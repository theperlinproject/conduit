#include "common/mip_chain.hpp"
#include "d3d12/d3d12_device.hpp"
#include "common/util.hpp"
#include "d3d12/d3d12_convert.hpp"

#include <d3dcompiler.h>
#include <algorithm>
#include <cstring>

namespace conduit::d3d12 {
    namespace {
        using compile_fn = decltype(&D3DCompile);
        compile_fn compiler() {
#ifdef CONDUIT_HAS_UWP
            return &D3DCompile;
#else
            static HMODULE dll = LoadLibraryW(L"d3dcompiler_47.dll");
            static const auto fn = dll ? function_cast<compile_fn>(GetProcAddress(dll, "D3DCompile")) : nullptr;
            return fn;
#endif
        }

        // A single fullscreen triangle, no vertex buffers. Sampling the source
        // subresource through a single-mip view matches the normalized-coordinate
        // linear blit (including odd extents). Depth uses nearest sampling.
        constexpr const char* kMipSource = R"hlsl(
struct Varying { float4 position : SV_Position; float2 uv : TEXCOORD0; };
Varying vsMain(uint id : SV_VertexID) {
    Varying v;
    v.uv = float2((id << 1) & 2, id & 2);
    v.position = float4(v.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return v;
}
Texture2D<float4> sourceTexture : register(t0);
SamplerState linearClamp : register(s0);
SamplerState pointClamp : register(s1);
float4 colorMain(Varying v) : SV_Target0 {
    return sourceTexture.SampleLevel(linearClamp, v.uv, 0);
}
float depthMain(Varying v) : SV_Depth {
    return sourceTexture.SampleLevel(pointClamp, v.uv, 0).r;
}
)hlsl";
    }

    bool mip_compiler_available() {
        return compiler() != nullptr;
    }

    bool mip_format_supported(format fmt, format_use use) {
        if (!has(use, format_use::sampled))
            return false;
        if (is_depth_format(fmt))
            return !has_stencil(fmt) && has(use, format_use::depth_target);
        // The shader writes floats. Integer and compressed targets are not
        // compatible with this filtered path, even if a driver samples them.
        switch (fmt) {
        case format::r8_uint:
        case format::r16_uint:
        case format::r32_uint:
        case format::rg32_uint:
        case format::rgba32_uint:
            return false;
        default:
            return has(use, format_use::color_target) && has(use, format_use::sampled_linear) &&
                   !get_format_info(fmt).compressed;
        }
    }

    ID3D12PipelineState* device::mip_pipeline(format fmt) {
        std::lock_guard lock(mip_mutex_);
        const auto found = mip_pipelines_.find(fmt);
        if (found != mip_pipelines_.end())
            return found->second.get();
        const auto compile = compiler();
        if (!compile)
            return nullptr;
        const bool depth = is_depth_format(fmt);
        const auto build = [&](const char* entry, const char* profile, winrt::com_ptr<ID3DBlob>& out) {
            if (out)
                return true;
            winrt::com_ptr<ID3DBlob> messages;
            const HRESULT hr = compile(kMipSource, std::strlen(kMipSource), "conduit mip generator", nullptr, nullptr,
                                       entry, profile, D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, out.put(), messages.put());
            if (FAILED(hr)) {
                report_error("mipmap shader compilation failed");
                return false;
            }
            return bool(out);
        };
        auto& ps = depth ? mip_depth_ps_ : mip_color_ps_;
        if (!build("vsMain", "vs_5_0", mip_vs_) || !build(depth ? "depthMain" : "colorMain", "ps_5_0", ps))
            return nullptr;
        if (!mip_root_) {
            D3D12_DESCRIPTOR_RANGE1 range{};
            range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
            range.NumDescriptors = 1;
            range.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE;
            D3D12_ROOT_PARAMETER1 param{};
            param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            param.DescriptorTable = {1, &range};
            param.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            D3D12_STATIC_SAMPLER_DESC samplers[2]{};
            for (UINT i = 0; i < 2; ++i) {
                auto& s = samplers[i];
                s.Filter = i ? D3D12_FILTER_MIN_MAG_MIP_POINT : D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT;
                s.AddressU = s.AddressV = s.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
                s.MaxAnisotropy = 1;
                s.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
                s.MaxLOD = D3D12_FLOAT32_MAX;
                s.ShaderRegister = i;
                s.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            }
            D3D12_VERSIONED_ROOT_SIGNATURE_DESC rs{};
            rs.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
            rs.Desc_1_1.NumParameters = 1;
            rs.Desc_1_1.pParameters = &param;
            rs.Desc_1_1.NumStaticSamplers = 2;
            rs.Desc_1_1.pStaticSamplers = samplers;
            winrt::com_ptr<ID3DBlob> code, error;
            if (FAILED(inst_->lib.serialize_root_signature(&rs, code.put(), error.put())) ||
                FAILED(device_->CreateRootSignature(0, code->GetBufferPointer(), code->GetBufferSize(),
                                                    winrt::guid_of<ID3D12RootSignature>(), mip_root_.put_void()))) {
                report_error("mipmap root signature creation failed");
                return nullptr;
            }
        }
        D3D12_GRAPHICS_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = mip_root_.get();
        pd.VS = {mip_vs_->GetBufferPointer(), mip_vs_->GetBufferSize()};
        pd.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
        pd.SampleMask = UINT_MAX;
        pd.SampleDesc.Count = 1;
        pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        pd.RasterizerState.DepthClipEnable = TRUE;
        for (auto& rt : pd.BlendState.RenderTarget) {
            rt.SrcBlend = rt.SrcBlendAlpha = D3D12_BLEND_ONE;
            rt.DestBlend = rt.DestBlendAlpha = D3D12_BLEND_ZERO;
            rt.BlendOp = rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
            rt.LogicOp = D3D12_LOGIC_OP_NOOP;
            rt.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        }
        auto& ds = pd.DepthStencilState;
        ds.DepthEnable = depth;
        ds.DepthWriteMask = depth ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
        ds.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
        ds.StencilReadMask = ds.StencilWriteMask = 0xff;
        ds.FrontFace = ds.BackFace = {D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP,
                                      D3D12_COMPARISON_FUNC_ALWAYS};
        const auto fm = map_format(fmt);
        pd.NumRenderTargets = depth ? 0 : 1;
        if (depth)
            pd.DSVFormat = fm.dsv;
        else
            pd.RTVFormats[0] = fm.view;
        winrt::com_ptr<ID3D12PipelineState> pso;
        if (FAILED(device_->CreateGraphicsPipelineState(&pd, winrt::guid_of<ID3D12PipelineState>(), pso.put_void()))) {
            report_error("mipmap graphics pipeline creation failed");
            mip_pipelines_.emplace(fmt, winrt::com_ptr<ID3D12PipelineState>{});
            return nullptr;
        }
        auto* result = pso.get();
        mip_pipelines_.emplace(fmt, std::move(pso));
        return result;
    }

    bool device::mip_descriptors(texture_rec& texture, uint32_t& descriptors) {
        const uint32_t count = texture.mips - 1;
        std::lock_guard lock(view_mutex_);
        if (texture.mip_offset != mip_views::invalid) {
            descriptors = mip_base_ + texture.mip_offset;
            return true;
        }
        if (!texture.external)
            texture.mip_offset = mip_views_.acquire(count);
        if (texture.mip_offset != mip_views::invalid)
            descriptors = mip_base_ + texture.mip_offset;
        else if (!ring_alloc(slot_, count, descriptors))
            return false;
        for (uint32_t i = 0; i < count; ++i) {
            D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
            srv.Format = texture.view_format;
            srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            srv.Texture2D.MostDetailedMip = i;
            srv.Texture2D.MipLevels = 1;
            device_->CreateShaderResourceView(texture.resource.get(), &srv, resource_heap_.cpu(descriptors + i));
            if (texture.mip_offset != mip_views::invalid)
                mip_targets_[texture.mip_offset + i] =
                    render_view_locked(texture, i + 1, 0, is_depth_format(texture.desc.format), false);
        }
        return true;
    }

    bool cmd_list::generate_mips(texture_handle h) {
        return record_mips(h, state::copy_dst, state::copy_dst);
    }

    bool cmd_list::generate_sampled_mips(texture_handle h, state initial) {
        return record_mips(h, initial, state::shader_read);
    }

    bool cmd_list::record_mips(texture_handle h, state initial, state final) {
        return record_mip_set(std::span(&h, 1), std::span(&initial, 1), final);
    }

    bool cmd_list::generate_sampled_mip_batch(std::span<const texture_handle> textures,
                                              std::span<const state> initial) {
        return detail::valid_mip_batch(textures, initial) && record_mip_set(textures, initial, state::shader_read);
    }

    bool cmd_list::record_mip_set(std::span<const texture_handle> textures, std::span<const state> initial,
                                  state final) {
        if (in_rendering_ || queue_ != queue_type::graphics)
            return false;
        struct chain {
            texture_rec* texture;
            uint32_t descriptors;
            const D3D12_CPU_DESCRIPTOR_HANDLE* targets;
        };
        std::array<chain, detail::mip_batch_limit> chains;
        for (size_t i = 0; i < textures.size(); ++i) {
            auto* t = device_.textures_.get(textures[i]);
            if (!t || t->desc.samples != 1 || t->desc.dim != texture_dim::tex2d || t->layers != 1 || t->simultaneous ||
                !has(t->desc.usage, texture_usage::copy_src) || !has(t->desc.usage, texture_usage::copy_dst) ||
                !has(t->desc.usage, texture_usage::sampled) ||
                !has(device_.caps_.format_support(t->desc.format), format_use::mip_blit))
                return false;
            if (t->mips <= 1)
                return textures.size() == 1 && initial[0] == final;
            const auto usage =
                is_depth_format(t->desc.format) ? texture_usage::depth_target : texture_usage::color_target;
            if (!has(t->desc.usage, usage))
                return false;
            if (i) {
                const auto* first = chains[0].texture;
                if (first->desc.format != t->desc.format || first->mips != t->mips ||
                    first->desc.width != t->desc.width || first->desc.height != t->desc.height)
                    return false;
                for (size_t j = 0; j < i; ++j)
                    if (chains[j].texture->resource.get() == t->resource.get())
                        return false;
            }
            chains[i].texture = t;
        }
        const auto* first = chains[0].texture;
        const bool depth = is_depth_format(first->desc.format);
        auto* pso = device_.mip_pipeline(first->desc.format);
        if (!pso || !device_.in_frame_)
            return false;
        for (size_t i = 0; i < textures.size(); ++i) {
            auto& c = chains[i];
            if (!device_.mip_descriptors(*c.texture, c.descriptors))
                return false;
            const auto offset = c.descriptors - device_.mip_base_;
            c.targets = offset < mip_views::capacity ? device_.mip_targets_.data() + offset : nullptr;
        }
        if (!heaps_set_) {
            ID3D12DescriptorHeap* heaps[] = {device_.resource_heap_.heap(), device_.sampler_heap_.heap()};
            list_->SetDescriptorHeaps(2, heaps);
        }
        list_->SetGraphicsRootSignature(device_.mip_root_.get());
        list_->SetPipelineState(pso);
        list_->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        const state target = depth ? state::depth_write : state::color_target;
        const auto sync = [&](std::span<const texture_barrier> transitions) { barrier(transitions, {}); };
        const auto draw = [&](uint32_t level) {
            const uint32_t w = std::max(1u, first->desc.width >> level);
            const uint32_t h = std::max(1u, first->desc.height >> level);
            const D3D12_VIEWPORT viewport{0, 0, static_cast<float>(w), static_cast<float>(h), 0, 1};
            const D3D12_RECT scissor{0, 0, static_cast<LONG>(w), static_cast<LONG>(h)};
            list_->RSSetViewports(1, &viewport);
            list_->RSSetScissorRects(1, &scissor);
            for (size_t i = 0; i < textures.size(); ++i) {
                const auto& c = chains[i];
                const auto view = c.targets ? c.targets[level - 1] : device_.render_view(*c.texture, level, 0, depth);
                if (depth)
                    list_->OMSetRenderTargets(0, nullptr, FALSE, &view);
                else
                    list_->OMSetRenderTargets(1, &view, FALSE, nullptr);
                list_->SetGraphicsRootDescriptorTable(0, device_.resource_heap_.gpu(c.descriptors + level - 1));
                list_->DrawInstanced(3, 1, 0, 0);
            }
            list_->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
        };
        if (textures.size() == 1) {
            const state read = final == state::shader_read ? state::shader_read : state::shader_read_fragment;
            detail::record_mip_chain(textures[0], first->mips, {read, target, initial[0], final}, sync, draw);
        } else {
            detail::record_sampled_batch(textures, initial, first->mips, state::shader_read, target, sync, draw);
        }
        invalidate_bound_state();
        // Internal draws used the same two device heaps as the application.
        heaps_set_ = true;
        have_viewport_ = have_scissor_ = false;
        return true;
    }
}
