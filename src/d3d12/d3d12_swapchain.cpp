#include "d3d12/d3d12_device.hpp"

#include "d3d12/d3d12_convert.hpp"

#include <algorithm>
#if defined(CONDUIT_HAS_UWP)
#include "d3d12/uwp_presentation_policy.hpp"
#include <cstdio>
#endif

namespace conduit::d3d12 {
    namespace {
        class swapchain_impl final : public conduit::swapchain {
        public:
            swapchain_impl(d3d12::device& device, const swapchain_desc& desc) : device_(device), desc_(desc) {}

            ~swapchain_impl() override {
                device_.wait_idle();
                release_buffers();
            }

            bool init() {
#if defined(CONDUIT_HAS_UWP)
                core_window_.copy_from(static_cast<IUnknown*>(desc_.window.window));
                if (!core_window_)
                    return false;
#else
                hwnd_ = static_cast<HWND>(desc_.window.window);
                if (!hwnd_)
                    return false;
#endif
                width_ = desc_.width;
                height_ = desc_.height;
                present_mode_ = desc_.present;
                image_count_ = std::clamp(desc_.image_count, 2u, 8u);
                tearing_ = device_.instance_info().tearing;
                hdr_ = false;

                DXGI_SWAP_CHAIN_DESC1 sd{};
                sd.Width = (std::max)(1u, width_);
                sd.Height = (std::max)(1u, height_);
                sd.Format = desc_.hdr ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_B8G8R8A8_UNORM;
                sd.SampleDesc.Count = 1;
                sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT | (desc_.allow_sampling ? DXGI_USAGE_SHADER_INPUT : 0);
                sd.BufferCount = image_count_;
                sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
                sd.Scaling = DXGI_SCALING_STRETCH;
                sd.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
                sd.Flags = (desc_.external_frame_pacing ? 0u : DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT) |
                           (tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0);
                winrt::com_ptr<IDXGISwapChain1> sc1;
                const auto create_chain = [&]() {
                    sc1 = nullptr;
#if defined(CONDUIT_HAS_UWP)
                    return device_.instance_info().factory->CreateSwapChainForCoreWindow(
                        device_.direct_queue().queue.get(), core_window_.get(), &sd, nullptr, sc1.put());
#else
                    return device_.instance_info().factory->CreateSwapChainForHwnd(
                        device_.direct_queue().queue.get(), hwnd_, &sd, nullptr, nullptr, sc1.put());
#endif
                };
                const auto try_format = [&]() {
#if defined(CONDUIT_HAS_UWP)
                    const auto choices =
                        uwp_presentation::candidates(desc_.external_frame_pacing, device_.instance_info().tearing);
                    HRESULT result = E_FAIL;
                    for (std::size_t i = 0; i < choices.count; ++i) {
                        const auto choice = choices.options[i];
                        sd.Flags = (choice.waitable ? DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT : 0u) |
                                   (choice.tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u);
                        sd.SwapEffect =
                            choice.discard ? DXGI_SWAP_EFFECT_FLIP_DISCARD : DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL;
                        result = create_chain();
                        if (SUCCEEDED(result) || result == DXGI_ERROR_DEVICE_REMOVED ||
                            result == DXGI_ERROR_DEVICE_RESET)
                            return result;
                    }
                    return result;
#else
                    return create_chain();
#endif
                };
                HRESULT hr = try_format();
                if (FAILED(hr) && desc_.hdr) {
                    sd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
                    hr = try_format();
                }
                if (FAILED(hr)) {
                    device_.check_removed(hr, "CreateSwapChain");
                    return false;
                }
                flags_ = sd.Flags;
                tearing_ = (flags_ & DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING) != 0;
                format_ = sd.Format;
                chain_ = sc1.try_as<IDXGISwapChain3>();
                if (!chain_)
                    return false;
#if !defined(CONDUIT_HAS_UWP)
                device_.instance_info().factory->MakeWindowAssociation(hwnd_, DXGI_MWA_NO_ALT_ENTER);
#endif
                if (flags_ & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT) {
                    chain_->SetMaximumFrameLatency(
                        std::min(image_count_ - 1, (std::max)(1u, device_.frames_in_flight())));
                    waitable_.attach(chain_->GetFrameLatencyWaitableObject());
                }

                if (format_ == DXGI_FORMAT_R16G16B16A16_FLOAT) {
                    UINT support = 0;
                    if (SUCCEEDED(chain_->CheckColorSpaceSupport(DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709, &support)) &&
                        (support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT)) {
                        hdr_ = SUCCEEDED(chain_->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709));
                    }
                }
#if defined(CONDUIT_HAS_UWP)
                std::fprintf(stderr,
                             "[conduit] CoreWindow swapchain: %s, buffers=%u, tearing=%s, waitable=%s, mode=%s\n",
                             sd.SwapEffect == DXGI_SWAP_EFFECT_FLIP_DISCARD ? "flip-discard" : "flip-sequential",
                             image_count_, tearing_ ? "yes" : "no", waitable_ ? "yes" : "no",
                             present_mode_ == present_mode::fifo        ? "fifo"
                             : present_mode_ == present_mode::immediate ? "immediate"
                                                                        : "mailbox");
#endif
                return wrap_buffers();
            }

            bool acquire(image& out) override {
                // The index and the latency object only move on with the present before this frame.
                device_.submissions().flush();
                if (width_ == 0 || height_ == 0)
                    return false;
#if !defined(CONDUIT_HAS_UWP)
                if (IsIconic(hwnd_))
                    return false;
#endif
                if (pending_resize_ && !do_resize())
                    return false;
                if (!chain_)
                    return false;
#if defined(CONDUIT_HAS_UWP)
                if (uwp_presentation::wait_for_display(present_mode_, desc_.external_frame_pacing, acquired_,
                                                       static_cast<bool>(waitable_)))
#else
                if (!acquired_ && waitable_)
#endif
                    WaitForSingleObjectEx(waitable_.get(), 1000, FALSE);
                const UINT index = chain_->GetCurrentBackBufferIndex();
                if (index >= textures_.size() || !textures_[index])
                    return false;
                acquired_ = true;
                out.index = index;
                out.texture = textures_[index];
                return true;
            }

            void present() override {
                if (!acquired_)
                    return;
                acquired_ = false;
                UINT interval = 1;
                UINT flags_out = 0;
                if (present_mode_ != present_mode::fifo) {
                    interval = 0;
                    if (present_mode_ == present_mode::immediate && tearing_)
                        flags_out = DXGI_PRESENT_ALLOW_TEARING;
                }
                if (auto& queue = device_.submissions(); queue.running()) {
                    queue.post([this, interval, flags_out] { present_now(interval, flags_out); });
                    return;
                }
                std::lock_guard lock(device_.direct_queue().mutex);
                present_now(interval, flags_out);
            }

            void present_now(UINT interval, UINT flags_out) {
                HRESULT hr = chain_->Present(interval, flags_out);
#if defined(CONDUIT_HAS_UWP)
                if (hr == DXGI_ERROR_INVALID_CALL && flags_out == DXGI_PRESENT_ALLOW_TEARING) {
                    // Keep flags_ unchanged: ResizeBuffers must retain the creation flags.
                    tearing_ = false;
                    std::fprintf(stderr, "[conduit] CoreWindow tearing rejected; using Present(0, 0)\n");
                    hr = chain_->Present(0, 0);
                }
#endif
                device_.check_removed(hr, "Present");
                if (FAILED(hr) && hr != DXGI_ERROR_DEVICE_REMOVED && hr != DXGI_ERROR_DEVICE_RESET)
                    pending_resize_ = true;
            }

            bool resize(uint32_t w, uint32_t h) override {
                device_.submissions().flush();
                if (w == 0 || h == 0) {
                    width_ = w;
                    height_ = h;
                    return false;
                }
                if (w == width_ && h == height_ && !pending_resize_)
                    return true;
                width_ = w;
                height_ = h;
                pending_resize_ = true;
                return do_resize();
            }

            void set_present_mode(present_mode mode) override { present_mode_ = desc_.present = mode; }
            format get_format() const override {
                return format_ == DXGI_FORMAT_R16G16B16A16_FLOAT ? format::rgba16_float : format::bgra8_unorm;
            }
            uint32_t width() const override { return width_; }
            uint32_t height() const override { return height_; }
            present_mode get_present_mode() const override { return present_mode_; }
            uint32_t image_count() const override { return image_count_; }
            bool is_hdr() const override { return hdr_; }
            bool external_frame_pacing() const override {
                return desc_.external_frame_pacing && !(flags_ & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT);
            }
            bool vendor_interposed() const override {
                // Streamline's documented query for the underlying native COM interface.
                static constexpr GUID native_interface{
                    0xadec44e2, 0x61f0, 0x45c3, {0xad, 0x9f, 0x1b, 0x37, 0x37, 0x92, 0x84, 0xff}};
                winrt::com_ptr<IUnknown> underlying;
                return chain_ && SUCCEEDED(chain_->QueryInterface(native_interface, underlying.put_void())) &&
                       underlying.get() != nullptr;
            }

        private:
            static std::string hex_string(uint32_t v) {
                static const char* digits = "0123456789abcdef";
                std::string out(8, '0');
                for (int i = 7; i >= 0; i--, v >>= 4)
                    out[i] = digits[v & 15];
                return out;
            }

            bool do_resize() {
                // buffers may still be in flight and every reference must be gone before ResizeBuffers
                device_.wait_idle();
                release_buffers();
                // A failed recreation can leave the chain empty; retry creation instead of dereferencing it.
                const HRESULT hr =
                    chain_ ? chain_->ResizeBuffers(0, width_, height_, DXGI_FORMAT_UNKNOWN, flags_) : E_FAIL;
                if (FAILED(hr)) {
                    device_.report_error("swapchain ResizeBuffers failed (0x" + hex_string(static_cast<uint32_t>(hr)) +
                                         "); building a new swapchain");
                    chain_ = nullptr;
                    waitable_.close();
                    desc_.width = width_;
                    desc_.height = height_;
                    acquired_ = false;
                    pending_resize_ = !init();
                    return !pending_resize_;
                }
                acquired_ = false;
                pending_resize_ = !wrap_buffers();
                return !pending_resize_;
            }

            bool wrap_buffers() {
                textures_.resize(image_count_);
                for (uint32_t i = 0; i < image_count_; i++) {
                    winrt::com_ptr<ID3D12Resource> res;
                    if (FAILED(chain_->GetBuffer(i, winrt::guid_of<ID3D12Resource>(), res.put_void()))) {
                        release_buffers();
                        return false;
                    }
                    texture_desc td;
                    td.width = width_;
                    td.height = height_;
                    td.format = get_format();
                    td.usage = texture_usage::color_target |
                               (desc_.allow_sampling ? texture_usage::sampled : texture_usage::none) |
                               texture_usage::copy_dst | texture_usage::copy_src;
                    textures_[i] = device_.wrap_swapchain_image(res.get(), td);
                    if (!textures_[i]) {
                        release_buffers();
                        return false;
                    }
                }
                return true;
            }

            void release_buffers() {
                for (texture_handle& t : textures_)
                    if (t)
                        device_.destroy_wrapped(t);
                textures_.clear();
            }

            device& device_;
            swapchain_desc desc_;
#if defined(CONDUIT_HAS_UWP)
            winrt::com_ptr<IUnknown> core_window_;
#else
            HWND hwnd_ = nullptr;
#endif
            winrt::com_ptr<IDXGISwapChain3> chain_;
            winrt::handle waitable_;
            std::vector<texture_handle> textures_;
            DXGI_FORMAT format_ = DXGI_FORMAT_B8G8R8A8_UNORM;
            UINT flags_ = 0;
            uint32_t width_ = 0, height_ = 0, image_count_ = 3;
            present_mode present_mode_ = present_mode::fifo;
            bool tearing_ = false, hdr_ = false, acquired_ = false, pending_resize_ = false;
        };
    }

    std::unique_ptr<conduit::swapchain> make_swapchain(d3d12::device& device, const swapchain_desc& desc) {
        auto sc = std::make_unique<swapchain_impl>(device, desc);
        if (!sc->init())
            return nullptr;
        return sc;
    }
}
