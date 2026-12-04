# conduit

conduit is a cross-platform rendering hardware interface for C++23. One API drives Vulkan, Direct3D 12, Direct3D 11,
Metal and WebGPU, with a null backend for headless tests. It also picks the best API and adapter for the machine it runs on.

```cpp
#include <conduit/device.hpp>

auto instance = conduit::create_instance(conduit::api::vulkan);
auto device = instance->create_device({});

conduit::buffer_desc desc;
desc.size = 64 << 10;
desc.usage = conduit::buffer_usage::vertex | conduit::buffer_usage::copy_dst;
conduit::buffer_handle vertices = device->create_buffer(desc);

device->begin_frame();
conduit::command_list* list = device->acquire_command_list(conduit::queue_type::graphics);
list->fill_buffer(vertices, 0, desc.size, 0);
device->submit(conduit::queue_type::graphics, list);
device->end_frame();
```

## Backends

| Backend      | Option            | Default on                  |
|--------------|-------------------|-----------------------------|
| Vulkan       | `CONDUIT_VULKAN`  | Windows, Linux, Android (1.1 or newer; 1.2 and 1.3 take the fast paths) |
| Direct3D 12  | `CONDUIT_D3D12`   | Windows                     |
| Direct3D 11  | `CONDUIT_D3D11`   | off                         |
| Metal        | `CONDUIT_METAL`   | macOS, iOS                  |
| WebGPU       | `CONDUIT_WEBGPU`  | Emscripten                  |
| OpenGL ES 3 / WebGL 2 | `CONDUIT_GLES` | everywhere except Apple (last resort) |
| Streamline   | `CONDUIT_STREAMLINE` | Windows x64 (DLSS, Reflex, frame generation) |

Other options:

| Option                       | Default | Effect                                              |
|------------------------------|---------|-----------------------------------------------------|
| `CONDUIT_LTO`                | off     | link-time optimization (on in the presets)          |
| `CONDUIT_UNITY_BUILD`        | off     | compile each backend as one unit (a clean build of the library takes about 30% less) |
| `CONDUIT_PGO`                | empty   | `generate` builds an instrumented library, `use` builds from `CONDUIT_PGO_DATA` (clang, gcc) |
| `CONDUIT_CLANG_TIDY`         | off     | run `.clang-tidy` on every conduit source as it compiles |
| `CONDUIT_WARNINGS_AS_ERRORS` | off     | `-Werror` / `/WX`                                   |
| `CONDUIT_BUILD_TESTS`        | top level only | tests                                        |
| `CONDUIT_INSTALL`            | top level only | install and package config                   |

Desktop backends load their drivers at run time. If a loader or driver is missing, `create_instance` returns null instead of
failing to start. WindowsStore uses native OS imports instead of dynamic desktop loaders.

## Xbox Dev Mode / WindowsStore x64

Conduit includes a native UWP Direct3D 12 path. Configure for WindowsStore, not
a desktop executable repackaged as AppX. On Windows with the UWP C++ tools and
Windows SDK installed, use a fresh UWP developer prompt:

```bat
vcvarsall.bat x64 store 10.0.22621.0
cmake --preset windows-uwp-x64
cmake --build --preset windows-uwp-x64
```

The `uwp` job in the existing CI workflow compiles this target. When used by a CMake
application with `CMAKE_SYSTEM_NAME=WindowsStore`, it exports
`CONDUIT_HAS_UWP=1`, selects DX12, and links the required OS import libraries.
For this build, pass an ABI `IUnknown*` for a CoreWindow in
`native_window::window`; desktop builds still use an HWND. See
[WindowsStore integration](docs/WINDOWSSTORE.md) for the contract and validation limits.

## Vulkan 1.1

Devices that only have Vulkan 1.1 work. Missing features are emulated with extensions or fallbacks (timeline semaphores
through pooled fences, a render pass instead of dynamic rendering, legacy barriers). That code only runs when the feature
is absent, so Vulkan 1.2 and 1.3 devices take exactly the same paths as before. `tools/pack_shaders.py` emits SPIR-V 1.3
so the same pack loads on 1.1 devices.

## OpenGL ES and Firefox

`CONDUIT_GLES` is the last-resort backend. Scoring always ranks it below every other API, so it is only picked when
nothing else works: older phones without Vulkan 1.1, and Firefox, which has no WebGPU (Emscripten builds it as WebGL 2 on
`#canvas`). Shaders come from the `spirv` pack and are translated at pipeline creation with SPIRV-Cross. The context
lives on a worker thread and command lists are replayed there at submit.

Limits: one GL context; no timestamps; no `draw_indexed_indirect_count`; compute, storage buffers and storage images need
ES 3.1 (not WebGL 2); upload buffers must be `flush()`ed before GPU use; each frame ends with one blit to the window. It
has not been run on a GPU yet, so treat it as unverified.

## Headers

| Header                         | Contents                                                     |
|--------------------------------|--------------------------------------------------------------|
| `conduit/types.hpp`            | handles, formats, resource and pipeline descriptions         |
| `conduit/device.hpp`           | `instance`, `device`, `command_list`, `swapchain`            |
| `conduit/render_profile.hpp`   | system probing, `choose_profile` (API, adapter, tier, features, tuning) and `adaptive_tuner` |
| `conduit/shader_library.hpp`   | reads shader packs built by `tools/pack_shaders.py`          |
| `conduit/vendor.hpp`           | upscaling, frame generation and low-latency sessions         |
| `conduit/conduit.hpp`          | all of the above                                             |

## Using it from CMake

```cmake
include(FetchContent)
FetchContent_Declare(conduit GIT_REPOSITORY https://github.com/theperlinproject/conduit.git GIT_TAG main)
FetchContent_MakeAvailable(conduit)
target_link_libraries(app PRIVATE conduit::conduit)
```

You can also use it as a subdirectory (`add_subdirectory(conduit)`), or install it and call `find_package(conduit CONFIG REQUIRED)`.
Dependencies (Vulkan-Headers, volk, VMA, DirectX-Headers, D3D12MA, Streamline, wgpu-native) are fetched at their pinned
revisions. Point `CONDUIT_DEPS_DIR` at a directory of checkouts to build offline.

## Shader packs

Shaders are written in Slang. `tools/pack_shaders.py` compiles each program for every target the enabled backends read
(SPIR-V, DXIL, HLSL, MSL, WGSL) and packs them with their uniform layout. `conduit_add_shader_pack()` wraps it:

```cmake
conduit_add_shader_pack(app_shaders
    OUTPUT ${CMAKE_BINARY_DIR}/app.pack
    SLANGC ${SLANGC}
    SLOTS ${CMAKE_SOURCE_DIR}/shaders/texture_slots.json
    TARGETS spirv msl
    PROGRAMS ${CMAKE_SOURCE_DIR}/shaders/programs)
```

The binding layout is as follows. Uniforms go in set 0, binding 0. Texture slot *n* goes in set 1, binding 2*n*, with its sampler at binding 2*n*+1.

## Choosing a configuration

`probe_system` lists every adapter on every compiled API with its capabilities, `query_system` describes the host (OS,
cores and how many of them are fast, memory), and `choose_profile` turns both into a `render_profile`:

```cpp
conduit::user_choice user;
user.workload = conduit::workload::draw_heavy;   // or balanced, gpu_heavy, texture_heavy, compute_heavy, low_latency, efficiency
user.expected_draws = 20000;
user.output_width = 3840, user.output_height = 2160;
const conduit::render_profile profile =
    conduit::choose_profile(conduit::probe_system({}), user, failures, conduit::query_system());
auto device = conduit::create_instance(profile.api)->create_device(profile.device());
std::puts(profile.explain().c_str());
```

The profile is deterministic for a given probe, host and `user_choice`. It carries the API and adapter, a tier, frames in
flight, whether to cull and draw GPU-side, recording and pipeline thread counts, the smallest list worth a thread, an upload
ring size, a memory budget, a render scale and the upscalers that apply. A feature is turned on when it pays for itself in
the stated workload, not merely because the hardware has it: a few hundred draws are culled on the CPU, a GPU that shares
its memory gets no second compute queue, a latency-sensitive title gets no generated frames and a shallower queue.

Nothing is hidden. `profile.decisions` lists every feature considered as enabled, unused (available but left off) or
unavailable, each with its reason; every candidate in `profile.fallbacks` carries the terms its score is the sum of; and
`explain()` prints all of it. `user_choice::api`, `adapter_index`, `tier` and `bias` override the heuristics, and
`known_failure` records keep a driver that crashed from being picked again.

`adaptive_tuner` is optional and runs while the application does. Fed one CPU and GPU time per frame, it says which of
the two is the bottleneck and nudges the render scale and the number of recording threads. A reading has to hold for
`settle_frames` before anything changes and nothing changes again for `cooldown_frames`, so a scene on the edge does not
flip settings back and forth. `hardware_key` names the API, GPU, driver and core count a tuned value was measured on, for
applications that store one.

## Building and testing

```sh
cmake --preset linux-clang
cmake --build --preset linux-clang
ctest --preset linux-clang
```

The shader and GPU tests are registered when `slangc` is found (on `PATH`, or in `CONDUIT_DEPS_DIR/slang/bin`). The GPU tests
exit with code 77 (skipped) on machines without a driver. `render_selftest <pack> <api>` draws 256 tiles whose colours
encode the bind group, texture, uniform offset and vertex range each draw used and checks every one after reading them
back, on Vulkan, Direct3D 12, Metal and WebGPU.

## Measuring

`tests/conduit_bench <pack> [api ...] [--draws N] [--frames N] [--json file]` measures what conduit itself costs on each
API: recording (four draw patterns), submission, CPU and GPU frame time, barriers, indirect draws, creation and
destruction of bind groups, buffers, textures and pipelines, uploads, recording on 1 to 8 threads, start-up, and
allocations per frame. Every row is a distribution (median, p95, p99, min, max, average), and `--json` writes the table
for comparing builds and backends. Where the platform reports it, recording is also given in instructions per draw: unlike
a timer that number does not move with machine load, so it is the one to compare two builds by.

## Performance

- `texture_usage::transient` marks a render target whose contents never leave its pass (a multisampled colour target,
  a depth buffer nothing reads later). On Apple GPUs it is given no memory at all: a 1440p 4x colour and depth pair
  with its resolve target went from 198 MiB to 28 MiB on an M4.
- A texture can be viewed in a second format only when `texture_desc::view_format` names it. Textures that can be
  reinterpreted lose framebuffer compression on most GPUs, and every colour texture used to be created that way:
  sixteen 2048x2048 passes that each read the previous one take 1.1 to 2.4 ms on an M4 without it and 4.4 to 5.4 ms
  with it.
- The Metal backend drains the autoreleased objects it creates, so a render thread without an autorelease pool no
  longer grows by a couple of kilobytes every frame.
- GPU-driven rendering by default where the hardware has it: `device_features::gpu_driven` is set when multi draw
  indirect and a GPU-side draw count are both available (Vulkan with `drawIndirectCount`, Direct3D 12, null), and
  `render_profile::gpu_culling` follows it. `draw_indexed_indirect_count` without driver support runs every slot
  instead of failing, like the backends that never had it: the culling pass zeroes unused slots.
- Pipelines compile off the render thread on Vulkan and Direct3D 12 with `device_options::async_pipelines` (it already
  did on Metal).
  The first bind waits up to 4 ms, after that draws with a pipeline still compiling are skipped instead of stalling
  the frame. `CONDUIT_SYNC_PIPELINES=1` turns it off. `device_stats::pipelines_pending` counts the ones in flight.
- Work graphs on Direct3D 12: `device_features::work_graphs` (tier 1.0, shader model 6.8),
  `device::create_work_graph` from a `lib_6_8` DXIL library with a pipeline layout as its global root signature,
  bound with `set_pipeline` and run with `command_list::dispatch_graph`. Elsewhere `create_work_graph` returns null.

- Draw, bind and barrier recording does not allocate once warmed up: command lists, barrier scratch and descriptor pools are pooled and reused.
- Redundant `set_pipeline`, `set_bind_group` and `set_vertex_buffer` calls are dropped, and dirty bind groups are bound in contiguous runs.
- Statistics are counted per command list and folded in once at submit, so recording on several threads shares no cache lines.
- Handle lookups are lock free: pool pages never move, and a generation in every handle catches stale use.
- Indirect draws use multi-draw indirect and GPU-side draw counts where the driver supports them. Otherwise they fall back to a loop.
- Pipelines compile off the render thread where the API allows it, and pipeline caches can be saved and reloaded.

See [hot-path optimizations and CPU benchmark results](docs/HOT_PATH_OPTIMIZATION.md) for additional renderer changes and reproducible comparisons.

See [GPU-driven submission and scheduling](docs/SUBMISSION_OPTIMIZATION.md) for the new indirect batching, GPU culling, asynchronous upload, persistent pipeline cache, parallel recording and render-pass fusion helpers and their integration contracts.

## Style

`.clang-format` and `.clang-tidy` define the house style: snake_case everywhere, a trailing underscore on private members,
and no `k` prefix on constants.


## Native frame generation

See [native frame generation integration and validation](docs/native-frame-generation.md).

### Optional frame-slot readiness

`device::next_frame_ready()` reports whether the next frame's reusable resources are
available without waiting for GPU fences, where supported (Vulkan, D3D12, Metal and Null).
`std::nullopt` means readiness is unknown. A true result is not a guarantee that swapchain
acquisition or presentation cannot block. Applications can use this hint to skip optional
synthetic frames instead of competing with their real rendering work. The
`CONDUIT_FRAME_SLOT_READINESS_ABI` macro identifies the interface; rebuild applications
against this revision because the C++ virtual interface has changed.
