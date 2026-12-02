# Native WindowsStore renderer

Conduit is responsible for its UWP renderer. Consumers do not need to modify its
source at configure or build time. UWP is selected by `CMAKE_SYSTEM_NAME` equal
to `WindowsStore`. The x64 target uses Direct3D 12 only; desktop Direct3D, Vulkan,
Metal, GLES, WebGPU and Streamline are not substituted into the AppContainer.
Desktop tests are disabled by default for WindowsStore because these console
executables are not packaged UWP applications. A separate desktop build can
run the existing tests. `CONDUIT_HAS_UWP=1` is a public target definition.

## Surface and lifecycle

`native_window::window` is a borrowed ABI `IUnknown*` for the application's
CoreWindow, retained by the swapchain. This differs from the desktop HWND
contract; no `native_window` layout change is needed. The caller owns window
activation, application suspension, resize notifications, device loss recovery,
and shutdown. The backend uses `CreateSwapChainForCoreWindow` with flip
sequential presentation, no desktop tearing flag or HWND association, and
waitable frame latency when supported. If creation fails, it can retry without
the optional waitable flag, and then use the existing SDR format fallback if
HDR is unsupported. A failed resize can be retried without a null-chain
dereference. Desktop HWND presentation retains its original flip-discard path.

## OS integration

D3D12 and DXGI entry points are imported through Windows SDK libraries. The
fence path uses an auto-reset `CreateEventExW` event and
`WaitForSingleObjectEx`; already-completed fences avoid creating/waiting on an
event. The UWP host profile reads `MemoryManager.AppMemoryUsageLimit`, not total
physical RAM. The caller's WinRT apartment is respected and balanced. DXGI
memory-budget reporting can retain the local segment result on UMA systems
that do not report a non-local segment. The application budget is not a promise
of dedicated VRAM; host and GPU allocations may share the same physical RAM.

## Building and validation

Use `cmake --preset windows-uwp-x64` in a UWP x64 developer prompt, optionally
specifying `-DCMAKE_SYSTEM_VERSION=<installed SDK>`. The `uwp` job in the existing CI workflow
compiles Conduit separately. It produces a library, not a standalone AppX.
Perlin provides the application lifecycle, input, audio, networking, app manifest,
packaging and signing. It links this library like any other Conduit target.

This source was based on the saved `conduit-gpu-work-optimized.zip` archive.
All preexisting queue-graph and throughput optimizations are retained.
The CPU/null-backend tests can be run without graphics dependencies. WindowsStore
compilation, real DX12 feature queries, shader model 6.0 support, descriptor
heap creation, queue scheduling, swapchain presentation, resume, and Xbox One
and Series console resource budgets need actual Windows/Xbox validation.
This is native UWP implementation work, not a claim of verified console support.

References:
- https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_2/nf-dxgi1_2-idxgifactory2-createswapchainforcorewindow
- https://learn.microsoft.com/en-us/windows/uwp/gaming/reduce-latency-with-dxgi-1-3-swap-chains
- https://learn.microsoft.com/en-us/windows/uwp/xbox-apps/system-resource-allocation
