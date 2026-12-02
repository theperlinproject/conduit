# Multi-queue scheduling

`submit_desc::wait_for_swapchain` defaults to true, preserving existing callers. Set it false for auxiliary submissions that do not access an acquired image. Vulkan no longer consumes the image-acquire semaphore for such submissions. The first graphics submission using the image must retain the default.

Vulkan queue selection prefers a separate transfer-only family, then an unused native queue. Where copy and compute share a lane, submissions remain ordered and can overlap graphics, but cannot be assumed to overlap one another.

`frame_compute_chain` is an optional frame dependency helper. Initialize on a device that supports native asynchronous compute and GPU waits; prime it with a graphics submission. A compute submission waits on the previous frame's graphics fence. The next graphics submission waits on the compute fence and an optional independent copy fence. Each timeline has one producer. Callers remain responsible for resource ownership and state transitions, resource lifetime, and avoiding additional unordered accesses. Wait for the device to become idle before shutdown. This is not a general render graph scheduler.

Build applications and Conduit together: `submit_desc` has changed. The null/CPU build with warnings as errors and all nine CTest tests passed. The matching Perlin GPU-core test also exercises the new chain and deferred transfers against the null device. Native Vulkan, D3D12 and other backend execution are unverified.

## Native queue topology and DX12 buffer transitions

`device_features::independent_copy_compute` distinguishes separate native copy/compute handles from aliases. The value is false for synchronous reference backends and when either queue is not separate from graphics. A true value does not guarantee physically independent GPU engines. Consumers can use it to avoid placing waits for previous graphics ahead of independent copy work on a shared lane.

DX12 `buffer_desc::cross_queue` no longer suppresses all explicit barriers on GPU-only buffers. For these resources, the caller-provided `buffer_barrier::before` state is used directly; no shared recording-time buffer state is mutated. Buffers decay to COMMON at ExecuteCommandLists boundaries, but COPY_DEST/UAV/INDIRECT transitions within a command list are necessary. As documented in Microsoft's D3D12 resource barrier guide, a promotable before-state is valid for a buffer that has decayed to COMMON. Callers must still supply correct logical before states and synchronize shared writers and consumers with fences. Non-cross-queue and fixed-state upload/readback buffers retain their established handling. The native GPU selftest now also exercises compact compute-generated indirect draws over three consecutive graphics/compute submissions. This new native test is syntax-checked here but has not run on a GPU. Rebuild dependents against the updated public device capabilities structure.
