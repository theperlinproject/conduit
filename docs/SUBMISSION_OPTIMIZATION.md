# GPU-driven submission and scheduling

This pass builds on the hot-path and throughput optimizations. The new helpers are exported by `<conduit/submission.hpp>` and the umbrella header. Existing calls remain available. Recompile applications and backends together: capability, limit and option structs have new fields.

## GPU-generated draws

Use `gpu_cull_job`, `record_gpu_cull` and `record_gpu_draws` to generate indexed indirect commands without CPU readback. The application owns the candidate buffer, compute shader, pipeline, descriptors and geometry. The helpers own the argument/count buffer transitions, count clear, dispatch and draw recording. Bind compute state before culling outside rendering, then bind graphics state inside rendering before drawing. Set `args_before` and `count_before` to the actual previous states (normally indirect argument on reuse). Allocate GPU-only argument storage with storage and indirect usage; the optional separate count buffer also requires copy destination usage. Keep all resources alive until execution completes.

- Fixed slots: write every indexed command, including zero count for culled slots. Requires `indexed_indirect` and `compute_dispatch`.
- Compact count: atomically append visible commands and bounds-check each write. Requires `multi_draw_indirect` and `draw_indirect_count`, and the count must fit the backend limit. WebGPU compact commands must be tightly packed.
- For unsupported capabilities retain the CPU renderer. GPU culling is an application integration, not an automatic replacement for existing draws. Split compact workloads by compatible graphics state and hardware draw-count limit.

## Indirect batching

`indirect_draw_batch::add` merges physically contiguous ranges with identical buffer and stride. `record` validates all ranges before recording. Only group draws with identical pipeline, bindings, vertex/index geometry and dynamic state. Shader draw IDs must not depend on resetting at original call boundaries. Clear and reuse the planner between state groups. Vulkan fixed-slot draws are split at the hardware limit. Native GLES can additionally merge adjacent indirect recordings when `device_options::merge_adjacent_indirect_draws` is explicitly enabled; leave it disabled for draw-ID-sensitive applications.

## Async transfers

Populate `buffer_upload_batch` with aligned, nonoverlapping ranges targeting fresh exclusive GPU-only buffers. Adjacent compatible ranges are coalesced. Flush mapped staging data as required before submit. Supply a live fence and a strictly increasing nonzero value. The helper chooses a dedicated copy queue only with GPU queue waits; otherwise it uses graphics. Call `acquire` before consuming the buffers in later graphics submissions. On a dedicated queue this records the queue wait and ownership acquisition without blocking the CPU. Keep the staging allocation unchanged until the transfer fence completes; keep destinations and the fence alive through their consuming work. Call `clear` after acquiring to reuse the planner. Keep upload sources exclusive to this work or use cross-queue staging buffers. This helper is not a texture-streaming scheduler or a safe mechanism for rewriting live buffers; those require application-managed hazards and lifetimes.

## Persistent pipeline caches

Before device creation, call `load_pipeline_cache(path, adapter, application_key)` and pass the resulting bytes in `device_options::pipeline_cache_data`. Keep the bytes valid through device creation. After warmup, call `save_pipeline_cache(path, dev, application_key)` when pipeline creation is quiescent. Use a versioned application key including shader/build compatibility and a separate path for each adapter. The wrapper is bounded, checksummed, keyed to adapter and application, and rejects malformed inputs. Use one writer per cache file. Files are local caches, not trusted distributed shader packages. Vulkan validates the native cache header; D3D12 keeps the native pipeline library input alive. Native GLES program-binary caching is opt-in using `cache_gles_program_binaries` (or supplying cache bytes); unsupported drivers/WebGL use normal linking. A failed binary load falls back to linking. Existing asynchronous pipeline compilation behavior remains intact.

## Parallel recording

Create one persistent `parallel_recorder` rather than creating threads per frame. Submit a span of `recording_job` objects with nonthrowing callbacks and stable contexts. Call `record(dev, queue, jobs, true)` only when recordings are independent, the backend supports it and order-sensitive validation is disabled. Do not mutate the device, shared resources or frame slot during recording. The helper returns lists in input order; submit in that order after checking every pointer. Small workloads and unsupported backends use serial recording. Returned spans are invalidated by the next record call. This parallelizes recording, not arbitrary resource creation or dependent rendering.

## Render-pass fusion

`record_render_passes` merges adjacent explicit `render_pass_job` entries only when the next job opts in, attachment subresources and depth modes agree, the preceding job stores, the next loads, and there are no resolves. First load and final store semantics are preserved. Each callback binds all needed state and records only draws; no barriers, attachment reads, render begin/end, boundary timing or reliance on encoder resets. Keep callbacks nonthrowing. The caller still manages resource transitions outside these jobs. Do not fuse passes with sampled attachment dependencies or other hazards. This is an explicit scheduling helper, not a general frame-graph optimizer.

## Validation and Perlin integration

`submission_test` exercises 10,000 contiguous ranges collapsing into one planned range, randomized range validation, staged buffer copies with both queue choices, cull command validation, pass compatibility, worker ordering, and malformed cache files. Null execution does not execute GPU shaders. The GPU self-test also exercises the new helpers when the native backend is available. CPU/null release tests and the new sanitizer test passed. Native GPU compilation, execution and in-game FPS measurements remain outstanding; no resolution or graphics-quality changes were made.

Perlin should construct material-compatible chunk and entity command lists, implement its culling shader using its own visibility data, use transfer fences to publish fresh meshes, persist caches at startup/shutdown, partition independent recording work, and opt in to compatible pass fusion. Benchmark each integration on the target GPU; throughput wins depend on workload and driver support.
