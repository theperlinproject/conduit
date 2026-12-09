# Native GPU regression checks

The portable `texture_table_test` checks 100,000 randomized slot operations,
stale generations, fallback descriptors and retirement. `sampled_texture_table`
provides a fixed-size indexed array on devices that advertise bindless support.
It publishes immutable binding entries; the application owns the textures,
bind-group cache and submission lifetimes. The API does not provide a global
unbounded descriptor heap, update-after-bind, or a replacement material system.

The native `gpu_selftest` additionally checks fused versus separate raster
passes with full image readback, and two immutable descriptor-table snapshots
using nonuniform shader indices. It runs the descriptor check on graphics and
on asynchronous compute where supported. Queue graph synchronization precedes
readback. Missing compiled shader binaries are failures, not skips.

With a normal configured native test build, run:

```
ctest --test-dir build --output-on-failure --no-tests=error -R gpu_selftest
```

For dedicated hardware testing, configure with `CONDUIT_BUILD_TESTS=ON` and
`CONDUIT_REQUIRE_GPU_TESTS=ON`, Slang and either Vulkan or DX12 (DX12 needs
DXC). This fails configuration when native tests cannot be registered and
requires an integrated or discrete GPU at runtime. Select the relevant
backend with `-R gpu_selftest_vulkan` or `-R gpu_selftest_d3d12`. If the device
is supposed to support bindless or independent compute, set the environment
variables `CONDUIT_REQUIRE_BINDLESS_TESTS=1` and/or
`CONDUIT_REQUIRE_ASYNC_TESTS=1` before running the executable directly.
On general-purpose CI, missing optional GPU features are reported as skipped;
software drivers may still execute the other native checks. Windows CI now
fetches DXC to build and register the DX12 regression shaders.

Use real hardware and timestamped captures for FPS conclusions. Portable
unit tests do not establish native graphics correctness or performance.

The shader packer supports optional target-specific variants through
`--variant PROGRAM:SUFFIX:DEFINE:TARGETS`. This appends programs without
changing the base program IDs; each variant carries only the selected target
blobs and a separate compiler cache key. The portable `shader_variants_test`
checks pack serialization without needing a shader compiler. Fixed-size
texture tables may also use Vulkan's enabled nonuniform sampled-image
indexing feature without requiring runtime arrays or partially bound slots.

The `pipeline_smoke_async_*` tests also exercise asynchronous native graphics
pipeline compilation using `device::get_pipeline_status`. This nonblocking
query lets applications retain a compatible fallback until an optional pipeline
is ready. The synchronous smoke test requires ready handles immediately. Both
tests reject failed compilation and check that destroyed native handles are no
longer usable. The portable `shader_lookup_test` compares indexed shader-name
lookups with the original linear searches across copies, moves, and reloads.
