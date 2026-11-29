# Memory and rendering throughput optimization

This is the complete updated Conduit source tree based on the supplied archive, including the earlier adaptive backend and pipeline worker policy changes. It is intended to be built separately or selected through Perlin's `PERLIN_CONDUIT_DIR` CMake option.

- Reusable GLES scratch arrays eliminate repeated allocations for buffer fill, texture repacking and readback. Each scratch object retains up to 16 MiB; oversized requests use temporary allocations. Readback preserves its zero-initialization behavior.
- Deferred mapped-memory uploads use reference-counted immutable snapshots. The device's idle snapshot pool retains at most eight buffers and 32 MiB; a buffer cannot be reused while a queued consumer owns it. Active transfers are not subject to the idle cap.
- The GLES idle command-stream pool retains up to 32 streams and 64 MiB, avoiding unbounded retention after large bursts.
- Vulkan timeline submission uses reusable thread-local scratch vectors.
- Host detection on Linux/Android respects CPU affinity and samples frequencies only from available CPUs. Pipeline compilation and recording policies leave headroom for rendering and application workers on constrained systems. Vulkan and D3D12 accept the pipeline worker budget; Metal uses a serial queue under constrained policy and a concurrent queue otherwise.
- Hardware GLES is not automatically penalized in favor of a software Vulkan implementation. Software adapter identification and per-adapter fallback settings are carried forward.

These changes trade bounded idle memory for fewer allocations and less contention. Backend selection is heuristic, not a native performance benchmark. No rendering quality reductions are intended.

## Verification

The available CPU/null backend was configured and built in Release mode:

```sh
cmake -S . -B build/null -G Ninja -DCMAKE_BUILD_TYPE=Release -DCONDUIT_VULKAN=OFF -DCONDUIT_GLES=OFF -DCONDUIT_METAL=OFF -DCONDUIT_D3D12=OFF -DCONDUIT_D3D11=OFF -DCONDUIT_WEBGPU=OFF -DCONDUIT_BUILD_TESTS=ON -DCONDUIT_INSTALL=OFF
cmake --build build/null
ctest --test-dir build/null --output-on-failure
```

All five tests passed. The new memory test covers 100,000 scratch leases, oversized requests, 40,000 concurrent immutable upload snapshots, non-aliasing, and late release. The profile test includes hardware GLES versus software Vulkan and verifies the constrained recording/pipeline worker policy. See MEMORY_THROUGHPUT_TEST_RESULTS.txt. Real GPU backends were not compiled or measured here; driver-level behavior and FPS need native testing.
