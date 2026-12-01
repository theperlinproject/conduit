# Second throughput optimization pass

This is a continuation of `HOT_PATH_OPTIMIZATION.md`, using the previously
optimized source as its baseline. Public headers, API contracts, rendering
settings, render ordering, and shader formats are unchanged.

## Changes

- Native GLES worker: move-only small-buffer jobs with a heap fallback for large
  or over-aligned captures. Reused producer/consumer batches avoid per-job heap
  allocation for ordinary upload and command captures. Shutdown drains queued
  work, recursive on-thread calls still execute inline, and each job releases
  captured upload storage before the next job runs. Exceptional producer bursts
  do not permanently retain oversized task arrays.
- Native GLES deferred uploads: use an exclusive immutable snapshot lease,
  eliminating shared-pointer control-block allocations. Size classes and bounded
  eviction improve buffer reuse when upload sizes vary. Uploads still copy the
  application shadow at flush time and execute in original queue order.
- GLES/WebGL: transient uniform data now uses reusable backing pages rather than
  replacing a single backing store in the middle of a command stream. This
  preserves earlier bound ranges across long lists, including unaligned uniform
  copies. Identical push-constant writes avoid further uploads; explicit state
  invalidation restores constants and stencil state. Pages are allocated lazily
  and kept at a workload high-water mark until device destruction. Very large
  streams can therefore consume more GPU memory than the old 1 MiB ring, which
  could overwrite still-bound ranges. This is a correctness/performance tradeoff,
  not a claim of reduced GPU memory usage in all workloads.
- GLES/WebGL: a last-framebuffer fast path bypasses the ordered framebuffer
  cache lookup for repeated attachments; deletion invalidates the cached pointer.
- Vulkan: index descriptor layouts once, avoid empty descriptor updates, and
  reset only frame descriptor pools actually touched by allocation attempts.
- D3D11: inline binding-to-entry lookup for common low binding numbers,
  preserving the old first matching array-index-zero rule and sparse fallback.
- Vulkan/D3D12: skip driver completion queries when no sealed retirements are
  pending. Frame-slot synchronization and explicit waits are unchanged.
- Vulkan, D3D12, D3D11, Metal, GLES, WebGPU: accumulate command-list statistics
  locally per submission, reducing atomic updates for multi-list submissions.

## Reproducible CPU measurements

GCC, C++23, `-O3 -DNDEBUG -pthread`, five runs per version on the same machine,
median elapsed time. The baseline is the *first optimized pass*, not the original
Conduit archive. Checksums match in every run. Allocation counts count ordinary
C++ heap allocations on the benchmark's producer thread, not driver allocations.

| Workload | Previous optimized pass | Second pass | Speedup |
| --- | ---: | ---: | ---: |
| 200,000 warm snapshot copies, 1–4 KiB | 12.483 ms | 9.764 ms | 1.28x |
| 163,840 queued worker jobs with 40 drains | 16.574 ms | 8.514 ms | 1.95x |
| 5,000,000 descriptor lookups (32 entries; hits and misses) | 82.713 ms | 24.531 ms | 3.37x |
| Statistics for 100,000 synthetic 32-list submissions | 45.542 ms | 2.003 ms | 22.74x |

The warm snapshot loop went from 200,000 ordinary producer allocations to zero.
The worker loop's median producer allocations went from 174,244 to 122 (including
synchronous drain tasks). These are deliberately isolated workloads. The 32-list
submission benchmark is not representative of every frame; one-list submissions
cannot realize that same speedup. None of the measurements is a GPU or in-game FPS
benchmark.

Build instructions for the CPU-only configuration are in `HOT_PATH_OPTIMIZATION.md`.
Use `build-cpu/tests/throughput_bench`, or compile the same benchmark source twice:

```sh
c++ -std=c++23 -O3 -DNDEBUG -pthread -DCONDUIT_PRIOR_PASS \
  -I/path/to/previous/include -I/path/to/previous/src \
  tests/throughput_bench.cpp -o prior_bench
c++ -std=c++23 -O3 -DNDEBUG -pthread -Iinclude -Isrc \
  tests/throughput_bench.cpp -o next_bench
./prior_bench
./next_bench
```

## Verification and limits

- All eight registered CPU/null Release tests passed.
- The new `throughput_test` passed AddressSanitizer and UndefinedBehaviorSanitizer
  with leak detection, including 20,000 queued immutable uploads, large/over-aligned
  task fallback, worker restart, randomized transient page allocation and 82,500
  descriptor lookups. It also checks sealed-only retirement polling and counters.
- Native graphics backend compilation and GPU tests remain unverified in this
  environment: external headers/dependencies and `slangc` are missing, and GitHub
  DNS resolution was unavailable. Clang-format was also unavailable.
- Run the existing native `render_selftest`, `gpu_selftest`, `pipeline_smoke` and
  `conduit_bench` where supported before release. Compare identical Perlin worlds,
  settings, render distances and camera paths, measuring median and 95th/99th
  percentile frame times. Neither the original nor these CPU benchmarks establish
  a maximum achievable FPS.
