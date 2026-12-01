# Renderer hot-path optimizations

This update is based on the supplied Conduit source (3c8af0ce894d1c1853926312667f59c4e279c860). It leaves the public headers, API and shader contracts unchanged. No rendering quality settings have been reduced.

## Changes

- **GLES / WebGL:** one capacity check per recorded command, uninitialized spare command-stream storage, retained stream allocations, batched worker queue draining, direct single-list submissions, cached transfer/indirect buffer bindings, precomputed active binding slots, and resource pointer reuse within a single replay. Existing upload ordering and resource lifetime rules remain in effect.
- **Vulkan / D3D12:** avoid repeated identical push-constant writes and redundant successful state validation when the tracked resource state has not changed. D3D12 additionally reuses unchanged dynamic CBV root bindings. Native-state invalidation still forces rebinding.
- **D3D11 / Metal / WebGPU:** avoid marking identical vertex and index bindings dirty. WebGPU also avoids redundant viewport, scissor and stencil state changes and visits only dirty binding slots. Required vertex streams are marked dirty on pipeline changes where necessary.
- **Shared resource management:** combine handle generation and liveness into one atomic metadata word; traverse handle pages directly; retire the ready prefix of monotonically ordered fence requirements, with a full-scan fallback for unordered requirements. Multi-queue completion and callback reentrancy are preserved.

## Local CPU benchmark

GCC, C++23, `-O3 -DNDEBUG -pthread`; median elapsed times of repeated runs on the same machine. The original and optimized cases process identical inputs with matching checksums and release counts.

| Workload | Original | Optimized |
| --- | ---: | ---: |
| Command recording, 50 synthetic frames, 20,000 draws/frame | 5.968 ms | 2.636 ms |
| Deferred retirement, 12,000 queued releases with advancing fence polls | 291.434 ms | 0.424 ms |
| 5,000,000 shuffled resource handle lookups | 10.896 ms | 10.065 ms |

The retirement workload intentionally stresses a large ordered backlog. Its speedup is not a prediction of normal frame-time improvement. These measurements are CPU microbenchmarks, not native GPU rendering or Minecraft FPS results. Actual results depend on hardware and workload.

Build the CPU tests without external GPU dependencies:

```sh
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release \
  -DCONDUIT_BUILD_TESTS=ON -DCONDUIT_VULKAN=OFF \
  -DCONDUIT_D3D12=OFF -DCONDUIT_D3D11=OFF -DCONDUIT_METAL=OFF \
  -DCONDUIT_GLES=OFF -DCONDUIT_WEBGPU=OFF -DCONDUIT_STREAMLINE=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

Run `build-cpu/tests/hot_path_bench` for the optimized microbenchmark. For a direct comparison, use the same compiler and the same benchmark source against the unmodified and modified source trees:

```sh
c++ -std=c++23 -O3 -DNDEBUG -pthread -DCONDUIT_ORIGINAL_STREAM \
  -I/path/to/original/include -I/path/to/original/src \
  tests/hot_path_bench.cpp -o original_bench
c++ -std=c++23 -O3 -DNDEBUG -pthread -Iinclude -Isrc \
  tests/hot_path_bench.cpp -o optimized_bench
./original_bench
./optimized_bench
```

## Validation status

- All seven registered Release CPU/null tests passed.
- The new `hot_path_test` also passed AddressSanitizer and UndefinedBehaviorSanitizer, with leak detection enabled.
- The test covers command-stream equivalence and overflow, handle recycling, successful-validation caching, GL worker ordering and shutdown, and advancing multi-queue retirement.
- Native backend compilation and GPU tests are not verified in the delivery environment: dependency retrieval failed (GitHub DNS unavailable), and `slangc` was unavailable. Run the existing shader, rendering and benchmark suites on the target platforms before release.
- Clang-format was unavailable in the delivery environment.

For a Perlin source checkout that supports a local Conduit override, configure Perlin with `-DPERLIN_CONDUIT_DIR=/absolute/path/to/conduit-main`. No API migration is required.
