# Conduit performance update R3

Baseline was conduit-main (31).zip. The same fixtures ran with each version's own headers and implementations. Nine alternating paired runs rotated across logical CPUs 2, 5 and 7 on a shared x86-64 Linux host with GCC 14.2, C++23 and -O3. All paired checksums matched. The table shows medians of the run statistics. Tail timings were noisy even on unchanged code. [Raw runs](R3Fixtures.csv) include slowdowns and unchanged control workloads.

The frame and changing graph fixtures use 30 warm-ups and 600 timed calls. The 24-node queue fixtures report the median of nine 10,000-compile batches without percentiles. The changing graph uses 256 nodes. Frame release retires 4,096 handles.

| CPU operation | Before ns | R3 ns | Before p99 ns | R3 p99 ns |
|---|---:|---:|---:|---:|
| frame_release | 31109.00 | 27633.00 | 104966.00 | 102597.00 |
| changing_graph | 4590.00 | 3864.00 | 13836.00 | 4952.00 |
| queue_mixed | 90.11 | 60.02 | — | — |
| queue_varying | 388.62 | 377.99 | — | — |
| queue_serial | 43.73 | 44.07 | — | — |

## Queue and resource lifetime checks

The direct table is allocated on a stack-table collision for graphs with at least 128 nodes. On this ABI it uses 12 KiB, substituting for a 24 KiB overflow table on the dense fixture. Sparse workloads may retain both tables. Retired handles reuse the validated slot and still release owning values immediately.

A separate comparison across 2,000 random graphs of 1 to 601 nodes, each compiled twice, produced identical waits and signals to the baseline. This included aligned IDs and explicit dependencies. Portable and null-backend checks passed, including handle reuse and concurrent reads. The shared mip scheduler passed 1,395 batch configurations covering Vulkan and both D3D12 target states under AddressSanitizer and UndefinedBehaviorSanitizer.

## GPU command changes

Perlin groups independent Java shader pack color and shadow mip inputs after checking history and pending clears. The grouping requires matching dimensions and level counts. D3D12 also requires a common format. Unsupported groups fall back to individual chains. Vulkan retains linear color and nearest depth filtering. D3D12 uses the existing color and depth shaders. No resolution, sample count, render distance or shader pack options were lowered.

For four compatible 2048 × 2048 inputs with 12 levels starting in attachment states, the common scheduler issues 12 barrier batches instead of 48. All 44 mip draws or blits and the individual subresource transitions remain. D3D12 can bind one pipeline instead of four and set the viewport and scissor 11 times each instead of 44. These are command counts. They do not predict a 75% time reduction. Batching may delay an individual chain behind the other chains. D3D12 also explicitly discards the selected mip of eligible single-plane color attachments with a don't-care load.

The terrain compute shader now addresses a changed interval of indirect slots when the view matches a committed dispatch. A 1,000-frame CPU model matched full recomputation and counted 22,074 versus 11,711 workgroups. Savings depend on camera motion and the distribution of edits. The command buffer retains the full draw layout.

## Build and verification limits

Extract both archives into the same parent and use a clean build including the Slang shaders. For an existing CMake cache set `PERLIN_CONDUIT_DIR` to the extracted conduit-main directory. Rebuild consumers of the Conduit command list interface and invalidate old shader binaries. The new record base occupies a previously reserved constant.

The Linux environment lacked the native graphics toolchains and a hardware GPU. Neither native backend, the Slang shader nor the full game was built or run here. Hardware GPU timings, game FPS, 1% lows, peak process memory, VRAM and image parity remain unverified. For a hardware comparison use the same world, world time, resolution, settings and camera replay after warm-up. Check color and depth captures including water, hand geometry, shadow history, resized targets and blended passes. Compare frame times and memory alongside GPU timestamps with `JSHADER_GPU_TIMES=1`.
