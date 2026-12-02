# Dependency-aware queue scheduling

`<conduit/queue_graph.hpp>` provides a reusable planner for pre-recorded command lists. Supply nodes in topological order, with whole-resource read/write declarations and any explicit dependencies on earlier nodes. The planner tracks the last writer and readers on each logical queue, preserves queue FIFO order, removes redundant inherited waits, and combines compatible adjacent submissions. Each participating queue uses its own caller-owned timeline fence. Submit updates the last enqueued fence values; it does not wait on the CPU.

The caller remains responsible for native layout/state/ownership barriers, external dependencies, resource lifetimes, and recording compatible fallback command lists for unsupported queues. Ownership or layout transitions must be declared as writes. The graph does not automatically migrate arbitrary existing render passes to another queue or allocate aliased GPU heaps. It is intended for reusable pre-recorded workloads, not as a mandatory replacement for specialized frame schedulers.

Verification: CPU/null CMake Release build with warnings as errors, all ten registered tests passing. The new test includes 3,000 randomized dependency graphs and repeated copy/compute/graphics submissions with readback. Native GPU performance and synchronization validation are still required.
