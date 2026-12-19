# Supplied Direct Launch patterns
Revision: 20261004.1. Source identity: task/manifest.json direct_launch_reference.source_revision and task/knowledge/manifest.json. Build verification is environment-specific; consult the framework verification report.

Read task/direct_launch_example/csrc/ops/add/op_kernel/add_kernel.cpp: it tiles per-core work, allocates input/output queues, transfers into UB, computes, and transfers out. Inspect its tail branch separately. Read csrc/ops/sqrt/op_kernel/sqrt_kernel.cpp for typed local buffers, optional conversion scratch, and queue handoff. Also inspect each op_plugin and CMakeLists for host launch and registration.

General pattern: establish legal output ownership and logical length; allocate bounded aligned local storage; GM-to-UB producer -> enqueue/dequeue -> compute -> output queue -> UB-to-GM -> free. Match the actual queue/API syntax in the supplied source. Noncontiguous inputs and non-last-axis outputs require their own address/ownership proof. These examples do not supply a scan algorithm or an official solution for the assigned task.
