# Direct Launch submission contract

Read this contract and task/direct_launch_example/README.md before editing.
The example is a locked, read-only teaching reference. Keep the assigned
operator and all generated artifacts in submission/.

## Source and build graph

Each operator is a self-registering directory under
submission/csrc/ops/<operator>/:

- op_kernel/*_kernel.cpp is compiled by Bisheng with the Ascend C
  device-language flags. It contains the device kernel, host tiling code, and
  extern "C" launch wrappers.
- op_kernel/*_launch.h is included by the g++ plugin translation unit. It
  declares the tiling function and every launch wrapper exported by the kernel
  translation unit.
- op_plugin/*_plugin.cpp is compiled by g++. It defines the torch.library
  schema, Meta implementation, PrivateUse1/NPU implementation, and calls only
  the declared launch wrappers.
- the operator CMakeLists.txt calls register_direct_launch_op with the kernel
  sources/include directory and plugin sources/include directory. The common
  CMake files discover that registration and combine the kernel and plugin
  objects into cann_bench/_C.abi3.so.

Do not move the registration into unrelated shared CMake files. The kernel,
launch header, plugin, and operator CMakeLists.txt must describe one consistent
operator and one consistent ABI boundary.

## Compiler and linker boundary

The kernel translation unit and plugin translation unit are compiled by
different compilers. Types crossing that boundary must be identical in the
definition and declaration: GM_ADDR, int64_t, uint32_t, stream handles,
argument order, return types, and tiling tuple types all have to match.
Launch functions exported from the device-language unit must use the same
extern "C" linkage that the header declares. A C++ name-mangling mismatch,
different integer width, missing declaration, or stale CMake source list can
produce an undefined symbol even when compilation itself succeeds.

## Python, Torch registration, and wheel

submission/cann_bench/__init__.py is the public Python entry point. It must
import the package extension, expose the exact function signature in
task/proto.yaml, and forward the function to
torch.ops.cann_bench.<function_name>. The plugin must register that exact
schema and a PrivateUse1/NPU implementation; registration is checked without
allocating a tensor or executing a kernel.

submission/build.sh must produce exactly one current wheel in submission/dist/.
The framework compile_check installs that wheel into a fresh target using the
evaluation interpreter, then starts a new isolated Python process. It imports
torch and torch_npu in dependency order, imports cann_bench and cann_bench._C,
checks that both modules came from the current wheel install rather than the
source directory or an old host package, and confirms the expected Python and
Torch operator entry points. A build-only exit code is not a compile_check
pass.

compile_check stops after build, install, import, and registration. It does not
allocate test tensors or call the operator. Use smoke_evaluate and the official
evaluator for correctness and kernel execution. Do not edit the reference
tree, evaluator, launcher, or feedback cache to make a candidate pass.
