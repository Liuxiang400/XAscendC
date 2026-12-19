"""Build, package, install, and bind a six-part CANN custom operator."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from .artifact import camel_to_snake, get_project_spec
from .command import last_error, run_cmd
from .config import ToolConfig, tool_environment


def build_cann_custom_op(
    sources: dict[str, str],
    build_dir: Path,
    compute_unit: str,
    tools: ToolConfig,
) -> tuple[Path | None, str]:
    spec = get_project_spec(sources["project_json_src"])
    op_name = spec["op"]
    op_snake = camel_to_snake(op_name)
    project_dir = build_dir / "project"
    json_path = build_dir / f"{op_name}.json"
    json_path.write_text(sources["project_json_src"].strip(), encoding="utf-8")

    rc, out, err = run_cmd(
        [
            tools.msopgen, "gen", "-i", str(json_path), "-f", "pytorch",
            "-c", f"ai_core-{compute_unit}", "-out", str(project_dir), "-lan", "cpp",
        ],
        cwd=build_dir,
        timeout=120,
    )
    if rc:
        return None, f"msopgen failed:\n{last_error(out, err)}"

    (project_dir / "op_kernel" / f"{op_snake}.cpp").write_text(
        sources["kernel_src"], encoding="utf-8"
    )
    (project_dir / "op_host" / f"{op_snake}.cpp").write_text(
        sources["host_operator_src"], encoding="utf-8"
    )
    (project_dir / "op_host" / f"{op_snake}_tiling.h").write_text(
        sources["host_tiling_src"], encoding="utf-8"
    )
    build_env = {
        "ASCEND_HOME_PATH": str(tools.cann_home),
        "ASCEND_INSTALL_PATH": str(tools.ascend_install_path),
    }
    commands = [
        ([tools.cmake, "-S", ".", "-B", "build_out", "--preset=default",
          f"-DASCEND_COMPUTE_UNIT={compute_unit}"], 120),
        ([tools.cmake, "--build", "build_out", "--target", "binary",
          f"-j{tools.build_jobs}"], 600),
        ([tools.cmake, "--build", "build_out", "--target", "package",
          f"-j{tools.build_jobs}"], 300),
    ]
    for cmd, timeout in commands:
        rc, out, err = run_cmd(cmd, cwd=project_dir, env=build_env, timeout=timeout)
        if rc:
            return None, f"{' '.join(cmd)} failed:\n{last_error(out, err)}"

    build_out = project_dir / "build_out"
    run_files = sorted(build_out.glob("*.run")) or sorted(build_out.rglob("*.run"))
    if not run_files:
        return None, "package target produced no .run installer"
    install_dir = build_dir / "install"
    install_dir.mkdir()
    rc, out, err = run_cmd(
        [tools.bash, str(run_files[0]), f"--install-path={install_dir}"],
        cwd=project_dir,
        env=build_env,
        timeout=120,
    )
    if rc:
        return None, f"custom OPP installation failed:\n{last_error(out, err)}"
    vendor_dirs = sorted((install_dir / "vendors").glob("*"))
    if not vendor_dirs:
        return None, f"installed package has no vendor directory under {install_dir}"
    return vendor_dirs[0], ""


def _python_build_paths(
    tools: ToolConfig,
) -> tuple[Path, Path, Path, Path, str, int]:
    code = (
        "import os, sysconfig, torch, torch_npu, pybind11\n"
        "print(os.path.dirname(torch.__file__))\n"
        "print(os.path.dirname(torch_npu.__file__))\n"
        "print(pybind11.get_include())\n"
        "print(sysconfig.get_path('include'))\n"
        "print(sysconfig.get_config_var('EXT_SUFFIX'))\n"
        "print(int(torch._C._GLIBCXX_USE_CXX11_ABI))\n"
    )
    proc = subprocess.run(
        [tools.python, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=tool_environment(tools),
    )
    lines = proc.stdout.strip().splitlines()
    return (
        Path(lines[-6]),
        Path(lines[-5]),
        Path(lines[-4]),
        Path(lines[-3]),
        lines[-2],
        int(lines[-1]),
    )


def build_pybind_module(
    sources: dict[str, str],
    build_dir: Path,
    vendor_dir: Path,
    include_dir: Path,
    tools: ToolConfig,
) -> tuple[Path | None, str]:
    pybind_dir = build_dir / "pybind"
    pybind_dir.mkdir()
    pybind_cpp = pybind_dir / "pybind11.cpp"
    pybind_cpp.write_text(sources["python_bind_src"], encoding="utf-8")
    helper = include_dir / "pytorch_npu_helper.hpp"
    if not helper.exists():
        return None, f"missing helper header: {helper}"
    shutil.copy2(helper, pybind_dir / helper.name)
    try:
        (
            torch_path,
            torch_npu_path,
            pybind_include,
            python_include,
            ext_suffix,
            abi,
        ) = _python_build_paths(tools)
    except subprocess.CalledProcessError as exc:
        return None, f"failed to inspect Python build paths:\n{exc.stderr}"

    output_so = pybind_dir / f"custom_ops_lib{ext_suffix}"
    torch_npu_lib = torch_npu_path / "lib"
    vendor_lib = vendor_dir / "op_api/lib"
    cmd: list[str] = [
        tools.cxx, "-shared", "-fPIC", "-O2", "-std=c++17",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        "-DTORCH_EXTENSION_NAME=custom_ops_lib",
        str(pybind_cpp), "-o", str(output_so),
        f"-I{python_include}",
        f"-I{torch_path / 'include'}",
        f"-I{torch_path / 'include/torch/csrc/api/include'}",
        f"-I{pybind_include}",
        f"-I{torch_npu_path / 'include'}",
        f"-I{torch_npu_path / 'include/third_party/acl/inc'}",
        f"-L{torch_path / 'lib'}", f"-Wl,-rpath,{torch_path / 'lib'}",
        f"-L{torch_npu_lib}", f"-Wl,-rpath,{torch_npu_lib}",
        f"-L{vendor_lib}", f"-Wl,-rpath,{vendor_lib}",
        "-ltorch", "-ltorch_python", "-lc10", "-ltorch_npu",
    ]
    if (torch_npu_lib / "libc10_npu.so").exists():
        cmd.append("-lc10_npu")
    rc, out, err = run_cmd(cmd, cwd=pybind_dir, timeout=300)
    if rc:
        return None, f"pybind compilation failed:\n{last_error(out, err)}"
    (build_dir / "model_impl.py").write_text(sources["model_src"], encoding="utf-8")
    return output_so, ""


def runtime_env(vendor_dir: Path, tools: ToolConfig) -> dict[str, str]:
    code = "import os, torch_npu; print(os.path.dirname(torch_npu.__file__))"
    torch_npu_path = Path(
        subprocess.check_output(
            [tools.python, "-c", code],
            text=True,
            env=tool_environment(tools),
        ).strip()
    )
    paths = [
        str(vendor_dir / "op_api/lib"),
        str(torch_npu_path / "lib"),
        os.environ.get("LD_LIBRARY_PATH", ""),
    ]
    custom_opp_paths = [
        str(vendor_dir),
        os.environ.get("ASCEND_CUSTOM_OPP_PATH", ""),
    ]
    return {
        "ASCEND_HOME_PATH": str(tools.cann_home),
        "ASCEND_INSTALL_PATH": str(tools.ascend_install_path),
        "ASCEND_CUSTOM_OPP_PATH": os.pathsep.join(
            value for value in custom_opp_paths if value
        ),
        "LD_LIBRARY_PATH": ":".join(value for value in paths if value),
    }
