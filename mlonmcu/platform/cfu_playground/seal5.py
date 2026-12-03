"""Run-local Seal5 model compilation; preserve LiteX GCC runtime and linker."""

import json
from pathlib import Path
import shutil
import sys


def prepare(platform):
    if platform.toolchain == "gcc":
        return None
    if platform.toolchain != "llvm":
        raise ValueError("cfu_playground.toolchain must be gcc or llvm")
    if platform.llvm_install_dir is None:
        raise ValueError("cfu_playground.toolchain=llvm requires llvm.install_dir")
    compiler = platform.llvm_install_dir.resolve() / "bin/clang"
    if not compiler.is_file():
        raise ValueError(f"Seal5 compiler missing: {compiler}")
    common = platform.project_dir / "seal5_common"
    common.mkdir(exist_ok=True)
    original = platform.cfu_playground_src_dir / "common"
    for child in original.iterdir():
        if child.name == "Makefile":
            continue
        dest = common / child.name
        if dest.is_symlink():
            dest.unlink()
        if child.is_dir():
            shutil.copytree(child, dest, dirs_exist_ok=True)
        else:
            shutil.copy2(child, dest)
    wrapper = common / "compile.py"
    shutil.copyfile(Path(__file__).with_name("seal5_compile.py"), wrapper)
    flags = [
        "--target=riscv32",
        f"-march={platform.llvm_arch}",
        "-mabi=ilp32",
        "-O3",
        "-gdwarf-4",
        "-mllvm",
        "-enable-post-misched=false",
    ]
    if getattr(platform, "llvm_builtins", True):
        flags.append("-DWCA_USE_BUILTINS=1")
    if platform.llvm_tune:
        flags.append(f"-mtune={platform.llvm_tune}")
    config = {
        "compiler": str(compiler),
        "flags": flags,
        "interface": "builtin" if getattr(platform, "llvm_builtins", True) else "asm",
        "scope": "default_lib*.c and kernel*.c; GCC runtime, assembly and link",
        "no_div_translation": "GCC -mno-div maps to rv32i_zmmul with other extensions retained",
    }
    (common / "compiler.json").write_text(json.dumps(config, indent=2) + "\n")
    # proj.mk copies this Makefile into the software build. Only commands change;
    # CPUFLAGS and all hardware generation inputs remain untouched.
    text = (original / "Makefile").read_text()
    import shlex

    invocation = " ".join(map(shlex.quote, (sys.executable, str(wrapper), str(common / "compiler.json"))))
    for assignment in ("CC         := $(RV64)gcc", "CXX        := $(RV64)g++"):
        if text.count(assignment) != 1:
            raise ValueError(f"Unsupported CFU Playground compiler assignment: {assignment}")
    text = text.replace("CC         := $(RV64)gcc", f"CC         := {invocation} $(RV64)gcc")
    text = text.replace("CXX        := $(RV64)g++", f"CXX        := {invocation} $(RV64)g++")
    text += f"\n$(COBJS): {common / 'compiler.json'} {wrapper}\n"
    (common / "Makefile").write_text(text)
    return common
