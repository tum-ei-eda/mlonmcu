"""Optional model compilation preserves GCC linking and hardware defaults."""

from types import SimpleNamespace
import json
import subprocess

from mlonmcu.platform.cfu_playground import seal5
from mlonmcu.platform.cfu_playground.seal5_compile import command


def test_model_and_link_commands():
    cfg = {"compiler": "/seal5/clang", "flags": ["--target=riscv32", "-march=rv32im_xcfuwca", "-O3"]}
    result = command(cfg, "gcc", ["-c", "src/default_lib2.c", "-march=rv32im", "-O2", "-o", "model.o"])
    assert result[0] == "/seal5/clang"
    assert "-march=rv32im" not in result and "-O2" not in result
    assert "-march=rv32im_xcfuwca" in result
    for args in (["model.o", "-o", "software.elf"], ["-c", "runtime.c"], ["-c", "start.S"]):
        assert command(cfg, "gcc", args) == ["gcc", *args]


def test_run_local_make_override(tmp_path):
    original = tmp_path / "deps/common"
    original.mkdir(parents=True)
    make = "CC         := $(RV64)gcc\nCXX        := $(RV64)g++\n"
    (original / "Makefile").write_text(make)
    (original / "src").mkdir()
    monitor = original / "interact_mlonmcu.expect"
    monitor.write_text("#!/usr/bin/expect\n")
    monitor.chmod(0o755)
    llvm = tmp_path / "llvm/bin"
    llvm.mkdir(parents=True)
    (llvm / "clang").touch()
    project = tmp_path / "project"
    project.mkdir()
    platform = SimpleNamespace(toolchain="gcc")
    assert seal5.prepare(platform) is None
    platform = SimpleNamespace(
        toolchain="llvm",
        llvm_install_dir=llvm.parent,
        project_dir=project,
        cfu_playground_src_dir=original.parent,
        llvm_arch="rv32im_xcfuwca",
        llvm_tune="seal5-wca-vex-pipeline-8casync",
    )
    common = seal5.prepare(platform)
    assert (original / "Makefile").read_text() == make
    assert (common / "src").is_dir() and not (common / "src").is_symlink()
    assert (common / monitor.name).stat().st_mode & 0o111
    config = json.loads((common / "compiler.json").read_text())
    assert "-mtune=seal5-wca-vex-pipeline-8casync" in config["flags"]
    assert "-enable-post-misched=false" in config["flags"]
    # Exercise GNU make variable expansion of the generated invocation.
    result = subprocess.check_output(
        ["make", "-f", str(common / "Makefile"), "--eval=print:;@echo $(CC)", "print"], text=True
    )
    assert str(common / "compile.py") in result
    platform.llvm_builtins = False
    common = seal5.prepare(platform)
    config = json.loads((common / "compiler.json").read_text())
    assert config["interface"] == "asm"
    assert "-DWCA_USE_BUILTINS=1" not in config["flags"]


def test_mlif_optional_tuning(tmp_path):
    from mlonmcu.platform.mlif.mlif import MlifPlatform

    default = MlifPlatform(config={"mlif.src_dir": tmp_path})
    assert default.toolchain == "gcc"
    platform = MlifPlatform(
        config={
            "mlif.src_dir": tmp_path,
            "mlif.toolchain": "llvm",
            "llvm.install_dir": tmp_path,
            "mlif.llvm_tune": "seal5-wca-vex-pipeline-2casync",
            "mlif.llvm_post_misched": False,
        }
    )
    definitions = platform.get_definitions()
    flags = definitions["EXTRA_CMAKE_C_FLAGS"]
    assert "-mtune=seal5-wca-vex-pipeline-2casync" in flags
    assert "-mllvm -enable-post-misched=false" in flags
    assert platform.get_definitions()["EXTRA_CMAKE_C_FLAGS"] == flags


def test_no_div_translation_preserves_software_division(tmp_path):
    cfg = {
        "compiler": "/var/tmp/ga87puy/llvm_wca/install/bin/clang",
        "flags": ["--target=riscv32", "-march=rv32im_zicsr_zifencei_xcfuwca", "-O3"],
    }
    args = command(cfg, "gcc", ["-c", str(tmp_path / "kernel_div.c"), "-mno-div", "-o", str(tmp_path / "div.o")])
    assert "-mno-div" not in args
    assert "-march=rv32i_zmmul_zicsr_zifencei_xcfuwca" in args
