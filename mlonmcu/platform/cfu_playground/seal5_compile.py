"""Compiler driver used only by the optional CFU Playground model path."""

import json
import os
from pathlib import Path
import sys


def command(config, gcc, args):
    sources = [Path(arg) for arg in args if arg.endswith(".c")]
    use_llvm = (
        "-c" in args
        and any(src.name.startswith(("default_lib", "kernel")) for src in sources)
        and "assembler-with-cpp" not in args
    )
    if not use_llvm:
        return [gcc, *args]
    # The custom extension must reach Clang; GCC still receives its original ISA.
    filtered = [arg for arg in args if not arg.startswith(("-march=", "-mtune=", "-O"))]
    flags = list(config["flags"])
    if "-mno-div" in filtered:
        filtered.remove("-mno-div")
        # LiteX VexRiscv uses GCC's -mno-div. Clang represents the same
        # multiply-without-division ISA using Zmmul, retaining software div.
        for i, flag in enumerate(flags):
            if flag.startswith("-march="):
                parts = flag.split("_")
                parts[0] = "-march=" + parts[0].split("=", 1)[1].replace("m", "")
                if "zmmul" not in parts:
                    parts.insert(1, "zmmul")
                flags[i] = "_".join(parts)
    return [config["compiler"], *filtered, *flags]


if __name__ == "__main__":
    config = json.loads(Path(sys.argv[1]).read_text())
    argv = command(config, sys.argv[2], sys.argv[3:])
    os.execvp(argv[0], argv)
