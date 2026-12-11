# SPDX-License-Identifier: Apache-2.0
"""CV32E40P instruction families used for static counts and utilization."""

import re

# OpenHW CV32E40P User Manual, instruction set extensions, encoding tables 20–56:
# https://docs.openhwgroup.org/projects/cv32e40p-user-manual/en/latest/instruction_set_extensions.html
_MEMORY = {f"cv.{op}" for op in ("lb", "lbu", "lh", "lhu", "lw", "sb", "sh", "sw")}
_SIMD_MODES = (
    "add sub avg avgu min minu max maxu srl sra sll or xor and "
    "dotup dotusp dotsp sdotup sdotusp sdotsp "
    "cmpeq cmpne cmpgt cmpge cmplt cmple cmpgtu cmpgeu cmpltu cmpleu"
).split()


def _names(ops):
    return {"cv." + op for op in ops.split()}


EXTENSIONS = {
    "XCVMac": _names("mac msu") | {
        f"cv.{op}{suffix}"
        for op in ("mulu", "mulhhu", "muls", "mulhhs", "macu", "machhu", "macs", "machhs")
        for suffix in ("n", "rn")
    },
    "XCVMem": {f"{op}_{mode}" for op in _MEMORY for mode in ("rr", "ri_inc", "rr_inc")},
    "XCVBi": _names("beqimm bneimm"),
    "XCVAlu": _names("abs sle sleu min minu max maxu exths exthz extbs extbz clip clipu clipr clipur") | {
        f"cv.{op}{suffix}" for op in ("add", "addu", "sub", "subu") for suffix in ("n", "rn", "nr", "rnr")
    },
    "XCVBitmanip": _names(
        "extract extractu extractr extractur insert insertr bclr bclrr bset bsetr ff1 fl1 clb cnt ror bitrev"
    ),
    "XCVSimd": {
        f"cv.{op}{mode}.{width}" for op in _SIMD_MODES for mode in ("", ".sc", ".sci") for width in ("h", "b")
    } | _names(
        "abs.h abs.b extract.h extract.b extractu.h extractu.b insert.h insert.b "
        "shuffle.h shuffle.sci.h shuffle.b shufflei0.sci.b shufflei1.sci.b shufflei2.sci.b shufflei3.sci.b "
        "shuffle2.h shuffle2.b pack pack.h packhi.b packlo.b cplxconj cplxmul.r cplxmul.i subrotmj"
    ) | {
        f"cv.{op}.div{div}" for op in ("cplxmul.r", "cplxmul.i", "subrotmj", "add", "sub") for div in (2, 4, 8)
    },
    "XCVHwlp": _names("start starti end endi count counti setup setupi"),
    "XCVElw": _names("elw"),
}
INSTRUCTION_SET = {name: ext for ext, names in EXTENSIONS.items() for name in names}
# Table 42 spells these zero-shift multiply encodings without the trailing N.
ALIASES = {f"cv.{op}": f"cv.{op}n" for op in ("mulu", "mulhhu", "muls", "mulhhs")}


def dump_mnemonic(insn, operands):
    insn = insn.removeprefix("seal5.")
    if insn not in _MEMORY:
        return insn
    address = operands.partition("#")[0].partition(",")[2].strip()
    match = re.fullmatch(r"([^()]*)\(([^()]*)\)(?:,\s*(\S+))?", address)
    if not match:
        return insn
    offset, base, increment = match.groups()
    displacement = increment or offset.strip()
    immediate = re.fullmatch(r"[+-]?(?:0[xX][0-9a-fA-F]+|[0-9]+)", displacement)
    mode = "ri" if immediate else "rr"
    suffix = "_inc" if increment or "!" in base else ""
    return f"{insn}_{mode}{suffix}"
