import pytest

from mlonmcu.session.postprocess import corev


@pytest.mark.parametrize(
    "name,operands,expected",
    [
        ("seal5.cv.extract", "a0, a1, 2, 1", "XCVBitmanip"),
        ("cv.extract.h", "a0, a1, 0", "XCVSimd"),
        ("cv.sleu", "", "XCVAlu"),
        ("cv.sdotusp.sci.b", "", "XCVSimd"),
        ("cv.elw", "a0, 0(a1)", "XCVElw"),
        ("cv.muls", "a0, a1, a2", "XCVMac"),
        ("cv.extract.sc.b", "", None),
        ("cv.sletu", "", None),
    ],
)
def test_classification(name, operands, expected):
    mnemonic = corev.dump_mnemonic(name, operands)
    assert corev.INSTRUCTION_SET.get(corev.ALIASES.get(mnemonic, mnemonic)) == expected


@pytest.mark.parametrize(
    "operands,form",
    [("a0, (a1), -0x4 # offset", "ri_inc"), ("a0,(a1),a2", "rr_inc"), ("a0, a2(a1)", "rr")],
)
def test_memory_form(operands, form):
    assert corev.dump_mnemonic("cv.lw", operands) == f"cv.lw_{form}"
