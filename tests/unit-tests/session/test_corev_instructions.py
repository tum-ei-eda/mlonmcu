import pandas as pd
import pytest

from mlonmcu.artifact import Artifact, ArtifactFormat
from mlonmcu.report import Report
from mlonmcu.session.postprocess import corev, get_postprocesses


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


@pytest.mark.parametrize("platform", ["mlif", ["microtvm", "mlif"], "['mlif_litex', 'microtvm']", ["microtvm"]])
def test_analyse_dump_accepts_mlif_in_multi_platform_runs(platform):
    report = Report()
    report.pre_df = pd.DataFrame({"Platform": [platform]})
    dump = Artifact("generic_mlonmcu.dump", content="1000: 8082\tret\n", fmt=ArtifactFormat.TEXT)
    result = get_postprocesses()["analyse_dump"]().post_run(report, [dump])
    if platform == ["microtvm"]:
        assert result == []
    else:
        assert result[0].name == "dump_counts.csv"
        assert "ret,1," in result[0].content
