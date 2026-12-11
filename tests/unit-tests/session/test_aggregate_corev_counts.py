import json
from io import StringIO

import pandas as pd
import pytest

from mlonmcu.artifact import Artifact, ArtifactFormat
from mlonmcu.report import Report
from mlonmcu.session.postprocess import get_postprocesses


def test_aggregate_corev_counts(tmp_path):
    report = Report()
    report.pre_df = pd.DataFrame({"Run": [0, 1, 1]})
    report.post_df = pd.DataFrame(index=report.pre_df.index)
    artifacts = [Artifact("label.txt", path=tmp_path / "label.txt", fmt=ArtifactFormat.PATH, flags=["label"])]
    processor = get_postprocesses()["aggregate_corev_counts"](config={"aggregate_corev_counts.to_df": True})

    # Include an empty variant, a repeated report row, and a checkpoint copy.
    for directory, count in [
        ("0", 2),
        ("1/stages/6/sub/a", 3),
        ("1/stages/6/sub/b", 0),
        ("0/checkpoint_artifacts/old", 20),
    ]:
        dest = tmp_path / "runs" / directory
        dest.mkdir(parents=True)
        for key, name, value in [("Instruction", "cv_counts", "cv.mac"), ("Set", "cv_ext_counts", "XCVMac")]:
            rows = f"{value},{count}\n" if count else ""
            (dest / f"{name}.csv").write_text(f"{key},Count\n" + rows)

    outputs = processor.post_session(report, artifacts)
    assert {a.name for a in outputs} == {"global_cv_counts.csv", "global_cv_ext_counts.csv"}
    tables = {a.name: pd.read_csv(StringIO(a.content)) for a in outputs}
    assert tables["global_cv_counts.csv"].Count.tolist() == [5]
    sets = tables["global_cv_ext_counts.csv"].set_index("Set")
    assert sets.loc["XCVMac", ["Count", "UniqueEmitted", "Available"]].tolist() == [5, 1, 18]
    assert sets.loc["XCVMac", "Coverage"] == pytest.approx(1 / 18)
    assert sets.loc["XCVElw", "Coverage"] == 0
    assert sets.loc["XCVTotal", "Coverage"] == pytest.approx(1 / 320)
    assert json.loads(report.post_df.GlobalXCVCounts[0]) == {"cv.mac": 5}
    assert json.loads(report.post_df.GlobalXCVExtCounts[0]) == {"XCVMac": 5}

    # Aliases share an encoding. Unclassified names have no known denominator.
    path = tmp_path / "runs/0/cv_counts.csv"
    with path.open("a") as handle:
        handle.write("cv.mulu,1\ncv.mulun,2\ncv.unknown,3\n")
    processor = get_postprocesses()["aggregate_corev_counts"](
        config={"aggregate_corev_counts.to_df": True, "aggregate_corev_counts.to_file": False}
    )
    assert processor.post_session(report, artifacts) == []
    coverage = json.loads(report.post_df.GlobalXCVExtCoverage[0])
    assert coverage["Unknown"] == {"UniqueEmitted": 1, "Available": None, "Coverage": None}
    assert coverage["XCVMac"]["UniqueEmitted"] == 2
    assert coverage["XCVTotal"]["Coverage"] == pytest.approx(2 / 320)

    report.pre_df.loc[2, "Run"] = 2
    with pytest.raises(ValueError, match="No CORE-V counts for run 2"):
        processor.post_session(report, artifacts)
