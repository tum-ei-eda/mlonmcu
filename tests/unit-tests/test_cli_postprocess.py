import pandas as pd
import yaml

from mlonmcu.cli.postprocess import get_run_artifacts, load_report
from mlonmcu.session.postprocess.postprocesses import AnalyseVivadoReportsPostprocess


def test_load_report_restores_report_sections(tmp_path):
    path = tmp_path / "report.csv"
    pd.DataFrame(
        {
            "Session": [1],
            "Run": [0],
            "Cycles": [42],
            "Features": ["[]"],
            "Config": ["{}"],
            "Comment": ["-"],
        }
    ).to_csv(path, index=False)

    report = load_report(path)

    assert list(report.pre_df.columns) == ["Session", "Run"]
    assert list(report.main_df.columns) == ["Cycles"]
    assert list(report.post_df.columns) == ["Features", "Config", "Comment"]


def test_get_run_artifacts_restores_flags(tmp_path):
    artifact_path = tmp_path / "vivado.rpt"
    artifact_path.touch()
    with open(tmp_path / "artifacts.yml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(
            {"artifacts": [{"name": "vivado.rpt", "path": str(artifact_path), "flags": ["vivado", "report"]}]},
            handle,
        )

    artifacts = get_run_artifacts(tmp_path)

    assert len(artifacts) == 1
    assert artifacts[0].path == artifact_path
    assert artifacts[0].flags == ("vivado", "report")


def test_vivado_metric_categories():
    postprocess = AnalyseVivadoReportsPostprocess(config={"analyse_vivado_reports.limit": "timing,power"})

    metrics = postprocess.resolve_limit(
        ["timing_met", "wns_ns", "tns_ns", "whs_ns", "power_total_w", "power_dynamic_w", "power_static_w"]
    )

    assert metrics == ["timing_met", "wns_ns", "tns_ns", "whs_ns", "power_total_w", "power_dynamic_w", "power_static_w"]


def test_combine_sessions_and_postprocess(tmp_path):
    from types import SimpleNamespace
    from mlonmcu.cli.combine import combine_sessions
    from mlonmcu.cli.postprocess import apply_run_postprocess, get_session_artifacts
    from mlonmcu.session.postprocess import get_postprocesses

    sessions = []
    for sid, frontend in [(11, "mathis"), (12, "embench")]:
        directory = tmp_path / str(sid)
        run = directory / "runs" / "0"
        run.mkdir(parents=True)
        pd.DataFrame({
            "Run": [0], "Frontend": [frontend], "Platform": ["mlif"],
            "GlobalXCVCounts": ["stale"], "Config": ["{'foo': 1}"],
        }).to_csv(directory / "report.csv", index=False)
        (run / "generic_mlonmcu.dump").write_text(" 1000: 12345678\tcv.mac a0,a1,a2\n")
        (run / "dump_counts.csv").write_text("old")
        (run / "artifacts.yml").write_text(yaml.safe_dump({"artifacts": [{"name": "generic_mlonmcu.dump"}]}))
        sessions.append(SimpleNamespace(dir=directory, idx=sid))

    dest = tmp_path / "combined"
    combine_sessions(sessions, dest)
    report = load_report(dest / "report.csv")
    assert report.pre_df[["Session", "SourceRun", "Run"]].values.tolist() == [[11, 0, 0], [12, 0, 1]]
    assert "GlobalXCVCounts" not in report.df
    assert report.post_df.Config.tolist() == [{"foo": 1}] * 2
    processors = get_postprocesses()
    for name in ("analyse_dump", "analyse_corev_counts"):
        apply_run_postprocess(processors[name](), report, dest)
    outputs = processors["aggregate_corev_counts"]().post_session(report, get_session_artifacts(dest))
    assert next(a.content for a in outputs if a.name == "global_cv_counts.csv").splitlines()[-1] == "cv.mac,2,1.0"
    for session in sessions:
        source_run = session.dir / "runs/0"
        assert (source_run / "dump_counts.csv").read_text() == "old"
        assert len(yaml.safe_load((source_run / "artifacts.yml").read_text())["artifacts"]) == 1
        assert not (source_run / "cv_counts.csv").exists()
