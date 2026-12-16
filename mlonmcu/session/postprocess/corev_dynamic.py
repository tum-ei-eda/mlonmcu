# SPDX-License-Identifier: Apache-2.0
"""Join ETISS program-counter counts with the linked image's disassembly."""

from collections import Counter
import json
import re

import pandas as pd

from mlonmcu.artifact import Artifact, ArtifactFormat
from . import corev

_LINE = re.compile(r"^\s*([0-9a-fA-F]+):\s*[0-9a-fA-F ]+\t\s*(\S+)(?:\s+(.*))?$")
COMMON = {name for name, ext in corev.INSTRUCTION_SET.items() if ext not in {"XCVElw", "XCVHwlp"}}


def profile(dump, histogram):
    """Count execution events, unique forms and distinct executed sites separately."""
    hits = {int(pc, 16): count for pc, count in histogram["pc_hits"].items()}
    if not hits or min(hits.values()) <= 0 or sum(hits.values()) != histogram["instructions"]:
        raise ValueError("Inconsistent ETISS PC histogram")
    static, dynamic = Counter(), Counter()
    sites = 0
    for line in dump.splitlines():
        match = _LINE.match(line)
        if not match:
            continue
        name = corev.dump_mnemonic(match[2].lower(), match[3] or "")
        if name == "<unknown>":
            continue
        count = hits.pop(int(match[1], 16), 0)
        if name.startswith("cv."):
            name = corev.ALIASES.get(name, name)
            if name not in corev.INSTRUCTION_SET:
                raise ValueError(f"Unclassified CORE-V instruction {name}")
            static[name] += 1
            if count:
                sites += 1
                dynamic[name] += count
    if hits:
        raise ValueError(f"{len(hits)} executed PCs missing from disassembly, first {hex(next(iter(hits)))}")
    return dict(
        scope=histogram["scope"],
        instructions=histogram["instructions"],
        emitted=static,
        executed=dynamic,
        executed_sites=sites,
    )


def summarize(profiles):
    """Union forms over the selected binaries. Weight utilization by executed instructions."""
    static, dynamic = Counter(), Counter()
    instructions = sites = 0
    for data in profiles:
        instructions += data["instructions"]
        sites += data["executed_sites"]
        static.update(data["emitted"])
        dynamic.update(data["executed"])
    total = sum(dynamic.values())
    return {
        "Scope": profiles[0]["scope"],
        "Binaries": len(profiles),
        "Instructions": instructions,
        "CORE-V Executions": total,
        "Dynamic Share": total / instructions,
        "Executed Forms": len(dynamic),
        "Emitted Forms": len(static),
        "Catalog Coverage": len(dynamic) / len(corev.INSTRUCTION_SET),
        "Common Coverage": len(COMMON.intersection(dynamic)) / len(COMMON),
        "Effective Form Coverage": len(dynamic) / len(static) if static else None,
        "Executed Sites": sites,
        "Emitted Sites": sum(static.values()),
        "Effective Site Coverage": sites / sum(static.values()) if static else None,
    }


def run_artifacts(report, dump, histogram, to_file, to_df):
    data = profile(dump, json.loads(histogram))
    if to_df:
        for key, value in summarize([data]).items():
            report.post_df[f"Dynamic {key}" if not key.startswith("Dynamic ") else key] = value
    if not to_file:
        return []
    return [Artifact("dynamic_corev.json", content=json.dumps(data, sort_keys=True), fmt=ArtifactFormat.TEXT)]


def session_artifacts(groups):
    summaries, counts = [], []
    for (scope, frontend, dataset), profiles in sorted(groups.items()):
        group = {"Frontend": frontend, "PolyBench Dataset": dataset, "Scope": scope}
        summaries.append({**group, **summarize(profiles)})
        events = Counter()
        for data in profiles:
            events.update(data["executed"])
        for name, count in sorted(events.items()):
            counts.append({**group, "Instruction": name, "Set": corev.INSTRUCTION_SET[name], "Count": count})
    if not summaries:
        return []
    return [
        Artifact(
            "dynamic_corev_summary.csv", content=pd.DataFrame(summaries).to_csv(index=False), fmt=ArtifactFormat.TEXT
        ),
        Artifact(
            "dynamic_corev_counts.csv",
            content=pd.DataFrame(
                counts, columns=["Frontend", "PolyBench Dataset", "Scope", "Instruction", "Set", "Count"]
            ).to_csv(index=False),
            fmt=ArtifactFormat.TEXT,
        ),
    ]
