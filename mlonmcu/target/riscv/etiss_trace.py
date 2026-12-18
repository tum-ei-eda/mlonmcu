# SPDX-License-Identifier: Apache-2.0
"""Stream ETISS PrintInstruction events before they reach the captured simulator log."""

from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import tempfile

from mlonmcu.artifact import Artifact, ArtifactFormat


class InstructionTrace:
    """Keep PC counts in memory and optionally stream ordered events to a file."""

    def __init__(self, target, mode, scope, keep_trace, directory):
        self.target = target
        self.scope = scope
        self.hits = Counter()
        self.events = 0
        self.markers = 0
        self.run_events = 0
        self.path = None
        self.temporary = None
        self.stream = None
        self.compressor = None
        if keep_trace:
            suffix = ".log" if mode == "full" else ".log.zst"
            self.path = Path(directory) / (target + "_instrs" + suffix)

    def __enter__(self):
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            out = tempfile.NamedTemporaryFile(dir=self.path.parent, suffix=".partial", delete=False)
            self.temporary = Path(out.name)
            if self.path.suffix == ".zst":
                try:
                    with out:
                        self.compressor = subprocess.Popen(
                            ["zstd", "-q", "-3", "-T1", "-c"], stdin=subprocess.PIPE, stdout=out
                        )
                    self.stream = self.compressor.stdin
                except BaseException:
                    self.temporary.unlink(missing_ok=True)
                    raise
            else:
                self.stream = out
        return self

    def consume(self, line):
        # PrintInstruction uses a fixed-width 64-bit address for both RV32 and RV64.
        prefix = b""
        if not line.startswith(b"0x") or line[18:20] != b": ":
            # A semihosting write can precede a trace line without a newline.
            match = re.search(rb"0x[0-9a-fA-F]{16}: [^\n]+ # (?:0[bBxX])?[0-9a-fA-F]+ ", line)
            if not match:
                return False
            prefix, line = line[: match.start()], line[match.start() :]
        pc = int(line[:18], 16)
        self.events += 1
        if self.stream:
            self.stream.write(line)
        if self.scope == "run":
            # The generic MLIF harness reads instret for total, init, run and deinit.
            # Count (start, stop] between reads four and five, including the stop read.
            in_run = self.markers == 4
            if b"csr=3074]" in line or b" # 11000000001000000010" in line:
                self.markers += 1
            if not in_run:
                return prefix or True
            self.run_events += 1
        self.hits[pc] += 1
        return prefix or True

    def finish_program(self, out):
        if self.scope != "run":
            return
        expected = re.findall(r"^# Run Instructions: (\d+)\s*$", out, re.MULTILINE)
        # MLIF jumps from run/check to total cleanup on failure, skipping both deinit reads.
        early_exit = re.search(r"^MLONMCU EXIT: -?[1-9]\d*\s*$", out, re.MULTILINE)
        complete = self.markers == 8 or (self.markers == 6 and early_exit)
        if not complete or expected != [str(self.run_events)]:
            raise ValueError(
                f"ETISS trace does not match the MLIF run interval: {self.markers} instret reads, "
                f"{self.run_events} events, reported {expected}. For other harnesses use log_instrs.scope=program."
            )
        self.markers = 0
        self.run_events = 0

    def finish(self, out):
        if self.markers:
            self.finish_program(out)
        count = sum(self.hits.values())
        if not count:
            raise ValueError("No ETISS instructions captured in the selected scope")
        data = {
            "scope": self.scope,
            "instructions": count,
            "program_events": self.events,
            "pc_hits": {hex(pc): n for pc, n in sorted(self.hits.items())},
        }
        artifacts = [
            Artifact(
                "etiss_pc_counts.json",
                content=json.dumps(data),
                fmt=ArtifactFormat.TEXT,
                flags=("pc_counts", self.target),
            )
        ]
        if self.path:
            artifacts.append(
                Artifact(self.path.name, path=self.path, fmt=ArtifactFormat.PATH, flags=("log_instrs", self.target))
            )
        return artifacts

    def __exit__(self, exc_type, exc, tb):
        if self.temporary is None:
            return
        try:
            try:
                self.stream.close()
            finally:
                if self.compressor and self.compressor.wait() and exc_type is None:
                    raise RuntimeError("Could not compress ETISS instruction trace")
            if exc_type is None:
                self.temporary.replace(self.path)
        finally:
            self.temporary.unlink(missing_ok=True)
