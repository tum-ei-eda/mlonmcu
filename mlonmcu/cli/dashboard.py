# SPDX-License-Identifier: Apache-2.0
"""Terminal and redirected-output views of the same session state."""

from contextlib import contextmanager
import logging
import os
import sys
import time

GIB = 1024**3


def elapsed(seconds):
    minutes, seconds = divmod(int(max(0, seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def panels(state, limit=6):
    """Yield title, color and (label, fraction, details) rows for either renderer."""
    session = state.session
    now = state.finished or time.time()
    counts, stages, active, failures = state.summary()
    total = session["total"]
    done = counts["passed"] + counts["failed"] + counts["skipped"] + counts["interrupted"]
    status = "   ".join(f"{key} {counts[key]}" for key in ("passed", "failed", "skipped", "running", "pending"))
    if counts["interrupted"]:
        status += f"   interrupted {counts['interrupted']}"
    color = "red" if counts["failed"] or state.phase in ("failed", "interrupted") else "cyan"
    yield f"Session #{session['session']} · {session['label']}", color, [
        ("Runs", done / total if total else 0, f"{done}/{total}   {state.phase}   {elapsed(now - session['time'])}"),
        ("Status", None, status),
        ("Executor", None, f"{session['executor']}   workers {session['workers']}   until {session['until']}"),
    ]
    if stages:
        rows = []
        for name, row in stages.items():
            details = f"{row['complete']}/{row['total']}   active {row['running']}   failed {row['failed']}"
            if row["interrupted"]:
                details += f"   interrupted {row['interrupted']}"
            rows.append((name, row["complete"] / row["total"], details))
        yield "Pipeline", "bright_blue", rows
    for title, color, runs in (("Active runs", "magenta", active), ("Failed or interrupted runs", "red", failures)):
        if not runs:
            continue
        rows = []
        for idx, run in runs[:limit]:
            duration = f"   {elapsed(now - run.since)}" if run.state == "running" else ""
            rows.append((f"#{idx}", None, f"{run.model}   {run.target}   {run.stage}{duration}"))
        if len(runs) > limit:
            rows.append(("", None, f"+ {len(runs) - limit} more"))
        yield title, color, rows
    host = state.host
    if not host:
        return
    cpu = host["cpu"]
    yield f"Host resources · {session['host']}", "green", [
        (
            "CPU",
            cpu / 100 if cpu is not None else None,
            f"peak {host['cpu_peak']:.1f}%   load 1m {host['load']:.2f}" if cpu is not None else "sampling",
        ),
        (
            "RAM",
            host["ram"] / host["ram_total"],
            f"{host['ram'] / GIB:.1f}/{host['ram_total'] / GIB:.1f} GiB   peak {host['ram_peak'] / GIB:.1f} GiB",
        ),
    ]
    if host["disks"]:
        rows = []
        for disk in host["disks"]:
            if disk.get("unavailable") or not disk["total"]:
                rows.append((disk["path"], None, "unavailable"))
            else:
                rows.append(
                    (
                        disk["path"],
                        disk["used"] / disk["total"],
                        f"{disk['free'] / GIB:.2f} GiB free   Δ used {disk['delta'] / GIB:+.2f} GiB",
                    )
                )
        yield "Storage", "yellow", rows


def compact(state):
    parts = []
    for title, _, rows in panels(state, limit=3):
        parts.append(
            title
            + " | "
            + " | ".join(
                f"{name} " + (f"{fraction:.1%} " if fraction is not None else "") + details
                for name, fraction, details in rows
            )
        )
    print("[monitor] " + " | ".join(parts), flush=True)


def render(state, console):
    from rich.console import Group
    from rich.panel import Panel
    from rich.progress_bar import ProgressBar
    from rich.table import Table
    from rich.text import Text

    blocks = []
    for title, color, rows in panels(state, limit=max(1, min(8, console.height - 23))):
        content = []
        table = Table.grid(expand=True, padding=(0, 1))
        table.add_column(max_width=max(10, console.width // 4), overflow="ellipsis", no_wrap=True)
        wide = console.width >= 76
        if wide:
            table.add_column(ratio=1, min_width=5)
        table.add_column(no_wrap=True)
        table.add_column(ratio=2 if wide else 1)
        for label, fraction, details in rows:
            if fraction is None:
                content.append(Text.assemble((label + "  ", "bold"), details, no_wrap=True, overflow="ellipsis"))
                continue
            cells = [Text(label, style="bold")]
            if wide:
                cells.append(ProgressBar(total=100, completed=100 * fraction, complete_style=color))
            cells.extend([f"{fraction:.1%}", Text(details)])
            table.add_row(*cells)
        if table.row_count:
            content.insert(0, table)
        blocks.append(Panel(Group(*content), title=Text(title, style="bold"), title_align="left", border_style=color))
    return Group(*blocks)


@contextmanager
def dashboard(*, redirect=True):
    """Rich stays optional. Redirected output works without terminal escape sequences."""
    if not sys.stdout.isatty() or os.environ.get("TERM") == "dumb":
        yield compact
        return
    try:
        from rich.live import Live
    except ImportError:
        yield compact
        return

    original = sys.stdout
    with Live(auto_refresh=False, redirect_stdout=redirect, redirect_stderr=redirect) as live:
        handlers = [h for h in logging.getLogger("mlonmcu").handlers if getattr(h, "stream", None) is original]
        for handler in handlers:
            handler.setStream(sys.stdout)
        try:
            yield lambda state: live.update(render(state, live.console), refresh=True)
        finally:
            for handler in handlers:
                handler.setStream(original)
