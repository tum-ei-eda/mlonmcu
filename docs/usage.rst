=====
Usage
=====

To use ML on MCU in a project::

    import mlonmcu

Continuing stopped sessions
==========================

``--resume`` restores the selected session's completed stages (latest by default) and runs only the
missing stages through the requested endpoint, **in the original session**.
For example::

    mlonmcu flow build aww --backend tflmi --target host_x86
    mlonmcu flow compile --resume
    mlonmcu flow run --resume

The second command skips loading and building. The third skips loading,
building and compilation. Repeating the final command does not execute the
completed run again. Session/run IDs, build directories, labels and reports
are retained. Custom pipeline endpoints work too::

    mlonmcu flow execute --initializer pipeline.yml --until quantize
    mlonmcu flow execute --resume --until done

Do not supply models or ``--initializer`` with recovery options. Saved frontend,
feature and pipeline selections are reused. You may select a backend or target
that was previously unspecified, e.g. ``flow load aww`` followed by
``flow build --resume --backend tflmi --target host_x86``. Existing backend,
target and platform selections cannot be replaced or expanded into sweeps.
Configuration overrides are limited to ``session.*``, ``runs_per_stage`` and
``print_report``; changing run configuration could invalidate completed work.
``--parallel``, ``--parallel-per-stage`` and ``--progress`` apply to the current
invocation. ``--dest`` must refer to the original session directory.

Retrying failed or interrupted runs
==================================

Use ``--retry`` after fixing a failing dependency/tool/device, or after an
interruption::

    mlonmcu flow run --retry

This selects failed, interrupted and unstarted runs and continues each from
its first incomplete stage. Successful stages within a failing run are restored;
successful runs are retained in the report without reexecution. A stage that was
interrupted before committing its checkpoint executes again. It may have already
performed external actions, such as programming a board. Checkpoints record
completed software work, not the current physical state of a device.

``--resume``, ``--retry`` and ``--rerun`` are mutually exclusive. In a partially failing
session, ``--resume`` advances healthy stopped runs and retains failed runs
without retrying them. ``--retry`` recovers the affected runs without advancing
healthy ones beyond their previous endpoint. Supply a flow subcommand or
``execute --until`` to choose the new endpoint in either case. A session held by
another process cannot be recovered concurrently. Dependency-lock records belonging
to crashed local processes are reclaimed automatically; records without verifiable
ownership, including legacy records and other hosts, remain protected.

Rerunning a command from scratch
===============================

``--rerun`` repeats a session's most recent recorded CLI flow command in a new
session, starting every stage from scratch::

    mlonmcu flow build aww --backend tflmi --target host_x86 --label experiment
    mlonmcu flow --rerun

No flow subcommand is required: the recorded endpoint, models/initializers,
features, configuration, sweeps and execution options are reused. The original
command's working directory is restored while the rerun executes, so relative
model and initializer paths still work when invoked elsewhere. Initializer files
and model groups are read again, and current extension implementations are
loaded; rerun does not copy saved runs, artifacts or completed-stage state.
Dependencies and explicitly configured shared tool caches remain available.

Explicit options replace saved options. ``-c`` assignments are merged with saved
``-c`` options, with later explicit assignments winning; sweep generators still
apply unless overridden. A supplied flow subcommand changes the endpoint. For example::

    mlonmcu flow run --rerun experiment --parallel 4 -c mlif.num_threads=2
    mlonmcu flow execute --rerun 12 --until quantize

Relative input/configuration overrides are interpreted in the recorded working
directory; use absolute paths for files elsewhere. An explicit ``--initializer``
replaces the saved model selection, and explicit model arguments replace the
saved initializer selection. List options such as ``--feature`` replace the
saved list rather than appending to it. Use ``--no-noop`` or ``--no-progress``
to disable those saved flags; ``--quiet`` and ``--verbose`` override one another.

Each rerun receives a new session ID and artifact directory. The old ``--dest``
is discarded; an explicit new destination must be empty. The default report
label is ``<original-label>_rerun_<new-id>`` to retain previous reports and keep
labels unique. Use ``--label`` to choose another report name. Rerunning a rerun
keeps the original base label rather than growing a chain of suffixes.

Arguments are saved in ``command.yml`` after argument/initializer parsing and
before model/component initialization, so later setup failures can also be
rerun after fixing the problem.
When a CLI resume/retry advances a session, its recorded command is updated to
the new endpoint and options, retaining the original model and feature
selections. A later rerun of that session therefore starts the updated command
from scratch. All four modes are mutually exclusive. Sessions created before
command recording was introduced, or exclusively through the Python API, have
no original CLI arguments; rerun reports that limitation instead of guessing.

Forking from completed work
===========================

``--fork SESSION`` creates a new independent session that inherits committed
stages from a parent, then executes only missing stages through the requested
endpoint::

    mlonmcu flow build aww --backend tflmi --target host_x86 --label prepared
    mlonmcu flow run --fork prepared --label measurement

The child skips loading/building and compiles/runs in its own directory. The
parent keeps its original ID, artifacts and results. IDs, unique labels and
``--session`` work as for other modes. Bare ``--fork`` selects the latest session.
Forking a parent that is currently running is rejected; closed failed/interrupted
parents can supply their committed work. Uncommitted stages and unstarted runs
execute in the child, without inheriting failure flags or partial mutations.

By default, all committed stages are retained. If the parent already completed
the requested endpoint, no stages execute. To experiment with later stages of a
completed session, specify the last stage to inherit::

    mlonmcu flow run --fork prepared --fork-until build --label different-compiler \
        -c mlif.optimize=3

``--fork-until`` is inclusive; later artifacts, metrics, timing and reports are
discarded from the child's execution state. ``nop`` inherits no executed stages.
The selected prefix must have completed in every parent run. Each stage boundary
now saves ``stage_checkpoints/<stage>.json``, including component and extension
state at that point. These snapshots prevent a later stage's changes from
leaking into a fork of an earlier stage. Parents without historical snapshots
can still supply their current committed state, but an unavailable earlier
boundary is an error rather than an approximation.

Run configuration overrides require an explicit ``--fork-until``. Choose a
boundary **before every stage affected by the changed configuration**; the tool
does not infer dependencies between arbitrary configuration keys and stages.
Session/scheduling overrides do not need a cutoff. Component, frontend, feature
and pipeline selections are inherited; a previously unspecified backend/target
may be added as with resume, but existing selections cannot be replaced.

This implementation uses copying, not parent fallback:

.. list-table::
   :header-rows: 1

   * - Policy
     - Consequence
   * - Copy committed artifacts (implemented)
     - More disk usage; parent cleanup cannot remove the child's inherited inputs.
   * - Child-first lookup with parent fallback (not implemented)
     - Less copying; requires retaining/locking parents and managing dependency chains.

Registered artifacts, including optional artifacts and externally stored
``PATH`` artifacts, are copied without hard links. Checkpoint paths, variant
lineage, metrics, cached postprocessed reports, component state and extension
state are relocated to the child. Inherited files are exported before extension
restore hooks or later stages use them. Child reports use the child's session ID;
``parent_report.csv``/``parent_report.xlsx`` retain the parent's original report
as provenance. Normal child reports are regenerated from the inherited prefix
and new results. Parent ID, label, directory, copy policy and cutoff are recorded
in the child's ``session.yml`` under ``parent``. Forks of forks remain independent.
Default labels use ``<base-label>_fork_<new-id>``; ``--label`` overrides this.
An explicit ``--dest`` must be empty and outside the parent directory.

Compiler build trees, opaque scratch files and CMake caches are **not** copied:
these often contain non-relocatable absolute paths. Compilation starts in the
child's own platform directory; configured build/project directories are isolated
there too. Platforms that need a full SDK project for flashing/execution should
fork before compilation so the child creates that project itself. Artifact
payload bytes are preserved, not rewritten; if generated source embeds absolute
parent paths, fork before its generating stage. Archives with absolute/traversing
member paths or links are rejected. Extensions must declare required files as
artifacts and use relocatable paths in their saved state; unregistered scratch
files cannot be reconstructed. The workspace's model/component registry,
dependencies and original input configuration remain required.

Fork continuation supports thread and process executors. Invalid/missing/changed
parent artifacts fail validation before child allocation. A copy failure leaves
an explicitly marked incomplete child; resume/retry will reject it. Fix the
copy problem and fork the original parent again. No parent fallback or silent
stage replay occurs. ``--fork`` is mutually exclusive with resume/retry/rerun.
A rerun of a CLI-created child starts its recorded command from scratch, without
inheriting the fork again; parents without recorded CLI arguments retain the
existing rerun limitation.

Python callers can use ``context.get_session(fork=12, fork_until="build")``
(or ``fork=True, session="prepared"``); it returns an open child session.

Selecting a session
===================

All four modes default to the latest session in the selected workspace. Pass a
session ID or an exact **unique** label after the flag::

    mlonmcu flow compile --resume 12
    mlonmcu flow run --retry experiment
    mlonmcu flow --rerun experiment

Alternatively, use an explicit selector::

    mlonmcu flow compile --resume --session 12
    mlonmcu flow run --retry --session experiment
    mlonmcu flow --rerun --session experiment

    mlonmcu flow run --fork --session experiment

``--label`` names the resulting report/session; ``--session`` selects the source.
A duplicate label is an error listing the matching IDs. Numeric selectors are
IDs; use ``label:123`` for a numeric label. ``latest`` selects the newest ID;
``label:latest`` selects a session literally named ``latest``. Missing IDs/labels
cause an error and do not create a replacement session. Selecting an older
session does not make it the latest one or change other sessions. Source
sessions are protected from automatic cleanup during these invocations,
including sessions stored in custom ``--dest`` directories.

In Python, select an existing session with
``context.get_session(resume=True, session=12)`` or
``context.get_session(retry=True, session="experiment")``. The selected session
is available as ``context.current_session``; ``context.sessions`` retains ID
order. ``context.find_session(...)`` resolves a selector without opening it.

Checkpoint contents and limits
==============================

``session.yml`` records all planned runs and the invocation's outcome, including
runs not yet initialized. Each initialized run writes a versioned
``checkpoint.json`` atomically before a stage starts, after successful artifact
export, and on stage failure. Completed stages, all artifacts (including optional
artifacts), variant lineage, metrics, timing, component configuration, platform
definitions and postprocessed reports are restored. Immutable text/binary payloads
live under ``checkpoint_artifacts`` so later exports cannot overwrite a completed
stage's inputs. File/path artifacts retain their original paths. File hashes detect changed payloads.
A failed stage's uncommitted configuration and extension-state mutations are not
restored by retry. Partial-run postprocessing
is refreshed when later stages produce new results; otherwise it is retained.

Persistent recovery supports the ``thread_pool`` and ``process_pool`` executors,
including per-stage scheduling for threads. Recovery with ``cmdline``, ``context``
or ``rpc`` executors is rejected explicitly. Remote filesystem/state transfer
needs additional support.

Keep the original workspace, dependencies, extensions, artifacts and build
directories available. Do not edit completed artifacts or change component or
extension implementations between invocations. ``session.cleanup_runs`` and
manual cleanup may remove files required for recovery. Missing artifacts,
unsupported checkpoint versions or a missing manifest cause an error; recovery
does not silently replay completed work. Sessions created before persistent
checkpoints were introduced cannot recover stage state from initializers alone.
Create a new session to rerun those configurations.

Custom stages normally communicate through artifacts. Stages that also mutate
additional in-memory state needed downstream must implement ``checkpoint_state``
and ``restore_state``; see :doc:`custom_stages`. Arbitrary live Python objects,
processes and device state are not serialized.
