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

``--resume`` and ``--retry`` are mutually exclusive. In a partially failing
session, ``--resume`` advances healthy stopped runs and retains failed runs
without retrying them. ``--retry`` recovers the affected runs without advancing
healthy ones beyond their previous endpoint. Supply a flow subcommand or
``execute --until`` to choose the new endpoint in either case. A session held by
another process cannot be recovered concurrently. Dependency-lock records belonging
to crashed local processes are reclaimed automatically; records without verifiable
ownership, including legacy records and other hosts, remain protected.

Selecting a session
===================

Both modes default to the latest session in the selected workspace. Pass a
session ID or an exact **unique** label after the flag::

    mlonmcu flow compile --resume 12
    mlonmcu flow run --retry experiment

Alternatively, use an explicit selector::

    mlonmcu flow compile --resume --session 12
    mlonmcu flow run --retry --session experiment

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
