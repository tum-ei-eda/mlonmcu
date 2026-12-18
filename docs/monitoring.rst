Monitoring a flow
=================

Add ``--monitor`` to a flow command to see a session dashboard and save
``monitor.jsonl`` in the session directory. For example, in a workspace
configured for ETISS, run

.. code-block:: console

   mlonmcu flow run coremark --target etiss --parallel 4 --monitor \
       --monitor-disk /var/tmp --monitor-disk /tmp --monitor-interval 2

Install the optional Rich dependency with ``python -m pip install 'mlonmcu[monitor]'``
or use ``python -m pip install -r requirements_monitor.txt`` from a checkout.
A terminal with Rich updates the panels in place. With redirected output,
a dumb terminal or no Rich, the monitor prints compact lines. The existing
``--progress`` bars remain available when monitoring is off. When both
options are present the dashboard takes precedence.

Viewing a session
-----------------

Open a second terminal in the same workspace and choose one command.

.. code-block:: console

   mlonmcu monitor --latest
   mlonmcu monitor --session 142
   mlonmcu monitor --session 142 --once
   mlonmcu monitor --file /path/to/monitor.jsonl --interval 2

The viewer reads the selected journal without acquiring a workspace or
session lock. It attaches to a single invocation. Use ``-H DIR`` to choose
a workspace. The default selector is ``--latest``. An explicit session ID
also works with a custom flow destination. Use ``--file`` to bypass workspace
lookup. The viewer refreshes every second by default. Ctrl+C in the viewer
leaves the flow running. A completed session shows its final snapshot and
exits. A failed or interrupted session gives the viewer exit code 1.

Start the flow with monitoring enabled before attaching. Each monitored
invocation replaces the previous journal for that session, including on
resume. A flow with monitoring disabled leaves any previous journal unchanged.
The journal contains run IDs, model and target names, stage transitions,
host samples and status. It contains no trace contents or artifact payloads.

Reading the dashboard
---------------------

* Session totals count runs, including individual runs inside batches.
  Runs waiting for another stage count as pending. The session can still
  be postprocessing or exporting reports after all runs have finished.
* Pipeline rows come from each realized run's enabled stages up to the
  requested endpoint, including applicable postprocessing. A stage counts
  as complete once its checkpoint is published. Per-stage denominators can
  grow as process workers initialize more runs.
* Active runs show their model, target, stage and time in that stage.
  Local thread and process pools support stage details. Other executors
  report results when their batches return. The resource samples describe
  the coordinator host, including other processes on that host.
* CPU utilization, RAM usage, peaks and one-minute load are sampled every
  two seconds by default. Change the recording interval with
  ``--monitor-interval SECONDS``. A short stage may finish between samples.
  Its transitions are still recorded.
* Storage appears only for explicitly selected directories.
  Repeat ``--monitor-disk DIR`` to select more filesystems. It also enables
  monitoring unless ``--no-monitor`` is specified. Directories with the same
  device ID share one row. Free space and change in used space since
  launch cover the entire filesystem.
