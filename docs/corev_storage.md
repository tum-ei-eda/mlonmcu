# MLIF storage and ETISS instruction counts

For long sessions pass the following options to the regular MLonMCU flow command.

```bash
-c session.cleanup=1 session.keep_failed=1 runs_per_stage=0 \
   mlif.keep_build_dir=0 mlif.generate_map=0 mlif.generate_srcdump=0 mlif.generate_dump=1
```

Cleanup is opt-in. The default retains build trees and generates all three outputs. With cleanup enabled, each successful compile first publishes its checkpoint, including the ELF, any target firmware, selected dumps, compile_commands.json and any compiler-launcher diagnostics. Each selector artifact is named with the zero-based compile database index followed by the object basename and .isel.json. The run can then release its private mlif build directory. This needs the two matching CMake changes in MLIF to suppress map and dump generation at the source. When using older MLIF revisions the platform still honors export selection.

The policy leaves other platform directories, configured build paths, symlinks, referenced paths and failed compilations alone. Use mlif.keep_build_dir=1 to retain the tree and session.keep_failed=0 to also discard failed compile scratch. A subsequent simulation failure retains the ELF and diagnostics but cannot restore a discarded CMake tree. Keep maps enabled for analyses that read linker maps. Session, checkpoint and archive retention are separate. A failed cleanup only produces a warning.

## ETISS execution

Use the real ETISS run_helper.sh. Add these options to an MLIF flow run with an appropriate CPU.

```bash
-f log_instrs -c log_instrs.mode=histogram log_instrs.scope=run log_instrs.keep_trace=0 \
  analyse_corev_counts.to_df=1 aggregate_corev_counts.to_df=1 \
  --post analyse_dump --post analyse_corev_counts --post aggregate_corev_counts
```

PrintInstruction events are consumed from the simulator pipe before MLonMCU captures stdout. Diagnostic lines and benchmark output remain in the normal target log. Histogram mode keeps counts by distinct PC and never writes an ordered trace. Memory scales with executed code size. Formatting each event still costs simulation time.

| log_instrs.mode | Default scope | Ordered trace |
|---|---|---|
| histogram | run | None, or zstd if keep_trace=1 |
| compressed | program | .log.zst, via the zstd executable |
| full (default for -f log_instrs) | program | .log |

Setting keep_trace=0 selects histogram mode. The full and compressed traces are streamed to disk and checkpointed as path artifacts. They include the whole program irrespective of histogram scope. For sequence analysis use --post analyse_instructions with an ordered trace. The ETISS analyzer reads those logs incrementally. Avoid full mode on large workloads. One 500 million instruction trace can exceed 40 GiB. Compression ratios depend on the execution pattern.

Run scope assumes the standard MLIF generic harness. It counts events between the fourth and fifth instret reads of each eight-read sequence and checks the sum against the printed Run Instructions. Missing or inconsistent counters fail the run. Program scope counts all PrintInstruction events including startup and validation. ETISS events are issued instructions and may differ from retired instructions in the presence of traps. Use validated runs and keep the two scopes separate. Confirm CPU opcode support before running extended code.

## Results

- etiss_pc_counts.json stores the scope, instruction count, whole-program events and PC histogram. Preserve the matching executable for later decoding.
- analyse_dump and analyse_corev_counts use generic_mlonmcu.dump to assign PC hits to CORE-V forms, including memory addressing modes. The static counts are unchanged. The dynamic profile is in dynamic_corev.json. Missing disassembly or unclassified executed addresses fail analysis.
- aggregate_corev_counts emits dynamic_corev_summary.csv and dynamic_corev_counts.csv for the session and frontends. Dynamic share is CORE-V executions divided by all counted instructions. Catalog coverage and common coverage divide unique executed forms by 320 and 311 respectively. Effective form coverage divides the union of executed forms by the union of emitted forms. Effective site coverage divides executed sites by emitted sites across binaries. Undefined ratios are blank. Groups exclude failed runs.
- Set polybench.dataset=mini explicitly. The CORE-V launchers default to mini. Check the PolyBench Dataset column in report.csv and the polybench_dataset.txt artifact. Historical large results are a separate measurement series. The current MLIF PolyBench check returns zero unconditionally, so validate numerical outputs separately.
