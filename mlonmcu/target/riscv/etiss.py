#
# Copyright (c) 2022 TUM Department of Electrical and Computer Engineering.
#
# This file is part of MLonMCU.
# See https://github.com/tum-ei-eda/mlonmcu.git for further info.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""MLonMCU ETISS/Pulpino Target definitions"""

import os
from contextlib import nullcontext
import re
import csv
import json
from pathlib import Path

from mlonmcu.logging import get_logger
from mlonmcu.timeout import exec_timeout
from mlonmcu.config import cfg, optional, parse_int, required, str2bool, str2dict, str2list
from mlonmcu.artifact import Artifact, ArtifactFormat
from mlonmcu.feature.features import SUPPORTED_TVM_BACKENDS
from mlonmcu.setup.utils import execute
from mlonmcu.target.common import cli
from mlonmcu.target.metrics import Metrics
from mlonmcu.target.bench import add_bench_metrics

from .etiss_trace import InstructionTrace
from .riscv_vext_target import RVVTarget

logger = get_logger()


class EtissTarget(RVVTarget):
    """Target using a simple RISC-V VP running in the ETISS simulator"""

    FEATURES = RVVTarget.FEATURES | {
        "gdbserver",
        "etissdbg",
        "trace",
        "log_instrs",
        "pext",
        "xcorev",
        "vanilla_accelerator",
    }

    gdbserver_enable = cfg(False, cast=str2bool)
    gdbserver_attach = cfg(False, cast=str2bool)
    gdbserver_port = cfg(2222, cast=int)
    debug_etiss = cfg(False, cast=str2bool)
    trace_memory = cfg(False, cast=str2bool)
    plugins = cfg([], cast=str2list)
    verbose = cfg(False, cast=str2bool)
    # cpu_arch is derived when its configured override is absent.
    DEFAULTS = {
        "cpu_arch": None,
        "rom_start": 0x1000000,
        "rom_size": 0x800000,  # 8 MB
        "ram_start": 0x1000000 + 0x800000,
        "ram_size": 0x4000000,  # 64 MB
        "flash_start": None,
        "flash_size": None,
        "min_stack_size": None,
        "min_heap_size": None,
        "cycle_time_ps": 31250,  # 32 MHz
        "enable_pext": False,
        "pext_spec": 0.96,
        "vlen": 0,  # vectorization=off
        "elen": 32,
        "jit": None,
        "allow_error": False,
        "max_block_size": None,
        "enable_xcorevmac": False,
        "enable_xcorevmem": False,
        "enable_xcorevbi": False,
        "enable_xcorevalu": False,
        "enable_xcorevbitmanip": False,
        "enable_xcorevsimd": False,
        "enable_xcorevhwlp": False,
        "xcorev_seal5": False,
        "extra_int_config": {},
        "extra_bool_config": {},
        "extra_string_config": {},
        "extra_plugin_config": {},
        "use_run_helper": True,
        "exit_on_loop": False,
        "log_pc": False,
        "log_level": None,
        "enable_semihosting": True,
        "output_path_prefix": "",
        "jit_gcc_cleanup": True,
        "jit_verify": False,
        "jit_debug": False,
        "load_integrated_libraries": True,
        "fclk": 100e6,
    }
    etiss_src_dir = required("etiss.src_dir")
    etiss_dir = required("etiss.install_dir")
    use_stats_file = cfg(False, cast=str2bool)
    rom_start = cfg(0x1000000, cast=parse_int)
    rom_size = cfg(0x800000, cast=parse_int)
    ram_start = cfg(0x1800000, cast=parse_int)
    ram_size = cfg(0x4000000, cast=parse_int)
    flash_start = cfg(None, cast=parse_int)
    flash_size = cfg(None, cast=parse_int)
    min_stack_size = cfg(None, cast=parse_int)
    min_heap_size = cfg(None, cast=parse_int)
    cycle_time_ps = cfg(31250, cast=int)
    enable_pext = cfg(False, cast=str2bool)
    pext_spec = cfg(0.96, cast=float)
    vlen = cfg(0, cast=int)
    elen = cfg(32, cast=int)
    jit = cfg("TCC")
    allow_error = cfg(False, cast=str2bool)
    max_block_size = cfg(None, cast=lambda value: int(value) if isinstance(value, str) else value)
    enable_xcorevmac = cfg(False, cast=str2bool)
    enable_xcorevmem = cfg(False, cast=str2bool)
    enable_xcorevbi = cfg(False, cast=str2bool)
    enable_xcorevalu = cfg(False, cast=str2bool)
    enable_xcorevbitmanip = cfg(False, cast=str2bool)
    enable_xcorevsimd = cfg(False, cast=str2bool)
    enable_xcorevhwlp = cfg(False, cast=str2bool)
    xcorev_seal5 = cfg(False, cast=str2bool)
    extra_int_config = cfg({}, cast=str2dict)
    extra_bool_config = cfg({}, cast=str2dict)
    extra_string_config = cfg({}, cast=str2dict)
    extra_plugin_config = cfg({}, cast=str2dict)
    use_run_helper = cfg(True, cast=str2bool)
    exit_on_loop = cfg(False, cast=str2bool)
    log_pc = cfg(False, cast=str2bool)
    instruction_log = cfg(None)
    instruction_scope = cfg("program")
    keep_instruction_trace = cfg(False, cast=str2bool)
    trace_directory = None
    log_level = cfg(None, cast=lambda value: int(value) if isinstance(value, str) else value)
    enable_semihosting = cfg(True, cast=str2bool)
    output_path_prefix = cfg("")
    jit_gcc_cleanup = cfg(True, cast=str2bool)
    jit_verify = cfg(False, cast=str2bool)
    jit_debug = cfg(False, cast=str2bool)
    load_integrated_libraries = cfg(True, cast=str2bool)
    OPTIONAL = {"boost.install_dir"}
    etiss_exe_config = optional("etiss.exe")
    etiss_script_config = optional("etiss.script")
    etissvp_exe = optional("etissvp.exe")
    etissvp_script = optional("etissvp.script")

    def __init__(self, name="etiss", features=None, config=None):
        super().__init__(name, features=features, config=config)
        # TODO: make optional or move to mlonmcu pkg
        self.metrics_script = Path(self.etiss_src_dir) / "src" / "bare_etiss_processor" / "get_metrics.py"

    @property
    def etiss_script(self):
        ret = self.config["etiss.script"]
        if ret is None:  # Fallback to old name:
            ret = self.config["etissvp.script"]
            assert ret is not None, "Missing dependency etiss.script/etissvp.script"
        return ret

    @property
    def etiss_exe(self):
        ret = self.config["etiss.exe"]
        if ret is None:  # Fallback to old name:
            ret = self.config["etissvp.exe"]
            assert ret is not None, "Missing dependency etiss.exe/etissvp.exe"
        return ret

    @property
    def boost_install_dir(self):
        value = self.config["boost.install_dir"]
        if value is not None:
            value = Path(value)
            assert value.is_dir()
        return value

    @property
    def enable_dmi(self):
        return False
        # return not self.trace_memory

    def get_plugin_names(self):
        ret = self.plugins
        if self.gdbserver_enable:
            ret.append("gdbserver")
        return list(set(ret))

    @property
    def cpu_arch(self):
        if self.config.get("cpu_arch", None):
            return self.config["cpu_arch"]
        elif self.enable_pext and self.enable_vext:
            return f"RV{self.xlen}IMACFDPV"
        elif self.enable_vext:
            return f"RV{self.xlen}IMACFDV"
        else:
            return f"RV{self.xlen}IMACFD"

    @property
    def extensions(self):
        exts = super().extensions
        required = set()
        if "xcorev" not in exts:
            if self.enable_xcorevmac:
                required.add("xcorevmac" if self.xcorev_seal5 else "xcvmac")
            if self.enable_xcorevmem:
                required.add("xcorevmem" if self.xcorev_seal5 else "xcvmem")
            if self.enable_xcorevbi:
                required.add("xcorevbi" if self.xcorev_seal5 else "xcvbi")
            if self.enable_xcorevalu:
                required.add("xcorevalu" if self.xcorev_seal5 else "xcvalu")
            if self.enable_xcorevbitmanip:
                required.add("xcorevbitmanip" if self.xcorev_seal5 else "xcvbitmanip")
            if self.enable_xcorevsimd:
                required.add("xcorevsimd" if self.xcorev_seal5 else "xcvsimd")
            if self.enable_xcorevhwlp:
                required.add("xcorevhwlp" if self.xcorev_seal5 else "xcvhwlp")
        for ext in required:
            if ext not in exts:
                exts.add(ext)
        return exts

    @property
    def attr(self):
        attrs = super().attr.split(",")
        # attrs.append("+unaligned-scalar-mem")
        # attrs = [x for x in attrs if x != "+c"]
        # attrs.append("-c")
        # TODO: check xcorev_seal5 & + prefix!
        if self.enable_xcorevmac:
            if "xcorevmac" not in attrs:
                attrs.append("+xcvmac")
        if self.enable_xcorevmem:
            if "xcorevmem" not in attrs:
                attrs.append("+xcvmem")
        if self.enable_xcorevbi:
            if "xcorevbi" not in attrs:
                attrs.append("+xcvbi")
        if self.enable_xcorevalu:
            if "xcorevalu" not in attrs:
                attrs.append("+xcvalu")
        if self.enable_xcorevbitmanip:
            if "xcorevbitmanip" not in attrs:
                attrs.append("+xcvbitmanip")
        if self.enable_xcorevsimd:
            if "xcorevsimd" not in attrs:
                attrs.append("+xcvsimd")
        if self.enable_xcorevhwlp:
            if "xcorevhwlp" not in attrs:
                attrs.append("+xcvhwlp")
        return ",".join(attrs)

    def get_ini_bool_config(self, override=None):
        override = {k: v for k, v in override.items() if isinstance(v, bool)}

        ret = {
            "arch.enable_semihosting": self.enable_semihosting,
            "simple_mem_system.error_on_invalid_access": not self.allow_error,
            "jit.verify": self.jit_verify,
            "jit.debug": self.jit_debug,
            "etiss.load_integrated_libraries": self.load_integrated_libraries,
        }
        if not self.use_run_helper:
            ret["simple_mem_system.print_dbus_access"] = self.trace_memory
            ret["simple_mem_system.print_to_file"] = self.trace_memory
            ret["etiss.exit_on_loop"] = self.exit_on_loop
            ret["etiss.log_pc"] = self.log_pc
            ret["etiss.enable_dmi"] = self.enable_dmi
        if self.jit == "GCC":
            ret["jit.gcc.cleanup"] = self.jit_gcc_cleanup

        ret.update(self.extra_bool_config)
        ret.update(override)
        return ret

    def get_ini_string_config(self, override=None):
        override = {k: v for k, v in override.items() if isinstance(v, (str, Path))}
        ret = {
            "arch.cpu": self.cpu_arch,
            # Mode will be overwritten by elf...
            # "simple_mem_system.memseg_mode_00": "RX",
            # "simple_mem_system.memseg_mode_01": "RWX",
            "etiss.output_path_prefix": self.output_path_prefix,
        }
        if self.jit is not None:
            ret["jit.type"] = f"{self.jit}JIT"
        ret.update(self.extra_string_config)
        ret.update(override)
        return ret

    def get_ini_int_config(self, override=None):
        override = {k: v for k, v in override.items() if isinstance(v, int)}
        ret = {
            "simple_mem_system.memseg_origin_00": self.rom_start,
            "simple_mem_system.memseg_length_00": self.rom_size,
            "simple_mem_system.memseg_origin_01": self.ram_start,
            "simple_mem_system.memseg_length_01": self.ram_size,
            **({"simple_mem_system.memseg_origin_02": self.flash_start} if self.flash_start is not None else {}),
            **({"simple_mem_system.memseg_length_02": self.flash_size} if self.flash_size is not None else {}),
            "arch.cpu_cycle_time_ps": self.cycle_time_ps,
        }
        if self.max_block_size:
            ret["etiss.max_block_size"] = self.max_block_size
        if self.has_fpu:
            # TODO: do not hardcode cpu_arch
            # TODO: i.e. use cpu_arch_lower
            ret["arch.rv32imacfdpv.mstatus_fs"] = 1
        # if self.enable_vext:
        #     ret["arch.rv32imacfdpv.mstatus_vs"] = 1
        #     if self.vlen > 0:
        #         ret["arch.rv32imacfdpv.vlen"] = self.vlen
        #     if self.elen > 0:
        #         ret["arch.rv32imacfdpv.elen"] = self.elen
        log_level = self.log_level
        if log_level is None and not self.use_run_helper:
            log_level = 5 if self.verbose else 4
        if log_level is not None:
            ret["etiss.loglevel"] = log_level
        # TODO
        # ETISS::CPU_quantum_ps=100000
        # ETISS::write_pc_trace_from_time_us=0
        # ETISS::write_pc_trace_until_time_us=3000000
        # ETISS::sim_mode=0
        # vp::simulation_time_us=20000000
        ret.update(self.extra_int_config)
        ret.update(override)
        return ret

    def get_ini_plugin_config(self):
        ret = {}
        if self.gdbserver_enable:
            if not self.use_run_helper:
                ret["gdbserver"] = {
                    "port": self.gdbserver_port,
                }
        ret.update(self.extra_plugin_config)  # TODO: merge nested dict instead of overriding
        return ret

    def write_ini(self, path, override=None):
        # TODO: Either create artifact for ini or prefer to use cmdline args.
        with open(path, "w") as f:
            ini_bool = self.get_ini_bool_config(override=override)
            if len(ini_bool) > 0:
                f.write("[BoolConfigurations]\n")
                for key, value in ini_bool.items():
                    assert isinstance(value, bool)
                    val = "true" if value else "false"
                    f.write(f"{key}={val}\n")
            ini_string = self.get_ini_string_config(override=override)
            if len(ini_string) > 0:
                f.write("[StringConfigurations]\n")
                for key, value in ini_string.items():
                    if isinstance(value, Path):
                        value = str(value)
                    assert isinstance(value, str)
                    f.write(f"{key}={value}\n")
            ini_int = self.get_ini_int_config(override=override)
            if len(ini_int) > 0:
                f.write("[IntConfigurations]\n")
                for key, value in ini_int.items():
                    assert isinstance(value, int)
                    f.write(f"{key}={value}\n")
            ini_plugin = self.get_ini_plugin_config()
            for plugin_name in self.get_plugin_names():
                f.write(f"[Plugin {plugin_name}]\n")
                LOOKUP = {
                    "TracePrinterPlugin": "tracePrinter",
                    "PerformanceEstimatorPlugin": "perfEst",
                }
                plugin_name_ = LOOKUP.get(plugin_name, plugin_name)
                cfg = ini_plugin.pop(plugin_name_, {})
                for key, value in cfg.items():
                    if isinstance(value, bool):
                        val = "true" if value else "false"
                    else:
                        val = value
                    f.write(f"plugin.{plugin_name_}.{key}={val}\n")
            # Check for remaining configs
            for plugin_name, cfg in ini_plugin.items():
                if len(cfg) == 0:
                    continue
                # logger.warning("Skipping config %s for disabled plugin %s", cfg, plugin_name)
                # FIXME: For etiss_perf there is a missmtach between plugin name and config prefix
                for key, value in cfg.items():
                    if isinstance(value, bool):
                        val = "true" if value else "false"
                    else:
                        val = value
                    f.write(f"plugin.{plugin_name}.{key}={val}\n")

    def exec(self, program, *args, cwd=os.getcwd(), **kwargs):
        """Use target to execute a executable with given arguments"""
        etiss_script_args = []
        if len(self.extra_args) > 0:
            if not self.use_run_helper:
                raise NotImplementedError("etiss.extra_args requires etiss.use_run_helper=1")
            etiss_script_args.extend(self.extra_args.split(" "))

        # TODO: this is outdated
        # TODO: validate features (attach xor noattach!)
        if self.debug_etiss:
            if self.use_run_helper:
                etiss_script_args.append("gdb")
            else:
                raise NotImplementedError("etiss.debug_etiss requires etiss.use_run_helper=1")
        if self.gdbserver_enable:
            if self.use_run_helper:
                etiss_script_args.append("tgdb")
                if not self.gdbserver_attach:
                    etiss_script_args.append("noattach")
                etiss_script_args.append(f"--plugin.gdbserver.port={self.gdbserver_port}")
                if self.gdbserver_attach:
                    raise NotImplementedError("etiss.gdbserver_attach requires etiss.use_run_helper=1")
        if self.trace_memory:
            if self.use_run_helper:
                etiss_script_args.append("trace")
                etiss_script_args.append("nodmi")
        if self.exit_on_loop:
            if self.use_run_helper:
                etiss_script_args.append("noloop")
        if self.log_pc:
            if self.use_run_helper:
                etiss_script_args.append("logpc")
        if not self.enable_dmi:
            if self.use_run_helper:
                if "nodmi" not in etiss_script_args:
                    etiss_script_args.append("nodmi")
        if self.verbose:
            etiss_script_args.append("v")
        if self.use_stats_file:
            stats_file = Path(cwd) / "stats.json"
            etiss_script_args.append(f"--vp.stats_file_path={stats_file}")
        # TODO: enable if vp.quiet=true
        # TODO: try etiss.log_to_stderr to deal with plugin output?
        if self.use_run_helper:
            for plugin in self.get_plugin_names():
                etiss_script_args.extend(["-p", plugin])

        # TODO: working directory?
        ini_override = {}
        if self.use_run_helper:
            etiss_script_args.insert(0, program)
        else:
            ini_override["vp.elf_file"] = program
        etiss_ini = os.path.join(cwd, "custom.ini")
        self.write_ini(etiss_ini, override=ini_override)
        etiss_script_args.append("-i" + etiss_ini)

        # if self.timeout_sec > 0:
        script = self.etiss_script if self.use_run_helper else self.etiss_exe
        script = Path(script).resolve()
        if "env" in kwargs:
            env = kwargs["env"]
        else:
            env = os.environ.copy()
        if self.boost_install_dir is not None:
            boost_lib_dir = self.boost_install_dir / "lib"
            ld_library_path = env.get("LD_LIBRARY_PATH", None)
            if ld_library_path is not None and len(ld_library_path) > 0:
                ld_library_path = f"{boost_lib_dir}:{ld_library_path}"
            else:
                ld_library_path = boost_lib_dir
            env["LD_LIBRARY_PATH"] = ld_library_path
            kwargs["env"] = env
        if False:
            ret = exec_timeout(
                self.timeout_sec,
                execute,
                script,
                *etiss_script_args,
                *args,
                cwd=cwd,
                **kwargs,
            )
        else:
            ret = execute(
                script,
                *etiss_script_args,
                *args,
                cwd=cwd,
                **kwargs,
            )
        return ret, []

    def parse_exit(self, out):
        exit_code = super().parse_exit(out)
        if exit_code is None:
            # legacy
            exit_match = re.search(r"exit called with code: (.*)", out)
            if exit_match:
                exit_code = int(exit_match.group(1))
        return exit_code

    def parse_stdout(self, out, metrics, exit_code=0, cwd=None):
        add_bench_metrics(out, metrics, exit_code != 0, target_name=self.name)
        error_match = re.search(r"ETISS: Error: (.*)", out)
        if error_match:
            error_msg = error_match.group(1)
            if self.allow_error:
                logger.error(f"An ETISS Error occured during simulation: {error_msg}")
            else:
                raise RuntimeError(f"An ETISS Error occured during simulation: {error_msg}")
        sim_insns = None
        runtime = None
        sim_time = None
        mips = None
        if self.use_stats_file:
            assert cwd is not None
            stats_file = Path(cwd) / "stats.json"
            assert stats_file.is_file()

            with open(stats_file) as f:
                stats_data = json.load(f)
            mips = stats_data.get("mips", None)
            sim_insns = stats_data.get("CPU_cycle", None)
            runtime = stats_data.get("CPU_Time", None)
            sim_time = stats_data.get("Simulation_Time", None)
        else:
            sim_insns_match = re.search(r"CPU Cycles \(estimated\): (.*)", out)
            if sim_insns_match:
                sim_insns_str = sim_insns_match.group(1)
                sim_insns = int(float(sim_insns_str))
            mips_match = re.search(r"MIPS \(estimated\): (.*)", out)
            if mips_match:
                mips_str = mips_match.group(1)
                mips = float(mips_str)
        if sim_insns is not None:
            assert isinstance(sim_insns, int)
            metrics.add("Simulated Instructions", sim_insns, True)
        if mips is not None:
            assert isinstance(mips, float)
            metrics.add("MIPS", mips, optional=True)
        if runtime is not None:
            assert isinstance(runtime, float)
            metrics.add("Runtime [s]", runtime, optional=True)
        if sim_time is not None:
            assert isinstance(sim_time, float)
            metrics.add("Simulation Time [s]", sim_time, optional=True)

    def get_metrics(self, elf, directory, *args, handle_exit=None):
        out = ""
        if self.trace_memory:
            trace_file = os.path.join(directory, "dBusAccess.csv")
            if os.path.exists(trace_file):
                os.remove(trace_file)
        else:
            trace_file = None

        metrics_file = os.path.join(directory, "metrics.csv")
        if os.path.exists(metrics_file):
            os.remove(metrics_file)

        def _handle_exit(code, out=None):
            assert out is not None
            temp = self.parse_exit(out)
            # TODO: before or after?
            if temp is None:
                temp = code
            if handle_exit is not None:
                temp = handle_exit(temp, out=out)
            if trace and temp == 0:
                trace.finish_program(out)
            return temp

        artifacts = []

        trace = None
        if self.instruction_log:
            trace = InstructionTrace(
                self.name, self.instruction_log, self.instruction_scope, self.keep_instruction_trace,
                self.trace_directory or Path(elf).parent,
            )
        with trace or nullcontext():
            opts = {"consume_line": trace.consume} if trace else {}
            out, artifacts = self.exec(
                elf, *args, cwd=directory, live=self.print_outputs, handle_exit=_handle_exit, **opts
            )
            if trace:
                artifacts.extend(trace.finish(out))
        # TODO: get exit code
        exit_code = 0
        metrics = Metrics()
        self.parse_stdout(out, metrics, exit_code=exit_code, cwd=directory)
        if not metrics.has("Runtime [s]") and self.fclk:
            if metrics.has("Total Cycles"):
                cycles = metrics.get("Total Cycles")
                if cycles > 0:
                    metrics.add("Runtime [s]", cycles / self.fclk, True)

        etiss_ini = os.path.join(directory, "custom.ini")
        needs_get_metrics = self.trace_memory
        if needs_get_metrics:
            get_metrics_args = [elf]
            if os.path.exists(etiss_ini):
                get_metrics_args.extend(["--ini", etiss_ini])
            if trace_file:
                get_metrics_args.extend(["--trace", trace_file])
            get_metrics_args.extend(["--out", metrics_file])
            if self.print_outputs:
                out += execute("python3", self.metrics_script.resolve(), *get_metrics_args, live=True)
            else:
                out += execute(
                    "python3",
                    self.metrics_script.resolve(),
                    *get_metrics_args,
                    live=False,
                    cwd=directory,
                    print_func=lambda *args, **kwargs: None,
                )

            metrics_file = os.path.join(directory, "metrics.csv")
            with open(metrics_file, "r") as handle:
                metrics_content = handle.read()
                lines = metrics_content.splitlines()
                reader = csv.DictReader(lines)
                data = list(reader)[0]

                # def get_rom_sizes(data):
                #     assert "rom_rodata" in data
                #     rom_ro = int(data["rom_rodata"])
                #     assert "rom_code" in data
                #     rom_code = int(data["rom_code"])
                #     assert "rom_misc" in data
                #     rom_misc = int(data["rom_misc"])

                #     rom_total = rom_ro + rom_code + rom_misc
                #     return rom_total, rom_ro, rom_code, rom_misc

                def get_ram_sizes(data):
                    assert "ram_data" in data
                    ram_data = int(data["ram_data"])
                    assert "ram_zdata" in data
                    ram_zdata = int(data["ram_zdata"])
                    ram_total = ram_data + ram_zdata
                    if self.trace_memory:
                        assert "ram_stack" in data
                        ram_stack = int(data["ram_stack"])
                        assert "ram_heap" in data
                        ram_heap = int(data["ram_heap"])
                        ram_total += ram_stack + ram_heap
                    else:
                        ram_stack = None
                        ram_heap = None
                    return ram_total, ram_data, ram_zdata, ram_stack, ram_heap

                # rom_total, rom_ro, rom_code, rom_misc = get_rom_sizes(data)
                ram_total, ram_data, ram_zdata, ram_stack, ram_heap = get_ram_sizes(data)
                # metrics.add("Total ROM", rom_total)
                metrics.add("Total RAM", ram_total)
                # metrics.add("ROM read-only", rom_ro)
                # metrics.add("ROM code", rom_code)
                # metrics.add("ROM misc", rom_misc)
                metrics.add("RAM data", ram_data)
                metrics.add("RAM zero-init data", ram_zdata)
                if self.trace_memory:
                    metrics.add("RAM stack", ram_stack)
                    metrics.add("RAM heap", ram_heap)

        ini_content = open(etiss_ini, "r").read()
        ini_artifact = Artifact("custom.ini", content=ini_content, fmt=ArtifactFormat.TEXT)
        artifacts.append(ini_artifact)

        return metrics, out, artifacts

    def get_target_system(self):
        if not self.enable_semihosting:
            raise NotImplementedError("etiss.enable_semihosting=0 is not supported anymore")
        return "etiss"

    def get_platform_defs(self, platform):
        assert platform == "mlif"
        assert self.is_bare, "ETISS Target needs baremetal toolchain (riscv[32|64]-unknown-elf)"
        ret = {}
        ret["MEM_ROM_ORIGIN"] = self.rom_start
        ret["MEM_ROM_LENGTH"] = self.rom_size
        ret["MEM_RAM_ORIGIN"] = self.ram_start
        ret["MEM_RAM_LENGTH"] = self.ram_size
        if self.flash_start is not None:
            ret["MEM_FLASH_ORIGIN"] = self.flash_start
        if self.flash_size is not None:
            ret["MEM_FLASH_LENGTH"] = self.flash_size
        if self.min_stack_size is not None:
            ret["MIN_STACK_SIZE"] = self.min_stack_size
        if self.min_heap_size is not None:
            ret["MIN_HEAP_SIZE"] = self.min_heap_size
        ret.update(RVVTarget.get_platform_defs(self, platform))
        return ret

    def get_backend_config(self, backend, optimized_layouts=False, optimized_schedules=False):
        ret = super().get_backend_config(
            backend, optimized_layouts=optimized_layouts, optimized_schedules=optimized_schedules
        )
        if backend in SUPPORTED_TVM_BACKENDS:
            if optimized_layouts:
                if self.enable_pext or self.enable_vext:
                    ret.update(
                        {
                            # Warning: passing kernel layouts does not work with upstream TVM
                            # TODO: allow passing map?
                            "desired_layout": "NHWC:HWOI",
                        }
                    )
        return ret


class EtissRV32Target(EtissTarget):
    """32-bit version of etiss target"""

    DEFAULTS = {
        **EtissTarget.DEFAULTS,
        "xlen": 32,
        "vlen": 0,  # vectorization=off
        "elen": 32,
    }

    def __init__(self, name="etiss_rv32", features=None, config=None):
        super().__init__(name, features=features, config=config)


class EtissRV32MinTarget(EtissTarget):
    """32-bit integer-only version of etiss target"""

    DEFAULTS = {
        **EtissTarget.DEFAULTS,
        "xlen": 32,
        "vlen": 0,  # vectorization=off
        "elen": 32,
        "fpu": None,
        "atomic": False,
        "compressed": False,
    }

    def __init__(self, name="etiss_rv32_min", features=None, config=None):
        super().__init__(name, features=features, config=config)


class EtissRV64Target(EtissTarget):
    """64-bit version of etiss target"""

    DEFAULTS = {
        **EtissTarget.DEFAULTS,
        "xlen": 64,
        "vlen": 0,  # vectorization=off
        "elen": 64,
    }

    def __init__(self, name="etiss_rv64", features=None, config=None):
        super().__init__(name, features=features, config=config)


class EtissRV64MinTarget(EtissTarget):
    """64-bit integer-only version of etiss target"""

    DEFAULTS = {
        **EtissTarget.DEFAULTS,
        "xlen": 64,
        "vlen": 0,  # vectorization=off
        "elen": 64,
        "fpu": None,
        "atomic": False,
        "compressed": False,
    }

    def __init__(self, name="etiss_rv64_min", features=None, config=None):
        super().__init__(name, features=features, config=config)


if __name__ == "__main__":
    cli(target=EtissTarget)
