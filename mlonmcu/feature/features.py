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
"""Definition of MLonMCU features and the feature registry."""

import re
from typing import Union
from pathlib import Path

import pandas as pd

from mlonmcu.utils import is_power_of_two, filter_none
from mlonmcu.config import cfg, one_of, optional, required, str2bool, str2list, str2dict
from mlonmcu.artifact import Artifact, ArtifactFormat
from .feature import (
    BackendFeature,
    FrameworkFeature,
    PlatformFeature,
    FrontendFeature,
    TargetFeature,
    SetupFeature,
    RunFeature,
    FeatureBase,
)

# from mlonmcu.flow import SUPPORTED_TVM_BACKENDS
SUPPORTED_TVM_BACKENDS = [
    "tvmaot",
    "tvmaotplus",
    "tvmrt",
    "tvmcg",
    "tvmllvm",
]  # Workaround for cirvular import until we have a backend registry


REGISTERED_FEATURES = {}
FEATURE_DEPS = {}


def register_feature(name, depends=None):
    """Decorator for adding a feature to the global registry."""
    if depends is None:
        depends = []

    def real_decorator(obj):
        REGISTERED_FEATURES[name] = obj
        FEATURE_DEPS[name] = depends

    return real_decorator


def get_available_feature_names(feature_type=None):
    """Utility for getting feature names."""
    ret = []
    if feature_type is None:
        return REGISTERED_FEATURES.keys()

    for name, feature in REGISTERED_FEATURES.items():
        if feature_type in list(feature.types()):
            ret.append(name)
    return ret


def get_available_features(feature_type=None, feature_name=None, deps=False):
    """Utility for looking up features."""
    names = get_available_feature_names(feature_type=feature_type)
    names = [name for name in names if feature_name is None or name == feature_name]
    ret = {}
    if deps:
        for name in names:
            names = list(set(names + FEATURE_DEPS[name]))
    for name in names:
        ret[name] = REGISTERED_FEATURES[name]
    return ret


def get_matching_features(features, feature_type):
    return [feature for feature in features if feature_type in feature.types()]


@register_feature("ccache")
class Ccache(PlatformFeature):
    """Cache MLIF C/C++ compilations within a session, workspace, or globally."""

    mode = cfg("session", cast=one_of(("global", "workspace", "session")))
    max_size = cfg(None)
    max_files = cfg(None, cast=int)
    compression = cfg(None, cast=str2bool)
    compiler_check = cfg(None)
    exe = cfg("ccache", cast=str)

    def __init__(self, features=None, config=None):
        super().__init__("ccache", features=features, config=config)

    def get_platform_config(self, platform):
        assert platform in ("mlif", "mlif_litex"), f"Unsupported feature '{self.name}' for platform '{platform}'"
        return {
            f"{platform}.ccache": self.enabled,
            **{
                f"{platform}.ccache_{key}": getattr(self, key)
                for key in ("mode", "max_size", "max_files", "compression", "compiler_check", "exe")
                if getattr(self, key) is not None
            },
        }


# @register_feature("debug_arena", depends=["debug"])
@register_feature("debug_arena")
class DebugArena(BackendFeature):
    """Enable verbose printing of arena usage for debugging."""

    def __init__(self, features=None, config=None):
        super().__init__("debug_arena", features=features, config=config)

    def get_backend_config(self, backend):
        assert backend in [
            "tvmaot",
            "tvmaotplus",
            "tvmrt",
            "tvmllvm",
            "tflmi",
        ], f"Unsupported feature '{self.name}' for backend '{backend}'"
        return {f"{backend}.debug_arena": self.enabled}


# @register_feature("validate", depends=["debug"])
@register_feature("validate")
class Validate(FrontendFeature, PlatformFeature):
    """Enable validaton of inout and output tensors."""

    allow_missing = cfg(True, cast=str2bool)
    fail_on_error = cfg(None)

    def __init__(self, features=None, config=None):
        super().__init__("validate", features=features, config=config)

    def get_frontend_config(self, frontend):
        if not self.allow_missing:
            raise NotImplementedError
        return {f"{frontend}.use_inout_data": True}

    def get_platform_config(self, platform):
        assert platform in ["mlif", "mlif_litex"], f"Unsupported feature '{self.name}' for platform '{platform}'"
        return filter_none(
            {
                f"{platform}.ignore_data": False,
                f"{platform}.fail_on_error": self.fail_on_error,
            }
        )


@register_feature("muriscvnn")
class Muriscvnn(SetupFeature, FrameworkFeature, PlatformFeature):
    """muRISCV-V NN wrappers for TFLite Micro"""

    DEFAULTS = {"use_vext": "AUTO", "use_portable": "AUTO", "use_pext": "AUTO", "use_corev": False}
    muriscvnn_dir = required("muriscvnn.src_dir", cast=str)

    def __init__(self, features=None, config=None):
        super().__init__("muriscvnn", features=features, config=config)

    @property
    def use_vext(self):
        value = self.config["use_vext"]
        if value == "AUTO" or value is None:
            return value
        value = str2bool(value)
        return "ON" if value else "OFF"

    @property
    def use_portable(self):
        value = self.config["use_portable"]
        if value == "AUTO" or value is None:
            return value
        value = str2bool(value)
        return "ON" if value else "OFF"

    @property
    def use_pext(self):
        value = self.config["use_pext"]
        if value == "AUTO" or value is None:
            return value
        value = str2bool(value)
        return "ON" if value else "OFF"

    @property
    def use_corev(self):
        value = self.config["use_corev"]
        value = str2bool(value)
        return "ON" if value else "OFF"

    def add_framework_config(self, framework, config):
        assert framework == "tflm", f"Unsupported feature '{self.name}' for framework '{framework}'"
        if f"{framework}.optimized_kernel" in config and config[f"{framework}.optimized_kernel"] not in [
            None,
            "cmsis_nn",
        ]:
            RuntimeError(f"There is already a optimized_kernel selected for framework '{framework}'")
        else:
            config[f"{framework}.optimized_kernel"] = "cmsis_nn"

    def get_platform_defs(self, platform):
        assert platform in ["mlif", "mlif_litex"], f"Unsupported feature '{self.name}' for platform '{platform}'"
        return {
            "MURISCVNN": self.enabled,
            "MURISCVNN_DIR": self.muriscvnn_dir,
            "MURISCVNN_PORTABLE": self.use_portable,
            "MURISCVNN_VEXT": self.use_vext,
            "MURISCVNN_PEXT": self.use_pext,
            "MURISCVNN_COREV": self.use_corev,
        }

    def get_required_cache_flags(self):
        ret = {}

        ret["tflmc.exe"] = ["muriscvnn"]
        return ret


@register_feature("cmsisnn")
class Cmsisnn(SetupFeature, FrameworkFeature, PlatformFeature):
    """CMSIS-NN kernels for TFLite Micro"""

    cmsisnn_dir = required("cmsisnn.dir", cast=str)
    cmsis_dir = required("cmsis.dir", cast=str)

    def __init__(self, features=None, config=None):
        super().__init__("cmsisnn", features=features, config=config)

    def add_framework_config(self, framework, config):
        assert framework == "tflm", f"Unsupported feature '{self.name}' for framework '{framework}'"
        if f"{framework}.optimized_kernel" in config and config[f"{framework}.optimized_kernel"] not in [
            None,
            "cmsis_nn",
        ]:
            RuntimeError(f"There is already a optimized_kernel selected for framework '{framework}'")
        else:
            config[f"{framework}.optimized_kernel"] = "cmsis_nn"

    def get_platform_defs(self, platform):
        assert platform in ["mlif", "mlif_litex"], f"Unsupported feature '{self.name}' for platform '{platform}'"
        return {
            "CMSISNN": self.enabled,
            "CMSIS_DIR": self.cmsis_dir,
            "CMSISNN_DIR": self.cmsisnn_dir,
        }

    def get_required_cache_flags(self):
        ret = {}
        ret["tflmc.exe"] = ["cmsisnn"]
        return ret


@register_feature("cmsisnnbyoc")
class CmsisnnByoc(SetupFeature, BackendFeature, PlatformFeature):
    """CMSIS-NN kernels for TVM using BYOC wrappers."""

    mcpu = cfg(None)
    mattr = cfg(None)
    debug_last_error = cfg(False, cast=str2bool)
    cmsisnn_dir = required("cmsisnn.dir", cast=str)
    cmsis_dir = required("cmsis.dir", cast=str)

    def __init__(self, features=None, config=None):
        super().__init__("cmsisnnbyoc", features=features, config=config)

    def add_backend_config(self, backend, config):
        assert backend in SUPPORTED_TVM_BACKENDS, f"Unsupported feature '{self.name}' for backend '{backend}'"
        extras = config.get(f"{backend}.extra_targets", [])
        if extras is None:
            extras = []
        if "cmsis-nn" not in extras:
            if isinstance(extras, str):
                extras = str2list(extras)
            extras.append("cmsis-nn")
        config[f"{backend}.extra_targets"] = extras
        # Ideally cmsisnnbyoc would have a mvei/dsp feature which could be used to set this automatically
        extra_target_details = config.get(f"{backend}.extra_target_details", {})
        if extra_target_details is None:
            extra_target_details = {}
        cmsisnn_target_details = extra_target_details.get("cmsis-nn", {})
        if self.mcpu:
            cmsisnn_target_details["mcpu"] = self.mcpu
        if self.mattr:
            cmsisnn_target_details["mattr"] = self.mattr
        if self.debug_last_error is not None:
            # TVM_ATTR_FIELD does not differentiate between bool and int...
            cmsisnn_target_details["debug_last_error"] = int(self.debug_last_error)
        extra_target_details["cmsis-nn"] = cmsisnn_target_details

        config[f"{backend}.extra_target_details"] = extra_target_details

    def get_platform_defs(self, platform):
        assert platform in ["mlif", "mlif_litex"], f"Unsupported feature '{self.name}' for platform '{platform}'"
        return {
            "CMSISNN": self.enabled,
            "CMSIS_DIR": self.cmsis_dir,
            "CMSISNN_DIR": self.cmsisnn_dir,
        }

    def get_required_cache_flags(self):
        ret = {}
        ret["tvm.build_dir"] = ["cmsisnn"]
        return ret


@register_feature("muriscvnnbyoc")
class MuriscvnnByoc(SetupFeature, BackendFeature, PlatformFeature):
    """MuRiscvNN kernels for TVM using BYOC wrappers."""

    DEFAULTS = {"use_vext": "AUTO", "use_portable": "AUTO", "use_pext": "AUTO"}
    mcpu = cfg(None)
    mattr = cfg(None)
    debug_last_error = cfg(False, cast=str2bool)
    muriscvnn_dir = required("muriscvnn.src_dir", cast=str)

    def __init__(self, features=None, config=None):
        super().__init__("muriscvnnbyoc", features=features, config=config)

    @property
    def use_vext(self):
        value = self.config["use_vext"]
        if value == "AUTO" or value is None:
            return value
        value = str2bool(value)
        return "ON" if value else "OFF"

    @property
    def use_portable(self):
        value = self.config["use_portable"]
        if value == "AUTO" or value is None:
            return value
        value = str2bool(value)
        return "ON" if value else "OFF"

    @property
    def use_pext(self):
        value = self.config["use_pext"]
        if value == "AUTO" or value is None:
            return value
        value = str2bool(value)
        return "ON" if value else "OFF"

    def add_backend_config(self, backend, config):
        assert backend in SUPPORTED_TVM_BACKENDS, f"Unsupported feature '{self.name}' for backend '{backend}'"
        extras = config.get(f"{backend}.extra_targets", [])
        if extras is None:
            extras = []
        if "cmsis-nn" not in extras:
            if isinstance(extras, str):
                extras = str2list(extras)
            extras.append("cmsis-nn")
        config[f"{backend}.extra_targets"] = extras
        # Ideally cmsisnnbyoc would have a mvei/dsp feature which could be used to set this automatically
        extra_target_details = config.get(f"{backend}.extra_target_details", {})
        if extra_target_details is None:
            extra_target_details = {}
        cmsisnn_target_details = extra_target_details.get("cmsis-nn", {})
        if self.mcpu:
            cmsisnn_target_details["mcpu"] = self.mcpu
        if self.mattr:
            cmsisnn_target_details["mattr"] = self.mattr
        if self.debug_last_error is not None:
            # TVM_ATTR_FIELD does not differentiate between bool and int...
            cmsisnn_target_details["debug_last_error"] = int(self.debug_last_error)
        extra_target_details["cmsis-nn"] = cmsisnn_target_details

        config[f"{backend}.extra_target_details"] = extra_target_details

    def get_platform_defs(self, platform):
        assert platform in ["mlif", "mlif_litex"], f"Unsupported feature '{self.name}' for platform '{platform}'"
        return {
            "MURISCVNN": self.enabled,
            "MURISCVNN_DIR": self.muriscvnn_dir,
            "MURISCVNN_PORTABLE": self.use_portable,
            "MURISCVNN_VEXT": self.use_vext,
            "MURISCVNN_PEXT": self.use_pext,
        }

    def get_required_cache_flags(self):
        ret = {}
        ret["tvm.build_dir"] = ["cmsisnn"]
        return ret


VEXT_MIN_ALLOWED_VLEN = 64


# @before_feature("muriscvnn")  # TODO: implement something like this
@register_feature("vext")
class Vext(SetupFeature, TargetFeature, PlatformFeature):
    """Enable vector extension for supported RISC-V targets"""

    vlen = cfg(None, cast=int)
    elen = cfg(None, cast=int)
    spec = cfg(None)
    embedded = cfg(None)

    def __init__(self, features=None, config=None):
        super().__init__("vext", features=features, config=config)

    def get_target_config(self, target):
        # TODO: enforce llvm toolchain using add_compile_config and CompileFeature?
        if self.vlen is not None:
            assert is_power_of_two(self.vlen)
            assert self.vlen >= VEXT_MIN_ALLOWED_VLEN
        return filter_none(
            {
                f"{target}.enable_vext": True,
                f"{target}.vlen": self.vlen,
                f"{target}.elen": self.elen,
                f"{target}.vext_spec": self.spec,
                f"{target}.embedded_vext": self.embedded,
            }
        )

    # It would be great if we could enforce an llvm toolchain here
    # def add_compile_config(self, config):
    #     # TODO: enforce llvm toolchain using add_compile_config and CompileFeature?
    #     if "mlif.toolchain" in config:
    #         assert "mlif.toolchain" == "llvm", "Vext requires LLVM target sw"
    #     else:
    #         config["mlif.toolchain"] = "llvm"

    def get_platform_defs(self, platform):
        assert platform in ["mlif", "mlif_litex"], f"Unsupported feature '{self.name}' for platform '{platform}'"
        return {
            "RISCV_VEXT": self.enabled,
            "RISCV_VLEN": self.vlen,
        }

    def get_required_cache_flags(self):
        return {
            "muriscvnn.lib": ["vext"],
            "tflmc.exe": ["vext"],
            # "riscv_gcc.install_dir": ["vext"],
            # "riscv_gcc.name": ["vext"],
        }


@register_feature("pext")
class Pext(SetupFeature, TargetFeature, PlatformFeature):
    """Enable packed SIMD extension for supported RISC-V targets"""

    spec = cfg(None)

    def __init__(self, features=None, config=None):
        super().__init__("pext", features=features, config=config)

    def get_target_config(self, target):
        return filter_none(
            {
                f"{target}.enable_pext": True,  # Handle via arch characters in the future
                f"{target}.pext_spec": self.spec,
            }
        )

    def get_platform_defs(self, platform):
        assert platform in ["mlif", "mlif_litex"], f"Unsupported feature '{self.name}' for platform '{platform}'"
        return {"RISCV_PEXT": self.enabled}

    def get_required_cache_flags(self):
        # These will be merged automatically with existing ones
        return {
            "muriscvnn.lib": ["pext"],
            "tflmc.exe": ["pext"],
            "riscv_gcc.install_dir": ["pext"],
            "riscv_gcc32.install_dir": ["pext"],
            "riscv_gcc64.install_dir": ["pext"],
            "riscv_gcc.name": ["pext"],
            "riscv_gcc32.name": ["pext"],
            "riscv_gcc64.name": ["pext"],
        }


@register_feature("bext")
class Bext(SetupFeature, TargetFeature, PlatformFeature):
    """Enable bitmanipulation extension for supported RISC-V targets"""

    spec = cfg(None)
    zba = cfg(True, cast=str2bool)
    zbb = cfg(True, cast=str2bool)
    zbc = cfg(True, cast=str2bool)
    zbs = cfg(True, cast=str2bool)

    def __init__(self, features=None, config=None):
        super().__init__("bext", features=features, config=config)

    def get_target_config(self, target):
        return filter_none(
            {
                f"{target}.enable_bext": True,  # Handle via arch characters in the future
                f"{target}.bext_spec": self.spec,
                f"{target}.bext_zba": self.zba,
                f"{target}.bext_zbb": self.zbb,
                f"{target}.bext_zbc": self.zbc,
                f"{target}.bext_zbs": self.zbs,
            }
        )

    def get_platform_defs(self, platform):
        assert platform in ["mlif", "mlif_litex"], f"Unsupported feature '{self.name}' for platform '{platform}'"
        return {"RISCV_PEXT": self.enabled}

    def get_required_cache_flags(self):
        # These will be merged automatically with existing ones
        return {
            # "riscv_gcc.install_dir": ["bext"],
            # "riscv_gcc.name": ["bext"],
            "riscv_gcc.install_dir": [],
            "riscv_gcc.name": [],
        }


@register_feature("debug")
class Debug(SetupFeature, PlatformFeature):
    """Enable debugging ability of target software."""

    def __init__(self, features=None, config=None):
        super().__init__("debug", features=features, config=config)

    def get_required_cache_flags(self):
        return {} if self.enabled else {}  # TODO: remove?

    def get_platform_config(self, platform):
        return {f"{platform}.debug": self.enabled}


@register_feature("gdbserver")
class GdbServer(TargetFeature):
    """Start debugging session for target software using gdbserver."""

    attach = cfg(None, cast=lambda value: str2bool(value, allow_none=True))
    port = cfg(None, cast=int)

    def __init__(self, features=None, config=None):
        super().__init__("gdbserver", features=features, config=config)

    def get_target_config(self, target):
        assert target in ["host_x86", "etiss_pulpino", "etiss", "etiss_rv32", "etiss_rv64", "ovpsim", "corev_ovpsim"]
        return filter_none(
            {
                f"{target}.gdbserver_enable": self.enabled,
                f"{target}.gdbserver_attach": self.attach,
                f"{target}.gdbserver_port": self.port,
            }
        )


@register_feature("etissdbg")
class ETISSDebug(SetupFeature, TargetFeature):
    """Debug ETISS internals."""

    def __init__(self, features=None, config=None):
        super().__init__("etissdbg", features=features, config=config)

    def get_required_cache_flags(self):
        return {"etiss.install_dir": ["dbg"], "etiss.script": ["dbg"]} if self.enabled else {}

    def get_target_config(self, target):
        assert target in ["etiss_pulpino", "etiss", "etiss_rv32", "etiss_rv64"]
        return {f"{target}.debug_etiss": self.enabled}


@register_feature("trace")
class Trace(TargetFeature):
    """Enable tracing of all memory accesses in ETISS."""

    to_file = cfg(True, cast=lambda value: str2bool(value, allow_none=True))

    def __init__(self, features=None, config=None):
        super().__init__("trace", features=features, config=config)

    # TODO: add callback to save artifact?
    # def add_target_config(self, target, config, directory=None):
    def add_target_config(self, target, config):
        assert target in ["etiss_pulpino", "etiss", "etiss_rv32", "etiss_rv64", "etiss_perf", "ovpsim"]
        if target in ["etiss_pulpino", "etiss", "etiss_rv32", "etiss_rv64", "etiss_perf"]:
            config.update({f"{target}.trace_memory": self.enabled})
        elif target == "ovpsim":
            extra_args_new = config.get("extra_args", [])
            extra_args_new.append("--trace --tracemem SAX")
            if self.to_file:
                # assert directory is not None
                directory = Path(".")  # Need to use relative path because target.dir not available here
                trace_file = directory / "trace.txt"
                extra_args_new.append("--tracefile")
                extra_args_new.append(trace_file)
            config.update({f"{target}.extra_args": extra_args_new})

    def get_target_callbacks(self, target):
        assert target in [
            "etiss_pulpino",
            "etiss",
            "etiss_rv32",
            "etiss_rv64",
            "etiss_perf",
            "ovpsim",
            "corev_ovpsim",
        ], f"Unsupported feature '{self.name}' for target '{target}'"
        if self.enabled:
            if self.to_file:

                def mem_trace_callback(stdout, metrics, artifacts, directory=None):
                    """Callback which parses collects the generated artifacts."""
                    file_name = "trace.txt"
                    if target in ["etiss_pulpino", "etiss", "etiss_rv32", "etiss_rv64", "etiss_perf"]:
                        file_name = "dBusAccess.csv"
                    assert directory is not None
                    file_path = Path(directory) / file_name
                    assert file_path.is_file()
                    with open(file_path, "r") as f:
                        content = f.read()
                    mem_artifact = Artifact(
                        f"{target}_mem.log",
                        content=content,
                        fmt=ArtifactFormat.TEXT,
                        flags=(self.name, target),
                    )
                    artifacts.append(mem_artifact)
                    return stdout

                return None, mem_trace_callback
        return None, None


@register_feature("unpacked_api")
class UnpackedApi(BackendFeature):  # TODO: should this be a feature or config only?
    """Use unpacked interface api for TVMAOT backend to reduce stack usage."""

    def __init__(self, features=None, config=None):
        super().__init__("unpacked_api", features=features, config=config)

    def get_backend_config(self, backend):
        assert backend in ["tvmaot"], f"Unsupported feature '{self.name}' for backend '{backend}'"
        return {f"{backend}.unpacked_api": self.enabled}


@register_feature("packed")
class Packed(FrameworkFeature, FrontendFeature, BackendFeature, SetupFeature):
    """Sub-8-bit and sparsity feature for TFLite Micro kernels."""

    def __init__(self, features=None, config=None):
        super().__init__("packed", features=features, config=config)

    def get_framework_config(self, framework):
        raise NotImplementedError

    def get_frontend_config(self, frontend):
        assert frontend in ["tflm"], f"Unsupported feature '{self.name} for frontend '{frontend}''"
        return {f"{frontend}.use_packed_weights": self.enabled}

    def get_backend_config(self, backend):
        raise NotImplementedError

    def get_required_cache_flags(self):
        return {"tflmc.exe": ["packed"]}


@register_feature("packing")
class Packing(FrontendFeature):
    """Sub-8-bit and sparse weight packing for TFLite Frontend."""

    def __init__(self, features=None, config=None):
        super().__init__("packing", features=features, config=config)

    def get_frontend_config(self, frontend):
        assert frontend in ["tflm"], f"Unsupported feature '{self.name} for frontend '{frontend}''"
        raise NotImplementedError
        return {f"{frontend}.pack_weights": self.enabled}


@register_feature("usmp")
class Usmp(BackendFeature):
    """Unified Static Memory Planning algorithm integrated in TVM"""

    algorithm = cfg("greedy_by_conflicts", cast=str)
    use_workspace_io = cfg(False, cast=str2bool)

    def __init__(self, features=None, config=None):
        super().__init__("usmp", features=features, config=config)

    def add_backend_config(self, backend, config):
        assert backend in ["tvmaot"], f"Unsupported feature '{self.name}' for backend '{backend}'"
        if f"{backend}.extra_pass_config" in config:
            tmp = config[f"{backend}.extra_pass_config"]
        elif "extra_pass_config" in config:
            tmp = config["extra_pass_config"]
        else:
            tmp = {}
        if isinstance(tmp, str):
            import ast

            tmp = ast.literal_eval(tmp)
        assert isinstance(tmp, dict)
        tmp["tir.usmp.enable"] = self.enabled
        tmp["tir.usmp.use_workspace_io"] = self.use_workspace_io
        if self.algorithm in ["greedy_by_size", "greedy_by_conflicts", "hill_climb"]:
            tmp["tir.usmp.algorithm"] = self.algorithm
        else:
            tmp["tir.usmp.custom_algorithm"] = self.algorithm
        config.update(
            {f"{backend}.extra_pass_config": tmp, f"{backend}.arena_size": 0}
        )  # In recent TVM versions USMP will have it's own arena.

    # -> enable this via backend


@register_feature("fuse_ops")
class FuseOps(BackendFeature):
    """Exposes relay.FuseOps.max_depth settings for TVM backends."""

    max_depth = cfg(100, cast=int)

    def __init__(self, features=None, config=None):
        super().__init__("fuse_ops", features=features, config=config)

    def add_backend_config(self, backend, config):
        # assert backend in ["tvmaot"], f"Unsupported feature '{self.name}' for backend '{backend}'"
        # TODO: tvm only
        if f"{backend}.extra_pass_config" in config:
            tmp = config[f"{backend}.extra_pass_config"]
        elif "extra_pass_config" in config:
            tmp = config["extra_pass_config"]
        else:
            tmp = {}
        if isinstance(tmp, str):
            import ast

            tmp = ast.literal_eval(tmp)
        assert isinstance(tmp, dict)
        tmp["relay.FuseOps.max_depth"] = self.max_depth
        config.update({f"{backend}.extra_pass_config": tmp})


@register_feature("moiopt")
class MOIOPT(BackendFeature):
    """Memory-Optimizing, Inter-Operator Tiling - currently only supported with custom TVM"""

    noftp = cfg(False, cast=str2bool)
    onlyftp = cfg(False, cast=str2bool)
    norecurse = cfg(False, cast=str2bool)
    maxpartitions = cfg(0, cast=int)

    def __init__(self, features=None, config=None):
        super().__init__("moiopt", features=features, config=config)

    def add_backend_config(self, backend, config):
        assert backend in ["tvmaot", "tvmrt"], f"Unsupported feature '{self.name}' for backend '{backend}'"
        if f"{backend}.extra_pass_config" in config:
            tmp = config[f"{backend}.extra_pass_config"]
        elif "extra_pass_config" in config:
            tmp = config["extra_pass_config"]
        else:
            tmp = {}
        tmp["relay.moiopt.enable"] = self.enabled
        tmp["relay.moiopt.noftp"] = self.noftp
        tmp["relay.moiopt.onlyftp"] = self.onlyftp
        tmp["relay.moiopt.norecurse"] = self.norecurse
        tmp["relay.moiopt.maxpartitions"] = self.maxpartitions
        config.update({f"{backend}.extra_pass_config": tmp})

    # -> enable this via backend


@register_feature("visualize")
class Visualize(FrontendFeature):
    """Visualize TFLite models."""

    tflite_visualize_exe = required("tflite_visualize.exe")

    def __init__(self, features=None, config=None):
        super().__init__("visualize", features=features, config=config)

    def get_frontend_config(self, frontend):
        assert frontend in ["tflite"], f"Unsupported feature '{self.name}' for frontend '{frontend}'"
        return filter_none(
            {
                f"{frontend}.visualize_enable": self.enabled,
                f"{frontend}.visualize_script": self.tflite_visualize_exe,
            }
        )

    def update_formats(self, frontend, input_formats, output_formats):
        assert frontend in ["tflite"], f"Unsupported feature '{self.name}' for frontend '{frontend}'"
        if self.enabled:
            output_formats.append(ArtifactFormat.TEXT)


@register_feature("relayviz")
class Relayviz(FrontendFeature):
    """Visualize TVM relay models."""

    plotter = cfg("term")

    def __init__(self, features=None, config=None):
        super().__init__("relayviz", features=features, config=config)

    def get_frontend_config(self, frontend):
        assert frontend in ["relay"], f"Unsupported feature '{self.name}' for frontend '{frontend}'"
        return filter_none(
            {
                f"{frontend}.visualize_graph": self.enabled,
                f"{frontend}.relayviz_plotter": self.plotter,
            }
        )

    def update_formats(self, frontend, input_formats, output_formats):
        assert frontend in ["relay"], f"Unsupported feature '{self.name}' for frontend '{frontend}'"
        if self.enabled:
            output_formats.append(ArtifactFormat.TEXT)


@register_feature("autotuned")
class Autotuned(BackendFeature):
    """Use existing TVM autotuning logs in backend."""

    # TODO: FronendFeature to collect tuning logs or will we store them somewhere else?

    DEFAULTS = {"mode": "autotvm"}  # validated below
    results_file = cfg(None)

    def __init__(self, features=None, config=None):
        super().__init__("autotuned", features=features, config=config)

    @property
    def mode(self):
        value = self.config["mode"]
        assert value in ["autotvm", "autoscheduler", "metascheduler"]
        return value

    def get_backend_config(self, backend):
        assert backend in SUPPORTED_TVM_BACKENDS
        # TODO: error handling her eor on backend?
        return filter_none(
            {
                f"{backend}.use_tuning_results": self.enabled,
                f"{backend}.autotuned_results_file": self.results_file,
                f"{backend}.autotuned_mode": self.mode,
            }
        )


@register_feature("autotune")
class Autotune(RunFeature):
    """Generic autotuning feature for enabling the TUNE stage only."""

    def __init__(self, features=None, config=None):
        super().__init__("autotune", features=features, config=config)

    def get_run_config(self):
        return {"run.tune_enabled": self.enabled}


# not registered!
class TVMTuneBase(PlatformFeature):
    results_file = cfg(None)
    append = cfg(None)
    trials = cfg(None)
    trials_single = cfg(None)
    early_stopping = cfg(None)
    num_workers = cfg(None)
    max_parallel = cfg(None)
    use_rpc = cfg(None)
    timeout = cfg(None)
    visualize = cfg(None)
    visualize_file = cfg(None)
    visualize_live = cfg(None)
    tasks = cfg(None)

    def get_platform_config(self, platform):
        assert platform in ["tvm", "microtvm"]
        # TODO: figure out a default path automatically
        return filter_none(
            {
                f"{platform}.autotuning_results_file": self.results_file,
                f"{platform}.autotuning_append": self.append,
                f"{platform}.autotuning_trials": self.trials,
                f"{platform}.autotuning_trials_single": self.trials_single,
                f"{platform}.autotuning_early_stopping": self.early_stopping,
                f"{platform}.autotuning_num_workers": self.num_workers,
                f"{platform}.autotuning_max_parallel": self.max_parallel,
                f"{platform}.autotuning_timeout": self.timeout,
                f"{platform}.autotuning_visualize": self.visualize,
                f"{platform}.autotuning_visualize_file": self.visualize_file,
                f"{platform}.autotuning_visualize_live": self.visualize_live,
                f"{platform}.autotuning_tasks": self.tasks,
            }
        )


@register_feature("autotvm", depends=["autotune"])
class AutoTVM(TVMTuneBase):
    """Use the TVM autotuner inside the backend to generate tuning logs."""

    # TODO: graphtuner
    # TODO: tuner base feature class

    tuner = cfg(None)

    def __init__(self, features=None, config=None):
        super().__init__("autotvm", features=features, config=config)

    def get_platform_config(self, platform):
        ret = super().get_platform_config(platform)
        new = filter_none(
            {
                f"{platform}.autotvm_enable": self.enabled,
                f"{platform}.autotvm_tuner": self.tuner,
            }
        )
        ret.update(new)
        return ret


@register_feature("autoscheduler", depends=["autotune"])
class AutoScheduler(TVMTuneBase):
    """TVM AutoScheduler Tuning Feature."""

    # TODO: metascheduler
    # TODO: graphtuner
    # TODO: tuner base feature class

    include_simple_tasks = cfg(None)
    log_estimated_latency = cfg(None)

    def __init__(self, features=None, config=None):
        super().__init__("autoschedule", features=features, config=config)

    def get_platform_config(self, platform):
        ret = super().get_platform_config(platform)
        new = filter_none(
            {
                f"{platform}.autoscheduler_enable": self.enabled,
                f"{platform}.autoscheduler_include_simple_tasks": self.include_simple_tasks,
                f"{platform}.autoscheduler_log_estimated_latency": self.log_estimated_latency,
            }
        )
        ret.update(new)
        return ret


@register_feature("metascheduler", depends=["autotune"])
class MetaScheduler(TVMTuneBase):
    """TVM MetaScheduler Tuning Feature."""

    DEFAULTS = {
        **TVMTuneBase.DEFAULTS,
    }

    def __init__(self, features=None, config=None):
        super().__init__("metascheduler", features=features, config=config)

    def get_platform_config(self, platform):
        ret = super().get_platform_config(platform)
        new = filter_none(
            {
                f"{platform}.metascheduler_enable": self.enabled,
            }
        )
        ret.update(new)
        return ret


@register_feature("disable_legalize")
class DisableLegalize(BackendFeature, SetupFeature):
    """Enable transformation to reduces sizes of intermediate buffers by skipping legalization passes."""

    tvm_extensions_wrapper = required("tvm_extensions.wrapper")

    def __init__(self, features=None, config=None):
        super().__init__("disable_legalize", features=features, config=config)

    def add_backend_config(self, backend, config):
        assert backend in SUPPORTED_TVM_BACKENDS, f"Unsupported feature '{self.name}' for backend '{backend}'"
        if f"{backend}.tvmc_extra_args" in config:
            config[f"{backend}.tvmc_extra_args"].append("--disable-legalize")
        else:
            config[f"{backend}.tvmc_extra_args"] = ["--disable-legalize"]
        if f"{backend}.tvmc_custom_script" in config:
            assert config[f"{backend}.tvmc_custom_script"] is None or str(
                config[f"{backend}.tvmc_custom_script"]
            ) == str(
                self.tvm_extensions_wrapper
            ), f"{backend}.tvmc_custom_script is already set. Can't enable feature: {self.name}"
        config[f"{backend}.tvmc_custom_script"] = self.tvm_extensions_wrapper

    def get_required_cache_flags(self):
        ret = {}

        ret["tvm.pythonpath"] = ["patch"]
        return ret


@register_feature("uma_backends")
class UMABackends(BackendFeature):
    """Add directories that contain UMA backends."""

    uma_dir = cfg("")
    uma_target = cfg("")

    def __init__(self, features=None, config=None):
        super().__init__("uma_backends", features=features, config=config)

    def add_backend_config(self, backend, config):
        assert backend in SUPPORTED_TVM_BACKENDS, f"Unsupported feature '{self.name}' for backend '{backend}'"
        tvmcArgs = ["--experimental-tvmc-extension", self.uma_dir]
        if f"{backend}.tvmc_extra_args" in config:
            config[f"{backend}.tvmc_extra_args"].extend(tvmcArgs)
        else:
            config[f"{backend}.tvmc_extra_args"] = tvmcArgs
        extras = config.get(f"{backend}.extra_target", [])
        if self.uma_target not in extras:
            if isinstance(extras, str):
                extras = [extras]
            extras.append(self.uma_target)
        config[f"{backend}.extra_target"] = extras


@register_feature("demo")
class Demo(PlatformFeature):
    """Run demo application instead of benchmarking code."""

    board = cfg(None)
    print_stats = cfg(False)
    print_interval_ms = cfg(5000, cast=int)

    def __init__(self, features=None, config=None):
        super().__init__("demo", features=features, config=config)

    def get_platform_defs(self, platform):
        assert platform in ["espidf"], f"Unsupported feature '{self.name}' for platform '{platform}'"
        # TODO: espidf.demo_mode, disable wdt, runtime stats,
        return {}

    def get_platform_config(self, platform):
        assert platform in ["espidf"], f"Unsupported feature '{self.name}' for platform '{platform}'"
        # TODO: espidf.demo_mode, disable wdt, runtime stats,
        return {}


@register_feature("cachesim")
class CacheSim(TargetFeature):
    """Collect information on cache misses etc. with spike target"""

    ic_enable = cfg(False, cast=str2bool)
    ic_config = cfg("64:8:32")
    dc_enable = cfg(False, cast=str2bool)
    dc_config = cfg("64:8:32")
    l2_enable = cfg(False, cast=str2bool)
    l2_config = cfg("262144:8:32")
    log_misses = cfg(False, cast=str2bool)
    detailed = cfg(False, cast=str2bool)

    def __init__(self, features=None, config=None):
        super().__init__("cachesim", features=features, config=config)

    # def add_target_config(self, target, config, directory=None):
    def add_target_config(self, target, config):
        assert target in [
            "spike",
            "spike_rv32",
            "spike_rv64",
            "spike_bm",
            "spike_pk",
            "spike_rv32_min",
        ], f"Unsupported feature '{self.name}' for target '{target}'"
        if self.enabled:
            spike_args = config.get(f"{target}.extra_args", [])
            if self.ic_enable:
                assert self.ic_config is not None and len(self.ic_config) > 0
                spike_args.append(f"--ic={self.ic_config}")
            if self.dc_enable:
                assert self.dc_config is not None and len(self.dc_config) > 0
                spike_args.append(f"--dc={self.dc_config}")
            if self.l2_enable:
                assert self.l2_config is not None and len(self.l2_config) > 0
                spike_args.append(f"--l2={self.l2_config}")
            if self.log_misses:
                spike_args.append("--log-cache-miss")
            config.update({f"{target}.extra_args": spike_args})

    def get_target_callbacks(self, target):
        assert target in [
            "spike",
            "spike_rv32",
            "spike_rv64",
            "spike_bm",
            "spike_pk",
            "spike_rv32_min",
        ], f"Unsupported feature '{self.name}' for target '{target}'"
        if self.enabled:

            def cachesim_callback(stdout, metrics, artifacts, directory=None):
                """Callback which parses the targets output and updates the generated metrics and artifacts."""
                expr = (
                    r"(D|I|L2)\$ ((?:Bytes (?:Read|Written))|(?:Read|Write) "
                    r"(?:Accesses|Misses)|(?:Writebacks)|(?:Miss Rate)):\s*(\d+\.?\d*%?)*"
                )
                matches = re.compile(expr).findall(stdout)
                prefixes = [
                    x for (x, y) in zip(["I", "D", "L2"], [self.ic_enable, self.dc_enable, self.l2_enable]) if y
                ]
                for groups in matches:
                    assert len(groups) == 3
                    prefix, label, value = groups
                    if not self.detailed:
                        if "Rate" not in label:
                            continue
                    value = int(value) if "%" not in value else float(value[:-1]) / 100
                    if prefix in prefixes:
                        for m in metrics:
                            m.add(f"{prefix}-Cache {label}", value)
                return stdout

            return None, cachesim_callback


@register_feature("log_instrs")
class LogInstructions(TargetFeature):
    """Enable logging of the executed instructions of a simulator-based target."""

    to_file = cfg(False, cast=lambda value: str2bool(value, allow_none=True))
    etiss_experimental_print_to_file = optional(
        "etiss.experimental_print_to_file", cast=lambda value: str2bool(value, allow_none=True)
    )

    def __init__(self, features=None, config=None):
        super().__init__("log_instrs", features=features, config=config)

    # def add_target_config(self, target, config, directory=None):
    def add_target_config(self, target, config):
        assert target in [
            "spike",
            "spike_rv32",
            "spike_rv64",
            "spike_bm",
            "spike_pk",
            "spike_rv32_min",
            "etiss_pulpino",
            "etiss",
            "etiss_rv32",
            "etiss_rv64",
            "etiss_perf",
            "ovpsim",
            "corev_ovpsim",
            "gvsoc_pulp",
            "vicuna2",
        ]
        if not self.enabled:
            return
        if target.startswith("spike"):
            extra_args_new = config.get(f"{target}.extra_args", [])
            if isinstance(extra_args_new, str):
                extra_args_new = [extra_args_new] if extra_args_new else []
            else:
                extra_args_new = list(extra_args_new)
            extra_args_new.append("-l")
            if self.to_file:
                # assert directory is not None
                directory = Path(".")  # Need to use relative path because target.dir not available here
                log_file = directory / "instrs.txt"
                extra_args_new.append(f"--log={log_file}")
            config.update({f"{target}.extra_args": extra_args_new})
        elif target in ["etiss_pulpino", "etiss", "etiss_rv32", "etiss_rv64", "etiss_perf"]:
            plugins_new = config.get("plugins", [])
            plugins_new.append("PrintInstruction")
            config.update({f"{target}.plugins": plugins_new})
            if self.etiss_experimental_print_to_file:
                extra_bool_config_new = config.get("extra_bool_config", {})
                if self.to_file:
                    extra_bool_config_new["plugin.printinstruction.print_to_file"] = True
                config.update({f"{target}.extra_bool_config": extra_bool_config_new})
        elif target in ["ovpsim", "corev_ovpsim"]:
            extra_args_new = config.get("extra_args", [])
            extra_args_new.append("--trace")
            if self.to_file:
                # assert directory is not None
                directory = Path(".")  # Need to use relative path because target.dir not available here
                log_file = directory / "instrs.txt"
                extra_args_new.append("--tracefile")
                extra_args_new.append(log_file)
            config.update({f"{target}.extra_args": extra_args_new})
        elif target == "gvsoc_pulp":
            extra_args_new = config.get("extra_args", [])
            if self.to_file:
                # assert directory is not None
                directory = Path(".")  # Need to use relative path because target.dir not available here
                log_file = directory / "instrs.txt"
                extra_args_new.append(f"--trace=insn:{log_file}")
            else:
                extra_args_new.append("--trace=insn")
            config.update({f"{target}.extra_args": extra_args_new})
        elif target == "vicuna2":
            config.update({f"{target}.log_instrs": True})

    def get_target_callbacks(self, target):
        assert target in [
            "spike",
            "spike_rv32",
            "spike_rv64",
            "spike_bm",
            "spike_pk",
            "spike_rv32_min",
            "etiss_pulpino",
            "etiss",
            "etiss_rv32",
            "etiss_rv64",
            "etiss_perf",
            "ovpsim",
            "corev_ovpsim",
            "gvsoc_pulp",
            "vicuna2",
        ], f"Unsupported feature '{self.name}' for target '{target}'"
        if self.enabled:
            if not target == "gvsoc_pulp":

                def log_instrs_callback(stdout, metrics, artifacts, directory=None):
                    """Callback which parses the targets output and updates the generated metrics and artifacts."""
                    new_lines = []
                    if self.to_file:
                        if target in ["etiss_pulpino", "etiss", "etiss_rv32", "etiss_rv64", "etiss_perf"]:
                            if self.etiss_experimental_print_to_file:
                                log_file = Path(directory) / "instr_trace.csv"
                                with open(log_file, "r") as f:
                                    content = f.read()
                            else:
                                # TODO: update stdout and remove log_instrs lines
                                instrs = []
                                for line in stdout.split("\n"):
                                    if target in ["etiss_pulpino", "etiss", "etiss_rv32", "etiss_rv64", "etiss_perf"]:
                                        expr = re.compile(r"0x[a-fA-F0-9]+: .* \[.*\]")
                                    match = expr.match(line)
                                    if match is not None:
                                        instrs.append(line)
                                    else:
                                        new_lines.append(line)
                                content = "\n".join(instrs)
                                stdout = "\n".join(new_lines)
                        elif target == "vicuna2":
                            log_file = Path(directory) / "log_instrs.csv"
                            with open(log_file, "r") as f:
                                content = f.read()
                        else:
                            assert target.startswith("spike") or target in ["ovpsim", "corev_ovpsim"]
                            log_file = Path(directory) / "instrs.txt"
                            with open(log_file, "r") as f:
                                content = f.read()
                        instrs_artifact = Artifact(
                            f"{target}_instrs.log",
                            content=content,
                            fmt=ArtifactFormat.TEXT,
                            flags=(self.name, target),
                        )
                        artifacts.append(instrs_artifact)
                    return stdout

                return None, log_instrs_callback
        return None, None


@register_feature("arm_mvei", depends=["arm_dsp"])
class ArmMvei(SetupFeature, TargetFeature, PlatformFeature):
    """Enable MVEI extension for supported ARM targets"""

    def __init__(self, features=None, config=None):
        super().__init__("arm_mvei", features=features, config=config)

    def get_target_config(self, target):
        assert target in ["corstone300"]
        return {
            f"{target}.enable_mvei": True,  # TODO: remove if not required (only enforce m33/m55)
        }

    def get_required_cache_flags(self):
        return {
            "cmsisnn.lib": ["mvei"],
            "tflmc.exe": ["mvei"],
        }

    def get_platform_defs(self, platform):
        return {"ARM_MVEI": self.enabled}


@register_feature("arm_dsp")
class ArmDsp(SetupFeature, TargetFeature, PlatformFeature):
    """Enable DSP extension for supported ARM targets"""

    def __init__(self, features=None, config=None):
        super().__init__("arm_dsp", features=features, config=config)

    def get_target_config(self, target):
        assert target in ["corstone300"]
        return {
            f"{target}.enable_dsp": True,  # TODO: remove if not required (only enforce m33/m55)
        }

    def get_required_cache_flags(self):
        # These will be merged automatically with existing ones
        return {
            "cmsisnn.lib": ["dsp"],
            "tflmc.exe": ["dsp"],
        }

    def get_platform_defs(self, platform):
        return {"ARM_DSP": self.enabled}


@register_feature("target_optimized")
class TargetOptimized(RunFeature):
    """Overwrite backend options according to chosen target."""

    layouts = cfg(True, cast=str2bool)
    schedules = cfg(True, cast=str2bool)

    def __init__(self, features=None, config=None):
        super().__init__("target_optimized", features=features, config=config)

    def get_run_config(self):
        if self.enabled:
            return {
                "run.target_optimized_layouts": self.layouts,
                "run.target_optimized_schedules": self.schedules,
            }
        else:
            return {}


# Needs: vext
# RISC-V only
# Warning: Auto-vectorization is turned on by default quite low optimization levels
# Therfore this feature is mainly for debugging the auto-vectorization procedure
@register_feature("auto_vectorize")
class AutoVectorize(PlatformFeature):
    """Enable auto_vectorization for supported MLIF platform targets."""

    DEFAULTS = {
        "verbose": False,
        "force_vector_width": None,  # llvm only
        "force_vector_interleave": None,  # llvm only
    }
    loop = cfg(True, cast=str2bool)
    slp = cfg(True, cast=str2bool)
    custom_unroll = cfg(False, cast=str2bool)

    def __init__(self, features=None, config=None):
        super().__init__("auto_vectorize", features=features, config=config)

    @property
    def verbose(self):
        value = self.config["verbose"]
        # return str2bool(value)
        if value is None or not value:
            return "OFF"
        assert isinstance(value, str)
        value = value.lower()
        assert value in ["loop", "slp", "none"]
        return value

    @property
    def force_vector_width(self):
        value = self.config["force_vector_width"]
        # bool not allowed!
        if value is None:
            return "OFF"
        if isinstance(value, str):
            value = int(value)
        assert isinstance(value, int)
        if value <= 1:
            return "OFF"
        return value

    @property
    def force_vector_interleave(self):
        value = self.config["force_vector_interleave"]
        # bool not allowed!
        if value is None:
            return "OFF"
        if isinstance(value, str):
            value = int(value)
        assert isinstance(value, int)
        if value <= 1:
            return "OFF"
        return value

    def get_platform_defs(self, platform):
        return {
            "RISCV_AUTO_VECTORIZE": self.enabled,
            "RISCV_AUTO_VECTORIZE_VERBOSE": self.verbose,
            "RISCV_AUTO_VECTORIZE_LOOP": self.loop and self.enabled,
            "RISCV_AUTO_VECTORIZE_SLP": self.slp and self.enabled,
            "RISCV_AUTO_VECTORIZE_FORCE_VECTOR_WIDTH": self.force_vector_width,
            "RISCV_AUTO_VECTORIZE_FORCE_VECTOR_INTERLEAVE": self.force_vector_interleave,
            "RISCV_AUTO_VECTORIZE_CUSTOM_UNROLL": self.custom_unroll,
        }


@register_feature("benchmark")
class Benchmark(PlatformFeature, TargetFeature):
    """Profile code using supported platforms."""

    # TODO: would make sense to move end_to_end here as well!

    DEFAULTS = {"aggregate": "avg"}  # validated below
    num_runs = cfg(1, cast=int)
    num_repeat = cfg(1, cast=int)
    total = cfg(False, cast=str2bool)

    def __init__(self, features=None, config=None):
        super().__init__("benchmark", features=features, config=config)

    @property
    def aggregate(self):
        value = self.config["aggregate"]
        assert value in ["avg", "all", "max", "min", "none"]
        return value

    def get_platform_config(self, platform):
        supported = ["mlif", "mlif_litex", "tvm", "microtvm"]  # TODO: support espidf
        assert platform in supported, f"Unsupported feature '{self.name}' for platform '{platform}'"

        if platform in ["tvm", "microtvm"]:
            return {
                f"{platform}.number": self.num_runs,
                f"{platform}.repeat": self.num_repeat,
                f"{platform}.aggregate": self.aggregate,
                f"{platform}.total_time": self.total,
            }
        else:
            return {}

    def get_target_config(self, target):
        return {
            f"{target}.repeat": self.num_repeat,
        }

    def get_platform_defs(self, platform):
        supported = ["mlif", "mlif_litex", "espidf", "tvm", "microtvm", "zephyr"]  # TODO: support microtvm and espidf
        assert platform in supported, f"Unsupported feature '{self.name}' for platform '{platform}'"

        if platform in ["mlif", "mlif_litex"]:
            return {"NUM_RUNS": self.num_runs}
        elif platform == "espidf":
            return {"MLONMCU_NUM_RUNS": self.num_runs}
        else:
            return {}

    def get_target_callbacks(self, target):
        if self.enabled:

            def benchmark_callback(stdout, metrics, artifacts, directory=None):
                if len(metrics) <= 1:
                    return stdout
                metrics_ = metrics[1:]  # drop first run (warmup)

                # TODO: this currently processes all numeric metrics, should probably ignore stuff like MIPS etc.
                candidates = ["cycle", "time", "instruction"]  # TODO: allow overriding via config
                data_ = [
                    {
                        key: (float(value) / self.num_runs) if self.num_runs > 1 else value
                        for key, value in m.data.items()
                        if any(x in key.lower() for x in candidates)
                    }
                    for m in metrics_
                ]

                df = pd.DataFrame(data_)

                if self.aggregate == "all":
                    aggs = ["mean", "min", "max"]
                elif self.aggregate in ["avg", "mean"]:
                    aggs = ["mean"]
                elif self.aggregate == "min":
                    aggs = ["min"]
                elif self.aggregate == "max":
                    aggs = ["max"]
                elif self.aggregate == "none":
                    aggs = []

                if len(df.columns) == 0:
                    data = {}
                elif len(aggs) == 0:
                    data = {}
                else:
                    df_ = df.agg(aggs)

                    # rename columns
                    index_mapping = {
                        "mean": "Average",
                        "min": "Min",
                        "max": "Max",
                    }

                    df_ = df_.rename(index=index_mapping)

                    data = df_.to_dict()

                    data = {f"{prefix} {key}": value for key, temp in data.items() for prefix, value in temp.items()}
                if self.total:
                    data.update(
                        {
                            f"Total {key}": (value * self.num_runs) if self.num_runs > 1 else value
                            for key, value in data_[-1].items()
                            if "cycle" in key.lower() or "time" in key.lower()
                        }
                    )
                metrics_ = metrics_[-1]
                metrics_.data.update(data)

                for key in data_[-1].keys():
                    if key in metrics_.order:
                        if self.total:
                            metrics_.order.append(f"Total {key}")
                        metrics_.order.remove(key)
                for key in data.keys():
                    if key not in metrics_.order:
                        metrics_.order.append(key)
                metrics.clear()
                metrics.append(metrics_)
                return stdout

            benchmark_callback.priority = 0

            return None, benchmark_callback


@register_feature("tvm_rpc")
class TvmRpc(PlatformFeature):
    """Run TVM models on a RPC device."""

    hostname = cfg(None)
    port = cfg(None)
    key = cfg(None)

    def __init__(self, features=None, config=None):
        super().__init__("tvm_rpc", features=features, config=config)

    def get_platform_config(self, platform):
        assert platform in ["tvm", "microtvm"]
        return filter_none(
            {
                f"{platform}.use_rpc": self.enabled,
                f"{platform}.rpc_hostname": self.hostname,
                f"{platform}.rpc_port": self.port,
                f"{platform}.rpc_key": self.key,
            }
        )


@register_feature("tvm_profile")
class TvmProfile(PlatformFeature):
    """Profile code using TVM Platform."""

    def __init__(self, features=None, config=None):
        super().__init__("tvm_profile", features=features, config=config)

    def get_platform_config(self, platform):
        supported = ["tvm", "microtvm"]
        assert platform in supported, f"Unsupported feature '{self.name}' for platform '{platform}'"
        return {
            f"{platform}.profile": self.enabled,
        }


@register_feature("xcorev")
class XCoreV(TargetFeature, PlatformFeature, SetupFeature):
    mac = cfg(True, cast=str2bool)
    mem = cfg(True, cast=str2bool)
    bi = cfg(True, cast=str2bool)
    alu = cfg(True, cast=str2bool)
    bitmanip = cfg(True, cast=str2bool)
    simd = cfg(True, cast=str2bool)
    hwlp = cfg(True, cast=str2bool)

    def __init__(self, features=None, config=None):
        super().__init__("xcorev", features=features, config=config)

    # def add_target_config(self, target, config, directory=None):
    def add_target_config(self, target, config):
        assert target in [
            "etiss",
            "etiss_rv32",
            "microtvm_etiss",
            "corev_ovpsim",
            "cv32e40p",
        ], f"Unsupported feature '{self.name}' for target '{target}'"
        if self.enabled:
            config[f"{target}.enable_xcorevmac"] = self.mac
            config[f"{target}.enable_xcorevmem"] = self.mem
            config[f"{target}.enable_xcorevbi"] = self.bi
            config[f"{target}.enable_xcorevalu"] = self.alu
            config[f"{target}.enable_xcorevbitmanip"] = self.bitmanip
            config[f"{target}.enable_xcorevsimd"] = self.simd
            config[f"{target}.enable_xcorevhwlp"] = self.hwlp


@register_feature("xpulp")
class Xpulp(TargetFeature, PlatformFeature, SetupFeature):
    DEFAULTS = {
        **FeatureBase.DEFAULTS,
        "xpulp_version": 2,
        "nopostmod": False,
        "noindregreg": False,
        "novect": False,
        "nohwloop": False,
        "hwloopmin": 2,
        "hwloopalign": False,
        "nomac": False,
        "nopartmac": False,
        "nominmax": False,
        "noabs": False,
        "nobitop": False,
        "nosext": False,
        "noclip": False,
        "noaddsubnormround": False,
        "noshufflepack": False,
        "nomulmacnormround": False,
        "noshufflepack": False,
    }

    REQUIRED = {"pulp_gcc.install_dir", "pulp_gcc.name"}

    def __init__(self, features=None, config=None):
        super().__init__("xpulp", features=features, config=config)

    # Except the "enabled" in FeatureBase.DEFAULTS and "xpulp_version"
    # every key in DEFAULTS should in principle have a getter function with the same name as the key
    # These getter functions will be stored in getter_functions array.
    # Default getter function for the keys whose corresponding value has bool type:
    # def getter_bool(self, key_name):
    #    return self.generalized_str2bool(self.config[key_name])
    # Default getter function for the keys whose corresponding value has int type:
    # def getter_int(self, key_name):
    #    return int(self.config["<key_name>"])
    # No default, i.e. customized getter functions are defined separately

    # Default getter functions:
    @staticmethod
    def generalized_str2bool(inp: Union[str, bool, int]) -> bool:
        return str2bool(inp)

    def getter_bool(self, key_name: Union[str, bool, int]) -> bool:
        return self.generalized_str2bool(self.config[key_name])

    def getter_int(self, key_name: Union[str, bool, int]) -> int:
        return int(self.config[key_name])

    # No default, i.e. customized getter functions are defined in the following (now empty)

    # custom_config_getter contains customized @property function which do not follow the pattern above.
    getter_functions = {
        "nopostmod": getter_bool,
        "noindregreg": getter_bool,
        "novect": getter_bool,
        "nohwloop": getter_bool,
        "hwloopmin": getter_int,
        "hwloopalign": getter_bool,
        "nomac": getter_bool,
        "nopartmac": getter_bool,
        "nominmax": getter_bool,
        "noabs": getter_bool,
        "nobitop": getter_bool,
        "nosext": getter_bool,
        "noclip": getter_bool,
        "noaddsubnormround": getter_bool,
        "noshufflepack": getter_bool,
        "nomulmacnormround": getter_bool,
        "noshufflepack": getter_bool,
    }

    @property
    def xpulp_version(self):
        value = self.config["xpulp_version"]
        value = int(value) if not isinstance(value, int) else value  # convert to int
        assert value in [None, 2, 3], f"xpulp_version must be None, 2 or 3, but get {value}"
        return value

    def get_platform_defs(self, platform):
        # The following create EXTRA_FLAGS (type is str) for gcc
        # example
        # {"nopostmod": True, "novect": True, ...} ==> EXTRA_FLAGS = "-mnopostmod -mnovect ..."
        EXTRA_FLAGS = ""
        for key in self.getter_functions:
            if isinstance(self.getter_functions[key](self, key), bool):
                if self.getter_functions[key](self, key):
                    EXTRA_FLAGS += f" -m{key}"
                continue
            if isinstance(self.getter_functions[key](self, key), int):
                EXTRA_FLAGS += f" -m{key}={self.getter_functions[key](self, key)}"
                continue
        EXTRA_FLAGS = "'" + EXTRA_FLAGS.strip() + "'"
        return {
            "EXTRA_C_FLAGS": EXTRA_FLAGS,
            "EXTRA_CXX_FLAGS": EXTRA_FLAGS,
            "EXTRA_ASM_FLAGS": EXTRA_FLAGS,
        }

    def add_platform_defs(self, platform, defs):
        addition_defs = self.get_platform_defs(platform)
        self.merge_dicts(defs, addition_defs)

    @staticmethod
    def merge_dicts(dict1, dict2):
        """
        This function tries to merge dict1 and dict2 into dict1
        :param dict1: A dictionary
        :param dict2: A dictionary to be added
        :return: Void
        Example 1:
        dict1 = {"a": 1, "b": "hello", "c": [1, 2, 3]}
        dict2 = {"f": 3, "b": "world", "c": [4, 5, 6]}
        merge_dicts(dict1, dict2)
        print(dict1)
        ==>
        {"a": 1, "b": "hello world", "c": [1, 2, 3, 4, 5, 6], "f":3}
        Note: Here "hello" and "world" are merged as two string join.
        Here [1,2,3] and [4,5,6] are merged as list addition
        Example 2:
        dict1 = {"a": 1}
        dict2 = {"a": 3}
        merge_dicts(dict1, dict2)
        ==>
        RuntimeError: The method to merge a: 1 and a: 3 is not defined
        """
        for key in dict2.keys():
            if key in dict1.keys():
                dict1_value = dict1[key]
                dict2_value = dict2[key]
                if isinstance(dict1_value, (str, list)) and type(dict1_value) is type(dict2_value):
                    if isinstance(dict1_value, str):
                        dict1[key] = dict1_value + " " + dict2_value
                    else:
                        dict1[key] = dict1_value + dict2_value
                else:
                    raise RuntimeError(
                        f"The method to merge {key}: {dict1_value} and {key}: {dict2_value} is not defined"
                    )
            else:
                dict1[key] = dict2[key]

    def get_target_config(self, target):
        return filter_none({f"{target}.xpulp_version": self.xpulp_version})


@register_feature("split_layers")
class SplitLayers(FrontendFeature):
    """Split TFLite models into subruns."""

    tflite_pack_exe = required("tflite_pack.exe")

    def __init__(self, features=None, config=None):
        super().__init__("split_layers", features=features, config=config)

    def get_frontend_config(self, frontend):
        assert frontend in ["tflite"], f"Unsupported feature '{self.name}' for frontend '{frontend}'"
        return filter_none(
            {
                f"{frontend}.split_layers": self.enabled,
                f"{frontend}.pack_script": self.tflite_pack_exe,
            }
        )


@register_feature("tflite_analyze")
class TfLiteAnalyze(FrontendFeature):
    """Get the estimated ROM, RAM and MACs from a TFLite model."""

    tflite_analyze_exe = required("tflite_analyze.exe")

    def __init__(self, features=None, config=None):
        super().__init__("tflite_analyze", features=features, config=config)

    def get_frontend_config(self, frontend):
        assert frontend in ["tflite"], f"Unsupported feature '{self.name}' for frontend '{frontend}'"
        return filter_none(
            {
                f"{frontend}.analyze_enable": self.enabled,
                f"{frontend}.analyze_script": self.tflite_analyze_exe,
            }
        )

    def update_formats(self, frontend, input_formats, output_formats):
        assert frontend in ["tflite"], f"Unsupported feature '{self.name}' for frontend '{frontend}'"
        if self.enabled:
            output_formats.append(ArtifactFormat.TEXT)


# @register_feature("hpmcounter")
class HpmCounter(TargetFeature, PlatformFeature):  # TODO: SetupFeature?
    """Use RISC-V Performance Counters"""

    DEFAULTS = {
        **FeatureBase.DEFAULTS,
        "num_counters": 32,
        "supported_counters": 1,  # To check if number of enabled counters exceeds counters implemented in hw
        "enabled_counters": [],
        "counter_names": [],
    }

    # def __init__(self, features=None, config=None):
    #     super().__init__("hpmcounter", features=features, config=config)

    @property
    def num_counters(self):
        temp = self.config["num_counters"]
        return int(temp)

    @property
    def supported_counters(self):
        temp = self.config["supported_counters"]
        return int(temp)

    @property
    def enabled_counters(self):
        temp = self.config["enabled_counters"]
        if isinstance(temp, int):
            temp = [temp]
        elif isinstance(temp, str):
            temp = str2list(temp)
        assert isinstance(temp, list)
        temp = list(map(int, temp))
        return temp

    @property
    def counter_names(self):
        temp = self.config["counter_names"]
        if not isinstance(temp, list):
            temp = str2list(temp)
        return temp

    def get_platform_defs(self, platform):
        assert platform in ["mlif", "mlif_litex"], f"Unsupported feature '{self.name}' for platform '{platform}'"
        assert self.supported_counters >= len(self.enabled_counters)
        assert max(self.enabled_counter) < self.supported_counters
        return {
            "HPM_COUNTERS": self.num_counters,
            **({f"USE_HPM{i}": i in self.enabled_counters for i in range(self.num_counters)}),
        }

    def get_target_callbacks(self, target):
        if self.enabled:

            def hpm_callback(stdout, metrics, artifacts, directory=None):
                """Callback for extracting HPM metrics from stdout"""
                print("stdout", stdout)
                # TODO: add metrics
                # TODO: remove HPM lines from stdout
                return stdout

            return None, hpm_callback
        return None, None


@register_feature("cv32_hpmcounter")
class CV32HpmCounter(HpmCounter):  # TODO: SetupFeature?
    """Use RISC-V Performance Counters"""

    DEFAULTS = {
        **HpmCounter.DEFAULTS,
        "num_counters": 12,
        "supported_counters": 32,  # TODO
        "enabled_counters": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        "counter_names": [
            "Cycles",
            "Instructions",
            "LD Stalls",
            "JMP Stalls",
            "IMiss",
            "LD",
            "ST",
            "Jump",
            "Branch",
            "Branch Taken",
            "Compressed",
            "Pipe Stall",
        ],
    }

    def __init__(self, features=None, config=None):
        super().__init__("cv32_hpmcounter", features=features, config=config)


@register_feature("vanilla_accelerator")
class VanillaAccelerator(TargetFeature):
    """BYOC Vanilla Accelerator Feature for TVM."""

    plugin_name = cfg("VanillaAccelerator")
    base_addr = cfg(None)

    def __init__(self, features=None, config=None):
        super().__init__("vanilla_accelerator", features=features, config=config)

    def add_target_config(self, target, config):
        assert target in ["etiss"]
        if not self.enabled:
            return
        plugins_new = config.get(f"{target}.plugins", [])
        plugins_new.append(self.plugin_name)
        config.update({f"{target}.plugins": plugins_new})
        if self.base_addr is not None:
            extra_plugin_config = config.get(f"{target}.extra_plugin_config", {})
            assert self.name not in extra_plugin_config
            extra_plugin_config[self.name]["baseaddr"] = self.base_addr
            config.update({f"{target}.extra_plugin_config": extra_plugin_config})


@register_feature("memgraph_llvm_cdfg")
class MemgraphLlvmCdfg(PlatformFeature):
    """Enable LLVM CDFG extraction pass (needs custom LLVM build)."""

    host = cfg(None)
    port = cfg(None)
    purge = cfg(None, cast=lambda value: str2bool(value, allow_none=True))
    session = cfg(None)

    def __init__(self, features=None, config=None):
        super().__init__("memgraph_llvm_cdfg", features=features, config=config)

    def get_platform_defs(self, platform):
        assert platform in ["mlif", "mlif_litex"]
        return filter_none(
            {
                "MEMGRAPH_LLVM_CDFG": self.enabled,
                "MEMGRAPH_LLVM_CDFG_HOST": self.host,
                "MEMGRAPH_LLVM_CDFG_PORT": self.port,
                "MEMGRAPH_LLVM_CDFG_PURGE": self.purge,
                "MEMGRAPH_LLVM_CDFG_SESSION": self.session,
            }
        )


@register_feature("global_isel")
class GlobalIsel(PlatformFeature):
    """LLVM's -global-isel=1 mode (replacing ISelDAG)"""

    DEFAULTS = {
        **FeatureBase.DEFAULTS,
        "abort": None,  # 0: fallback, 1: abort 2: fallback+msg
    }

    def __init__(self, features=None, config=None):
        super().__init__("global_isel", features=features, config=config)

    @property
    def abort(self):
        value = self.config["abort"]
        assert value is None or str(value) in ["0", "1", "2"]
        return value

    def get_platform_defs(self, platform):
        assert platform in ["mlif", "mlif_litex"]
        return filter_none(
            {
                "GLOBAL_ISEL": self.enabled,
                "GLOBAL_ISEL_ABORT": self.abort,
            }
        )


@register_feature("gen_data")
class GenData(FrontendFeature):  # TODO: use custom stage instead of LOAD
    """Generate input data for validation."""

    fill_mode = cfg("file", cast=one_of(("random", "ones", "zeros", "file", "dataset")))
    file = cfg("auto")
    number = cfg(10, cast=int)
    fmt = cfg("npy", cast=one_of(("npy", "npz")))

    def __init__(self, features=None, config=None):
        super().__init__("gen_data", features=features, config=config)

    def get_frontend_config(self, frontend):
        assert frontend in ["tflite"]
        return {
            f"{frontend}.gen_data": self.enabled,
            f"{frontend}.gen_data_fill_mode": self.fill_mode,
            f"{frontend}.gen_data_file": self.file,
            f"{frontend}.gen_data_number": self.number,
            f"{frontend}.gen_data_fmt": self.fmt,
        }


@register_feature("gen_ref_data", depends=["gen_data"])
class GenRefData(FrontendFeature):  # TODO: use custom stage instead of LOAD
    """Generate reference outputs for validation."""

    mode = cfg("file", cast=one_of(("file", "model")))
    file = cfg("auto")
    fmt = cfg("npy", cast=one_of(("npy", "npz")))

    def __init__(self, features=None, config=None):
        super().__init__("gen_ref_data", features=features, config=config)

    def get_frontend_config(self, frontend):
        assert frontend in ["tflite"]
        return {
            f"{frontend}.gen_ref_data": self.enabled,
            f"{frontend}.gen_ref_data_mode": self.mode,
            f"{frontend}.gen_ref_data_file": self.file,
            f"{frontend}.gen_ref_data_fmt": self.fmt,
        }


@register_feature("gen_ref_labels", depends=["gen_data"])
class GenRefLabels(FrontendFeature):  # TODO: use custom stage instead of LOAD
    """Generate reference labels for classification."""

    mode = cfg("file", cast=one_of(("file", "model")))
    file = cfg("auto")
    fmt = cfg("npy", cast=one_of(("npy", "npz")))

    def __init__(self, features=None, config=None):
        super().__init__("gen_ref_labels", features=features, config=config)

    def get_frontend_config(self, frontend):
        assert frontend in ["tflite"]
        return {
            f"{frontend}.gen_ref_labels": self.enabled,
            f"{frontend}.gen_ref_labels_mode": self.mode,
            f"{frontend}.gen_ref_labels_file": self.file,
            f"{frontend}.gen_ref_labels_fmt": self.fmt,
        }


@register_feature("set_inputs")
class SetInputs(PlatformFeature):  # TODO: use custom stage instead of LOAD
    """Apply test inputs to model."""

    interface = cfg("auto", cast=one_of(("auto", "rom", "filesystem", "stdin", "stdin_raw", "uart")))

    def __init__(self, features=None, config=None):
        super().__init__("set_inputs", features=features, config=config)

    def get_platform_config(self, platform):
        assert platform in ["mlif", "mlif_litex", "tvm", "microtvm"]
        # if tvm/microtvm: allow using --fill-mode provided by tvmc run
        return {
            f"{platform}.set_inputs": self.enabled,
            f"{platform}.set_inputs_interface": self.interface,
        }


@register_feature("get_outputs")
class GetOutputs(PlatformFeature):  # TODO: use custom stage instead of LOAD
    """Extract resulting outputs from model."""

    interface = cfg("auto", cast=one_of(("auto", "filesystem", "stdout", "stdout_raw", "uart")))
    fmt = cfg("npy", cast=one_of(("npy", "npz")))

    def __init__(self, features=None, config=None):
        super().__init__("get_outputs", features=features, config=config)

    def get_platform_config(self, platform):
        assert platform in ["mlif", "mlif_litex", "tvm", "microtvm"]
        return {
            f"{platform}.get_outputs": self.enabled,
            f"{platform}.get_outputs_interface": self.interface,
            f"{platform}.get_outputs_fmt": self.fmt,
        }


@register_feature("validate_new", depends=["gen_data", "gen_ref_data", "set_inputs", "get_outputs"])
class ValidateNew(RunFeature):
    """Enable validation data generation and tensor I/O; use --post validate_outputs to compare."""

    DEFAULTS = {
        **FeatureBase.DEFAULTS,
    }

    def __init__(self, features=None, config=None):
        super().__init__("validate_new", features=features, config=config)

    # def get_postprocesses(self):
    #     # config = {}
    #     # from mlonmcu.session.postprocess import ValidateOutputsPostprocess
    #     # validate_outputs_postprocess = ValidateOutputsPostprocess(features=[], config=config)
    #     # return [validate_outputs_postprocess]
    #     return ["validate_outputs"]


@register_feature("llvm_basic_block_sections")
class BasicBlockSections(PlatformFeature):
    """LLVM's -fbasic-block-sections=labels feature"""

    def __init__(self, features=None, config=None):
        super().__init__("llvm_basic_block_sections", features=features, config=config)

    def get_platform_defs(self, platform):
        assert platform in ["mlif", "mlif_litex"]
        return filter_none(
            {
                "LLVM_BASIC_BLOCK_SECTIONS": self.enabled,
            }
        )


@register_feature("perf_sim")
class PerfSim(TargetFeature):
    """ETISS Performance Estimation/Simulation Feature."""

    DEFAULTS = {
        **FeatureBase.DEFAULTS,
        "to_file": False,
    }

    core = cfg("cv32e40p")
    estimator = cfg(True, cast=str2bool)
    trace_asm = cfg(False, cast=str2bool)
    trace_instr = cfg(False, cast=str2bool)

    def __init__(self, features=None, config=None):
        super().__init__("perf_sim", features=features, config=config)

    @property
    def to_file(self):
        value = self.config["to_file"]
        return str2bool(value, allow_none=True)

    def add_target_config(self, target, config):
        assert target in ["etiss_perf"]
        if not self.enabled:
            return
        plugins_new = config.get(f"{target}.plugins", [])
        extra_plugin_config = config.get(f"{target}.extra_plugin_config", {})
        if self.estimator:
            plugins_new.append("PerformanceEstimatorPlugin")
            if self.core is not None:
                assert self.name not in extra_plugin_config
                extra_plugin_config["perfEst"] = {}
                extra_plugin_config["perfEst"]["uArch"] = self.core.upper()
                if self.to_file:
                    extra_plugin_config["perfEst"]["print"] = 1
                    extra_plugin_config["perfEst"]["printDir"] = "."
        if self.trace_asm or self.trace_instr:
            if self.to_file:
                assert not (self.trace_asm and self.trace_instr)
                assert not self.trace_instr or self.core.upper() == "CVA6"
                plugins_new.append("TracePrinterPlugin")
                trace = "InstructionTrace_RV64" if self.trace_instr else "AssemblyTrace"
                # trace = "InstructionTrace_RV64" if self.trace_instr else "CV32E40P"
                extra_plugin_config["tracePrinter"] = {}
                extra_plugin_config["tracePrinter"]["trace"] = trace
                extra_plugin_config["tracePrinter"]["stream.toFile"] = 1
                # extra_plugin_config["tracePrinter"]["outDir"] = "/tmp/perf_out/"  # TODO: do not hardcode
                extra_plugin_config["tracePrinter"]["stream.outDir"] = "."
                extra_plugin_config["tracePrinter"]["stream.fileName"] = (
                    "instr_trace" if self.trace_instr else "asm_trace"
                )
                extra_plugin_config["tracePrinter"]["stream.postfix"] = ".csv"
                extra_plugin_config["tracePrinter"]["rotateSize"] = 0x100000
        config.update({f"{target}.plugins": plugins_new})
        config.update({f"{target}.extra_plugin_config": extra_plugin_config})

    def get_target_callbacks(self, target):
        assert target in ["etiss_perf"]
        if self.enabled:

            def metrics_callback(stdout, metrics, artifacts, directory=None):
                """Callback for extracting perf metrics from stdout"""
                assert len(metrics) == 1
                if self.estimator:
                    instrs_match = re.compile(r" >> Number of instructions: (\d+)").findall(stdout)
                    assert instrs_match is not None
                    assert len(instrs_match) == 1
                    cycles_match = re.compile(r" >> Estimated number of processor cycles: (\d+)").findall(stdout)
                    assert cycles_match is not None
                    assert len(cycles_match) == 1
                    cpi_match = re.compile(
                        r" >> Estimated average number of processor cycles per instruction: (\d+?\.\d+)"
                    ).findall(stdout)
                    assert cpi_match is not None
                    assert len(cpi_match) == 1
                    metrics[0].add("PerfSim Instructions", int(instrs_match[0]))
                    metrics[0].add("PerfSim Cycles", int(cycles_match[0]))
                    metrics[0].add("PerfSim CPI", float(cpi_match[0]))
                if self.to_file:
                    assert directory is not None
                    assert self.core is not None
                    csv_files = list(Path(directory).glob(f"{self.core.upper()}_*.csv"))
                    if self.trace_asm:
                        csv_files_ = list(Path(directory).glob("asm_trace_*.csv"))
                        csv_files += csv_files_
                    for file in csv_files:
                        with open(file, "r") as f:
                            content = f.read()
                        artifact = Artifact(
                            file.name,
                            content=content,
                            fmt=ArtifactFormat.TEXT,
                            flags=(self.name, target),
                        )
                        artifacts.append(artifact)
                return stdout

            return None, metrics_callback
        return None, None


@register_feature("cfu_wca")
class CFUWCA(FrameworkFeature, BackendFeature, PlatformFeature):
    """CFU-based Weight-Sharing Acceleration."""

    DEFAULTS = {**FeatureBase.DEFAULTS, "mode": "CFU", "use_intrin": False, "conv2d_idx_init": None}  # EMUL/CFU/CPU

    support_dir = required("cfu_wca.support_dir", cast=str)
    OPTIONAL = {"cfu_wca.tflm_overrides"}
    use_intrin = cfg(False, cast=str2bool)
    conv2d_idx_init = cfg(None, cast=int)

    def __init__(self, features=None, config=None):
        super().__init__("cfu_wca", features=features, config=config)

    @property
    def tflm_overrides(self):
        value = self.config["cfu_wca.tflm_overrides"]
        if value is None:
            return value
        value = Path(value)
        assert value.is_dir()
        return value

    @property
    def mode(self):
        value = self.config["mode"]
        if value is None:
            return value
        if isinstance(value, str):
            if value.isnumeric():
                return int(value)
        assert value in ["CFU", "EMUL", "CPU"]
        return value

    @property
    def mode_idx(self):
        if self.mode is None:
            return None
        if isinstance(self.mode, int):
            return self.mode
        assert isinstance(self.mode, str)
        lookup = {"CPU": 0, "CFU": 3, "EMUL": 2}
        ret = lookup.get(self.mode)
        assert ret is not None, f"Failed to lookup mode_idx for: {self.mode}"
        return ret

    def get_framework_config(self, framework):  # TODO: check if other kernels enabled?
        assert framework in ["tflm", "tvm"], f"Unsupported feature '{self.name}' for framework '{framework}'"
        if not self.enabled:
            return {}
        ret = {}
        incs = [self.support_dir]
        defs = {}
        if self.mode is not None:
            defs["MODE"] = self.mode_idx
        if self.use_intrin:
            defs["SEAL5"] = None
        defs = [f"{k}={v}" if v is not None else k for k, v in defs.items()]
        if framework == "tflm":
            ret[f"{framework}.generate_tree"] = True
            if self.tflm_overrides:
                ret[f"{framework}.override_dir"] = self.tflm_overrides
            ret[f"{framework}.optimized_kernel_inc_dirs"] = incs
            if len(defs) > 0:
                ret[f"{framework}.optimized_kernel_defs"] = defs
        elif framework == "tvm":
            ret[f"{framework}.extra_incs"] = incs
            if len(defs) > 0:
                ret[f"{framework}.extra_defs"] = defs
        return ret

    def get_backend_config(self, backend):
        if not self.enabled:
            return {}
        ret = {}
        if backend.startswith("tvm"):
            ret[f"{backend}.tir_add_lower_pass"] = "3,tvm.tir.transform.CompressWeights"
        return ret

    def get_platform_defs(self, platform):
        assert platform in ["mlif", "mlif_litex"], f"Unsupported feature '{self.name}' for platform '{platform}'"
        ret = {}
        if self.enabled:
            ret["CFU_ACCELERATE"] = True
            if self.conv2d_idx_init is not None:
                ret["CFU_CONV2D_IDX_INIT"] = self.conv2d_idx_init
        return ret

    def get_required_cache_flags(self):
        ret = {}

        ret["tflmc.exe"] = ["muriscvnn"]
        return ret


@register_feature("convert_model")
class ConvertModel(RunFeature):
    """Insert format/layout conversion without quantizing the model."""

    input_format = cfg(None, cast=one_of(("onnx", "tflite")))
    output_format = cfg(None, cast=one_of(("onnx", "tflite")))
    opset = cfg(15, cast=int)
    input_layouts = cfg({}, cast=str2dict)
    output_layouts = cfg({}, cast=str2dict)
    optimize_layouts = cfg(False, cast=str2bool)

    def __init__(self, features=None, config=None):
        super().__init__("convert_model", features=features, config=config)

    def get_pipeline(self, pipeline):
        if not self.enabled:
            return pipeline
        config = {
            name: getattr(self, name)
            for name in (
                "input_format",
                "output_format",
                "opset",
                "input_layouts",
                "output_layouts",
                "optimize_layouts",
            )
            if getattr(self, name) is not None
        }
        return configure_quant_pipeline(self.name, pipeline, config, None)


@register_feature("quant_onnx")
class QuantOnnx(RunFeature):
    """Insert ONNX conversion and quantization into a run's model pipeline."""

    mode = cfg("dynamic", cast=one_of(("auto", "dynamic", "static")))
    weight_type = cfg("int8")
    activation_type = cfg(None)
    per_channel = cfg(False, cast=str2bool)
    reduce_range = cfg(False, cast=str2bool)
    reuse_validation_inputs = cfg(False, cast=str2bool)
    representative_data = cfg(None)
    calibration_data_reader = cfg(None)
    data_reader_args = cfg({}, cast=str2dict)
    input_name_map = cfg({}, cast=str2dict)
    quant_format = cfg(None)
    calibration_method = cfg(None)
    op_types_to_quantize = cfg(None, cast=str2list)
    opset = cfg(15, cast=int)
    input_layouts = cfg({}, cast=str2dict)
    output_layouts = cfg({}, cast=str2dict)
    optimize_layouts = cfg(False, cast=str2bool)

    def __init__(self, features=None, config=None):
        super().__init__("quant_onnx", features=features, config=config)

    def get_pipeline(self, pipeline):
        if not self.enabled:
            return pipeline
        quant_config = {
            name: getattr(self, name)
            for name in (
                "mode",
                "weight_type",
                "activation_type",
                "per_channel",
                "reduce_range",
                "reuse_validation_inputs",
                "representative_data",
                "calibration_data_reader",
                "data_reader_args",
                "input_name_map",
                "quant_format",
                "calibration_method",
                "op_types_to_quantize",
            )
            if getattr(self, name) is not None
        }
        convert_config = {
            "output_format": "onnx",
            "opset": self.opset,
            "input_layouts": self.input_layouts,
            "output_layouts": self.output_layouts,
            "optimize_layouts": self.optimize_layouts,
        }
        return configure_quant_pipeline(self.name, pipeline, convert_config, quant_config)


def configure_quant_pipeline(name, pipeline, convert_config, quant_config):
    """Insert conversion and optionally quantization, preserving explicit bindings."""
    from copy import deepcopy

    result = deepcopy(pipeline)
    stages = result["stages"]
    by_id = {spec["id"]: spec for spec in stages}
    current = None
    rewritten = []
    for spec in stages:
        if spec["uses"] == "load":
            current = spec["id"]
            rewritten.append(spec)
            convert_id, quant_id = f"{name}_convert_{current}", f"{name}_{current}"
            if quant_config is None:
                chain = [(quant_id, "convert", current, convert_config)]
            else:
                chain = [
                    (convert_id, "convert", current, convert_config),
                    (quant_id, "quantize", convert_id, quant_config),
                ]
            for stage_id, uses, source, config in chain:
                if stage_id in by_id:
                    existing = by_id[stage_id]
                    if existing["uses"] != uses or existing["inputs"].get("model") != f"{source}.model":
                        raise ValueError(f"{name} stage ID conflicts with pipeline: {stage_id}")
                    continue
                rewritten.append(
                    {"id": stage_id, "uses": uses, "inputs": {"model": f"{source}.model"}, "config": deepcopy(config)}
                )
        else:
            if current is not None and spec["uses"] in ("tune", "build"):
                binding = spec["inputs"].get("model")
                if binding is None or binding.lower() == f"{current}.model":
                    spec["inputs"]["model"] = f"{name}_{current}.model"
            rewritten.append(spec)
    if current is None:
        raise ValueError(f"{name} requires a LOAD stage")
    result["stages"] = rewritten
    return result


@register_feature("quant_tflite")
class QuantTflite(RunFeature):
    """Insert calibrated TFLite quantization with an explicit TFLite output requirement."""

    mode = cfg("static", cast=one_of(("auto", "static")))
    weight_type = cfg("int8")
    input_type = cfg("int8")
    output_type = cfg("int8")
    activation_type = cfg("int8")
    per_channel = cfg(True, cast=str2bool)
    allow_float = cfg(False, cast=str2bool)
    reuse_validation_inputs = cfg(False, cast=str2bool)
    representative_data = cfg(None)
    calibration_data_reader = cfg(None)
    data_reader_args = cfg({}, cast=str2dict)
    input_name_map = cfg({}, cast=str2dict)

    def __init__(self, features=None, config=None):
        super().__init__("quant_tflite", features=features, config=config)

    def get_pipeline(self, pipeline):
        if not self.enabled:
            return pipeline
        config = {
            name: getattr(self, name)
            for name in (
                "mode",
                "weight_type",
                "input_type",
                "output_type",
                "activation_type",
                "per_channel",
                "allow_float",
                "reuse_validation_inputs",
                "representative_data",
                "calibration_data_reader",
                "data_reader_args",
                "input_name_map",
            )
            if getattr(self, name) is not None
        }
        return configure_quant_pipeline(self.name, pipeline, {"output_format": "tflite"}, config)
