"""CV32E40P Verilator microTVM Project API target."""

from pathlib import Path

from mlonmcu.config import cfg, required
from mlonmcu.target.riscv.riscv import RISCVTarget
from .microtvm_template_target import TemplateMicroTvmPlatformTarget


class CV32E40PMicroTvmPlatformTarget(TemplateMicroTvmPlatformTarget, RISCVTarget):
    DEFAULTS = {**RISCVTarget.DEFAULTS, "atomic": False, "compressed": False, "fpu": "none"}
    template_dir = required("microtvm_cv32e40p.template", cast=Path)
    gcc_prefix = cfg(None)
    corev_prefix = cfg(None)
    simulator = cfg(None)

    def __init__(self, name=None, features=None, config=None):
        super().__init__(name=name, features=features, config=config)
        self.template_path = self.template_dir
        self.option_names = ["gcc_prefix", "corev_prefix", "simulator"]

    def get_backend_config(self, backend, optimized_layouts=False, optimized_schedules=False):
        config = super().get_backend_config(backend, optimized_layouts, optimized_schedules)
        if "target_model" in config:
            config["target_model"] = f"cv32e40p-{self.arch}"
        return config
