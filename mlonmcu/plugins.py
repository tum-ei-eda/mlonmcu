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
"""Utilities for MLonMCUs extension mechanism."""

import importlib
from pathlib import Path

_loaded_extensions = set()


def process_extensions(file, desc=None, skip_loaded=False):
    """Load an extension, optionally retaining registrations inherited by workers."""
    path = Path(file).resolve()
    if skip_loaded and path in _loaded_extensions:
        return
    mod_name = "mlonmcu.extensions"
    if desc:
        mod_name += f".{desc}"
    spec = importlib.util.spec_from_file_location(mod_name, file)
    mod = importlib.util.module_from_spec(spec)
    # Development reruns must see edits even when mtime/size match a cached .pyc.
    exec(compile(path.read_bytes(), str(path), "exec"), mod.__dict__)
    _loaded_extensions.add(path)
