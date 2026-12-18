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
"""Artifacts defintions internally used to refer to intermediate results."""

import copy
from tempfile import TemporaryDirectory
from enum import IntFlag, auto
from pathlib import Path

from mlonmcu.setup import utils

# TODO: offer pack/unpack/flatten methods for mlf
# TODO: implement restore methods
# TODO: decide if inheritance based scheme would fit better


class ArtifactFormat(IntFlag):
    """Enumeration of artifact types."""

    UNKNOWN = auto()
    SOURCE = auto()
    TEXT = auto()
    MLF = auto()
    MODEL = auto()
    IMAGE = auto()
    DATA = auto()
    NUMPY = auto()
    PARAMS = auto()
    JSON = auto()  # TODO: how about YAML or more general: DICT?
    PATH = auto()  # NOT A DIRECTORY?
    RAW = auto()
    BIN = RAW
    SHARED_OBJECT = auto()  # Here: the parent tar archive
    ARCHIVE = auto()
    YAML = auto()


def lookup_artifacts(artifacts, name=None, fmt=None, flags=None, first_only=False):
    """Utility to get a matching artifact for a given set of properties."""
    if isinstance(name, Path):
        name = str(name)
    matches = []
    # Warning: if neither name, fmt nor flags is provided, the first artifact (first_only=True)
    # or all (first_only=False) are returned
    for artifact in artifacts:
        valid = True
        if name is not None and artifact.name != name:
            valid = False
        if fmt is not None and artifact.fmt != fmt:
            valid = False
        if flags is not None and not all(
            flag in artifact.flags for flag in flags
        ):  # A valid artifact may have more flags than specified
            valid = False
        if valid:
            matches.append(artifact)
    if len(matches) > 0 and first_only:
        matches = [matches[0]]
    return matches


class Artifact:
    """Artifact type."""

    def __init__(
        self,
        name,
        content=None,
        path=None,
        data=None,
        raw=None,
        fmt=ArtifactFormat.UNKNOWN,
        flags=None,
        archive=False,
        optional=False,
    ):
        # TODO: Allow to store filenames as well as raw data
        self.name = name
        # TODO: too many attributes...
        self.content = content
        self.path = path
        self.data = data
        self.raw = raw
        self.fmt = fmt
        self.flags = flags if flags is not None else {}
        self.archive = archive
        self.optional = optional
        self.validate()

    def serialize(self, full: bool = False):
        ret = {
            "name": self.name,
            "path": str(self.path) if self.path else None,
            "fmt": self.fmt.value,
            "flags": list(self.flags),
            "archive": self.archive,
            "optional": self.optional,
            **(
                {
                    "content": self.content,
                    "data": self.data,
                    "raw": self.raw,
                }
                if full
                else {}
            ),
        }
        return ret

    # TODO: unserialize

    def __repr__(self):
        return f"Artifact({self.name}, fmt={self.fmt}, flags={self.flags})"

    @property
    def exported(self):
        """Returns true if the artifact was written to disk."""
        return bool(self.path is not None)

    def validate(self):
        """Checker for artifact attributes for the given format."""
        if self.fmt in [ArtifactFormat.TEXT, ArtifactFormat.SOURCE]:
            assert self.content is not None
        elif self.fmt in [ArtifactFormat.RAW, ArtifactFormat.BIN]:
            assert self.raw is not None
        elif self.fmt in [ArtifactFormat.MLF, ArtifactFormat.SHARED_OBJECT, ArtifactFormat.ARCHIVE]:
            assert self.raw is not None
        elif self.fmt in [ArtifactFormat.PATH]:
            assert self.path is not None
        elif self.fmt in [ArtifactFormat.UNKNOWN]:
            pass
        else:
            raise NotImplementedError

    def cache(self):
        raise NotImplementedError

    def uncache(self):
        assert self.path is not None, "Can only uncache artifacts written to disk"
        assert self.path.is_file(), f"Missing file: {self.path}"
        if self.content:
            self.content = None
        if self.data:
            self.data = None
        if self.raw:
            self.raw = None
        # TODO: logging msg

    def export(self, dest, extract=False, skip_exported: bool = True):
        """Export the artifact to a given path (file or directory) and update its path.

        Arguments
        ---------
        dest : str
            Path of the destination.
        extract : bool
            If archive: extract to destination.

        """
        if not isinstance(dest, Path):
            dest = Path(dest)
        if dest.is_dir():
            filename = dest / self.name
        else:
            filename = dest
        if self.exported and not extract:
            assert self.path is not None
            if self.path == filename:
                if self.path.is_file() or self.path.is_dir():
                    if skip_exported:
                        return
        if extract and getattr(self, "_checkpoint_restored", False) and self._extracted_payload_matches(dest):
            return
        # Restored payloads live in immutable checkpoint storage. Avoid touching
        # identical generated sources, which would force unnecessary recompiles.
        if skip_exported and not extract and getattr(self, "_checkpoint_restored", False) and filename.is_file():
            payload = (
                self.content.encode("utf-8") if self.fmt in (ArtifactFormat.TEXT, ArtifactFormat.SOURCE) else self.raw
            )
            if payload is not None and filename.read_bytes() == payload:
                return
        if extract:
            assert self.fmt in (ArtifactFormat.MLF, ArtifactFormat.SHARED_OBJECT, ArtifactFormat.ARCHIVE)
        if filename.is_file() and filename.stat().st_nlink > 1:
            # A checkpoint may still reference this inode after a later stage
            # exports another artifact under the same name.
            payload = (
                self.content.encode("utf-8") if self.fmt in (ArtifactFormat.TEXT, ArtifactFormat.SOURCE) else self.raw
            )
            if payload is None or filename.read_bytes() != payload:
                with TemporaryDirectory(dir=filename.parent) as tmp:
                    replacement = Path(tmp) / filename.name
                    self._write_file(replacement)
                    if self.fmt != ArtifactFormat.PATH:
                        replacement.chmod(filename.stat().st_mode & 0o777)
                    replacement.replace(filename)
        else:
            self._write_file(filename)
        if extract:
            utils.extract(filename, dest)
        self.path = filename if self.path is None else self.path

    def _write_file(self, filename):
        if self.fmt in (ArtifactFormat.TEXT, ArtifactFormat.SOURCE):
            filename.write_text(self.content, encoding="utf-8")
        elif self.fmt in (ArtifactFormat.RAW, ArtifactFormat.MLF, ArtifactFormat.SHARED_OBJECT, ArtifactFormat.ARCHIVE):
            filename.write_bytes(self.raw)
        elif self.fmt == ArtifactFormat.PATH:
            utils.copy(self.path, filename)
        else:
            raise NotImplementedError

    def _extracted_payload_matches(self, dest):
        """Keep restored generated sources' timestamps when extraction is already intact."""
        import io
        import tarfile
        import zipfile

        try:
            with tarfile.open(fileobj=io.BytesIO(self.raw)) as archive:
                for member in archive.getmembers():
                    path = dest / member.name
                    if member.isfile():
                        if not path.is_file() or path.read_bytes() != archive.extractfile(member).read():
                            return False
                    elif not path.exists():
                        return False
                return True
        except tarfile.TarError:
            try:
                with zipfile.ZipFile(io.BytesIO(self.raw)) as archive:
                    return all(
                        (
                            (dest / item.filename).is_dir()
                            if item.is_dir()
                            else (dest / item.filename).is_file()
                            and (dest / item.filename).read_bytes() == archive.read(item)
                        )
                        for item in archive.infolist()
                    )
            except zipfile.BadZipFile:
                return False

    def print_summary(self):
        """Utility to print information about an artifact to the cmdline."""
        print("Format:", self.fmt)
        print("Optional: ", self.optional)
        if self.fmt in [ArtifactFormat.TEXT, ArtifactFormat.SOURCE]:
            print("Content:")
            print(self.content)
        elif self.fmt in [ArtifactFormat.RAW, ArtifactFormat.BIN]:
            print(f"Data Size: {len(self.raw)}B")
        elif self.fmt in [ArtifactFormat.MLF, ArtifactFormat.SHARED_OBJECT, ArtifactFormat.ARCHIVE]:
            print(f"Archive Size: {len(self.raw)}B")
        elif self.fmt in [ArtifactFormat.PATH]:
            print(f"File Location: {self.path}")
        else:
            raise NotImplementedError

    def copy(self):
        return copy.deepcopy(self)

    def convert(self, to: ArtifactFormat, **kwargs):
        # UNKNOWN = 0
        # SOURCE = 1
        # TEXT = 2
        # MLF = 3
        # MODEL = 4
        # IMAGE = 5
        # DATA = 6
        # NUMPY = 7
        # PARAMS = 8
        # JSON = 9  # ?
        # PATH = 10  # NOT A DIRECTORY?
        # RAW = 11
        # BIN = 11
        # SHARED_OBJECT = 12  # Here: the parent tar archive
        # ARCHIVE = 13
        if to == self.fmt:  # trivial (noop)
            ret = self.copy()
            ret.validate()
            return ret
        if to in [ArtifactFormat.SOURCE, ArtifactFormat.TEXT]:
            if self.fmt in [ArtifactFormat.SOURCE, ArtifactFormat.TEXT]:
                ret = self.copy()
                ret.fmt = to
                ret.validate()
                return ret
            elif self.fmt in [ArtifactFormat.PATH]:
                with open(self.path, "r") as f:
                    content = f.read()
                ret = self.copy()
                ret.content = content
                ret.fmt = to
                ret.validate()
                return ret
        if to in [ArtifactFormat.BIN, ArtifactFormat.RAW]:
            if self.fmt in [ArtifactFormat.SOURCE, ArtifactFormat.TEXT]:
                ret = self.copy()
                encoding = kwargs.get("encoding", "utf-8")
                raw = ret.content.encode(encoding)
                ret.content = None
                ret.raw = raw
                ret.fmt = to
                ret.validate()
                return ret
            elif self.fmt in [ArtifactFormat.PATH]:
                with open(self.path, "rb") as f:
                    raw = f.read()
                ret = self.copy()
                ret.raw = raw
                ret.fmt = to
                ret.validate()
                return ret
        raise NotImplementedError(f"Missing conversion from {self.fmt} to {to}.")
        return None  # Should not be reached
