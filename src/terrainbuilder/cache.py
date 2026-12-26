"""Remembering what a build step was made from, so an unchanged step can be skipped.

A step is unchanged when the key of its inputs (file contents and settings) equals the stored one
and every file it wrote is still there with the size and time it had.  The records live in a
``.terrainbuilder`` folder next to the project file.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

__all__ = ["Cache", "file_digest", "make_key"]

_CHUNK = 1 << 22


def file_digest(path) -> str:
    h = hashlib.blake2b(digest_size=20)
    with open(path, "rb") as f:
        while True:
            block = f.read(_CHUNK)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def make_key(values: dict, files) -> str:
    """One key for settings (anything ``repr`` describes) and the contents of ``files``."""
    h = hashlib.blake2b(digest_size=20)
    h.update(repr(sorted(values.items())).encode())
    for f in files:
        h.update(b"\0" + str(f).lower().encode() + b"\0" + file_digest(f).encode())
    return h.hexdigest()


class Cache:
    def __init__(self, folder):
        self.folder = Path(folder)

    def _record(self, step: str) -> Path:
        return self.folder / f"{step}.json"

    def _arrays(self, step: str) -> Path:
        return self.folder / f"{step}.npz"

    def load(self, step: str, key: str):
        """``(files, data, arrays)`` of a step that is unchanged, else ``None``."""
        try:
            record = json.loads(self._record(step).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if record.get("key") != key:
            return None
        files = []
        for name, size, mtime in record.get("files", []):
            p = Path(name)
            try:
                st = p.stat()
            except OSError:
                return None
            if st.st_size != size or st.st_mtime_ns != mtime:
                return None
            files.append(p)
        arrays = {}
        if record.get("arrays"):
            try:
                with np.load(self._arrays(step)) as z:
                    arrays = {k: z[k] for k in z.files}
            except (OSError, ValueError):
                return None
        return files, record.get("data", {}), arrays

    def store(self, step: str, key: str, files, data: dict | None = None, arrays: dict | None = None) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        listed = []
        for p in files:
            st = Path(p).stat()
            listed.append([str(p), st.st_size, st.st_mtime_ns])
        if arrays:
            np.savez_compressed(self._arrays(step), **arrays)
        record = {"key": key, "files": listed, "data": data or {}, "arrays": bool(arrays)}
        self._record(step).write_text(json.dumps(record), encoding="utf-8")

    def drop(self, step: str) -> None:
        for p in (self._record(step), self._arrays(step)):
            try:
                p.unlink()
            except OSError:
                pass
