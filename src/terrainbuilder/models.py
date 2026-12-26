"""What placing a model needs to know about it, read from the model file itself.

An object list can name a model directly (``"dz\\rocks\\rock_big.p3d";...``) instead of a
template.  The position in the list is then the model's bounding centre, which a binarised
model states in its header.  An unbinarised model does not, so those still need a template.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .sources import Template

__all__ = ["ModelError", "is_model_path", "ModelReader"]


class ModelError(ValueError):
    pass


def is_model_path(name: str) -> bool:
    """Whether a name in an object list is a model path (it ends with ``.p3d``)."""
    return name.strip().lower().endswith(".p3d")


def _game_path(name: str) -> str:
    return name.strip().replace("/", "\\").lstrip("\\")


def _read(path: Path) -> tuple[float, float, float]:
    from bisbox.depbo.p3d import DeP3d
    messages: list[str] = []
    model = DeP3d()
    try:
        code = model.p3d_Open(os.fspath(path), 0, lambda text, *a: messages.append(str(text).strip()) or True)
        if code:
            raise ModelError(f"{path}: cannot read the model (error {code})")
        if not model.p3d_isBinarised():
            raise ModelError(f"{path}: an unbinarised model does not state its bounding centre; "
                             f"place it through a template library")
        info = model.p3d_GetModelInfo()
        if info is None:
            raise ModelError(f"{path}: the model has no header")
        # to six decimals, as a template library states it: both ways of naming a model then
        # place it at exactly the same spot
        return tuple(float("%.6f" % v) for v in info.bounding_center)
    finally:
        model.Close()


class ModelReader:
    """Templates for model paths, with what was read kept in a file so that an unchanged model
    is read once."""

    def __init__(self, drive, cache_file=None):
        self.drive = Path(drive)
        self.cache_file = Path(cache_file) if cache_file else None
        self._known: dict = {}
        self._dirty = False
        if self.cache_file is not None:
            try:
                self._known = json.loads(self.cache_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self._known = {}

    def template(self, name: str) -> Template:
        """A template for the model named by game path; raises :class:`ModelError`."""
        game = _game_path(name)
        path = self.drive.joinpath(*game.split("\\"))
        try:
            st = path.stat()
        except OSError:
            raise ModelError(f"{path}: no such model") from None
        key = game.lower()
        stamp = [st.st_size, st.st_mtime_ns]
        known = self._known.get(key)
        if known is None or known.get("stamp") != stamp:
            known = {"stamp": stamp, "center": list(_read(path))}
            self._known[key] = known
            self._dirty = True
        return Template(name=game, file=game, library="", bounding_center=tuple(known["center"]),
                        auto_center=True, scale=1.0)

    def save(self) -> None:
        if self._dirty and self.cache_file is not None:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            self.cache_file.write_text(json.dumps(self._known), encoding="utf-8")
            self._dirty = False
