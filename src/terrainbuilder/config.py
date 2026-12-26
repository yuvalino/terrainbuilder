"""Text configs (``layers.cfg``, ``.rvmat``) as nested dictionaries.

Values are kept exactly as written: the tile materials repeat texture names of the surface
materials character for character.  Only what these files use is read: classes, ``name = value;``
and ``name[] = {...};`` with nested arrays, quoted and bare strings, numbers and comments.
Preprocessor lines are not supported.
"""
from __future__ import annotations

import os
from pathlib import Path

__all__ = ["ConfigError", "ConfigClass", "load", "parse"]


class ConfigError(ValueError):
    pass


class ConfigClass(dict):
    """A config class: a dict that keeps the entries' order and spelling and finds them without
    regard to case.  Values are ``str``, ``int``, ``float``, ``list`` (arrays) or
    :class:`ConfigClass`."""

    def __init__(self, name: str = "", parent: str = ""):
        super().__init__()
        self.name = name
        self.parent = parent
        self._keys: dict[str, str] = {}

    def __setitem__(self, key, value):
        self._keys.setdefault(key.lower(), key)
        super().__setitem__(self._keys[key.lower()], value)

    def __getitem__(self, key):
        return super().__getitem__(self._keys[key.lower()])

    def __contains__(self, key):
        return isinstance(key, str) and key.lower() in self._keys

    def get(self, key, default=None):
        real = self._keys.get(key.lower()) if isinstance(key, str) else None
        return super().__getitem__(real) if real is not None else default


def _scalar(text: str):
    for conv in (int, float):
        try:
            return conv(text)
        except ValueError:
            pass
    return text


class _Parser:
    def __init__(self, text: str, what: str):
        self.s = text
        self.i = 0
        self.what = what

    def error(self, message: str):
        line = self.s.count("\n", 0, self.i) + 1
        raise ConfigError(f"{self.what}, line {line}: {message}")

    def ws(self) -> None:
        s, n = self.s, len(self.s)
        while self.i < n:
            c = s[self.i]
            if c.isspace():
                self.i += 1
            elif s.startswith("//", self.i):
                j = s.find("\n", self.i)
                self.i = n if j < 0 else j
            elif s.startswith("/*", self.i):
                j = s.find("*/", self.i + 2)
                if j < 0:
                    self.error("comment is not closed")
                self.i = j + 2
            elif c == "#":
                self.error("preprocessor lines are not supported")
            else:
                break

    def ident(self) -> str:
        self.ws()
        j = self.i
        while j < len(self.s) and (self.s[j].isalnum() or self.s[j] == "_"):
            j += 1
        if j == self.i:
            self.error("a name was expected")
        name, self.i = self.s[self.i:j], j
        return name

    def expect(self, ch: str) -> None:
        self.ws()
        if not self.s.startswith(ch, self.i):
            self.error(f"{ch!r} was expected")
        self.i += len(ch)

    def peek(self) -> str:
        self.ws()
        return self.s[self.i:self.i + 1]

    def quoted(self) -> str:
        out = []
        self.i += 1
        while True:
            j = self.s.find('"', self.i)
            if j < 0:
                self.error("string is not closed")
            out.append(self.s[self.i:j])
            self.i = j + 1
            if self.s.startswith('"', self.i):      # "" is a quote inside the string
                out.append('"')
                self.i += 1
            else:
                return "".join(out)

    def value(self, stop: str):
        if self.peek() == '"':
            return self.quoted()
        if self.peek() == "{":
            return self.array()
        j = self.i
        while j < len(self.s) and self.s[j] not in stop and self.s[j] != "\n":
            j += 1
        text, self.i = self.s[self.i:j].strip(), j
        return _scalar(text)

    def array(self) -> list:
        self.expect("{")
        out = []
        while self.peek() != "}":
            if not self.peek():
                self.error("array is not closed")
            out.append(self.value(",}"))
            if self.peek() == ",":
                self.i += 1
        self.i += 1
        return out

    def body(self, cls: ConfigClass, top: bool) -> ConfigClass:
        while True:
            c = self.peek()
            if not c:
                if not top:
                    self.error("class is not closed")
                return cls
            if c == "}":
                if top:
                    self.error("unexpected '}'")
                self.i += 1
                if self.peek() == ";":
                    self.i += 1
                return cls
            if c == ";":
                self.i += 1
                continue
            name = self.ident()
            if name.lower() == "class":
                name, parent = self.ident(), ""
                if self.peek() == ":":
                    self.i += 1
                    parent = self.ident()
                if self.peek() == ";":              # class X;
                    self.i += 1
                    continue
                self.expect("{")
                cls[name] = self.body(ConfigClass(name, parent), False)
            elif name.lower() == "delete":
                self.ident()
                self.expect(";")
            else:
                is_array = self.peek() == "["
                if is_array:
                    self.i += 1
                    self.expect("]")
                self.expect("=")
                cls[name] = self.array() if is_array else self.value(";")
                self.expect(";")


def parse(text: str, what: str = "config") -> ConfigClass:
    return _Parser(text, what).body(ConfigClass(), True)


def load(path) -> ConfigClass:
    """Read a text config file into a :class:`ConfigClass`."""
    data = Path(path).read_bytes()
    if data[:4] == b"\0raP":
        raise ConfigError(f"{os.fspath(path)}: a binarised config; the text form is needed")
    if data[:3] == b"\xef\xbb\xbf":
        data = data[3:]
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    return parse(text, os.fspath(path))
