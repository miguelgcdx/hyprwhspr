"""Read the Settings pronunciation dictionary for local pill display."""

import json
import os
import stat
import unicodedata
from pathlib import Path


_MAX_FILE_BYTES = 384 * 1024
_MAX_PREVIEW_LENGTH = 16 * 1024
_DEFAULT_ENTRIES = (("Omachi", "Omarchy"), ("Omarchi", "Omarchy"))


def _fold(text):
    folded = text.casefold()
    if len(folded) == len(text):
        return folded

    # Keep text positions stable for literal matching, as Qt's comparison does.
    characters = []
    for character in text:
        folded = character.casefold()
        if len(folded) != 1:
            lowercase = character.lower()
            folded = lowercase if len(lowercase) == 1 else character
        characters.append(folded)
    return "".join(characters)


def _is_word(character):
    return character == "_" or unicodedata.category(character)[0] in "LMN"


def _valid_term(term):
    return (
        isinstance(term, str)
        and bool(term)
        and len(term) <= 128
        and term.strip() == term
        and len(term.encode("utf-16-le")) <= 256
        and not any(unicodedata.category(char) in ("Cc", "Zl", "Zp") for char in term)
    )


class PreviewDictionary:
    def __init__(self, path=None):
        self._path = Path(path) if path else None
        self._aliases = {}

    def _read_entries(self):
        try:
            fd = os.open(self._path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        except FileNotFoundError:
            return _DEFAULT_ENTRIES

        with os.fdopen(fd, "rb") as file:
            info = os.fstat(file.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_FILE_BYTES:
                return ()
            payload = file.read(_MAX_FILE_BYTES + 1)
        if len(payload) > _MAX_FILE_BYTES:
            return ()
        rows = json.loads(payload.decode("utf-8"))
        if not isinstance(rows, list) or len(rows) > 256:
            return ()

        entries = []
        for row in rows:
            if not isinstance(row, dict) or row.keys() != {"heard", "spelling"}:
                return ()
            heard, spelling = row["heard"], row["spelling"]
            if not _valid_term(heard) or not _valid_term(spelling):
                return ()
            entries.append((heard, spelling))
        return entries

    def refresh(self):
        self._aliases = {}
        if self._path is None or not self._path.is_absolute():
            return

        aliases = {}
        seen = set()
        try:
            for heard, spelling in self._read_entries():
                term = _fold(heard)
                if term in seen:
                    return
                seen.add(term)
                aliases.setdefault(term[0], []).append((term, spelling))
        except (OSError, ValueError, RecursionError):
            return
        for group in aliases.values():
            group.sort(key=lambda entry: len(entry[0]), reverse=True)
        self._aliases = aliases

    def apply(self, text):
        if not self._aliases or not text or len(text) > _MAX_PREVIEW_LENGTH:
            return text

        folded = _fold(text)
        parts = []
        copied = 0
        position = 0
        while position < len(text):
            group = self._aliases.get(folded[position])
            if group and (position == 0 or not _is_word(text[position - 1])):
                for term, spelling in group:
                    end = position + len(term)
                    if folded.startswith(term, position) and (
                        end == len(text) or not _is_word(text[end])
                    ):
                        parts.extend((text[copied:position], spelling))
                        copied = position = end
                        break
                else:
                    position += 1
            else:
                position += 1
        if not parts:
            return text
        parts.append(text[copied:])
        return "".join(parts)
