"""Every `hyprwhspr ...` command shown in docs/ parses with the real CLI parser."""
import argparse
import contextlib
import importlib.util
import io
import re
import shlex
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
CLI_SPEC = importlib.util.spec_from_file_location("hyprwhspr_cli_docs", ROOT / "lib" / "cli.py")
cli = importlib.util.module_from_spec(CLI_SPEC)
CLI_SPEC.loader.exec_module(cli)

SHELL_LANGS = {"", "bash", "sh", "shell", "console"}
INLINE = re.compile(r"`((?:\./bin/)?hyprwhspr [^`]+)`")
COMMAND = re.compile(r"^(?:\$ )?(?:\S*/)?hyprwhspr(?:\s+(.*))?$")
PLACEHOLDER = re.compile(r"^[\[<].*[\]>]$")


class _Captured(Exception):
    pass


def real_parser():
    captured = {}

    def capture(parser, *_args, **_kwargs):
        captured["parser"] = parser
        raise _Captured

    with mock.patch.object(argparse.ArgumentParser, "parse_args", capture), \
            contextlib.suppress(_Captured):
        cli.main()
    return captured["parser"]


def documented_commands():
    for page in sorted((ROOT / "docs").rglob("*.md")):
        text = page.read_text(encoding="utf-8")
        lines, fence = [], None
        for line in text.splitlines():
            if line.lstrip().startswith("```"):
                fence = None if fence is not None else line.strip()[3:].strip()
            elif fence in SHELL_LANGS:
                lines.append((line, False))
        # Inline mentions may name a command without its arguments.
        lines += [(line, True) for line in INLINE.findall(text)]
        for line, inline in lines:
            line = re.split(r"\s#", line)[0].strip()
            for part in re.split(r"\s*(?:&&|\|\||;|\|)\s*", line):
                match = COMMAND.match(part.strip())
                if match:
                    yield page.relative_to(ROOT), part.strip(), match.group(1) or "", inline


class DocsCliCommandTests(unittest.TestCase):
    def test_documented_commands_parse(self):
        parser = real_parser()
        failures = []
        commands = list(documented_commands())
        self.assertGreater(len(commands), 20, "docs command extraction found too few commands")
        for page, shown, args, inline in commands:
            tokens = [t for t in shlex.split(args) if not PLACEHOLDER.match(t)]
            stderr = io.StringIO()
            try:
                with contextlib.redirect_stderr(stderr):
                    parser.parse_args(tokens)
            except SystemExit as exit_:
                error = stderr.getvalue().strip().splitlines()[-1]
                if exit_.code and not (inline and "arguments are required" in error):
                    failures.append(f"{page}: `{shown}`: {error}")
        self.assertEqual(failures, [], "Docs show commands the CLI rejects; fix the docs or lib/cli.py")


if __name__ == "__main__":
    unittest.main()
