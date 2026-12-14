"""Config snippets in docs/ use real keys and, for enums, real values.

Checks the top-level keys of every ```json/```jsonc block against
share/config.schema.json, so a renamed or removed key cannot linger in the docs.
"""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Top-level keys of snippets that configure something other than hyprwhspr.
FOREIGN_KEYS = {"custom/hyprwhspr": "Waybar module"}

KEY_LINE = re.compile(r'\s*"([^"]+)"\s*:\s*(.*)')
STRING = re.compile(r'"(?:\\.|[^"\\])*"')
SCALAR = re.compile(r'^("(?:\\.|[^"\\])*"|-?\d+(?:\.\d+)?|true|false|null)\s*,?\s*$')


def config_snippets():
    """Yield (page, key, raw value) for each top-level key in json/jsonc blocks."""
    for page in sorted((ROOT / "docs").rglob("*.md")):
        fence, depth = None, 0
        for line in page.read_text(encoding="utf-8").splitlines():
            if line.lstrip().startswith("```"):
                fence = None if fence is not None else line.strip()[3:].strip()
                depth = 0
                continue
            if fence not in ("json", "jsonc"):
                continue
            code = re.sub(r"\s//.*|^\s*//.*", "", line)
            match = KEY_LINE.match(code)
            if match and depth == 1:
                yield page.relative_to(ROOT), match.group(1), match.group(2).strip()
            bare = STRING.sub('""', code)
            depth += bare.count("{") + bare.count("[") - bare.count("}") - bare.count("]")


class DocsConfigSnippetTests(unittest.TestCase):
    def setUp(self):
        schema = json.loads((ROOT / "share" / "config.schema.json").read_text(encoding="utf-8"))
        self.properties = schema["properties"]
        self.patterns = [re.compile(p) for p in schema.get("patternProperties", {})]

    def test_snippet_keys_and_enum_values_match_schema(self):
        snippets = list(config_snippets())
        self.assertGreater(len(snippets), 50, "docs snippet extraction found too few keys")
        failures = []
        for page, key, raw in snippets:
            if key in FOREIGN_KEYS or any(p.match(key) for p in self.patterns):
                continue
            spec = self.properties.get(key)
            if spec is None:
                failures.append(f"{page}: unknown config key {key!r}")
                continue
            scalar = SCALAR.match(raw)
            if "enum" in spec and scalar:
                value = json.loads(scalar.group(1))
                if value not in spec["enum"]:
                    failures.append(f"{page}: {key}={value!r} not in schema enum {spec['enum']}")
        self.assertEqual(failures, [], "Fix the docs snippet or share/config.schema.json")


if __name__ == "__main__":
    unittest.main()
