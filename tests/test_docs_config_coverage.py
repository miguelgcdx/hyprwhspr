"""Every user-settable config key is named on a docs/ page.

ConfigManager.default_config and share/config.schema.json are kept in sync by
test_config_schema_sync; this closes the third side of that contract.
"""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Keys users never set by hand, with the reason.
UNDOCUMENTED = {
    "audio_device_vendor_id": "written by setup/device selection from udev",
    "audio_device_model_id": "written by setup/device selection from udev",
    "rest_api_provider": "written by setup when the REST provider is chosen",
    "rest_audio_format": "unused; REST uploads are always WAV",
}


class DocsConfigCoverageTests(unittest.TestCase):
    def test_every_schema_key_is_documented(self):
        schema = json.loads((ROOT / "share" / "config.schema.json").read_text(encoding="utf-8"))
        docs = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "docs").rglob("*.md"))
        missing = sorted(
            key for key in schema["properties"]
            if not key.startswith("$") and key not in UNDOCUMENTED
            and not re.search(rf"\b{re.escape(key)}\b", docs)
        )
        self.assertEqual(
            missing, [],
            "Config keys absent from docs/: add each to the docs page for its feature, "
            "or to UNDOCUMENTED here if users never set it by hand.")

    def test_undocumented_allowlist_has_no_dead_entries(self):
        schema = json.loads((ROOT / "share" / "config.schema.json").read_text(encoding="utf-8"))
        self.assertEqual(sorted(set(UNDOCUMENTED) - set(schema["properties"])), [])


if __name__ == "__main__":
    unittest.main()
