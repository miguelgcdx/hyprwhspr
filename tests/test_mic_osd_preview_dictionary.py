import json
import os
import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from mic_osd.preview_dictionary import PreviewDictionary


class PreviewDictionaryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "pronunciation-dictionary.json"
        self.dictionary = PreviewDictionary(self.path)

    def write_entries(self, *entries):
        self.path.write_text(json.dumps([
            {"heard": heard, "spelling": spelling} for heard, spelling in entries
        ]), encoding="utf-8")

    def test_longest_literal_match_preserves_boundaries_and_does_not_reapply(self):
        self.write_entries(
            ("marchi", "Omarchy"), ("marchi linux", "Omarchy Linux"),
            ("Omarchy", "other"), ("straße", "Street"),
        )
        self.dictionary.refresh()
        original = "MARCHI Linux, marchi! marchi2 x_marchi marçhi marchi\u0301 STRAẞE C++"
        expected = "Omarchy Linux, Omarchy! marchi2 x_marchi marçhi marchi\u0301 Street C++"
        self.assertEqual(self.dictionary.apply(original), expected)
        self.assertEqual(self.dictionary.apply("marchi li"), "Omarchy li")
        self.assertEqual(self.dictionary.apply("marching"), "marching")

    def test_opt_in_defaults_and_snapshot_refresh(self):
        disabled = PreviewDictionary()
        disabled.refresh()
        self.assertEqual(disabled.apply("Omachi"), "Omachi")

        self.dictionary.refresh()
        self.assertEqual(self.dictionary.apply("Omachi and Omarchi"), "Omarchy and Omarchy")
        self.write_entries(("marchi", "Omarchy"))
        self.assertEqual(self.dictionary.apply("marchi"), "marchi")
        self.dictionary.refresh()
        self.assertEqual(self.dictionary.apply("marchi"), "Omarchy")
        self.write_entries()
        self.dictionary.refresh()
        self.assertEqual(self.dictionary.apply("marchi and Omachi"), "marchi and Omachi")

    def test_invalid_store_fails_open_and_discards_old_rules(self):
        self.write_entries(("marchi", "Omarchy"))
        self.dictionary.refresh()
        self.assertEqual(self.dictionary.apply("marchi"), "Omarchy")
        for payload in (
            b"[",
            b"[" * 2000,
            b"x" * (384 * 1024 + 1),
            b'[{"heard":"marchi","spelling":"\\ud800"}]',
            b'[{"heard":"marchi","spelling":"Omarchy"},{"heard":"MARCHI","spelling":"Other"}]',
        ):
            with self.subTest(size=len(payload), start=payload[:30]):
                self.path.write_bytes(payload)
                self.dictionary.refresh()
                self.assertEqual(self.dictionary.apply("marchi and Omachi"), "marchi and Omachi")

    def test_symlink_and_fifo_are_ignored(self):
        self.path.symlink_to(self.path.with_suffix(".missing"))
        self.dictionary.refresh()
        self.assertEqual(self.dictionary.apply("Omachi"), "Omachi")
        self.path.unlink()
        os.mkfifo(self.path)
        self.dictionary.refresh()
        self.assertEqual(self.dictionary.apply("Omachi"), "Omachi")


if __name__ == "__main__":
    unittest.main()
