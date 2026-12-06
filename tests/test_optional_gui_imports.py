"""Core modules must import without GTK, layer-shell, GPU libraries or a desktop session.

GUI and GPU packages are optional extras; a top-level import of one in a core
module breaks the service and the test suite on machines without it. Import
those packages lazily inside the function that needs them.
"""
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Optional at runtime: GTK and layer-shell come through gi; the rest are GPU/backend extras.
OPTIONAL_PACKAGES = (
    "gi", "gi.repository", "torch", "onnxruntime", "onnx_asr", "pywhispercpp",
    "faster_whisper", "ctranslate2", "transformers", "nemo",
)

# Required runtime packages the test suite mocks; stubbed when not installed.
REQUIRED_PACKAGES = (
    "sounddevice", "soxr", "soundfile", "evdev", "evdev.ecodes", "pyperclip", "pyudev", "pulsectl",
)

_PROBE = """
import importlib, importlib.util, sys, traceback
from unittest import mock
for name in {required!r}:
    try:
        present = importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        present = False
    if not present:
        sys.modules[name] = mock.MagicMock(name=name)
for name in {optional!r}:
    sys.modules[name] = None
sys.path[:0] = [{lib!r}, {src!r}]
failed = []
for module in sys.argv[1:]:
    try:
        importlib.import_module(module)
    except BaseException:
        failed.append(module + ":\\n" + traceback.format_exc(limit=3))
print("\\n".join(failed))
sys.exit(1 if failed else 0)
"""


# Entry scripts that only run inside a prepared environment.
SCRIPTS = {"__init__", "managed_backend"}


def core_modules():
    modules = sorted(p.stem for p in (ROOT / "lib" / "src").glob("*.py") if p.stem not in SCRIPTS)
    return ["main", "cli"] + modules


class OptionalGuiImportTests(unittest.TestCase):
    def test_core_modules_import_without_gui_gpu_or_desktop(self):
        env = {k: v for k, v in os.environ.items()
               if k not in ("WAYLAND_DISPLAY", "DISPLAY", "HYPRLAND_INSTANCE_SIGNATURE")}
        probe = _PROBE.format(optional=OPTIONAL_PACKAGES, required=REQUIRED_PACKAGES,
                              lib=str(ROOT / "lib"), src=str(ROOT / "lib" / "src"))
        result = subprocess.run([sys.executable, "-c", probe, *core_modules()],
                                capture_output=True, text=True, env=env, cwd=ROOT, timeout=120,
                                check=False)
        self.assertEqual(
            result.returncode, 0,
            "These modules import an optional GUI/GPU package at module level; "
            "move the import inside the function that needs it:\n"
            + result.stdout + result.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
