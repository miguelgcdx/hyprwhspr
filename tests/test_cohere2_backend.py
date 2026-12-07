"""Cohere Transcribe 2.0 backend: variant mapping, load path, transcribe call path and wiring."""
import contextlib
import io
import json
import sys
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
sys.path.insert(0, str(ROOT / "lib" / "src"))

import backend_installer
from backend_utils import (
    COHERE_TRANSCRIBE_2_DEFAULT_MODEL,
    COHERE_TRANSCRIBE_2_IGNORE_PATTERNS,
    COHERE_TRANSCRIBE_2_MODELS,
    LOCAL_INSTALL_BACKENDS,
    cohere_transcribe_2_variant,
)
from backends import BACKENDS
from backends.cohere2_backend import Cohere2Backend, _cached_model_path
from cli import models
from processing_trace import _backend_model

from tests import test_setup_backend_menu as menu_tests

NANO = 'CohereLabs/cohere-transcribe-2.0-nano'
FULL = 'CohereLabs/cohere-transcribe-2.0'


class FakeConfig:
    def __init__(self, values=None):
        self.values = values or {}

    def get_setting(self, key, default=None):
        return self.values.get(key, default)


class FakeManager:
    def __init__(self, config):
        self.config = config
        self.current_model = None
        self.ready = False
        self._last_use_time = 0.0


class FakeInputs(dict):
    """BatchFeature stand-in: .to() returns itself, .get() reads the chunk index."""

    def __init__(self):
        super().__init__(input_features='features', audio_chunk_index=[(0, 0)])
        self.moved_to = None

    def to(self, device, dtype=None):
        self.moved_to = (device, dtype)
        return self


class FakeProcessor:
    def __init__(self, text=' hola mundo '):
        self.requests = []
        self.decoded = []
        self.text = text
        self.inputs = FakeInputs()

    def apply_transcription_request(self, audio, language, transcript_mode):
        self.requests.append({'audio': audio, 'language': language, 'mode': transcript_mode})
        return self.inputs

    def decode(self, output, skip_special_tokens, audio_chunk_index):
        self.decoded.append((output, skip_special_tokens, audio_chunk_index))
        return [self.text]


class FakeModel:
    device = 'cpu'
    dtype = 'float32'

    def __init__(self):
        self.generated = []

    def generate(self, **inputs):
        self.generated.append(inputs)
        return 'token-ids'


def fake_torch_and_transformers(model, processor=None, cuda=False):
    """Stand in for the torch/transformers imports inside the backend."""
    torch = mock.MagicMock()
    torch.cuda.is_available.return_value = cuda
    torch.float32 = 'float32'
    torch.bfloat16 = 'bfloat16'
    loaded = mock.MagicMock()
    loaded.to.return_value = model
    model.eval = mock.MagicMock()
    transformers = mock.MagicMock()
    transformers.AutoModelForSpeechSeq2Seq.from_pretrained.return_value = loaded
    transformers.AutoProcessor.from_pretrained.return_value = processor or FakeProcessor()
    return torch, transformers, mock.patch.dict(sys.modules, {'torch': torch, 'transformers': transformers})


class VariantMappingTests(unittest.TestCase):
    def test_variants_map_to_model_ids(self):
        self.assertEqual(COHERE_TRANSCRIBE_2_MODELS['nano'][0], NANO)
        self.assertEqual(COHERE_TRANSCRIBE_2_MODELS['full'][0], FULL)

    def test_parse_defaults_normalizes_and_rejects(self):
        for value, expected in ((None, 'nano'), ('', 'nano'), ('nano', 'nano'), ('full', 'full'),
                                (' FULL ', 'full'), ('large', None), (3, None)):
            with self.subTest(value=value):
                self.assertEqual(cohere_transcribe_2_variant(value), expected)

    def test_schema_and_defaults_agree(self):
        schema = json.loads((ROOT / 'share' / 'config.schema.json').read_text())['properties']
        self.assertEqual(set(schema['cohere_transcribe_2_model']['enum']), set(COHERE_TRANSCRIBE_2_MODELS))
        self.assertEqual(schema['cohere_transcribe_2_model']['default'], COHERE_TRANSCRIBE_2_DEFAULT_MODEL)
        self.assertEqual(schema['cohere_transcribe_2_transcript_mode']['enum'], ['verbatim', 'clean'])
        self.assertEqual(schema['cohere_transcribe_2_transcript_mode']['default'], 'verbatim')
        self.assertIn('cohere-transcribe-2', schema['transcription_backend']['enum'])
        self.assertIn('cohere-transcribe-2', LOCAL_INSTALL_BACKENDS)
        self.assertIs(BACKENDS['cohere-transcribe-2'], Cohere2Backend)

    def test_processing_trace_names_the_configured_model(self):
        config = FakeConfig({'transcription_backend': 'cohere-transcribe-2'})
        self.assertEqual(_backend_model(config, 'cohere-transcribe-2'), NANO)
        config.values['cohere_transcribe_2_model'] = 'full'
        self.assertEqual(_backend_model(config, 'cohere-transcribe-2'), FULL)
        self.assertEqual(_backend_model(config, 'cohere-transcribe'), 'CohereLabs/cohere-transcribe-03-2026')


class InitializeTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch('backends.cohere2_backend._cached_model_path', side_effect=lambda mid: f'/cached/{mid}')
        self.cached = patcher.start()
        self.addCleanup(patcher.stop)
        out = contextlib.redirect_stdout(io.StringIO())
        out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)

    def _init(self, values=None, cuda=False):
        backend = Cohere2Backend(FakeManager(FakeConfig(values)))
        model = FakeModel()
        torch, transformers, patch = fake_torch_and_transformers(model, cuda=cuda)
        with patch:
            ok = backend.initialize()
        return backend, ok, torch, transformers

    def test_default_loads_nano_natively_in_float32_on_cpu(self):
        backend, ok, _, transformers = self._init()
        self.assertTrue(ok)
        self.cached.assert_called_once_with(NANO)
        load = transformers.AutoModelForSpeechSeq2Seq.from_pretrained
        self.assertEqual(load.call_args.args, (f'/cached/{NANO}',))
        self.assertEqual(load.call_args.kwargs['dtype'], 'float32')
        self.assertNotIn('trust_remote_code', load.call_args.kwargs)
        self.assertNotIn('token', load.call_args.kwargs)
        load.return_value.to.assert_called_once_with('cpu')
        self.assertNotIn('trust_remote_code', transformers.AutoProcessor.from_pretrained.call_args.kwargs)
        self.assertEqual(backend.current_model, NANO)
        self.assertTrue(backend.ready)

    def test_full_variant_on_cuda_uses_bfloat16(self):
        _, ok, _, transformers = self._init({'cohere_transcribe_2_model': 'full'}, cuda=True)
        self.assertTrue(ok)
        self.cached.assert_called_once_with(FULL)
        load = transformers.AutoModelForSpeechSeq2Seq.from_pretrained
        self.assertEqual(load.call_args.kwargs['dtype'], 'bfloat16')
        load.return_value.to.assert_called_once_with('cuda')

    def test_only_a_cuda_model_reloads_after_long_idle(self):
        cpu, _, _, _ = self._init()
        self.assertFalse(cpu.reinit_on_idle)
        gpu, _, _, _ = self._init(cuda=True)
        self.assertTrue(gpu.reinit_on_idle)

    def test_explicit_float32_dtype_and_cpu_device_are_honoured(self):
        _, ok, _, transformers = self._init(
            {'cohere_transcribe_device': 'cpu', 'cohere_transcribe_dtype': 'bfloat16'}, cuda=True)
        self.assertTrue(ok)
        load = transformers.AutoModelForSpeechSeq2Seq.from_pretrained
        self.assertEqual(load.call_args.kwargs['dtype'], 'float32')
        load.return_value.to.assert_called_once_with('cpu')

    def test_unknown_variant_fails_without_loading(self):
        backend, ok, _, transformers = self._init({'cohere_transcribe_2_model': 'large'})
        self.assertFalse(ok)
        self.cached.assert_not_called()
        transformers.AutoModelForSpeechSeq2Seq.from_pretrained.assert_not_called()
        self.assertFalse(backend.ready)

    def test_missing_snapshot_fails_and_stays_unloaded(self):
        self.cached.side_effect = OSError('not cached')
        backend, ok, _, _ = self._init()
        self.assertFalse(ok)
        self.assertFalse(backend.is_loaded)

    def test_bad_language_is_reported_without_failing(self):
        backend = Cohere2Backend(FakeManager(FakeConfig({
            'language': 'sv', 'secondary_language': 'no', 'secondary_shortcut': 'SUPER+ALT+I'})))
        reported = []
        backend._reject_language = lambda language, setting: reported.append((language, setting))
        _, _, patch = fake_torch_and_transformers(FakeModel())
        with patch:
            self.assertTrue(backend.initialize())
        self.assertEqual(reported, [('sv', 'language'), ('no', 'secondary_language')])

    def test_reinitialize_reloads_and_failure_leaves_it_unloaded(self):
        backend, _, _, _ = self._init()
        model = FakeModel()
        _, _, patch = fake_torch_and_transformers(model)
        with patch, mock.patch('backends.cohere2_backend.release_memory') as release:
            self.assertTrue(backend.reinitialize())
        release.assert_called_once()
        self.assertIs(backend._model, model)
        self.cached.side_effect = OSError('gone')
        _, _, patch = fake_torch_and_transformers(FakeModel())
        with patch, mock.patch('backends.cohere2_backend.release_memory'):
            self.assertFalse(backend.reinitialize())
        self.assertFalse(backend.is_loaded)
        self.assertIsNone(backend._processor)

    def test_snapshot_resolution_is_local_only(self):
        self.cached.side_effect = None
        hub = mock.MagicMock()
        hub.snapshot_download.return_value = '/snap'
        with mock.patch.dict(sys.modules, {'huggingface_hub': hub}):
            self.assertEqual(_cached_model_path(FULL), '/snap')
        hub.snapshot_download.assert_called_once_with(
            FULL, local_files_only=True, ignore_patterns=list(COHERE_TRANSCRIBE_2_IGNORE_PATTERNS))


class TranscribeTests(unittest.TestCase):
    def _backend(self, values=None):
        backend = Cohere2Backend(FakeManager(FakeConfig(values)))
        backend._model = FakeModel()
        backend._processor = FakeProcessor()
        return backend

    def _transcribe(self, backend, audio=None, sample_rate=16000, language_override=None):
        torch = mock.MagicMock()
        audio = np.zeros(16000, dtype=np.float32) if audio is None else audio
        with mock.patch.dict(sys.modules, {'torch': torch}), \
                mock.patch('desktop_notify.notify') as notify, \
                contextlib.redirect_stdout(io.StringIO()):
            text = backend.transcribe(audio, sample_rate=sample_rate, language_override=language_override)
        return text, notify

    def test_unset_language_auto_detects(self):
        backend = self._backend()
        text, _ = self._transcribe(backend)
        self.assertEqual(text, 'hola mundo')
        request = backend._processor.requests[0]
        self.assertIsNone(request['language'])
        self.assertEqual(request['mode'], 'verbatim')
        self.assertEqual(backend._processor.inputs.moved_to, ('cpu', 'float32'))
        self.assertEqual(backend._model.generated, [dict(backend._processor.inputs)])
        self.assertEqual(backend._processor.decoded, [('token-ids', True, [(0, 0)])])

    def test_configured_language_and_override_pass_through(self):
        backend = self._backend({'language': 'ES'})
        self._transcribe(backend)
        self._transcribe(backend, language_override='pt')
        self.assertEqual([r['language'] for r in backend._processor.requests], ['es', 'pt'])

    def test_clean_transcript_mode_is_forwarded_and_junk_falls_back(self):
        backend = self._backend({'cohere_transcribe_2_transcript_mode': 'clean'})
        self._transcribe(backend)
        backend.config.values['cohere_transcribe_2_transcript_mode'] = 'tidy'
        self._transcribe(backend)
        self.assertEqual([r['mode'] for r in backend._processor.requests], ['clean', 'verbatim'])

    def test_unsupported_language_refuses_and_notifies_once(self):
        backend = self._backend({'language': 'sv'})
        text, notify = self._transcribe(backend)
        self.assertEqual(text, '')
        self.assertEqual(backend._processor.requests, [])
        self.assertEqual(notify.call_count, 1)
        _, notify = self._transcribe(backend)
        self.assertEqual(notify.call_count, 0)

    def test_other_sample_rates_are_resampled_to_16k(self):
        backend = self._backend()
        self._transcribe(backend, audio=np.zeros(48000, dtype=np.float32), sample_rate=48000)
        audio = backend._processor.requests[0]['audio']
        self.assertEqual(len(audio), 16000)
        self.assertEqual(audio.dtype, np.float32)

    def test_inference_error_returns_empty_text(self):
        backend = self._backend()
        backend._model.generate = mock.Mock(side_effect=RuntimeError('boom'))
        with contextlib.redirect_stderr(io.StringIO()):
            text, _ = self._transcribe(backend)
        self.assertEqual(text, '')

    def test_uninitialized_backend_returns_empty_text(self):
        backend = Cohere2Backend(FakeManager(FakeConfig()))
        text, _ = self._transcribe(backend)
        self.assertEqual(text, '')


class InstallAndModelCommandTests(unittest.TestCase):
    def _venv(self, tmp):
        venv = Path(tmp) / 'venv'
        (venv / 'bin').mkdir(parents=True)
        (venv / 'bin' / 'python').touch()
        return venv

    def test_download_fetches_the_variant_repo(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(backend_installer, 'VENV_DIR', self._venv(tmp)), \
                mock.patch.object(backend_installer, 'run_command') as run:
            self.assertEqual(backend_installer.download_cohere_transcribe_2_model('full'), (True, None))
        env = run.call_args.kwargs['env']
        self.assertEqual(env['HYPRWHSPR_MODEL_ID'], FULL)
        # The offline load must skip exactly what the download skipped.
        self.assertEqual(json.loads(env['HYPRWHSPR_IGNORE_PATTERNS']), list(COHERE_TRANSCRIBE_2_IGNORE_PATTERNS))
        self.assertEqual(env.get('HF_TOKEN'), os.environ.get('HF_TOKEN'))  # ungated: no token added
        self.assertNotIn('timeout', run.call_args.kwargs)

    def test_download_rejects_unknown_variant_without_running(self):
        with mock.patch.object(backend_installer, 'run_command') as run:
            ok, diagnostic = backend_installer.download_cohere_transcribe_2_model('large')
        self.assertFalse(ok)
        self.assertIn('nano, full', diagnostic)
        run.assert_not_called()

    def _install(self, execute=None, download=(True, None), variant='full'):
        states = []
        with (
            mock.patch.object(backend_installer, 'HYPRWHSPR_ROOT', str(ROOT)),
            mock.patch.object(backend_installer, 'init_state'),
            mock.patch.object(backend_installer, '_check_mise_active', return_value=False),
            mock.patch.object(backend_installer, 'get_state', return_value=''),
            mock.patch.object(backend_installer, 'execute_dependency_plan', side_effect=execute) as plan,
            mock.patch.object(backend_installer, '_configured_cohere_transcribe_2_variant', return_value=variant),
            mock.patch.object(backend_installer, 'download_cohere_transcribe_2_model',
                              return_value=download) as fetch,
            mock.patch.object(backend_installer, 'download_cohere_transcribe_model') as old_fetch,
            mock.patch.object(backend_installer, 'set_install_state',
                              side_effect=lambda state, error=None: states.append((state, error))),
        ):
            ok = backend_installer.install_backend('cohere-transcribe-2')
        return ok, states, plan, fetch, old_fetch

    def test_install_uses_its_own_plan_and_downloads_the_configured_variant(self):
        ok, states, plan, fetch, old_fetch = self._install()
        self.assertTrue(ok)
        self.assertEqual(plan.call_args.args[0].manifest.name, 'requirements-cohere-transcribe-2.txt')
        fetch.assert_called_once_with('full')
        old_fetch.assert_not_called()
        self.assertIn(('completed', None), states)

    def test_dependency_failure_prevents_model_download(self):
        ok, states, _, fetch, _ = self._install(execute=RuntimeError('git not found'))
        self.assertFalse(ok)
        fetch.assert_not_called()
        self.assertTrue(any(s == 'failed' and 'git not found' in (e or '') for s, e in states))

    def test_download_failure_records_failed(self):
        ok, states, _, _, _ = self._install(download=(False, 'traceback'))
        self.assertFalse(ok)
        self.assertIn(('failed', 'traceback'), states)
        self.assertNotIn(('completed', None), states)

    def _command(self, action, model=None, values=None):
        settings = {'transcription_backend': 'cohere-transcribe-2', **(values or {})}
        config = FakeConfig(settings)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(models, 'ConfigManager', return_value=config), \
                mock.patch.object(models, 'VENV_DIR', self._venv(tmp)), \
                mock.patch.object(models, '_download_cohere_2', return_value=(True, None)) as fetch, \
                mock.patch.object(models, '_download_cohere') as old_fetch, \
                mock.patch.object(models, 'set_install_state'), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            ok = models.model_command(action, model)
        return ok, fetch, old_fetch, out.getvalue()

    def test_model_download_uses_configured_or_explicit_variant(self):
        ok, fetch, old_fetch, _ = self._command('download')
        self.assertTrue(ok)
        fetch.assert_called_once_with('nano')
        old_fetch.assert_not_called()
        ok, fetch, _, out = self._command('download', 'full')
        self.assertTrue(ok)
        fetch.assert_called_once_with('full')
        self.assertIn('not selected', out)

    def test_model_download_rejects_unknown_variant(self):
        ok, fetch, _, _ = self._command('download', 'large')
        self.assertFalse(ok)
        fetch.assert_not_called()

    def test_model_list_marks_selected_variant(self):
        ok, _, _, out = self._command('list', values={'cohere_transcribe_2_model': 'full'})
        self.assertTrue(ok)
        self.assertIn(NANO, out)
        self.assertIn(f'{FULL}  (~4.3 GB)  (selected)', out)


class SetupMenuTests(unittest.TestCase):
    """Cohere submenu: 2.0 variants beside 03-2026."""

    _select = menu_tests.BackendMenuTests._select

    def test_fresh_cohere_choice_defaults_to_nano(self):
        result, asked = self._select(None, ['3', None])
        self.assertEqual(result, ('cohere-transcribe-2', False, False, 'nano'))
        self.assertEqual(asked[1], ('Select Cohere', '1'))

    def test_cohere_03_2026_stays_selectable(self):
        result, _ = self._select(None, ['3', '3'])
        self.assertEqual(result, ('cohere-transcribe', False, False, None))

    def test_switching_variant_is_not_a_reinstall(self):
        result, asked = self._select('cohere-transcribe-2', ['3', '2'])
        self.assertEqual(result, ('cohere-transcribe-2', False, False, 'full'))
        self.assertNotIn('Reinstall backend?', [prompt for prompt, _ in asked])

    def test_same_variant_offers_reinstall_and_defaults_to_it(self):
        result, asked = self._select('cohere-transcribe-2', ['3', None],
                                     settings={'cohere_transcribe_2_model': 'full'})
        self.assertEqual(asked[1], ('Select Cohere', '2'))
        self.assertEqual(result, ('cohere-transcribe-2', False, True, 'full'))

    def test_switching_from_03_2026_rebuilds(self):
        result, _ = self._select('cohere-transcribe', ['3', '1'])
        self.assertEqual(result, ('cohere-transcribe-2', False, True, 'nano'))


if __name__ == '__main__':
    unittest.main()
