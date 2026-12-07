"""
Cohere Transcribe 2.0 transcription backend (transformers).

Runs CohereLabs/cohere-transcribe-2.0-nano or CohereLabs/cohere-transcribe-2.0
through the native transformers architecture (no trust_remote_code), on CUDA
(bfloat16) or CPU (float32). Kept apart from the 03-2026 backend because the
two need incompatible transformers releases and so separate environments.
"""

import time
from typing import Optional

try:
    from ..service_log import log
except ImportError:
    from service_log import log

try:
    from ..dependencies import require_package
except ImportError:
    from dependencies import require_package

np = require_package('numpy')

try:
    from ..backend_utils import (COHERE_LANGUAGES, COHERE_TRANSCRIBE_2_IGNORE_PATTERNS,
                                 COHERE_TRANSCRIBE_2_MODELS, cohere_transcribe_2_variant,
                                 release_memory)
except ImportError:
    from backend_utils import (COHERE_LANGUAGES, COHERE_TRANSCRIBE_2_IGNORE_PATTERNS,
                               COHERE_TRANSCRIBE_2_MODELS, cohere_transcribe_2_variant,
                               release_memory)

from .base import TranscriptionBackend
from .cohere_backend import _quiet_loader_output


SAMPLE_RATE = 16000
TRANSCRIPT_MODES = ('verbatim', 'clean')


def _cached_model_path(model_id):
    from huggingface_hub import snapshot_download

    # Weights are fetched by setup or `hyprwhspr model download`; the service
    # never reaches the Hub, so a missing snapshot fails fast instead.
    return snapshot_download(model_id, local_files_only=True,
                             ignore_patterns=list(COHERE_TRANSCRIBE_2_IGNORE_PATTERNS))


class Cohere2Backend(TranscriptionBackend):
    """Transformers backend; CUDA context needs a refresh after long idle."""

    # Only a CUDA context goes stale over a long idle; reloading the CPU model
    # would just add seconds to the next dictation.
    @property
    def reinit_on_idle(self):
        return self._device == 'cuda'

    name = 'cohere-transcribe-2'
    loads_in_background = True

    def __init__(self, manager):
        super().__init__(manager)
        self._device = None
        self._model = None
        self._processor = None
        self._rejected_languages = set()  # unsupported codes already reported

    def _model_id(self) -> Optional[str]:
        value = self.config.get_setting('cohere_transcribe_2_model', None)
        variant = cohere_transcribe_2_variant(value)
        if variant is None:
            log(f"ERROR: cohere_transcribe_2_model '{value}' is not one of: "
                f"{', '.join(COHERE_TRANSCRIBE_2_MODELS)}")
            return None
        return COHERE_TRANSCRIBE_2_MODELS[variant][0]

    def _load(self, model_id) -> None:
        """Load processor and model for the configured device and dtype."""
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        # Shares the 03-2026 device/dtype settings: same semantics, and only
        # one Cohere backend can be active at a time.
        device = self.config.get_setting('cohere_transcribe_device', 'auto')
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        dtype_setting = self.config.get_setting('cohere_transcribe_dtype', 'bfloat16')
        if device == 'cuda' and dtype_setting in ('float16', 'bfloat16'):
            dtype = torch.bfloat16
        else:
            dtype = torch.float32

        self._device = device
        log(f'[BACKEND] Loading {model_id} (device={device}, dtype={dtype})')
        model_path = _cached_model_path(model_id)
        with _quiet_loader_output():
            self._processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
            self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
                model_path, dtype=dtype, local_files_only=True).to(device)
        self._model.eval()

    def initialize(self) -> bool:
        """Configure Cohere Transcribe 2.0 backend (transformers, CUDA/CPU)"""
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor  # noqa: F401
        except ImportError:
            log('ERROR: cohere-transcribe-2 dependencies not installed. '
                'Run: hyprwhspr setup and select Cohere Transcribe 2.0')
            return False

        model_id = self._model_id()
        if model_id is None:
            return False
        try:
            self._load(model_id)
            log(f'[BACKEND] Cohere Transcribe 2.0 ready ({model_id})')
        except Exception as e:
            self.unload()
            log(f'ERROR: Failed to load Cohere Transcribe 2.0 model: {e}')
            log('       Download it with: hyprwhspr model download')
            return False

        # Report a broken language at startup, never failing init over it.
        checked = ['language']
        if self.config.get_setting('secondary_shortcut', None):
            checked.append('secondary_language')
        for setting in checked:
            value = (self.config.get_setting(setting, None) or '').lower()
            if value and value not in COHERE_LANGUAGES:
                self._reject_language(value, setting)

        self.current_model = model_id
        self.ready = True
        self._last_use_time = time.monotonic()
        return True

    def _reject_language(self, language: str, setting: str) -> None:
        """Report an unsupported language; the model would only raise on it."""
        supported = ' '.join(COHERE_LANGUAGES)
        log(f"[ERROR] cohere-transcribe-2 does not support {setting} '{language}'")
        log(f"        supported: {supported} (or unset to auto-detect)")

        if language in self._rejected_languages:
            return
        self._rejected_languages.add(language)
        try:
            from desktop_notify import notify
            notify("hyprwhspr",
                   f"Unsupported language '{language}' for Cohere Transcribe 2.0.\n"
                   f"Supported: {supported}, or unset to auto-detect",
                   urgency="critical")
        except Exception:
            pass  # Best effort notification

    def transcribe(self, audio_data: np.ndarray, sample_rate: int = SAMPLE_RATE,
                   language_override: Optional[str] = None) -> str:
        """Transcribe using Cohere Transcribe 2.0 (transformers)."""
        if self._model is None or self._processor is None:
            log('[ERROR] Cohere Transcribe 2.0 model not initialized')
            return ''

        language = language_override if language_override is not None else self.config.get_setting('language', None)
        # None lets the model detect the language; the card advises an explicit
        # code for clips under ~4 s when it is known.
        language = (language or '').lower() or None
        if language is not None and language not in COHERE_LANGUAGES:
            self._reject_language(language, 'language')
            return ''

        mode = self.config.get_setting('cohere_transcribe_2_transcript_mode', 'verbatim')
        if mode not in TRANSCRIPT_MODES:
            mode = 'verbatim'

        try:
            import torch

            if sample_rate != SAMPLE_RATE:
                audio_data = self._resample_audio(audio_data, sample_rate, SAMPLE_RATE)
            audio = np.asarray(audio_data, dtype=np.float32)
            inputs = self._processor.apply_transcription_request(
                audio, language=language, transcript_mode=mode,
            ).to(self._model.device, dtype=self._model.dtype)
            with torch.inference_mode():
                output = self._model.generate(**inputs)
            texts = self._processor.decode(
                output, skip_special_tokens=True,
                audio_chunk_index=inputs.get('audio_chunk_index'))
            result = texts[0].strip() if texts else ''
            self._last_use_time = time.monotonic()
            return result
        except Exception as e:
            log(f'[ERROR] Cohere Transcribe 2.0 transcription failed: {e}')
            import traceback
            traceback.print_exc()
            return ''

    def reinitialize(self) -> bool:
        """Reinitialize the model after suspend/resume or long idle."""
        # Drop the old copy first: holding both briefly doubles VRAM.
        self.unload()
        release_memory()
        model_id = self._model_id()
        if model_id is None:
            return False
        try:
            log(f'[MODEL] Reinitializing Cohere Transcribe 2.0 ({model_id})')
            self._load(model_id)
            self.current_model = model_id
            self._last_use_time = time.monotonic()
            return True
        except Exception as e:
            self.unload()
            log(f'[ERROR] Cohere Transcribe 2.0 reinitialization failed: {e}')
            return False

    def unload(self) -> None:
        self._model = None
        self._processor = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None
