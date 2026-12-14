"""Ordered REST dictations. The recording lock owns admission and the queue."""

from collections import deque
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from zipfile import BadZipFile

import numpy as np

from backend_utils import normalize_backend
from paths import DATA_DIR
from service_log import log
from text_injector import BatchTarget
from text_processing import ProcessingContext, resolve_processing_context


@dataclass(frozen=True)
class Take:
    audio: np.ndarray
    rate: int
    language: str | None
    context: ProcessingContext
    generation: int
    released: float
    target: BatchTarget | None
    retry: Path | None = None
    capture: bool = False


def _destination(config):
    # Never store credentials, URL parameters or headers with the recording.
    fields = [config.get_setting(key) for key in (
        'rest_api_provider', 'rest_endpoint_url', 'rest_fallback_endpoint_urls')]
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()


SAVED_TAKES_LIMIT = 20


def _prune_saved(folder, saved, protect):
    # Order by mtime like _retry_batch, so a failed retry counts as recent.
    entries = []
    for path in folder.glob('*.npz'):
        try:
            entries.append((path.lstat().st_mtime_ns, path))
        except FileNotFoundError:
            continue
    entries.sort(reverse=True)
    for _, path in entries[SAVED_TAKES_LIMIT:]:
        if path != saved and path not in protect:
            path.unlink(missing_ok=True)


def keep_take(take, config, protect=()):
    """Save ``take`` for `record retry`, keeping the newest saved takes.

    ``protect`` names saved takes a retry is using; they are never pruned.
    """
    folder = DATA_DIR / 'timed-out'
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    if folder.is_symlink() or folder.stat().st_uid != os.getuid():
        raise OSError('Unsafe recording directory')
    folder.chmod(0o700)
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as output:
        path = Path(output.name)
        try:
            np.savez(output, audio=take.audio, rate=take.rate, language=take.language or '',
                     destination=_destination(config))
            output.flush()
            os.fsync(output.fileno())
            saved = folder / f'{time.time_ns()}-{path.name}.npz'
            path.rename(saved)
        finally:
            path.unlink(missing_ok=True)
    try:
        _prune_saved(folder, saved, frozenset(protect))
    except OSError as exc:
        log(f'[WARN] Could not prune old timed-out recordings: {exc}')


def read_take(path, config, generation):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as source:
        with np.load(source, allow_pickle=False) as data:
            if data['destination'].item() != _destination(config):
                raise ValueError('REST destination changed')
            audio, rate, language = data['audio'], data['rate'].item(), data['language'].item()
            if (audio.dtype != np.float32 or audio.ndim != 1 or not audio.size
                    or not isinstance(rate, int) or rate <= 0 or not isinstance(language, str)):
                raise ValueError('Invalid saved recording')
            return Take(audio, rate, language or None, resolve_processing_context(config, language or None),
                        generation, time.monotonic(), None, path)


class BatchMixin:
    _SLOW_SECONDS = 9
    _HELD_KEY_POLL_SECONDS = 0.02

    def _await_push_to_talk_release(self):
        """Hold a queued paste while the push-to-talk key is down for a newer take.

        Nothing sends the paste chord around a physically held key (Right Alt by
        default), so the chord could reach the app or a compositor bind with that
        modifier added. Returns False if the daemon shuts down while waiting.
        """
        if self.config.get_setting('recording_mode') != 'push_to_talk':
            return True
        while True:
            with self._recording_lock:
                if self._playback_shutdown:
                    return False
                if not (self.is_recording or self._recording_starting):
                    return True
            time.sleep(self._HELD_KEY_POLL_SECONDS)

    def _queue_batch(self, audio, released):
        take = Take(audio, self.audio_capture.sample_rate,
                    self._current_language_override or self.config.get_setting('language'),
                    self._get_processing_context(), getattr(self, '_osd_generation', 0),
                    released, self.text_injector.batch_target(),
                    capture=self._recording_control_server.claim_batch_capture())
        try:
            with self._recording_lock:
                busy = self.is_processing and getattr(self, '_batch_queue', None) is None
                if not busy and not self._playback_shutdown:
                    self._enqueue_locked(take)
                    return
                protect = self._retries_in_use_locked()
            # A non-batch processor owns the backend during a mode transition.
            keep_take(take, self.config, protect)
            if not self._playback_shutdown:
                self._show_result_and_hide(False, detail='retry', generation=take.generation)
        except Exception:
            if take.capture:
                self._notify_capture("", final=True, context=take.context, batch=True)
            raise
        if take.capture:
            self._notify_capture("", final=True, context=take.context, batch=True)

    def _enqueue_locked(self, take):
        # Measure the wait from release, including time queued behind another POST.
        delay = max(0, take.released + self._SLOW_SECONDS - time.monotonic())
        generation = take.generation
        timer = threading.Timer(delay, lambda: self._slow_batch(generation, timer.finished))
        timer.daemon = True
        timer.start()
        if self.is_processing:
            self._batch_queue.append((take, timer))
            return
        self._batch_queue = deque([(take, timer)])
        self.is_processing = True
        try:
            threading.Thread(target=self._drain_batch, name='BatchDictation', daemon=True).start()
        except Exception:
            self.is_processing = False
            timer.cancel()
            self._batch_queue.clear()
            raise

    def _retries_in_use_locked(self):
        """Saved takes that a queued or running retry still owns."""
        takes = [take for take, _ in getattr(self, '_batch_queue', None) or ()]
        takes.append(getattr(self, '_batch_inflight', None))
        return frozenset(take.retry for take in takes if take is not None and take.retry)

    def _drain_batch(self):
        while True:
            with self._recording_lock:
                if self._playback_shutdown:
                    self.is_processing = False
                    return
                if not self._batch_queue:
                    self._batch_queue = None
                    self.is_processing = False
                    return
                take, timer = self._batch_queue.popleft()
                self._batch_inflight = take
            try:
                self._process_audio(take.audio, take=take, timer=timer)
            except Exception as exc:
                log(f'[ERROR] Batch delivery failed: {exc}')
                self._show_result_and_hide(False, generation=take.generation)
            finally:
                timer.cancel()
                with self._recording_lock:
                    if not self._playback_shutdown:
                        self._batch_inflight = None

    def _preserve_pending_batches(self):
        """Take ownership of unfinished requests before daemon threads exit."""
        with self._recording_lock:
            pending = getattr(self, '_batch_queue', None) or deque()
            self._batch_queue = None
            active = getattr(self, '_batch_inflight', None)
            self._batch_inflight = None
        if active is not None:
            pending.appendleft((active, None))
        protect = frozenset(take.retry for take, _ in pending if take.retry)
        for take, timer in pending:
            if timer is not None:
                timer.cancel()
            if take.retry is None:
                try:
                    keep_take(take, self.config, protect)
                    log('[BATCH] Saved interrupted dictation for manual retry')
                except Exception as exc:
                    log(f'[ERROR] Cannot preserve interrupted audio: {exc}')

    def _retry_batch(self):
        # The recovery socket acknowledges admission only. A terminal invoking
        # this command is not a safe paste target, so the result is copy-only.
        with self._recording_lock:
            if (self._model_busy_locked() or self._playback_shutdown or self._backend_init_failed
                    or self.config.get_setting('recording_mode') in ('long_form', 'continuous')):
                return False, 'Busy — retry after the current dictation finishes'
            if normalize_backend(self.config.get_setting('transcription_backend')) != 'rest-api':
                return False, 'Switch back to the original REST backend to retry'
            folder = DATA_DIR / 'timed-out'
            if folder.is_symlink() or (folder.exists() and folder.stat().st_uid != os.getuid()):
                return False, 'Unsafe recording directory'
            paths = sorted(folder.glob('*.npz'), key=lambda path: path.lstat().st_mtime_ns)
            if not paths:
                return False, 'No timed-out recordings'
            for path in paths:
                try:
                    take = read_take(path, self.config, getattr(self, '_osd_generation', 0) + 1)
                    break
                except (OSError, ValueError, KeyError, EOFError, BadZipFile):
                    continue
            else:
                return False, 'Cannot read saved audio or REST destination changed'
            self._show_mic_osd()
            self._set_visualizer_state('processing')
            try:
                self._enqueue_locked(take)
            except Exception:
                self._show_result_and_hide(False, detail='retry', generation=take.generation)
                raise
        return True, 'Retry started — the result will be copied to the clipboard'

    def _slow_batch(self, generation, finished):
        alerted = False
        while True:
            with self._cancel_pending_hide_lock:
                if (finished.is_set() or self.is_recording or self._playback_shutdown
                        or generation != getattr(self, '_osd_generation', 0)):
                    return
                if not self._set_status_detail('slow') and not alerted:
                    self._alert_result('slow')
                    alerted = True
            if finished.wait(self._SLOW_SECONDS):
                return
