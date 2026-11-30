"""Offline ElevenLabs completion tests using the client's SDK callbacks."""

import asyncio
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib" / "src"))

from elevenlabs_realtime_client import ElevenLabsRealtimeClient


class _Connection:
    def __init__(self):
        self.handlers = {}
        self.on_commit = lambda: None

    def on(self, event, callback):
        self.handlers[event] = callback
        if event == "started":
            callback({})

    async def commit(self):
        self.on_commit()


class ElevenLabsFinalizationTests(unittest.TestCase):
    def setUp(self):
        self.client = ElevenLabsRealtimeClient()
        self.connection = _Connection()
        self.client._run_async = asyncio.run
        self.client._elevenlabs = SimpleNamespace(speech_to_text=SimpleNamespace(
            realtime=SimpleNamespace(connect=self._connect),
        ))
        sdk = SimpleNamespace(
            RealtimeEvents=SimpleNamespace(
                SESSION_STARTED="started", PARTIAL_TRANSCRIPT="partial",
                COMMITTED_TRANSCRIPT="committed", COMMITTED_TRANSCRIPT_WITH_TIMESTAMPS="with_timestamps",
                ERROR="error", CLOSE="close",
            ),
            RealtimeAudioOptions=dict, AudioFormat=SimpleNamespace(PCM_16000="pcm"),
            CommitStrategy=SimpleNamespace(VAD="vad"),
        )
        with mock.patch.dict(sys.modules, {"elevenlabs": sdk}):
            self.assertTrue(self.client._connect_internal())
        self._queue_and_send_audio()

    async def _connect(self, options):
        return self.connection

    def _emit(self, event, text=None):
        self.connection.handlers[event]({"text": text} if text is not None else {})

    def _queue_and_send_audio(self):
        self.client.append_audio(np.zeros(160, dtype=np.float32))
        with self.client.lock:
            self.client._audio_queue.popleft()
            self.client.audio_buffer_seconds = 0.0

    def _emit_later(self, seconds, event, text=None):
        timer = threading.Timer(seconds, self._emit, args=(event, text))
        timer.start()
        self.addCleanup(timer.join, 1)

    def test_single_final_returns_without_the_old_fixed_delay_and_cleans_up(self):
        self.connection.on_commit = lambda: self._emit("committed", "First.")
        start = time.monotonic()
        self.assertEqual(self.client.commit_and_get_text(timeout=1), "First.")
        self.assertLess(time.monotonic() - start, 0.45)
        self.assertEqual(self.client._committed_segments, [])
        self.assertFalse(self.client._transcript_event.is_set())

    def test_late_final_callback_can_append_a_tail_during_settling(self):
        def commit():
            self._emit("committed", "First.")
            self._emit_later(0.075, "with_timestamps", "Tail.")

        self.connection.on_commit = commit
        self.assertEqual(self.client.commit_and_get_text(timeout=1), "First. Tail.")
        self.assertEqual(self.client._committed_segments, [])

    def test_spurious_notification_does_not_treat_old_generation_as_final(self):
        self._emit("committed", "Earlier.")
        self.client._audio_activity_id += 1
        def commit():
            self._emit("error")
            self._emit_later(0.075, "committed", "New tail.")

        self.connection.on_commit = commit
        self.assertEqual(self.client.commit_and_get_text(timeout=1), "Earlier. New tail.")

    def test_completion_deadline_bounds_settle_and_timeout_still_returns_partial(self):
        self.connection.on_commit = lambda: self._emit("partial", "Partial.")
        self.assertEqual(self.client.commit_and_get_text(timeout=0.03), "Partial.")
        self.assertEqual(self.client._partial_transcript, "")
        self.client.clear_audio_buffer()
        self._queue_and_send_audio()
        self.connection.on_commit = lambda: self._emit("committed", "Final.")
        start = time.monotonic()
        self.assertEqual(self.client.commit_and_get_text(timeout=0.03), "Final.")
        self.assertLess(time.monotonic() - start, 0.16)

    def test_next_recording_discards_late_commits_before_new_audio(self):
        self.connection.on_commit = lambda: self._emit("committed", "First.")
        self.assertEqual(self.client.commit_and_get_text(timeout=1), "First.")
        self._emit("with_timestamps", "Late before reset.")

        self.client.clear_audio_buffer()
        self._emit("committed", "Late after reset.")
        self._emit("with_timestamps", "Timestamped late after reset.")
        self._queue_and_send_audio()
        self.connection.on_commit = lambda: self._emit("committed", "Second.")
        self.assertEqual(self.client.commit_and_get_text(timeout=1), "Second.")


if __name__ == "__main__":
    unittest.main()
