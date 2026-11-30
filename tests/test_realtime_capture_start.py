"""Exercise offline realtime reconnect, capture, and the actual FIFO listener."""

from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from tests.test_suspend_resume_recovery import _import_main_isolated, patch_app_global
from backends.realtime_ws_backend import DeferredRealtimeCapture, RealtimeWsBackend
from whisper_manager import WhisperManager


class _Config:
    values = {
        "transcription_backend": "realtime-ws",
        "recording_mode": "push_to_talk",
        "websocket_provider": "elevenlabs",
    }

    def get_setting(self, key, default=None):
        return self.values.get(key, default)


class RealtimeCaptureStartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main = _import_main_isolated()

    def setUp(self):
        self.capture_started = threading.Event()
        self.capture_stopped = threading.Event()
        self.reconnect_began = threading.Event()
        self.allow_reconnect = threading.Event()
        self.processed = threading.Event()
        self.first = np.array([0.2, 0.3], dtype=np.float32)
        self.tail = np.array([0.4, 0.5], dtype=np.float32)
        self.sent = []
        config = _Config()
        manager = WhisperManager(config)
        backend = RealtimeWsBackend(manager)
        manager._backend = backend
        self.backend = backend
        self.client = SimpleNamespace(connected=False, busy=False, needs_fresh_session=False,
                                      max_buffer_seconds=5.0,
                                      clear_audio_buffer=mock.Mock(), update_language=mock.Mock())
        backend._realtime_client = self.client
        backend._realtime_streaming_callback = mock.Mock(side_effect=self.sent.append)
        backend._reconnect_realtime_client = self._mock_reconnect

        app = self.main.hyprwhsprApp.__new__(self.main.hyprwhsprApp)
        self.app = app
        app.config = config
        app.whisper_manager = manager
        app.text_injector = mock.Mock()
        app.text_injector.stream_busy.return_value = False
        app._recording_lock = threading.Lock()
        app._recording_finalizing = threading.Event()
        app._start_settled = threading.Event()
        app._playback_shutdown = app._recording_starting = False
        app.is_recording = app.is_processing = False
        app._model_initializing = app._backend_init_failed = False
        app._file_transcription_active = app._model_operation_active = False
        app._background_recovery_needed = threading.Event()
        app.audio_manager = mock.Mock()
        app.audio_capture = SimpleNamespace(lock=threading.Lock(), frames_since_start=0,
                                           start_recording=self._start_capture,
                                           stop_recording=self._stop_capture)
        for name in (
            "_clear_mic_osd_preview_text", "_clear_zero_volume_signal", "_write_recording_status",
            "_start_audio_level_monitoring", "_autostop_stop_silence_monitor", "_set_visualizer_state",
            "_stop_audio_level_monitoring", "_restore_recording_playback", "_save_debug_recording",
            "_show_result_and_hide", "_notify_capture", "_show_mic_osd", "_open_live_typing",
            "_cancel_live_typing", "_release_blocked_capture", "_hide_mic_osd", "_notify_user",
            "_notify_zero_volume",
        ):
            setattr(app, name, mock.Mock())
        app._suppress_recording_playback = mock.Mock(return_value=True)
        app._is_zero_volume = mock.Mock(return_value=False)
        app._process_audio = mock.Mock(side_effect=lambda *a, **kw: self.processed.set())
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        runtime = Path(temp.name)
        server = self.main.RecordingControlServer(
            runtime / "recording_control", runtime / "hyprwhspr.sock",
            app._handle_control_command, lambda: app.is_recording,
        )
        app._recording_control_server = server
        self.server = server
        self.assertTrue(server.prepare_fifo())
        self.assertTrue(server.start())
        self.addCleanup(server.stop)
        self.addCleanup(self.allow_reconnect.set)

    def _mock_reconnect(self):
        self.reconnect_began.set()
        if not self.allow_reconnect.wait(3):
            return False
        self.client.connected = True
        return True

    def _start_capture(self, *, streaming_callback):
        self.callback = streaming_callback
        self.callback.set_input_sample_rate(48000)
        self.callback(self.first)
        self.app.audio_capture.frames_since_start = 1
        self.capture_started.set()
        return True

    def _stop_capture(self):
        self.capture_stopped.set()
        return self.first

    def _start_cold(self):
        self.assertTrue(self.server._write_fifo("start"))
        self.assertTrue(self.reconnect_began.wait(1))
        self.assertTrue(self.capture_started.is_set(), "capture must start before the remote handshake")
        self.assertEqual(self.sent, [])

    def test_short_fifo_release_stops_capture_before_reconnect_and_sends_prefix(self):
        self._start_cold()
        self.callback(self.tail)
        self.assertTrue(self.server._write_fifo("stop"))
        self.assertTrue(self.capture_stopped.wait(0.5), "key-up waited for the provider handshake")
        self.callback(np.zeros(2, dtype=np.float32))  # callback racing shutdown
        self.app._process_audio.assert_not_called()
        self.allow_reconnect.set()
        self.assertTrue(self.processed.wait(1))
        self.assertEqual([id(chunk) for chunk in self.sent], [id(self.first), id(self.tail)])
        self.backend._realtime_streaming_callback.set_input_sample_rate.assert_called_once_with(48000)

    def test_connected_callback_follows_the_buffer_in_order(self):
        self._start_cold()
        self.allow_reconnect.set()
        self.assertTrue(self.callback.wait_ready(1))
        self.callback(self.tail)
        self.assertTrue(self.server._write_fifo("stop"))
        self.assertTrue(self.processed.wait(1))
        self.assertEqual([id(chunk) for chunk in self.sent], [id(self.first), id(self.tail)])

    def test_cancel_from_another_thread_discards_unconnected_prefix(self):
        self._start_cold()
        cancel = threading.Thread(target=self.app._cancel_recording)
        cancel.start()
        try:
            self.assertTrue(self.capture_stopped.wait(0.5), "cancel waited for the provider handshake")
            self.assertFalse(self.client.connected)
        finally:
            self.allow_reconnect.set()
            cancel.join(2)
        self.assertFalse(cancel.is_alive())
        self.callback._worker.join(1)
        self.assertFalse(self.callback.wait_ready(1))
        self.assertEqual(self.sent, [])
        self.app._process_audio.assert_not_called()

    def test_warm_capture_uses_existing_direct_path(self):
        self.client.connected = True

        def second_frame(_delay):
            with self.app.audio_capture.lock:
                self.app.audio_capture.frames_since_start += 1

        # Deliver the second frame after the stability check samples the first.
        capture_time = mock.Mock(wraps=time)
        capture_time.sleep.side_effect = second_frame
        with patch_app_global(self.main.hyprwhsprApp, "time", capture_time):
            self.assertTrue(self.server._write_fifo("start"))
            self.assertTrue(self.capture_started.wait(1))
            self.assertIs(self.callback, self.backend._realtime_streaming_callback)
            self.assertFalse(self.reconnect_began.is_set())
            self.assertTrue(self.app._start_settled.wait(1))
            self.assertTrue(self.server._write_fifo("stop"))
            self.assertTrue(self.processed.wait(1))


class DeferredRealtimeCaptureTests(unittest.TestCase):
    def test_overflow_fail_closed_and_free_buffer(self):
        send = mock.Mock()
        deferred = DeferredRealtimeCapture(lambda: send)
        deferred.set_input_sample_rate(2)
        deferred([1, 2, 3])
        deferred([4, 5])
        deferred.start()
        self.assertFalse(deferred.wait_ready(1))
        send.assert_not_called()

    def test_timed_out_initial_frames_never_reach_late_connection(self):
        send = mock.Mock()
        allow_reconnect = threading.Event()
        deferred = DeferredRealtimeCapture(lambda: allow_reconnect.wait(1) and send)
        deferred([1, 2])
        deferred.start()
        try:
            self.assertFalse(deferred.wait_ready(0))
        finally:
            allow_reconnect.set()
        deferred._worker.join(1)
        send.assert_not_called()
