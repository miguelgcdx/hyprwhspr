"""FIFO to real HTTP to delivery, with fake microphone, desktop and provider."""

import collections
import http.server
import json
import os
import signal
import socket
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import requests

# These test modules put lib/ and lib/src/ on sys.path for the imports below.
from tests import test_push_to_talk_lock as ptt
from tests.test_rest_api_backend import Config, RestApiBackend
from tests.test_suspend_resume_recovery import _import_main_isolated, patch_app_global

# isort: split
from cli import record
from text_injector import TextInjector
from whisper_manager import WhisperManager


class BatchRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main = _import_main_isolated()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.requests = []
        self.release = threading.Event()
        self.entered = threading.Event()
        self.disconnect = False
        self.send_headers_first = False
        self.status = 200
        fixture = self

        class Provider(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                fixture.requests.append(self.rfile.read(int(self.headers['Content-Length'])))
                number = len(fixture.requests)
                fixture.entered.set()
                if fixture.disconnect:
                    self.close_connection = True
                    return
                try:
                    if not fixture.send_headers_first:
                        fixture.release.wait(5)
                    self.send_response(fixture.status)
                    self.end_headers()
                    if fixture.send_headers_first:
                        fixture.release.wait(5)
                    self.wfile.write(json.dumps({'text': f'take {number}'}).encode())
                except BrokenPipeError:
                    pass

            def log_message(self, *args):
                pass

        provider = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Provider)
        self.addCleanup(provider.server_close)
        self.addCleanup(provider.shutdown)
        threading.Thread(target=provider.serve_forever, daemon=True).start()
        self.config = Config(transcription_backend='rest-api', recording_mode='push_to_talk',
                             rest_endpoint_url=f'http://127.0.0.1:{provider.server_port}/',
                             rest_fallback_endpoint_urls=[], rest_timeout=4)
        self.config.get_hallucination_markers = list
        self.config.get_word_overrides = dict
        self.config.get_filter_filler_words = lambda: False
        for key, value in [('DATA_DIR', self.root), ('VISUALIZER_STATE_FILE', self.root / 'state')]:
            patcher = patch_app_global(self.main.hyprwhsprApp, key, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.clock = types.SimpleNamespace(now=time.time())
        self.app = self.make_app()
        self.addCleanup(self.release.set)

    def make_app(self):
        app = ptt.PushToTalkLockTests._app(self, mock_start=False, mock_stop=False)
        del app._process_audio, app._show_mic_osd, app._set_visualizer_state
        app._mic_osd_runner = mock.Mock()
        app._cancel_pending_hide_lock = threading.Lock()
        app._osd_generation = 0
        app._longform_active = app.is_processing = False
        app._mark_delivery_healthy = mock.Mock()
        app.config = self.config
        app.whisper_manager = WhisperManager(self.config)
        backend = RestApiBackend(app.whisper_manager)
        backend._requests = requests
        app.whisper_manager._backend = backend
        app.whisper_manager.ready = True
        app.audio_capture.stop_result = np.linspace(-.3, .3, 8000, dtype=np.float32)
        app.audio_capture.start_recording = mock.Mock(return_value=True)
        app.text_injector = TextInjector.__new__(TextInjector)
        injector = app.text_injector
        injector.config_manager = self.config
        injector._delivery_lock = threading.Lock()
        injector._last_text_lock = threading.Lock()
        injector.stream_busy = lambda: False
        injector._get_active_window_info = mock.Mock(return_value={'address': 'a', 'title': 'tab'})
        injector._copy_text_to_clipboard = mock.Mock(return_value=True)
        injector._inject_via_clipboard_and_hotkey = mock.Mock(return_value=True)
        injector._should_append_trailing_space = lambda text: False
        server = self.main.RecordingControlServer(
            self.root / 'fifo', self.root / 'socket', app._handle_control_command,
            lambda: app.is_recording, on_recover=app._handle_recovery)
        app._recording_control_server = server
        self.assertTrue(server.prepare_fifo())
        self.assertTrue(server.start())
        self.addCleanup(server.stop)
        return app

    def send(self, commands):
        with (self.root / 'fifo').open('w') as fifo:
            fifo.write(commands)

    def wait(self, condition):
        deadline = time.monotonic() + 4
        while not condition() and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertTrue(condition())

    def retry(self):
        with mock.patch.object(record, 'SOCKET_FILE', self.root / 'socket'):
            record.record_recovery_command('retry')

    def test_slow_response_does_not_block_second_capture_or_reorder_pastes(self):
        app = self.app
        app._SLOW_SECONDS = .05
        self.send('start:es\nrelease\n')
        self.assertTrue(self.entered.wait(3))
        self.wait(lambda: mock.call('slow') in app._mic_osd_runner.set_detail.call_args_list)
        self.send('start:fr\n')
        self.wait(lambda: app.audio_capture.start_recording.call_count == 2)
        self.assertTrue(app.is_recording)
        app.audio_capture.stop_result = -app.audio_capture.stop_result
        self.send('release\n')
        self.wait(lambda: app.audio_manager.play_stop_sound.call_count == 2)
        self.assertEqual(len(self.requests), 1)
        self.release.set()
        self.wait(lambda: not app.is_processing)
        self.assertEqual(len(self.requests), 2)
        self.assertIn(b'\r\nes\r\n', self.requests[0])
        self.assertIn(b'\r\nfr\r\n', self.requests[1])
        self.assertEqual([c.args[0] for c in app.text_injector._inject_via_clipboard_and_hotkey.call_args_list],
                         ['take 1', 'take 2'])

    def test_hook_receives_the_recording_length(self):
        seen = self.root / 'seconds'
        self.config.settings['post_transcription_hook'] = f'printf %s "$HYPRWHSPR_AUDIO_SECONDS" > {seen}'
        app = self.app
        app.audio_capture.sample_rate = 16000
        self.release.set()
        self.send('start\nrelease\n')
        self.wait(lambda: app.text_injector._inject_via_clipboard_and_hotkey.called)
        self.assertEqual(seen.read_text(), '0.500')

        with mock.patch.dict(os.environ, {'HYPRWHSPR_AUDIO_SECONDS': '9'}):
            app.text_injector.inject_text('length unknown')
        self.assertEqual(seen.read_text(), '')

    def test_reply_during_next_push_to_talk_hold_pastes_after_release_in_order(self):
        app = self.app
        paste = app.text_injector._inject_via_clipboard_and_hotkey
        self.send('start:es\nrelease\n')
        self.assertTrue(self.entered.wait(3))
        self.send('start:fr\n')  # the push-to-talk key is down for take 2
        self.wait(lambda: app.is_recording)
        self.release.set()  # take 1's reply arrives while the key is held
        self.wait(lambda: app._batch_inflight is None)
        time.sleep(.2)
        paste.assert_not_called()
        self.send('release\n')
        self.wait(lambda: not app.is_processing)
        self.assertEqual([c.args[0] for c in paste.call_args_list], ['take 1', 'take 2'])

    def test_shutdown_during_held_key_copies_the_paid_transcript(self):
        app = self.app
        self.send('start\nrelease\n')
        self.assertTrue(self.entered.wait(3))
        self.send('start\n')
        self.wait(lambda: app.is_recording)
        self.release.set()
        self.wait(lambda: app._batch_inflight is None)
        app._playback_shutdown = True
        self.wait(lambda: not app.is_processing)
        app.text_injector._copy_text_to_clipboard.assert_called_once_with('take 1')
        app.text_injector._inject_via_clipboard_and_hotkey.assert_not_called()
        self.assertEqual(len(self.requests), 1)

    def test_toggle_mode_pastes_while_the_next_take_records(self):
        self.config.settings['recording_mode'] = 'toggle'
        app = self.app
        self.send('start\nstop\n')
        self.assertTrue(self.entered.wait(3))
        self.send('start\n')
        self.wait(lambda: app.is_recording)
        self.release.set()
        self.wait(lambda: app.text_injector._inject_via_clipboard_and_hotkey.called)
        self.assertTrue(app.is_recording)
        self.send('stop\n')
        self.wait(lambda: not app.is_processing)

    def test_service_termination_uses_cleanup_path(self):
        daemon = mock.Mock()
        def terminate():
            handler = register.call_args.args[1]
            handler(signal.SIGTERM, None)
        daemon.run.side_effect = terminate
        # main() is a module function: patch the namespace it reads.
        with mock.patch.dict(self.main.main.__globals__, {
                 '_acquire_lock_file': mock.Mock(return_value=(True, '')),
                 '_is_hyprwhspr_running': mock.Mock(return_value=(False, None)),
                 '_release_lock_file': mock.Mock(),
                 'hyprwhsprApp': mock.Mock(return_value=daemon)}), \
             mock.patch.object(signal, 'signal') as register:
            self.main.main()
        register.assert_called_once_with(signal.SIGTERM, signal.default_int_handler)
        daemon._cleanup.assert_called_once_with()

    def test_sigterm_saves_pending_takes_and_keeps_config_edited_after_startup(self):
        import config_manager
        import managed_install
        folder = self.root / 'config'
        folder.mkdir()
        path = folder / 'config.json'
        path.write_text(json.dumps({'language': 'es'}))
        with mock.patch.object(config_manager, 'CONFIG_DIR', folder), \
             mock.patch.object(config_manager, 'CONFIG_FILE', path):
            startup = config_manager.ConfigManager(verbose=False)
        self.send('start:es\nstop\n')
        self.assertTrue(self.entered.wait(3))
        self.send('start:fr\nstop\n')
        self.wait(lambda: len(self.app._batch_queue) == 1)
        # Settings edits config.json, then runs `systemctl --user restart`.
        edited = {'language': 'de', 'rest_timeout': 9}
        path.write_text(json.dumps(edited))
        app = self.app
        app.config = startup
        app._longform = mock.Mock()
        app._reset_stale_state = mock.Mock()

        def run():
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5)
            self.fail('SIGTERM did not stop the daemon')
        app.run = run
        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
        with mock.patch.dict(self.main.main.__globals__, {
                 '_acquire_lock_file': mock.Mock(return_value=(True, '')),
                 '_is_hyprwhspr_running': mock.Mock(return_value=(False, None)),
                 '_release_lock_file': mock.Mock(),
                 'hyprwhsprApp': mock.Mock(return_value=app)}), \
             mock.patch.object(managed_install, 'record_ownership'):
            self.main.main()
        self.assertTrue(app._playback_shutdown)  # the real _cleanup ran
        self.assertEqual(json.loads(path.read_text()), edited)
        self.assertEqual(len(list((self.root / 'timed-out').glob('*.npz'))), 2)
        self.assertEqual(len(self.requests), 1)

    def test_shutdown_preserves_inflight_and_queued_takes_once(self):
        self.send('start:es\nstop\n')
        self.assertTrue(self.entered.wait(3))
        self.send('start:fr\nstop\n')
        self.wait(lambda: len(self.app._batch_queue) == 1)
        self.app._playback_shutdown = True
        self.app._preserve_pending_batches()
        self.release.set()
        self.wait(lambda: not self.app.is_processing)
        self.app._preserve_pending_batches()
        paths = sorted((self.root / 'timed-out').glob('*.npz'))
        self.assertEqual(len(paths), 2)
        for path, language in zip(paths, ('es', 'fr'), strict=True):
            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(data['language'].item(), language)
        self.assertEqual(len(self.requests), 1)
        self.app.text_injector._inject_via_clipboard_and_hotkey.assert_not_called()

    def test_saved_takes_rotate_without_losing_the_new_or_retried_take(self):
        # The isolated import keeps the batch module only through its functions.
        batch = types.SimpleNamespace(**type(self.app)._preserve_pending_batches.__globals__)
        folder = self.root / 'timed-out'
        folder.mkdir(mode=0o700)
        # Future mtimes make the take being saved the oldest file in the folder.
        future = time.time_ns() + 10**12
        old = []
        for index in range(batch.SAVED_TAKES_LIMIT + 3):
            path = folder / f'{index:02}.npz'
            path.write_bytes(b'saved')
            os.utime(path, ns=(future + index, future + index))
            old.append(path)
        audio = np.ones(160, dtype=np.float32)
        retry = batch.Take(audio, 16000, 'es', None, 0, 0, None, retry=old[0])
        self.app._batch_queue = collections.deque([(retry, None)])
        self.app._batch_inflight = batch.Take(audio, 16000, 'fr', None, 0, 0, None)
        self.app._preserve_pending_batches()
        remaining = set(folder.glob('*.npz'))
        new, = remaining - set(old)
        with np.load(new, allow_pickle=False) as saved:
            self.assertEqual(saved['language'].item(), 'fr')
        self.assertIn(old[0], remaining)  # the retry still owns it
        self.assertEqual(remaining - {new, old[0]}, set(old[3:]))  # newest 20
        self.assertEqual(self.requests, [])

    def test_busy_non_batch_processor_preserves_the_new_take(self):
        self.app.is_processing = True
        self.send('start\nstop\n')
        self.wait(lambda: list((self.root / 'timed-out').glob('*.npz')))
        self.assertEqual(self.requests, [])

    def test_failed_retry_does_not_block_other_saved_takes(self):
        self.config.settings['rest_timeout'] = .2
        for count in (1, 2):
            self.send('start\nstop\n')
            self.wait(lambda count=count: len(self.requests) == count and not self.app.is_processing)
        folder = self.root / 'timed-out'
        first, second = sorted(folder.glob('*.npz'))
        corrupt = folder / 'broken.npz'
        corrupt.write_bytes(b'PK\x03\x04')
        os.utime(corrupt, (1, 1))
        self.status = 500
        self.release.set()
        self.retry()
        self.wait(lambda: not self.app.is_processing)
        self.status = 200
        self.retry()
        self.wait(lambda: not self.app.is_processing)
        self.assertTrue(first.exists())
        self.assertFalse(second.exists())
        self.assertEqual(len(self.requests), 4)

    def test_blocked_application_never_receives_queued_paste(self):
        with mock.patch.dict(os.environ, HYPRLAND_INSTANCE_SIGNATURE='fixture'):
            injector = self.app.text_injector
            injector._get_application_rule = mock.Mock(return_value=('app', {'auto_paste': False}))
            self.release.set()
            self.send('start\nstop\n')
            self.wait(lambda: self.entered.is_set() and not self.app.is_processing)
            injector._inject_via_clipboard_and_hotkey.assert_not_called()
            injector._copy_text_to_clipboard.assert_not_called()

    def test_focus_change_copies_instead_of_pasting(self):
        with mock.patch.dict(os.environ, HYPRLAND_INSTANCE_SIGNATURE='fixture'):
            self.send('start\nstop\n')
            self.assertTrue(self.entered.wait(3))
            self.app.text_injector._get_active_window_info.return_value['address'] = 'b'
            self.release.set()
            self.wait(lambda: not self.app.is_processing)
            self.app.text_injector._inject_via_clipboard_and_hotkey.assert_not_called()
            self.app.text_injector._copy_text_to_clipboard.assert_called_once_with('take 1')

    def test_retitled_window_still_receives_the_paste(self):
        # Terminals and agent UIs retitle their window while the request runs.
        window = self.app.text_injector._get_active_window_info.return_value
        window['class'] = 'kitty'
        with mock.patch.dict(os.environ, HYPRLAND_INSTANCE_SIGNATURE='fixture'):
            self.send('start\nstop\n')
            self.assertTrue(self.entered.wait(3))
            window['title'] = 'agent is working'
            self.release.set()
            self.wait(lambda: not self.app.is_processing)
        self.app.text_injector._inject_via_clipboard_and_hotkey.assert_called_once_with('take 1', retain=True)
        self.app.text_injector._copy_text_to_clipboard.assert_not_called()

    def test_retry_rejects_incompatible_mode_backend_or_directory(self):
        for mode in ('long_form', 'continuous'):
            self.config.settings['recording_mode'] = mode
            self.assertFalse(self.app._retry_batch()[0])
        self.config.settings['recording_mode'] = 'push_to_talk'
        self.config.settings['transcription_backend'] = 'realtime-ws'
        self.assertIn('original REST', self.app._retry_batch()[1])
        self.config.settings['transcription_backend'] = 'rest-api'
        (self.root / 'timed-out').symlink_to(self.root)
        self.assertIn('Unsafe', self.app._retry_batch()[1])
        self.assertEqual(self.requests, [])

    def test_save_failure_reports_error_without_offering_retry(self):
        self.config.settings['rest_timeout'] = .2
        self.app._notify_user = mock.Mock()
        (self.root / 'timed-out').touch()
        self.send('start\nstop\n')
        self.wait(lambda: self.entered.is_set() and not self.app.is_processing)
        self.assertIn('could not be saved', self.app._notify_user.call_args.args[1])
        self.assertNotIn(mock.call('retry'), self.app._mic_osd_runner.set_detail.call_args_list)

    def test_refused_connection_falls_back_before_upload(self):
        self.release.set()
        with socket.socket() as unused:
            unused.bind(('127.0.0.1', 0))
            self.config.settings['rest_fallback_endpoint_urls'] = [self.config.settings['rest_endpoint_url']]
            self.config.settings['rest_endpoint_url'] = f'http://127.0.0.1:{unused.getsockname()[1]}/'
            self.send('start\nstop\n')
            self.wait(lambda: self.entered.is_set() and not self.app.is_processing)
        self.assertEqual(len(self.requests), 1)
        self.app.text_injector._inject_via_clipboard_and_hotkey.assert_called_once()

    def test_disconnect_after_upload_does_not_repeat_a_paid_request(self):
        self.release.set()
        self.send('start\nstop\n')
        self.wait(lambda: len(self.requests) == 1 and not self.app.is_processing)
        self.disconnect = True
        self.send('start\nstop\n')
        self.wait(lambda: len(self.requests) >= 2 and not self.app.is_processing)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(len(list((self.root / 'timed-out').glob('*.npz'))), 1)

    def test_warm_response_body_timeout_does_not_replay_or_switch_destination(self):
        self.release.set()
        self.send('start\nrelease\n')
        self.assertTrue(self.entered.wait(3))
        self.wait(lambda: not self.app.is_processing)
        self.release.clear()
        self.send_headers_first = True
        self.config.settings['rest_timeout'] = .2
        self.send('start\nrelease\n')
        self.wait(lambda: len(self.requests) >= 2)
        self.wait(lambda: not self.app.is_processing)
        path, = (self.root / 'timed-out').glob('*.npz')
        self.config.settings['rest_endpoint_url'] += 'other'
        with self.assertRaises(SystemExit):
            self.retry()
        self.assertTrue(path.exists())
        self.assertEqual(len(self.requests), 2)
        self.app.text_injector._inject_via_clipboard_and_hotkey.assert_called_once()

    def test_timeout_restart_failed_retry_then_explicit_copy_once(self):
        self.config.settings['rest_timeout'] = .2
        self.send('start:es\nrelease\n')
        self.assertTrue(self.entered.wait(3))
        self.wait(lambda: not self.app.is_processing)
        folder = self.root / 'timed-out'
        path, = folder.glob('*.npz')
        self.assertEqual(folder.stat().st_mode & 0o777, 0o700)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        with np.load(path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['audio'], self.app.audio_capture.stop_result)
        self.app._mic_osd_runner.set_detail.assert_called_with('retry')
        self.app._recording_control_server.stop()
        self.app = self.make_app()
        self.assertEqual(len(self.requests), 1)
        self.config.settings['rest_timeout'] = 3
        self.config.settings.update(rest_hedge_enabled=True, rest_hedge_delay=.001)
        self.status = 500
        self.retry()
        self.wait(lambda: len(self.requests) == 2)
        with self.assertRaises(SystemExit):
            self.retry()
        self.release.set()
        self.wait(lambda: not self.app.is_processing)
        self.assertTrue(path.exists())
        self.status = 200
        copy = self.app.text_injector._copy_text_to_clipboard
        copy.return_value = False
        self.retry()
        self.wait(lambda: not self.app.is_processing)
        self.assertTrue(path.exists())
        copy.return_value = True
        self.retry()
        self.wait(lambda: not self.app.is_processing)
        self.assertFalse(path.exists())
        with self.assertRaises(SystemExit):
            self.retry()
        self.assertEqual(len(self.requests), 4)
        self.assertEqual(copy.call_args_list, [mock.call('take 3'), mock.call('take 4')])
        self.assertTrue(self.app.text_injector.recover_last('copy_last')[0])
        copy.assert_called_with('take 4')
        for request in self.requests:
            self.assertIn(b'\r\nes\r\n', request)
            self.assertEqual(request.split(b'RIFF')[1].split(b'\r\n--')[0],
                             self.requests[0].split(b'RIFF')[1].split(b'\r\n--')[0])
        self.app.text_injector._inject_via_clipboard_and_hotkey.assert_not_called()
