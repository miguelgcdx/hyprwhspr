"""Exercise the failure log at the real HTTP boundary using only loopback."""
import errno
import socket
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib" / "src"))
from backends.rest_api_backend import _post_with_diagnostics


class FailureHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers['Content-Length']))
        if self.path.startswith('/partial'):
            self.send_response(200)
            self.send_header('Content-Length', '100')
            self.end_headers()
            self.wfile.write(b'incomplete')

    def log_message(self, *args):
        pass


class TransportLogTests(unittest.TestCase):
    def check_failure(self, port, path, phase, scheme="http"):
        with requests.Session() as session, patch('backends.rest_api_backend.log') as emit:
            session.trust_env = False
            with self.assertRaises(requests.RequestException):
                _post_with_diagnostics(session, f'{scheme}://127.0.0.1:{port}/{path}?private-token',
                                       {'data': b'private-audio', 'timeout': 2}, 'primary')
        line = emit.call_args.args[0]
        self.assertIn(f'phase={phase} ', line)
        self.assertIn('attempt=primary', line)
        self.assertIn('elapsed=', line)
        self.assertNotIn('private', line)

    def test_dns_failure(self):
        with patch('socket._socket.getaddrinfo', side_effect=socket.gaierror('private-message')):
            self.check_failure(80, '', 'dns')

    def test_tls_failure(self):
        def close_on_connect(listener):
            client, _ = listener.accept()
            client.close()

        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            listener.listen()
            worker = threading.Thread(target=close_on_connect, args=(listener,), daemon=True)
            worker.start()
            self.check_failure(listener.getsockname()[1], '', 'tls', scheme='https')
            worker.join(2)

    def test_send_failure(self):
        sendall = socket.socket.sendall

        def fail_on_body(sock, data, *args):
            if data == b'private-audio':
                raise TimeoutError(errno.ETIMEDOUT, 'private-message')
            return sendall(sock, data, *args)

        with HTTPServer(('127.0.0.1', 0), FailureHandler) as server:
            with patch.object(socket.socket, 'sendall', fail_on_body):
                self.check_failure(server.server_port, '', 'send-request')

    def test_suppressed_send_error_cannot_confirm_a_complete_upload(self):
        sendall = socket.socket.sendall
        for code in (errno.EPIPE, errno.ECONNRESET):
            with self.subTest(code=code), HTTPServer(('127.0.0.1', 0), FailureHandler) as server:
                def fail_on_body(sock, data, *args):
                    if data == b'private-audio':
                        raise OSError(code, 'private-message')
                    return sendall(sock, data, *args)

                with patch.object(socket.socket, 'sendall', fail_on_body):
                    self.check_failure(server.server_port, '', 'send-or-wait-response-headers')

    def test_connection_refused(self):
        with socket.socket() as reserved:
            reserved.bind(('127.0.0.1', 0))
            self.check_failure(reserved.getsockname()[1], '', 'connect')

    def test_disconnect_before_headers_and_during_body(self):
        with HTTPServer(('127.0.0.1', 0), FailureHandler) as server:
            for path, phase in [('drop', 'send-or-wait-response-headers'), ('partial', 'read-response-body')]:
                with self.subTest(path=path):
                    worker = threading.Thread(target=server.handle_request, daemon=True)
                    worker.start()
                    self.check_failure(server.server_port, path, phase)
                    worker.join(2)
