"""Exercise the failure log at the real HTTP boundary using only loopback."""
import socket
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

from tests.test_rest_api_backend import requests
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
    def check_failure(self, port, path, phase):
        with requests.Session() as session, patch('backends.rest_api_backend.log') as emit:
            session.trust_env = False
            with self.assertRaises(requests.RequestException):
                _post_with_diagnostics(session, f'http://127.0.0.1:{port}/{path}?private-token',
                                       {'data': b'private-audio', 'timeout': 2})
        line = emit.call_args.args[0]
        self.assertIn(f'phase={phase} ', line)
        self.assertIn('elapsed=', line)
        self.assertNotIn('private', line)

    def test_send_failure(self):
        sendall = socket.socket.sendall

        def fail_on_body(sock, data, *args):
            if data == b'private-audio':
                raise ConnectionResetError('private-message')
            return sendall(sock, data, *args)

        with HTTPServer(('127.0.0.1', 0), FailureHandler) as server:
            with patch.object(socket.socket, 'sendall', fail_on_body):
                self.check_failure(server.server_port, '', 'send-request')

    def test_connection_refused(self):
        with socket.socket() as reserved:
            reserved.bind(('127.0.0.1', 0))
            self.check_failure(reserved.getsockname()[1], '', 'connect')

    def test_disconnect_before_headers_and_during_body(self):
        with HTTPServer(('127.0.0.1', 0), FailureHandler) as server:
            for path, phase in [('drop', 'wait-response-headers'), ('partial', 'read-response-body')]:
                with self.subTest(path=path):
                    worker = threading.Thread(target=server.handle_request, daemon=True)
                    worker.start()
                    self.check_failure(server.server_port, path, phase)
                    worker.join(2)
