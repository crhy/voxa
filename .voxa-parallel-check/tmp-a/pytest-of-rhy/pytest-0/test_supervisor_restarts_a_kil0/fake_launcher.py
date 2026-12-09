
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_GET(self):
        body = b'{"ok": true, "device": "cpu", "voices": ["maggie"]}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

open(os.environ["VOXA_FAKE_PIDFILE"], "w").write(str(os.getpid()))
HTTPServer(("127.0.0.1", int(os.environ["VOXA_VOICE_PORT"])), _Handler).serve_forever()
