"""Small pieces shared by the brain's own HTTP services (speech recognition, text to speech)."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import wave


def multipart_file(body, content_type, field='file'):
    """Return the bytes of one file field from a multipart/form-data body, or None."""
    match = re.search(r'boundary="?([^";]+)"?', content_type or '')
    if not match:
        return None
    boundary = b'--' + match.group(1).encode()
    for part in body.split(boundary)[1:]:
        if part.strip() in (b'', b'--'):
            continue
        head, _, data = part.partition(b'\r\n\r\n')
        if re.search(rb'name="%s"' % re.escape(field.encode()), head):
            return data[:-2] if data.endswith(b'\r\n') else data
    return None


def read_wav(data):
    """(sample rate, int16 samples as bytes) of a mono 16-bit WAV; ValueError otherwise."""
    import io
    try:
        with wave.open(io.BytesIO(data), 'rb') as w:
            if w.getnchannels() != 1 or w.getsampwidth() != 2:
                raise ValueError('expected mono 16-bit PCM')
            return w.getframerate(), w.readframes(w.getnframes())
    except (wave.Error, EOFError) as e:
        raise ValueError(f'not a WAV file: {e}') from e


def write_wav(rate, pcm_bytes):
    import io
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm_bytes)
    return buf.getvalue()


class JsonHandler(BaseHTTPRequestHandler):
    """Request handler with JSON helpers; subclasses implement do_GET / do_POST."""

    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):  # one line per request, no client address noise
        print(fmt % args, flush=True)

    def body(self):
        return self.rfile.read(int(self.headers.get('Content-Length', 0)))

    def send(self, code, payload, content_type):
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def send_json(self, obj, code=200):
        self.send(code, json.dumps(obj, ensure_ascii=False).encode(), 'application/json')


def serve(handler, port, host='127.0.0.1'):
    server = ThreadingHTTPServer((host, port), handler)
    print(f'listening on http://{host}:{port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
