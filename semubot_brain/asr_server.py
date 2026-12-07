"""Speech recognition service with the whisper-server API, backed by a streaming zipformer."""
# POST /inference with a multipart `file` (mono 16-bit WAV) -> {"text": "..."}, the same request
# and answer the brain sends to whisper.cpp, so WHISPER_URL can point here instead. The model is a
# TalTech streaming zipformer transducer run through sherpa-onnx on the CPU; a 3 s utterance takes
# about 0.3 s on eight laptop threads where whisper-server takes 16 s.
#
# Two things the model needs that whisper does not: the audio is scaled to a fixed peak level first
# (it returns nothing on very quiet input), and 1.5 s of silence is appended so the last word is
# emitted. Start: asr_server --model-dir DIR [--int8] [--threads 4] [--port 8081].
import argparse
import os
import threading
import time

import numpy as np

from semubot_brain.http_service import JsonHandler, multipart_file, read_wav, serve


class Zipformer:
    """sherpa-onnx online recogniser used offline: one whole utterance in, its text out."""

    def __init__(self, model_dir, int8=False, threads=4, normalise=0.5, tail_pad=1.5,
                 provider='cpu'):
        import sherpa_onnx
        suffix = '.int8.onnx' if int8 else '.onnx'
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=os.path.join(model_dir, 'tokens.txt'),
            encoder=os.path.join(model_dir, 'encoder' + suffix),
            decoder=os.path.join(model_dir, 'decoder' + suffix),
            joiner=os.path.join(model_dir, 'joiner' + suffix),
            num_threads=threads, provider=provider)
        self.normalise = normalise
        self.tail_pad = tail_pad
        self.lock = threading.Lock()
        self.name = os.path.basename(os.path.normpath(model_dir)) + (' int8' if int8 else '')

    def transcribe(self, rate, pcm_bytes):
        pcm = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        peak = float(np.abs(pcm).max()) if pcm.size else 0.0
        if self.normalise and peak > 0:
            pcm = pcm * (self.normalise / peak)
        with self.lock:
            stream = self.recognizer.create_stream()
            stream.accept_waveform(rate, pcm)
            stream.accept_waveform(rate, np.zeros(int(rate * self.tail_pad), dtype=np.float32))
            stream.input_finished()
            while self.recognizer.is_ready(stream):
                self.recognizer.decode_stream(stream)
            return self.recognizer.get_result(stream).strip()


def make_handler(recogniser):
    class Handler(JsonHandler):
        def do_GET(self):
            self.send_json({'status': 'ok', 'model': recogniser.name})

        def do_POST(self):
            if self.path.rstrip('/') != '/inference':
                return self.send_json({'error': 'not found'}, 404)
            data = multipart_file(self.body(), self.headers.get('Content-Type'))
            if data is None:
                return self.send_json({'error': 'multipart field "file" missing'}, 400)
            try:
                rate, pcm = read_wav(data)
            except ValueError as e:
                return self.send_json({'error': str(e)}, 400)
            start = time.monotonic()
            text = ' '.join(recogniser.transcribe(rate, pcm).split())
            took = time.monotonic() - start
            self.log_message('%.1f s audio -> %d chars in %.2f s', len(pcm) / 2 / rate,
                             len(text), took)
            self.send_json({'text': text})
    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-dir', required=True,
                    help='directory with encoder/decoder/joiner .onnx and tokens.txt')
    ap.add_argument('--int8', action='store_true', help='use the *.int8.onnx files')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--port', type=int, default=8081)
    ap.add_argument('--normalise', type=float, default=0.5,
                    help='peak level the audio is scaled to before recognition, 0 = off')
    ap.add_argument('--tail-pad', type=float, default=1.5,
                    help='seconds of silence appended so the last word is emitted')
    ap.add_argument('--provider', default='cpu')
    args = ap.parse_args()
    start = time.monotonic()
    recogniser = Zipformer(args.model_dir, args.int8, args.threads, args.normalise,
                           args.tail_pad, args.provider)
    print(f'{recogniser.name} loaded in {time.monotonic() - start:.1f} s', flush=True)
    serve(make_handler(recogniser), args.port)


if __name__ == '__main__':
    main()
