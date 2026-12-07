"""Text-to-speech service with the TartuNLP API, backed by Pocket TTS."""
# GET /v2 -> {"speakers": [{"name": ...}]}; POST /v2 {"text", "speaker", "speed"} -> 16-bit WAV.
# The same two calls the brain makes to the TartuNLP container, so the brain can switch voices by
# URL. Speakers are the WAV files in --voices (one short recording each, the file name is the
# speaker name); speed is applied with sox tempo (pitch kept) when sox is installed.
# Start: tts_server --config estonian.yaml --voices DIR [--port 8002].
import argparse
import os
import shutil
import subprocess
import threading
import time

from semubot_brain.http_service import JsonHandler, serve, write_wav


class PocketVoices:
    """Pocket TTS loaded once, one cloned-voice state per speaker."""

    def __init__(self, config, voices_dir, temperature=0.3):
        import torch  # noqa: F401  (pocket-tts needs it; fail early with a clear message)
        from pocket_tts.models.tts_model import TTSModel
        self.model = TTSModel.load_model(config=config, temp=temperature)
        self.rate = self.model.config.mimi.sample_rate
        self.states = {}
        for name in sorted(os.listdir(voices_dir)):
            if name.lower().endswith('.wav'):
                path = os.path.join(voices_dir, name)
                self.states[name[:-4]] = self.model.get_state_for_audio_prompt(path)
        if not self.states:
            raise SystemExit(f'no .wav voice files in {voices_dir}')
        self.lock = threading.Lock()

    @property
    def speakers(self):
        return list(self.states)

    def synthesize(self, text, speaker):
        with self.lock:
            audio = self.model.generate_audio(self.states[speaker], text)
        pcm = audio.detach().cpu().float().clamp(-1, 1).numpy().reshape(-1)
        return (pcm * 32767).astype('<i2').tobytes()


def change_tempo(wav_bytes, speed):
    """Speed up or slow down a WAV with sox (pitch unchanged); unchanged if sox is missing."""
    if abs(speed - 1.0) < 0.01 or not shutil.which('sox'):
        return wav_bytes
    result = subprocess.run(['sox', '-t', 'wav', '-', '-t', 'wav', '-', 'tempo', '-s', str(speed)],
                            input=wav_bytes, capture_output=True)
    return result.stdout if result.returncode == 0 and result.stdout else wav_bytes


def make_handler(voices):
    import json

    class Handler(JsonHandler):
        def do_GET(self):
            if self.path.rstrip('/') == '/v2':
                return self.send_json({'speakers': [{'name': n} for n in voices.speakers]})
            self.send_json({'status': 'ok', 'speakers': voices.speakers})

        def do_POST(self):
            if self.path.rstrip('/') != '/v2':
                return self.send_json({'error': 'not found'}, 404)
            try:
                request = json.loads(self.body())
                text = str(request['text']).strip()
                speaker = request.get('speaker') or voices.speakers[0]
                speed = float(request.get('speed', 1.0))
            except (ValueError, KeyError, TypeError) as e:
                return self.send_json({'error': f'bad request: {e}'}, 400)
            if not text:
                return self.send_json({'error': 'text is empty'}, 400)
            if speaker not in voices.speakers:
                return self.send_json({'error': f'unknown speaker {speaker!r}'}, 400)
            start = time.monotonic()
            wav = change_tempo(write_wav(voices.rate, voices.synthesize(text, speaker)), speed)
            self.log_message('%d chars, %s, speed %.2f -> %.1f s audio in %.2f s', len(text),
                             speaker, speed, (len(wav) - 44) / 2 / voices.rate,
                             time.monotonic() - start)
            self.send(200, wav, 'audio/wav')
    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True, help='Pocket TTS model config (yaml or hf:// path)')
    ap.add_argument('--voices', required=True, help='directory of <speaker>.wav voice samples')
    ap.add_argument('--port', type=int, default=8002)
    ap.add_argument('--temperature', type=float, default=0.3)
    args = ap.parse_args()
    start = time.monotonic()
    voices = PocketVoices(args.config, args.voices, args.temperature)
    print(f'Pocket TTS loaded in {time.monotonic() - start:.1f} s, speakers: '
          f'{", ".join(voices.speakers)}', flush=True)
    serve(make_handler(voices), args.port)


if __name__ == '__main__':
    main()
