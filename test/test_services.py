"""The brain's own ASR and TTS services, through a real local socket with fake models."""
from http.server import ThreadingHTTPServer
import json
import threading
import wave

import pytest
import requests

from semubot_brain import asr_server, tts_server
from semubot_brain.http_service import multipart_file, read_wav, write_wav


@pytest.fixture
def served():
    servers = []

    def start(handler):
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f'http://127.0.0.1:{server.server_address[1]}'
    yield start
    for server in servers:
        server.shutdown()


class FakeRecogniser:
    name = 'fake'

    def __init__(self):
        self.calls = []

    def transcribe(self, rate, pcm):
        self.calls.append((rate, len(pcm)))
        return '  Tere, Semu!  '


def test_multipart_file_parses_the_file_field():
    body = (b'--XX\r\nContent-Disposition: form-data; name="other"\r\n\r\nno\r\n'
            b'--XX\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
            b'Content-Type: audio/wav\r\n\r\nRIFF\x00\x01\r\n--XX--\r\n')
    assert multipart_file(body, 'multipart/form-data; boundary=XX') == b'RIFF\x00\x01'
    assert multipart_file(body, 'multipart/form-data; boundary="XX"', 'other') == b'no'
    assert multipart_file(body, 'multipart/form-data; boundary=XX', 'missing') is None
    assert multipart_file(body, 'application/json') is None


def test_wav_roundtrip_and_rejections():
    pcm = (b'\x00\x10' * 160)
    rate, data = read_wav(write_wav(16000, pcm))
    assert rate == 16000 and data == pcm
    with pytest.raises(ValueError):
        read_wav(b'not a wav')


def test_asr_service_speaks_the_whisper_server_api(served):
    recogniser = FakeRecogniser()
    url = served(asr_server.make_handler(recogniser))
    wav = write_wav(16000, b'\x00\x08' * 16000)
    # The same request the brain's _transcribe sends to whisper-server
    response = requests.post(url + '/inference', files={'file': ('audio.wav', wav, 'audio/wav')})
    assert response.status_code == 200 and response.json() == {'text': 'Tere, Semu!'}
    assert recogniser.calls == [(16000, 32000)]
    assert requests.get(url + '/').json() == {'status': 'ok', 'model': 'fake'}
    assert requests.post(url + '/inference', data=b'x').status_code == 400
    bad = requests.post(url + '/inference', files={'file': ('a.wav', b'nope', 'audio/wav')})
    assert bad.status_code == 400
    assert requests.post(url + '/other', files={'file': ('a.wav', wav)}).status_code == 404


class FakeVoices:
    rate = 24000
    speakers = ['reporter', 'kelmsaar']

    def __init__(self):
        self.calls = []

    def synthesize(self, text, speaker):
        self.calls.append((text, speaker))
        return b'\x00\x01' * 2400  # 0.1 s


def test_tts_service_speaks_the_tartunlp_api(served, monkeypatch):
    monkeypatch.setattr(tts_server, 'change_tempo', lambda wav, speed: wav)
    voices = FakeVoices()
    url = served(tts_server.make_handler(voices))
    # The same two calls the brain makes: GET /v2 for the speakers, POST /v2 for audio
    assert requests.get(url + '/v2').json() == {
        'speakers': [{'name': 'reporter'}, {'name': 'kelmsaar'}]}
    response = requests.post(url + '/v2', json={'text': ' Tere! ', 'speaker': 'kelmsaar',
                                                'speed': 1.0})
    assert response.status_code == 200
    assert response.headers['Content-Type'] == 'audio/wav'
    rate, pcm = read_wav(response.content)
    assert rate == 24000 and len(pcm) == 4800
    assert voices.calls == [('Tere!', 'kelmsaar')]
    assert requests.post(url + '/v2', json={'text': 'x'}).status_code == 200  # default speaker
    assert voices.calls[-1] == ('x', 'reporter')
    assert requests.post(url + '/v2', json={'text': '  '}).status_code == 400
    assert requests.post(url + '/v2', json={'text': 'x', 'speaker': 'mari'}).status_code == 400
    assert requests.post(url + '/v2', data=b'{').status_code == 400


def test_change_tempo_keeps_the_audio_when_nothing_to_do():
    wav = write_wav(16000, b'\x00\x00' * 160)
    assert tts_server.change_tempo(wav, 1.0) is wav
    faster = tts_server.change_tempo(wav, 2.0)  # sox when installed, else unchanged
    with wave.open(__import__('io').BytesIO(faster)) as w:
        assert w.getframerate() == 16000


def test_json_is_utf8_with_estonian_letters(served):
    class Recogniser(FakeRecogniser):
        def transcribe(self, rate, pcm):
            return 'Kõik sõnad ääres'
    url = served(asr_server.make_handler(Recogniser()))
    wav = write_wav(16000, b'\x00\x00' * 160)
    raw = requests.post(url + '/inference', files={'file': ('a.wav', wav, 'audio/wav')}).content
    assert json.loads(raw) == {'text': 'Kõik sõnad ääres'}
