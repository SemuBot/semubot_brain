import threading

import pytest

from semubot_brain.speech_out import SentenceSpeaker, split_sentences


@pytest.mark.parametrize('text, sentences, rest', [
    ('', [], ''),
    ('Tere', [], 'Tere'),
    ('Tere!', [], 'Tere!'),  # nothing follows yet, so it may still continue
    ('Tere! Kuidas', ['Tere!'], 'Kuidas'),
    ('Kell on 15.30 ja väljas on soe. Kas', ['Kell on 15.30 ja väljas on soe.'], 'Kas'),
    ('Üks. Kaks? Kolm… neli', ['Üks.', 'Kaks?', 'Kolm…'], 'neli'),
])
def test_split_sentences(text, sentences, rest):
    assert split_sentences(text) == (sentences, rest)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_speaker_speaks_sentences_in_order_and_flushes_the_rest():
    played = []
    synthesised = []

    def synthesize(text):
        synthesised.append(text)
        return None if text == 'Katki.' else f'wav:{text}'.encode()
    speaker = SentenceSpeaker(synthesize, played.append)
    speaker.add('Tere! Ku')
    speaker.add('idas läheb? Katki. Hästi')
    speaker.finish()
    assert synthesised == ['Tere!', 'Kuidas läheb?', 'Katki.', 'Hästi']
    assert played == ['wav:Tere!'.encode(), 'wav:Kuidas läheb?'.encode(), 'wav:Hästi'.encode()]
    assert speaker.spoken == synthesised


def test_speaker_overlaps_synthesis_with_playback_and_records_first_audio():
    clock = Clock()
    playing = threading.Event()
    release = threading.Event()
    order = []

    def synthesize(text):
        order.append(('synth', text))
        clock.now += 1.0
        return b'w'

    def play(wav):
        order.append(('play', wav))
        playing.set()
        release.wait(timeout=5)
    speaker = SentenceSpeaker(synthesize, play, clock=clock)
    speaker.add('Üks. ')
    assert playing.wait(timeout=5)  # the first sentence plays ...
    speaker.add('Kaks. ')  # ... while the second one is synthesised
    assert order == [('synth', 'Üks.'), ('play', b'w'), ('synth', 'Kaks.')]
    release.set()
    speaker.finish()
    assert speaker.first_audio == 1.0 and speaker.synth_seconds == 2.0


def test_speaker_stops_when_keep_going_is_false():
    alive = [True]
    synthesised = []

    def synthesize(text):
        synthesised.append(text)
        alive[0] = False  # e.g. the mode changed after the first sentence
        return b'w'
    played = []
    speaker = SentenceSpeaker(synthesize, played.append, keep_going=lambda: alive[0])
    speaker.add('Üks. Kaks. Kolm.')
    speaker.finish()
    assert synthesised == ['Üks.']
    assert played == []  # playback checks too, nothing plays after the change
