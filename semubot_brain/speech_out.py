"""Speak a reply sentence by sentence while the language model still writes it. No ROS."""
import queue
import re
import threading
import time

# A sentence ends at . ! ? or an ellipsis followed by white space; a dot inside a number
# (kell 15.30) or at the very end of the text so far does not split.
_SENTENCE_END = re.compile(r'(?<=[.!?\u2026])\s+')


def split_sentences(text):
    """Return (the finished sentences, the unfinished rest) of the text received so far."""
    parts = _SENTENCE_END.split(text)
    rest = parts.pop()
    return [p.strip() for p in parts if p.strip()], rest


class SentenceSpeaker:
    """Collect reply text as it arrives, synthesise each finished sentence, play them in order."""

    # Synthesis of the next sentence overlaps playback of the current one, so the robot starts
    # talking after the first sentence instead of after the whole reply.

    def __init__(self, synthesize, play, keep_going=lambda: True, clock=time.monotonic):
        self.synthesize = synthesize  # text -> WAV bytes, or None when synthesis failed
        self.play = play  # WAV bytes -> plays them, blocking
        self.keep_going = keep_going  # checked before every sentence; False stops the reply
        self.clock = clock
        self.buffer = ''
        self.spoken = []  # sentences handed to synthesis
        self.synth_seconds = 0.0
        self.first_audio = None  # clock() when the first sentence started playing
        self._sounds = queue.Queue()
        self._player = threading.Thread(target=self._play_all, daemon=True)
        self._player.start()

    def add(self, text):
        """Take the next piece of the reply; speaks every sentence it completes."""
        self.buffer += text
        sentences, self.buffer = split_sentences(self.buffer)
        for sentence in sentences:
            self._say(sentence)

    def finish(self):
        """Speak what is left in the buffer and wait until playback has ended."""
        rest = self.buffer.strip()
        self.buffer = ''
        if rest:
            self._say(rest)
        self._sounds.put(None)
        self._player.join()

    def _say(self, sentence):
        if not self.keep_going():
            return
        self.spoken.append(sentence)
        start = self.clock()
        wav = self.synthesize(sentence)
        self.synth_seconds += self.clock() - start
        if wav:
            self._sounds.put(wav)

    def _play_all(self):
        while True:
            wav = self._sounds.get()
            if wav is None:
                return
            if self.first_audio is None:
                self.first_audio = self.clock()
            if self.keep_going():
                self.play(wav)
