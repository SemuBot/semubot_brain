"""Chat history kept between turns, plus a short log of the conversation for the chest display."""
import collections
import time


class Conversation:

    def __init__(self, max_exchanges=12, keep_exchanges=None, idle_reset=300.0,
                 clock=time.monotonic):
        self.max_exchanges = max_exchanges
        # Past max_exchanges the history is cut back to keep_exchanges in one step, not one
        # exchange per turn, so the messages the model has already cached stay identical for
        # several turns in a row (llama.cpp re-reads everything after the first changed token).
        self.keep_exchanges = max_exchanges // 2 if keep_exchanges is None else keep_exchanges
        self.idle_reset = idle_reset  # Seconds without an exchange before a new conversation
        self.clock = clock
        self.messages = []
        self.last_activity = clock()

    def reset(self):
        self.messages = []

    def expire_if_idle(self):
        """Forget the history after idle_reset seconds of silence; True if it was forgotten."""
        if self.messages and self.clock() - self.last_activity >= self.idle_reset:
            self.reset()
            return True
        return False

    def ask(self, backend, system_prompt, user_text, on_text=None):
        """Get a reply for user_text; history only changes if the backend succeeds."""
        # With on_text and a backend that has stream(), every piece of the reply is handed to
        # on_text as it arrives; other backends hand over the whole reply once.
        self.expire_if_idle()
        user_message = {'role': 'user', 'content': user_text}
        messages = self.messages + [user_message]
        if on_text is not None and hasattr(backend, 'stream'):
            pieces = []
            for piece in backend.stream(system_prompt, messages):
                pieces.append(piece)
                on_text(piece)
            reply = ''.join(pieces).strip()
        else:
            reply = backend.reply(system_prompt, messages)
            if on_text is not None:
                on_text(reply)
        self.messages += [user_message, {'role': 'assistant', 'content': reply}]
        if len(self.messages) > 2 * self.max_exchanges:
            self.messages = self.messages[-2 * self.keep_exchanges:]
        self.last_activity = self.clock()
        return reply


class ConversationLog:
    """Last few things heard and said. Kept in memory only, never written to disk."""

    KINDS = ('heard', 'said', 'typed', 'info', 'error', 'audio')  # audio: recording events

    def __init__(self, size=30, clock=time.time):
        self.entries = collections.deque(maxlen=size)
        self.clock = clock

    def add(self, kind, text, details=None):
        """details: optional short note, e.g. how long each step took."""
        if kind not in self.KINDS:
            raise ValueError(f'unknown log entry kind {kind!r}')
        entry = {'time': round(self.clock(), 1), 'kind': kind, 'text': text}
        if details:
            entry['details'] = details
        self.entries.append(entry)

    def clear(self):
        self.entries.clear()

    def as_list(self):
        return list(self.entries)
