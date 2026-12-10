"""
Speech settings shared through ~/.config/semubot/tts.json.

Voice service, speaker, speed and language.
"""
# voice: which text-to-speech service speaks, 'tartunlp' or 'pocket', or 'auto' = the TartuNLP
# voice in the Estonian-only language mode and Pocket TTS in the bilingual one.
# language: 'et' (the robot answers in Estonian only) or 'et-en' (it may answer in English when
# spoken to in English and returns to Estonian when the person does).
import json
import os

SETTINGS_FILE = os.path.expanduser('~/.config/semubot/tts.json')
MIN_SPEED = 0.5  # Limits of the TartuNLP TTS API
MAX_SPEED = 2.0
VOICES = ('auto', 'tartunlp', 'pocket')
LANGUAGES = ('et', 'et-en')
DEFAULT_SPEAKER = {'tartunlp': 'mari', 'pocket': 'reporter'}
KEYS = ('voice', 'speaker', 'speed', 'language')


def active_voice(settings):
    """Name the service that speaks for these settings: 'tartunlp' or 'pocket'."""
    if settings['voice'] != 'auto':
        return settings['voice']
    return 'tartunlp' if settings['language'] == 'et' else 'pocket'


def validate(settings, speakers, current):
    """Return clean settings from a partial update, or raise ValueError."""
    # speakers: {'tartunlp': [names], 'pocket': [names]} as read from the services (an empty
    # list means the service could not be asked, so any name passes), or one list for the
    # active voice.
    if not isinstance(settings, dict):
        raise ValueError('settings must be a JSON object')
    voice = settings.get('voice', current['voice'])
    if voice not in VOICES:
        raise ValueError(f'voice must be one of {", ".join(VOICES)}')
    language = settings.get('language', current['language'])
    if language not in LANGUAGES:
        raise ValueError(f'language must be one of {", ".join(LANGUAGES)}')
    speed = settings.get('speed', current['speed'])
    if isinstance(speed, bool) or not isinstance(speed, (int, float)):
        raise ValueError('speed must be a number')
    if not MIN_SPEED <= speed <= MAX_SPEED:
        raise ValueError(f'speed must be between {MIN_SPEED} and {MAX_SPEED}')
    new = {'voice': voice, 'language': language, 'speed': round(float(speed), 2)}
    active = active_voice(new)
    known = speakers.get(active, []) if isinstance(speakers, dict) else list(speakers)
    if 'speaker' in settings:
        speaker = settings['speaker']
    elif active == active_voice(current):
        speaker = current['speaker']
    else:  # the service changed, its speaker names with it
        speaker = DEFAULT_SPEAKER[active] if DEFAULT_SPEAKER[active] in known or not known \
            else known[0]
    if not isinstance(speaker, str) or not speaker:
        raise ValueError('speaker must be a name')
    if known and speaker not in known:
        raise ValueError(f'unknown speaker {speaker!r} for the {active} voice')
    new['speaker'] = speaker
    return {key: new[key] for key in KEYS}


def defaults(voice='auto', speaker='', language='et'):
    """Build the settings used before anything was saved; speaker '' = the voice's default."""
    base = {'voice': voice if voice in VOICES else 'auto', 'speaker': '', 'speed': 1.0,
            'language': language if language in LANGUAGES else 'et'}
    base['speaker'] = speaker or DEFAULT_SPEAKER[active_voice(base)]
    return base


def load(path, default):
    """Read the saved settings over the defaults; the defaults alone if the file is unusable."""
    try:
        with open(path, encoding='utf-8') as file:
            saved = json.load(file)
        return validate({k: v for k, v in saved.items() if k in KEYS}, {}, default)
    except (OSError, ValueError, AttributeError):
        return dict(default)


def save(path, settings):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + '.tmp'
    with open(temporary, 'w', encoding='utf-8') as file:
        json.dump(settings, file)
    os.replace(temporary, path)
