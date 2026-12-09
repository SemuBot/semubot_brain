"""Brain configuration from environment variables (see brain.env)."""
from dataclasses import dataclass
import os

from semubot_brain.llm_backends import ClaudeBackend, OpenAIChatBackend
from semubot_brain.usage import price_for

MODES = ('manual', 'local', 'cloud')
ENV_FILE = os.path.expanduser('~/.config/semubot/brain.env')
# Settings that describe the robot rather than the computer: they come from the robot profile
# (semubot_bringup/config/profiles) as ROS parameters. brain.env and the environment override them.
PROFILE_KEYS = ('tts_voice', 'tts_speaker', 'language', 'cloud_enabled', 'cloud_provider',
                'claude_model', 'openai_model', 'cloud_price_input', 'cloud_price_output')


def read_env_file(path):
    """Parse KEY=VALUE lines; blank lines and # comments are ignored."""
    values = {}
    try:
        with open(path, encoding='utf-8') as file:
            lines = file.read().splitlines()
    except FileNotFoundError:
        return values
    for line in lines:
        line = line.split(' #', 1)[0].strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        values[key.strip()] = value.strip().strip('"\'')
    return values


def profile_env(values):
    """Profile parameter values as env-style keys; unset (empty) ones are left out."""
    return {key.upper(): str(value) for key, value in values.items()
            if key in PROFILE_KEYS and value not in ('', None)}


@dataclass
class Config:
    whisper_url: str  # whisper-server or the brain's asr_server, same API
    tts_url: str  # the TartuNLP voice service
    pocket_tts_url: str  # the brain's tts_server (Pocket TTS), same API
    tts_voice: str  # auto | tartunlp | pocket
    tts_speaker: str  # '' = the voice's default speaker
    language: str  # et | et-en
    max_utterance_seconds: float  # the recogniser's limit per utterance
    local_backend: object
    cloud_backend: object  # None when misconfigured
    cloud_error: str  # why cloud_backend is None
    vad_model: str
    cloud_model: str = ''
    cloud_prices: tuple = None  # USD per million (input, output) tokens, None if unknown
    cloud_enabled: bool = True  # False: the profile forbids cloud mode on this robot


def load_config(env):
    local = OpenAIChatBackend(
        env.get('LOCAL_LLM_URL', 'http://127.0.0.1:8082'),
        model='local',
        extra_body={'cache_prompt': True},
        timeout=180,  # an uncached system prompt takes ~50 s on the NUC CPU
    )
    enabled = _enabled(env.get('CLOUD_ENABLED'))
    if enabled:
        cloud, error = _cloud_backend(env)
    else:
        cloud = None
        error = 'Cloud mode is disabled for this robot (cloud_enabled: false)'
    cloud_model = getattr(cloud, 'model', '')
    return Config(
        cloud_enabled=enabled,
        cloud_model=cloud_model,
        cloud_prices=price_for(cloud_model, env) if cloud else None,
        whisper_url=env.get('WHISPER_URL', 'http://127.0.0.1:8081/inference'),
        tts_url=env.get('TTS_URL', 'http://127.0.0.1:8001/v2'),
        pocket_tts_url=env.get('POCKET_TTS_URL', 'http://127.0.0.1:8002/v2'),
        tts_voice=env.get('TTS_VOICE', 'auto').strip().lower(),
        tts_speaker=env.get('TTS_SPEAKER', '').strip(),
        language=env.get('LANGUAGE', 'et').strip().lower(),
        max_utterance_seconds=_seconds(env.get('UTTERANCE_LIMIT'), 15.0),
        local_backend=local,
        cloud_backend=cloud,
        cloud_error=error,
        vad_model=os.path.expanduser(
            env.get('VAD_MODEL', '~/.local/share/semubot/silero_vad.onnx')),
    )


def _seconds(value, default):
    try:
        return float(value) if value not in (None, '') else default
    except ValueError:
        return default


def _enabled(value):
    """Read a yes/no setting: anything but false, no, off or 0 means enabled."""
    word = str(value if value is not None else '').strip().lower()
    return word not in ('false', 'no', 'off', '0')


def _cloud_backend(env):
    provider = env.get('CLOUD_PROVIDER', 'claude').strip().lower()
    if provider == 'claude':
        key = env.get('ANTHROPIC_API_KEY', '').strip()
        if not key:
            return None, 'CLOUD_PROVIDER=claude but ANTHROPIC_API_KEY is not set'
        model = env.get('CLAUDE_MODEL', '').strip() or 'claude-opus-5-5'
        return ClaudeBackend(model, key), ''
    if provider == 'openai':
        key = env.get('OPENAI_API_KEY', '').strip()
        model = env.get('OPENAI_MODEL', '').strip()
        if not key or not model:
            return None, 'CLOUD_PROVIDER=openai needs OPENAI_API_KEY and OPENAI_MODEL'
        return OpenAIChatBackend(
            'https://api.openai.com', model, api_key=key,
            max_tokens=1024, token_param='max_completion_tokens'), ''
    return None, f'Unknown CLOUD_PROVIDER {provider!r} (use claude or openai)'
