import pytest

from semubot_brain import tts_settings

CURRENT = {'voice': 'auto', 'speaker': 'mari', 'speed': 1.0, 'language': 'et'}
SPEAKERS = {'tartunlp': ['albert', 'mari', 'vesta'], 'pocket': ['reporter', 'rohemae']}


def test_partial_updates_keep_the_other_values():
    assert tts_settings.validate({'speaker': 'albert'}, SPEAKERS, CURRENT) == {
        'voice': 'auto', 'speaker': 'albert', 'speed': 1.0, 'language': 'et'}
    assert tts_settings.validate({'speed': 1.25}, SPEAKERS, CURRENT) == {
        'voice': 'auto', 'speaker': 'mari', 'speed': 1.25, 'language': 'et'}


def test_auto_voice_follows_the_language_and_picks_that_voice_default_speaker():
    bilingual = tts_settings.validate({'language': 'et-en'}, SPEAKERS, CURRENT)
    assert tts_settings.active_voice(bilingual) == 'pocket'
    assert bilingual['speaker'] == 'reporter'  # mari does not exist there
    back = tts_settings.validate({'language': 'et'}, SPEAKERS, bilingual)
    assert tts_settings.active_voice(back) == 'tartunlp' and back['speaker'] == 'mari'


def test_explicit_voice_wins_over_the_language():
    fixed = tts_settings.validate({'voice': 'pocket'}, SPEAKERS, CURRENT)
    assert tts_settings.active_voice(fixed) == 'pocket' and fixed['speaker'] == 'reporter'
    still = tts_settings.validate({'language': 'et'}, SPEAKERS, fixed)
    assert tts_settings.active_voice(still) == 'pocket' and still['speaker'] == 'reporter'


def test_speaker_is_checked_against_the_active_voice():
    assert tts_settings.validate({'voice': 'pocket', 'speaker': 'rohemae'}, SPEAKERS, CURRENT)[
        'speaker'] == 'rohemae'
    with pytest.raises(ValueError):
        tts_settings.validate({'voice': 'pocket', 'speaker': 'mari'}, SPEAKERS, CURRENT)


def test_first_known_speaker_when_the_default_name_is_missing():
    speakers = {'tartunlp': ['albert'], 'pocket': ['kelmsaar']}
    assert tts_settings.validate({'voice': 'pocket'}, speakers, CURRENT)['speaker'] == 'kelmsaar'


@pytest.mark.parametrize('settings', [
    {'speaker': 'nobody'}, {'speaker': ''}, {'speaker': 5}, {'voice': 'siri'}, {'language': 'fi'},
    {'speed': 0.4}, {'speed': 2.1}, {'speed': 'fast'}, {'speed': True}, ['mari'],
])
def test_invalid_settings_raise(settings):
    with pytest.raises(ValueError):
        tts_settings.validate(settings, SPEAKERS, CURRENT)


def test_any_speaker_allowed_when_list_unknown():
    assert tts_settings.validate({'speaker': 'x'}, {}, CURRENT)['speaker'] == 'x'
    assert tts_settings.validate({'speaker': 'x'}, [], CURRENT)['speaker'] == 'x'


def test_defaults_from_the_profile():
    assert tts_settings.defaults() == CURRENT
    assert tts_settings.defaults('pocket', '', 'et')['speaker'] == 'reporter'
    assert tts_settings.defaults('auto', 'vesta', 'et')['speaker'] == 'vesta'
    assert tts_settings.defaults('nonsense', '', 'xx') == CURRENT


def test_save_and_load_roundtrip(tmp_path):
    path = str(tmp_path / 'sub' / 'tts.json')
    settings = {'voice': 'pocket', 'speaker': 'reporter', 'speed': 1.5, 'language': 'et-en'}
    tts_settings.save(path, settings)
    assert tts_settings.load(path, CURRENT) == settings


def test_load_falls_back_to_defaults(tmp_path):
    assert tts_settings.load(str(tmp_path / 'missing.json'), CURRENT) == CURRENT
    broken = tmp_path / 'tts.json'
    broken.write_text('{"speed": 9}')
    assert tts_settings.load(str(broken), CURRENT) == CURRENT
    old_format = tmp_path / 'old.json'
    old_format.write_text('{"speaker": "vesta", "speed": 1.2}')  # before voice and language
    assert tts_settings.load(str(old_format), CURRENT) == {
        'voice': 'auto', 'speaker': 'vesta', 'speed': 1.2, 'language': 'et'}
