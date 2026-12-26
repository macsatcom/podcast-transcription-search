from pathlib import Path

from app.services.transcript_quality import detect_text_language, is_looping, loop_stats

FIXTURES = Path(__file__).parent / "fixtures"
# Real, clean transcript excerpts (3000 words each) from cloud transcriptions.
ENGLISH = (FIXTURES / "speech_english.txt").read_text()
DANISH = (FIXTURES / "speech_danish.txt").read_text()


def test_normal_speech_is_not_a_loop():
    assert not is_looping(ENGLISH)
    assert not is_looping(DANISH)
    assert loop_stats(ENGLISH)[0] == 0.0


def test_whisper_repetition_loop_is_detected():
    # Real case: an English episode that degenerated into "børn og de gamle" for over half the text.
    text = ENGLISH + " børn og de gamle" * 1500
    share, repeats = loop_stats(text)
    assert share > 0.5 and repeats >= 20
    assert is_looping(text)


def test_short_loop_in_an_ad_is_tolerated():
    # A few seconds of looped ad copy must not fail a whole episode.
    text = ENGLISH + " Hvis du har hver morgenfølge." * 25 + DANISH
    assert not is_looping(text)


def test_language_comes_from_words_not_special_letters():
    # Danish text without æ/ø/å, and English text with a Danish ad in front.
    assert detect_text_language("Det er en god vin, og den er ikke dyr. Vi har den med i dag. " * 20) == "danish"
    ad = "Hvordan bliver min arbejdsdag nemmere? Så slipper du for køen hos bageren. "
    assert detect_text_language(ad + ENGLISH) == "english"
    assert detect_text_language(DANISH) == "danish"
