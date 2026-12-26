"""Checks on a finished transcript: repetition loops and the transcript's language."""

import zlib

# A window whose text compresses this well is a loop, not speech.
LOOP_COMPRESSION_RATIO = 4.0
LOOP_WINDOW_WORDS = 300
# Fail the transcript when this share of it is looped AND one phrase repeats back-to-back this often.
LOOP_MAX_SHARE = 0.10
LOOP_MIN_REPEATS = 20
MAX_PHRASE_WORDS = 20

_DANISH = frozenset("og det er en jeg ikke som til på med har af den så vi kan der at du var".split())
_ENGLISH = frozenset("the and is that to of it you in this was he i they what".split())


def _max_back_to_back_repeats(words: list[str]) -> int:
    norm = [w.lower().strip(".,!?") for w in words]
    n, best = len(norm), 0
    for size in range(1, MAX_PHRASE_WORDS + 1):
        i = 0
        while i + 2 * size <= n:
            reps = 1
            while i + (reps + 1) * size <= n and norm[i + reps * size : i + (reps + 1) * size] == norm[i : i + size]:
                reps += 1
            best = max(best, reps)
            i += (reps - 1) * size if reps > 1 else 1
    return best


def loop_stats(text: str) -> tuple[float, int]:
    """(share of 300-word windows that are loops, most back-to-back repeats of one phrase)."""
    words = text.split()
    if not words:
        return 0.0, 0
    windows = [" ".join(words[i : i + LOOP_WINDOW_WORDS]).encode() for i in range(0, len(words), LOOP_WINDOW_WORDS)]
    looped = sum(len(w) / max(1, len(zlib.compress(w))) > LOOP_COMPRESSION_RATIO for w in windows)
    return looped / len(windows), _max_back_to_back_repeats(words)


def is_looping(text: str) -> bool:
    share, repeats = loop_stats(text)
    return share >= LOOP_MAX_SHARE and repeats >= LOOP_MIN_REPEATS


def detect_text_language(text: str) -> str:
    """'danish' or 'english', by common words across the whole text (a Danish ad can't tip it)."""
    words = [w.lower().strip(".,!?\"'") for w in text.split()]
    danish = sum(w in _DANISH for w in words)
    english = sum(w in _ENGLISH for w in words)
    return "danish" if danish > english else "english"
