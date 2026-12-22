from app.services.embedder import CONTEXT_SUMMARY_CHARS, build_context_header


def test_header_full():
    h = build_context_header("Pod", "Ep 1", "Kort resumé.")
    assert h == "Podcast: Pod\nEpisode: Ep 1\nSummary: Kort resumé.\n\n"


def test_header_without_summary():  # Review Focus #4
    assert build_context_header("Pod", "Ep", None) == "Podcast: Pod\nEpisode: Ep\n\n"
    assert build_context_header("Pod", "Ep", "   ") == "Podcast: Pod\nEpisode: Ep\n\n"


def test_header_truncates_summary_on_word_boundary():
    h = build_context_header("P", "E", "ord " * 200)
    summary_line = h.splitlines()[2]
    assert len(summary_line) <= len("Summary: ") + CONTEXT_SUMMARY_CHARS + 1 and summary_line.endswith("…")


def test_header_all_empty():
    assert build_context_header(None, None, None) == ""


def test_header_collapses_newlines_so_it_stays_three_lines():
    h = build_context_header("Pod\ncast", "Ep\r\n1", "Linje et.\nLinje to.")
    assert h == "Podcast: Pod cast\nEpisode: Ep 1\nSummary: Linje et. Linje to.\n\n"
