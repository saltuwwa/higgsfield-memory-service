"""Token-bounded context fallback."""

from src.context_assembly import count_tokens, truncate_text_to_token_budget


def test_truncate_respects_token_budget():
    long_text = "word " * 5000
    assert count_tokens(long_text) > 50
    clipped = truncate_text_to_token_budget(long_text, 50)
    assert count_tokens(clipped) <= 50


def test_truncate_empty_and_small():
    assert truncate_text_to_token_budget("", 10) == ""
    assert truncate_text_to_token_budget("hi", 100) == "hi"
