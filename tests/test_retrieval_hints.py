"""Pure tests for retrieval query hints."""

from src.retrieval import _employment_query_hint


def test_employment_hint_positive():
    assert _employment_query_hint("What is my job?")
    assert _employment_query_hint("Where do I work")
    assert _employment_query_hint("my career plans")
    assert _employment_query_hint("Describe my position at the firm")


def test_employment_hint_negative():
    assert not _employment_query_hint("How to improve my tech skills?")
    assert not _employment_query_hint("What is my dog's name?")
