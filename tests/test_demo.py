import pytest

from rag_lab.models import SearchResult

demo = pytest.importorskip("rag_lab.demo", reason="Hosted inference dependencies are optional")


def test_answer_support_requires_a_contiguous_phrase_in_a_single_chunk():
    passages = [
        SearchResult(1, 8, "She carried a glass", 0.8),
        SearchResult(2, 9, "slipper that sparkled.", 0.7),
        SearchResult(3, 0, "The prince picked up a glass slipper.", 0.6),
    ]

    assert demo.source_for("Glass slipper!", passages) == 0
    assert demo.source_for("glass slipper", passages[:2]) is None
    assert demo.source_for("prince picked up a glass slip", passages) is None
    assert demo.source_for("...", passages) is None
