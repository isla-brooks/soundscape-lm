import numpy as np

from soundscape.retrieval import EmbeddingIndex, batch_search, search


def test_search_orders_by_similarity():
    index = EmbeddingIndex(np.eye(3), ids=["a", "b", "c"])
    results = search(index, np.array([1.0, 0.0, 0.0]))
    assert results[0].id == "a"
    assert results[0].rank == 0
    assert results[0].score > results[1].score


def test_top_k_limits_results():
    index = EmbeddingIndex(np.eye(5))
    assert len(search(index, np.eye(5)[0], top_k=2)) == 2


def test_batch_search_one_list_per_query():
    index = EmbeddingIndex(np.eye(4))
    out = batch_search(index, np.eye(4), top_k=1)
    assert len(out) == 4
    assert all(len(r) == 1 for r in out)
    # each query's best match is the matching row
    assert [r[0].id for r in out] == ["0", "1", "2", "3"]


def test_dimension_mismatch_raises():
    index = EmbeddingIndex(np.eye(3))
    try:
        search(index, np.zeros(4))
    except ValueError:
        return
    raise AssertionError("expected ValueError for dimension mismatch")
