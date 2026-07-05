import numpy as np

from soundscape.metrics.retrieval import (
    average_precision_at_k,
    identity_relevance,
    mean_average_precision_at_k,
    recall_at_k,
    retrieval_report,
)


def test_identity_similarity_is_perfect():
    sim = np.eye(5)
    rel = identity_relevance(5)
    assert recall_at_k(sim, rel, 1) == 1.0
    assert mean_average_precision_at_k(sim, rel, 10) == 1.0


def test_recall_increases_with_k():
    # correct item sits at rank 3 for every query
    n = 4
    sim = np.zeros((n, n))
    for i in range(n):
        sim[i, i] = 0.5  # relevant
        sim[i, (i + 1) % n] = 0.9
        sim[i, (i + 2) % n] = 0.8
    rel = identity_relevance(n)
    assert recall_at_k(sim, rel, 1) == 0.0
    assert recall_at_k(sim, rel, 3) == 1.0


def test_average_precision_single_query():
    # relevant item at position 2 -> AP = 1/2
    ap = average_precision_at_k([9, 0, 1], relevant_items=[0], k=10)
    assert abs(ap - 0.5) < 1e-9


def test_report_keys():
    sim = np.eye(6)
    report = retrieval_report(sim, ks=(1, 5))
    assert set(report) == {"R@1", "R@5", "mAP@10"}
    assert report["R@1"] == 1.0
