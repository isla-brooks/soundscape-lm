from soundscape.metrics.event import EventBasedMetrics, _max_bipartite_matching
from soundscape.sed.events import Event


def test_perfect_match():
    ref = [Event(0.0, 1.0, "Dog"), Event(2.0, 3.0, "Cat")]
    metrics = EventBasedMetrics(["Dog", "Cat"], t_collar=0.2)
    metrics.evaluate(ref, ref)
    assert metrics.results()["f_measure"] == 1.0


def test_onset_outside_collar_is_missed():
    ref = [Event(0.0, 1.0, "Dog")]
    est = [Event(0.5, 1.0, "Dog")]  # onset off by 0.5s > collar
    metrics = EventBasedMetrics(["Dog"], t_collar=0.2)
    metrics.evaluate(ref, est)
    result = metrics.results()
    assert result["recall"] == 0.0
    assert result["precision"] == 0.0


def test_wrong_label_not_matched():
    ref = [Event(0.0, 1.0, "Dog")]
    est = [Event(0.0, 1.0, "Cat")]
    metrics = EventBasedMetrics(["Dog", "Cat"], t_collar=0.2)
    metrics.evaluate(ref, est)
    assert metrics.results()["f_measure"] == 0.0


def test_bipartite_beats_greedy():
    # ref0 fits only est0; ref1 fits est0 or est1. Greedy on ref1-first could
    # steal est0 and lose a match; optimal matching keeps both.
    feasible = [[True, False], [True, True]]
    assert _max_bipartite_matching(feasible) == 2
