from soundscape.metrics.segment import SegmentBasedMetrics
from soundscape.sed.events import Event


def test_perfect_match_scores_one():
    ref = [Event(0.0, 2.0, "Dog"), Event(3.0, 4.0, "Cat")]
    metrics = SegmentBasedMetrics(["Dog", "Cat"], time_resolution=1.0)
    metrics.evaluate(ref, ref, duration=5.0)
    result = metrics.results()
    assert result["overall"]["f_measure"] == 1.0
    assert result["overall"]["error_rate"] == 0.0


def test_missed_event_counts_as_deletion():
    ref = [Event(0.0, 2.0, "Dog")]
    est: list[Event] = []
    metrics = SegmentBasedMetrics(["Dog"], time_resolution=1.0)
    metrics.evaluate(ref, est, duration=2.0)
    result = metrics.results()
    assert result["overall"]["recall"] == 0.0
    assert result["overall"]["deletion_rate"] == 1.0


def test_false_alarm_counts_as_insertion():
    ref: list[Event] = []
    est = [Event(0.0, 1.0, "Dog")]
    metrics = SegmentBasedMetrics(["Dog"], time_resolution=1.0)
    # one reference segment so nref > 0
    metrics.evaluate([Event(1.0, 2.0, "Dog")], est + [Event(1.0, 2.0, "Dog")], duration=2.0)
    result = metrics.results()
    assert result["overall"]["insertion_rate"] == 1.0


def test_class_wise_breakdown_present():
    metrics = SegmentBasedMetrics(["Dog", "Cat"], time_resolution=0.5)
    metrics.evaluate([Event(0.0, 1.0, "Dog")], [Event(0.0, 1.0, "Dog")], duration=1.0)
    result = metrics.results()
    assert set(result["class_wise"]) == {"Dog", "Cat"}
    assert result["class_wise"]["Dog"]["f_measure"] == 1.0
