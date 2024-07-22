from soundscape.io.labels import (
    read_event_list,
    read_scene_labels,
    write_event_list,
    write_scene_labels,
)
from soundscape.sed.events import Event


def test_event_list_roundtrip(tmp_path):
    events = [Event(0.0, 1.5, "Dog"), Event(2.0, 3.0, "Cat")]
    path = tmp_path / "events.txt"
    write_event_list(path, events)
    loaded = read_event_list(path)
    assert [e.as_tuple() for e in loaded] == [(0.0, 1.5, "Dog"), (2.0, 3.0, "Cat")]


def test_event_list_skips_comments_and_blanks(tmp_path):
    path = tmp_path / "events.txt"
    path.write_text("# header\n0.0\t1.0\tDog\n\n", encoding="utf-8")
    assert len(read_event_list(path)) == 1


def test_scene_labels_roundtrip(tmp_path):
    mapping = {"a.wav": "park", "b.wav": "metro"}
    path = tmp_path / "scenes.txt"
    write_scene_labels(path, mapping)
    assert read_scene_labels(path) == mapping


def test_malformed_event_line_raises(tmp_path):
    path = tmp_path / "events.txt"
    path.write_text("0.0\tDog\n", encoding="utf-8")  # only two fields
    try:
        read_event_list(path)
    except ValueError:
        return
    raise AssertionError("expected ValueError on malformed line")


def test_empty_event_list_writes_empty_file(tmp_path):
    path = tmp_path / "events.txt"
    write_event_list(path, [])
    assert path.read_text(encoding="utf-8") == ""
