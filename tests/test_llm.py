from soundscape.llm import SceneNarrator, TemplateBackend, render_description
from soundscape.sed.events import Event


def test_offline_description_zh_mentions_scene_and_count():
    events = [Event(0.0, 1.0, "Dog"), Event(1.0, 2.0, "Speech")]
    text = render_description("park", events, "zh")
    assert "park" in text
    assert "2" in text


def test_offline_description_without_events():
    text = render_description("metro", [], "zh")
    assert "未检测到" in text


def test_offline_description_english():
    text = render_description("park", [Event(0.0, 1.0, "Dog")], "en")
    assert text.startswith("The acoustic scene")


def test_narrator_routes_through_backend():
    narrator = SceneNarrator(backend=TemplateBackend(lead_in="X:"), language="en")
    out = narrator.describe("park", [Event(0.0, 1.0, "Dog")])
    assert out.startswith("X:")
    assert "park" in out  # the built prompt embeds the scene


def test_narrator_defaults_to_offline():
    narrator = SceneNarrator(language="en")
    out = narrator.describe("park", [Event(0.0, 1.0, "Dog")])
    assert "park" in out


def test_unknown_language_raises():
    try:
        render_description("x", [], "fr")
    except ValueError:
        return
    raise AssertionError("expected ValueError for unsupported language")
