import soundscape


def test_version_is_nonempty_string():
    assert isinstance(soundscape.__version__, str)
    assert soundscape.__version__
