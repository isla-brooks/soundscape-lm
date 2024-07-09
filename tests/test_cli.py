from soundscape.cli import main


def test_scenes_lists_ten(capsys):
    assert main(["scenes"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 10
    assert "airport" in lines


def test_events_lists_speech(capsys):
    assert main(["events"]) == 0
    assert "Speech" in capsys.readouterr().out


def test_no_command_returns_error(capsys):
    assert main([]) == 1


def test_describe_english(capsys):
    assert main(["describe", "--scene", "park", "--lang", "en"]) == 0
    assert "park" in capsys.readouterr().out


def test_demo_runs_offline(capsys):
    assert main(["demo", "--seconds", "1", "--seed", "1"]) == 0
    assert "事件" in capsys.readouterr().out


def test_evaluate_segment_from_files(tmp_path, capsys):
    ref = tmp_path / "ref.txt"
    est = tmp_path / "est.txt"
    ref.write_text("0.0\t1.0\tDog\n", encoding="utf-8")
    est.write_text("0.0\t1.0\tDog\n", encoding="utf-8")
    code = main(
        ["evaluate", "--reference", str(ref), "--estimated", str(est), "--mode", "segment"]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "f_measure" in out
