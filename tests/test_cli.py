from evirca.cli import main


def test_config_command(capsys):
    assert main(["config"]) == 0
    assert "hypothesis" in capsys.readouterr().out


def test_demo_command(capsys):
    assert main(["demo", "--incidents", "3"]) == 0
    out = capsys.readouterr().out
    assert "EviRCA" in out and "Diagnosis" in out
