"""Only the desktop may initiate live work."""
import pytest
from unittest.mock import patch

from autococ.cli import main


def test_default_launches_new_window_without_submitting_a_job():
    with patch("autococ.gui.main", return_value=0) as start:
        assert main(["--config", "local.toml"]) == 0
    start.assert_called_once_with(["--config", "local.toml"])


@pytest.mark.parametrize("arguments", [
    ["run", "--once"], ["gui", "--legacy"], ["--daily-once"], ["--combo-acceptance"],
    ["--strategy", "two_edge"], ["--strategy-file", "legacy.toml"],
])
def test_retired_handlers_are_unavailable(arguments):
    with patch("autococ.gui.main") as start, pytest.raises(SystemExit) as halt:
        main(arguments)
    assert halt.value.code == 2
    start.assert_not_called()


def test_check_offline_only(tmp_path, capsys):
    path = tmp_path / "config.toml"
    path.write_text('[battle]\nstrategy = "two_edge"\n', encoding="utf-8")
    with patch("autococ.adb.ADBClient.run") as run, patch("autococ.gui.main") as start:
        assert main(["check", "--config", str(path)]) == 0
        path.write_text("[battle]\nstrategy = 'unsupported'", encoding="utf-8")
        assert main(["check", "--config", str(path)]) == 1
    assert "unsupported" not in capsys.readouterr().err
    run.assert_not_called()
    start.assert_not_called()
