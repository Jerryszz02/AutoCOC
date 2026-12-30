"""The GUI entry point can launch only the current task window."""
from unittest.mock import Mock

import pytest

from autococ import gui


def test_gui_launches_current_window(tmp_path, monkeypatch):
    root = Mock()
    task_window = Mock()
    monkeypatch.setattr(gui.tk, "Tk", lambda: root)
    monkeypatch.setattr(gui, "TaskWindow", task_window)
    config = tmp_path / "config.toml"
    assert gui.main(["--config", str(config)]) == 0
    task_window.assert_called_once_with(root, config)
    root.mainloop.assert_called_once()
    with pytest.raises(SystemExit):
        gui.main(["--legacy"])
    assert task_window.call_count == 1
