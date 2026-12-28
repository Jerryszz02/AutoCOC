from pathlib import Path
import subprocess

from scripts.test_changes import changed, select


def test_league_edit_stays_local_even_in_batch():
    fast, _, _ = select(["src/autococ/league_menu.py"])
    assert len(fast) == 3 and all("::" in test for test in fast)
    batch, _, _ = select(["src/autococ/league_menu.py"], True)
    assert batch == ["tests/test_league_menu.py", "tests/test_local_navigation.py"]


def test_shared_input_and_deduplication():
    cases, reasons, _ = select(["src/autococ/actions.py", "src/autococ/session.py", "tests/test_actions.py"], True)
    assert {"tests/test_daily.py", "tests/test_combat.py", "tests/test_session.py",
            "tests/test_battle_timeline.py"} <= set(cases)
    assert len(cases) == len(set(cases)) and len(reasons["shared"]) == 2
    assert select(["docs/a.md"])[0] == []
    assert select(["new.cfg"])[0] == ["tests"]


def test_git_includes_committed_staged_working_and_new(tmp_path):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=Tester", "-c", "user.email=test@example.invalid", *args],
                       cwd=tmp_path, check=True)

    git("init", "-q")
    for name in "abcd":
        (tmp_path / name).write_text(name)
    git("add", "a", "b", "c")
    git("commit", "-qm", "base")
    (tmp_path / "a").write_text("modified")
    git("commit", "-qam", "later")
    (tmp_path / "b").write_text("staged")
    git("add", "b")
    (tmp_path / "c").unlink()
    assert changed("HEAD~1", tmp_path) == list("abcd")
