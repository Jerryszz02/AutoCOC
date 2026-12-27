"""Opt-in local campaign image storage, without touching a device."""
from types import SimpleNamespace

import pytest

from autococ import campaign_frames as store, tool_campaign as campaign
from autococ.config import load_config
from autococ.hybrid_acceptance import Refused

RUN = "20260101-102030-123456-abcd1234"


@pytest.fixture
def paths(tmp_path, monkeypatch):
    base = tmp_path/"reports"/"accepted"
    base.mkdir(parents=True)
    monkeypatch.setattr(store, "PROJECT", base)
    return tmp_path/"ledger"/RUN, base


def test_frame_location_cannot_move_the_ledger(paths):
    directory, base = paths
    assert store.frame_directory(directory) == directory/"frames"
    assert store.preflight_frames() >= 1024**3 and not list(base.iterdir())
    assert not directory.exists()
    image_dir = store.reserve_frames(directory)
    assert image_dir == base/RUN/"frames" and store.frame_directory(directory) == image_dir
    assert (directory/"project-frames").read_text() == RUN
    assert not (directory/"frames").exists()
    with pytest.raises(Refused):
        store.reserve_frames(directory)
    assert store.frame_directory(directory) == image_dir


@pytest.mark.parametrize("conflict", ["previous", "different", "redirect", "missing", "storage", "duplicate"])
def test_frame_location_rejects_changed_or_ambiguous_directories(paths, conflict):
    directory, base = paths
    if conflict == "previous":
        (directory/"frames").mkdir(parents=True)
        with pytest.raises(Refused):
            store.reserve_frames(directory)
        assert not list(base.iterdir())
        return
    images = store.reserve_frames(directory)
    marker = directory/"project-frames"
    if conflict == "different":
        marker.write_text(RUN.upper())
    elif conflict == "redirect":
        marker.write_text("../different")
    elif conflict == "missing":
        marker.unlink()
    elif conflict == "storage":
        images.rmdir()
    elif conflict == "duplicate":
        (directory/"frames").mkdir()
    with pytest.raises(Refused):
        store.frame_directory(directory, project=True)


def test_preflight_checks_destination_before_any_connection(paths, monkeypatch):
    directory, base = paths
    monkeypatch.setattr(store.shutil, "disk_usage", lambda _: SimpleNamespace(free=1024**3-1))
    with pytest.raises(Refused):
        store.preflight_frames()
    assert not directory.exists()
    base.rmdir()
    with pytest.raises(Refused):
        store.preflight_frames()
    assert not base.exists()
    with pytest.raises(Refused):
        store.reserve_frames(directory.parent/"not-a-run")


def test_campaign_trial_selects_project_session_before_first_observation(paths, monkeypatch):
    from autococ import hybrid_samples_capture

    directory, base = paths
    display = SimpleNamespace(logical_id=7, physical_id=14)
    reader = SimpleNamespace(binding=[display], serial="local", adb=object())
    monkeypatch.setattr(hybrid_samples_capture, "_Reader", lambda config: reader)
    def connect(cls, config, adb, serial, folder, **options):
        assert options["launch"] is False and directory == folder
        assert cls is campaign.ProjectTrialSession
        assert store.frame_directory(folder) == base/RUN/"frames"
        return SimpleNamespace(capture=SimpleNamespace(input_display_id=7, screenshot_display_id=14))
    monkeypatch.setattr(campaign.TrialSession, "connect", classmethod(connect))
    runner = SimpleNamespace(project_frames=True)
    session = campaign.TrialRunner._connect(runner, None, None, None, directory)
    assert session.reader is reader


def test_session_uses_project_images_with_local_events(paths):
    directory, base = paths
    store.reserve_frames(directory)
    config = directory/"config.toml"
    config.write_text("")
    session = campaign.ProjectTrialSession(load_config(config), None, None, directory)
    assert session.events_path == directory/"events.jsonl"
    assert session.context.runtime.screenshot_dir == session._frame_directory() == base/RUN/"frames"
    assert not (directory/"frames").exists()
    shot = session._frame_directory()/"00010-visit.png"
    shot.write_bytes(b"local")
    events = [dict(kind="observation", frame=str(shot))]
    store.verify_frames(directory, events)
    with pytest.raises(Refused):
        store.verify_frames(directory, [dict(kind="observation", frame=str(config))])
    (directory/"project-frames").unlink()
    with pytest.raises(Refused):
        session._frame_directory()
    with pytest.raises(Refused):
        store.verify_frames(directory, events)


@pytest.mark.parametrize("large,limited", [(True, False), (True, True), (False, False)])
def test_project_capture_preserves_the_original_config(tmp_path, large, limited):
    from dataclasses import replace
    path = tmp_path/"capture.toml"
    path.write_text("[runtime]\npng_compression_level = 1\n")
    config = load_config(path)
    config = replace(config, vision_agent=replace(config.vision_agent, enabled=limited))
    actual = campaign._project_capture(config, (2 if large else 1)*1024**3)
    assert actual.runtime.png_compression_level == (0 if large and not limited else 1)
    assert config.runtime.png_compression_level == 1
    assert replace(actual, runtime=config.runtime) == config


@pytest.mark.parametrize("stage", ["board", "readonly"])
def test_readonly_never_uses_project_frames(stage, paths):
    directory, base = paths
    with pytest.raises(Refused, match="独立战斗"):
        campaign.run(stage, directory/"absent", project_frames=True)
    assert not list(base.iterdir())
