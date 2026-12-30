from dataclasses import replace
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from autococ.config import load_config
from autococ.errors import FlowError
from autococ.flow import FlowRunner, return_to_village
from autococ.scene import SceneSnapshot
from autococ.session import GameSession


class FlowTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        path = self.root / "config.toml"
        path.write_text("", encoding="utf-8")
        config = load_config(path)
        self.config = replace(
            config,
            runtime=replace(config.runtime, screenshot_dir=self.root / "screenshots", report_dir=self.root / "reports"),
            stop=replace(config.stop, max_runs=1),
        )
        self.frame = self.root / "observed.png"
        self.frame.write_bytes(b"test-frame")
        self.session = Mock(spec=GameSession)
        self.session.config = self.config
        self.session.events_path = self.root / "events.jsonl"
        self.session.last_snapshot = self.snapshot()
        self.session.observe.return_value = self.session.last_snapshot
        self.factory = Mock(return_value=self.session)
        self.adb = _FailingADB()
        self.logger = Mock(spec=logging.Logger)

    def snapshot(self, scene: str = "village", confidence: float = 0.95) -> SceneSnapshot:
        return SceneSnapshot(scene, confidence, self.frame, {
            "source_resolution": [2560, 1440],
            "buttons": [{"name": "attack", "point": [50, 670], "text": "Attack"},
                        {"name": "shop", "point": [1200, 670], "text": "Shop"}],
        })

    def test_removed_profile_actions_cannot_be_dispatched(self) -> None:
        runner = FlowRunner(self.config, self.adb, "offline", session_factory=self.factory)
        for task in ("donate", "recover", "settle"):
            with self.subTest(task=task), self.assertRaisesRegex(FlowError, "No task handler"):
                runner._handler(task)
        self.factory.assert_not_called()

    def test_account_in_use_return_to_village_never_waits_or_inputs(self) -> None:
        occupied = self.snapshot("account_in_use")
        with self.assertRaisesRegex(FlowError, "account_in_use"):
            return_to_village(self.session, initial_snapshot=occupied)
        self.session.wait_for.assert_not_called()
        self.session.click.assert_not_called()
        self.session.back.assert_not_called()

    def test_return_to_village_for_other_tasks_never_implicitly_retries_connection(self) -> None:
        self.session.observe.return_value = self.snapshot("disconnected")
        self.session.wait_for.side_effect = FlowError("Game interruption: disconnected")
        with patch("autococ.flow.recover_connection") as recovery:
            with self.assertRaisesRegex(FlowError, "disconnected"):
                return_to_village(self.session)
        recovery.assert_not_called()
        self.session.click.assert_not_called()
        self.session.back.assert_not_called()

    def test_return_to_village_exits_request_then_chat(self) -> None:
        request, chat, village = self.snapshot("request"), self.snapshot("clan_chat"), self.snapshot()
        self.session.observe.return_value = request
        self.session.wait_for.side_effect = [chat, village]
        self.assertIs(return_to_village(self.session), village)
        self.assertEqual([call.args[0] for call in self.session.back.call_args_list], [request, chat])
        targets = [call.args[0] for call in self.session.wait_for.call_args_list]
        self.assertNotIn("request", targets[0])
        self.assertIn("clan_chat", targets[0])
        self.assertNotIn("clan_chat", targets[1])

    def test_return_home_waits_for_overlay_to_finish_without_more_input(self) -> None:
        partial = self.snapshot()
        partial.observations["buttons"] = [{"name": "shop"}]
        home = self.snapshot()
        self.session.observe.side_effect = [self.snapshot("popup"), home]
        with patch("autococ.flow.time.sleep"):
            self.assertIs(return_to_village(self.session, initial_snapshot=partial), home)
        self.assertEqual(self.session.observe.call_count, 2)
        self.session.back.assert_not_called()
        self.session.click.assert_not_called()

    def test_background_shop_never_counts_as_verified_home(self) -> None:
        partial = self.snapshot()
        partial.observations["buttons"] = [{"name": "shop"}]
        self.session.observe.return_value = partial
        with patch("autococ.flow.time.sleep"), self.assertRaisesRegex(FlowError, "HOME navigation evidence"):
            return_to_village(self.session, initial_snapshot=partial)
        self.assertEqual(self.session.observe.call_count, 2)
        self.session.back.assert_not_called()
        self.session.click.assert_not_called()

    def test_recovery_does_not_repeat_back_without_scene_progress(self) -> None:
        self.session.observe.return_value = self.snapshot("request")
        self.session.wait_for.side_effect = FlowError("no scene change")
        with self.assertRaises(FlowError):
            return_to_village(self.session)
        self.session.back.assert_called_once()

    def test_recovery_cannot_loop_between_known_dialogs_forever(self) -> None:
        request, chat = self.snapshot("request"), self.snapshot("clan_chat")
        self.session.observe.return_value = request
        self.session.wait_for.side_effect = [chat, request, chat, request]
        with self.assertRaisesRegex(FlowError, "four"):
            return_to_village(self.session)
        self.assertEqual(self.session.back.call_count, 4)

class _FailingADB:
    def run(self, *args: object, **kwargs: object) -> object:
        raise AssertionError("Unit tests must not run ADB commands")

    def run_bytes(self, *args: object, **kwargs: object) -> bytes:
        raise AssertionError("Unit tests must not run ADB commands")


if __name__ == "__main__":
    unittest.main()
