import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from autococ import scout_return as sr
from autococ.hybrid_acceptance import Refused
from autococ.scene import SceneSnapshot


class ScoutReturnTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_id = "20261212-123456-123456-abc12345"
        self.root = Path(tmp.name).resolve()/"ledger"
        self.folder = self.root/f"review-{self.run_id}"
        self.folder.mkdir(parents=True)
        self.pending = self.root.parent/"single-pending.json"
        self.pending.write_text(json.dumps(dict(run=self.run_id, action="battle")))
        self.end = dict(gold=3200, elixir=6000, dark_elixir=500, gems=8)
        self.data = dict(run=self.run_id, pending=sr.available(self.root, self.run_id), final=self.end)

    def frame(self, index):
        def row(text, box):
            return dict(text=text, bbox=box, confidence=.99)

        rows = [row("失败", [608, 195, 671, 236]), row("0%", [616, 98, 666, 136]),
                row("回营", [621, 606, 661, 632])]
        button = dict(rows[-1], point=[641, 619], name="return_home")
        for key, box in sr.recovery.HUD.items():
            rows.append(row(str(self.end[key]), box))
        data = dict(percentage=0, stars=0, loot=dict.fromkeys(sr.recovery.HUD, 0),
                    bonus=dict.fromkeys(sr.recovery.HUD, 0), event_reward=None,
                    evidence=dict(layout="regular_defeat_gold_elixir_only_v1"))
        path = self.folder/f"{index}.png"
        path.write_bytes(str(index).encode())
        return SceneSnapshot("settlement", .95, path, dict(ocr=rows, buttons=[button], settlement=data,
                             source_resolution=[2560, 1440], observed_at_monotonic=index))

    def test_only_exact_zero_result_and_credited_hud(self):
        self.assertEqual(sr.point(self.frame(1), self.end), [641, 619])
        for key in self.end.keys() - {"gems"}:
            with self.subTest(key=key), self.assertRaises(Refused):
                sr.point(self.frame(1), dict(self.end, **{key: self.end[key]+1}))
        for flag in ("battle_reward", "event_panel", "battle_reward_claim", "account_in_use", "star_bonus"):
            frame = self.frame(1)
            frame.observations[flag] = {}
            with self.subTest(flag=flag), self.assertRaises(Refused):
                sr.point(frame, self.end)
        for key, value in (("percentage", 1), ("stars", 1), ("loot", {"gold": 1}), ("event_reward", True)):
            frame = self.frame(1)
            frame.observations["settlement"][key] = value
            with self.subTest(key=key), self.assertRaises(Refused):
                sr.point(frame, self.end)

    def test_wrong_or_ambiguous_return_button_and_unsafe_text(self):
        for fault in ("point", "duplicate", "price", "reward", "login", "repeated", "cloud"):
            frame = self.frame(1)
            o = frame.observations
            if fault == "point":
                o["buttons"][0]["point"] = [600, 600]
            elif fault == "duplicate":
                o["buttons"] *= 2
            elif fault == "repeated":
                o["repeated_pixels"] = True
            elif fault == "cloud":
                o["cloud_cover"] = {"obscured": True}
            else:
                o["ocr"].append(dict(text={"price": "宝石", "reward": "领取", "login": "登录"}[fault]))
            with self.subTest(fault=fault), self.assertRaises(Refused):
                sr.point(frame, self.end)

    def test_two_confirmations_before_exclusive_return_and_preserve_pending(self):
        session = Mock(directory=self.folder/"session", events_path=self.folder/"events.jsonl",
                       action_count=1, _uncertain_input=False)
        session.events_path.write_bytes(b"events")
        session.observe.side_effect = [self.frame(1), self.frame(2)]
        outcome = sr.leave(session, self.root, self.data)
        self.assertEqual(outcome["inputs"], 1)
        self.assertTrue(outcome["pending"])
        self.assertTrue(self.pending.exists())
        session.tap.assert_called_once()
        self.assertTrue((self.folder/"scout-return-returned.json").exists())
        with self.assertRaises(Refused):
            sr.available(self.root, self.run_id)

    def test_ambiguous_transport_or_same_image_cannot_be_retried(self):
        session = Mock(directory=self.folder/"session")
        session.observe.side_effect = [self.frame(1), self.frame(1)]
        with self.assertRaises(Refused):
            sr.leave(session, self.root, self.data)
        session.tap.assert_not_called()
        session.observe.side_effect = [self.frame(1), self.frame(2)]
        session.tap.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            sr.leave(session, self.root, self.data)
        with self.assertRaises(Refused):
            sr.available(self.root, self.run_id)
        self.assertFalse((self.folder/"scout-return-returned.json").exists())
        self.assertTrue(self.pending.exists())

    def test_independent_replay_requires_both_images_and_the_exact_return(self):
        session = self.folder/("scout-return-" + "a"*32)
        session.mkdir()
        (session/"events.jsonl").write_bytes(b"events")
        evidence = dict(self.data, display=[3, "test"], ended=1)
        frames = [self.frame(i) for i in (1, 2)]
        items = [dict(sha256=sr.campaign.digest(f.screenshot_path), point=[641, 619],
                      captured=f.observations["observed_at_monotonic"]) for f in frames]
        intent = self.folder/"scout-return-intent.json"
        intent.write_text(json.dumps(dict(evidence=dict(evidence, recovery_source="1"*64),
                                          session=session.name, frames=items)))
        ack = self.folder/"scout-return-returned.json"
        ack.write_text(json.dumps(dict(intent=sr.campaign.digest(intent),
                                       events=sr.campaign.digest(session/"events.jsonl"))))
        tap = dict(kind="tap", scene="settlement", point=[641, 619], reason=sr.REASON, frame="second")
        prepared = dict(kind="input_prepared", input_id=1, operation="tap", point=[1282, 1238])
        returned = dict(prepared, kind="input_returned", time=3, simulated=False)
        events = [dict(kind="session_connected", reused_foreground=False),
                  dict(kind="observation", frame="first"), dict(kind="observation", frame="second"),
                  tap, prepared, returned]
        with patch.object(sr.defense, "events_for", return_value=events), patch.object(
                sr.defense, "native", side_effect=lambda d, e, i, label: frames[i-1]):
            def replay():
                return sr.verify_return(self.folder, evidence, recognize=False)

            self.assertEqual(replay()["ended"], 3)
            for item, changes in ((tap, {"frame": "first"}), (tap, {"reason": "unrelated"}),
                                  (tap, {"point": [1, 2]}), (prepared, {"operation": "zoom_out"}),
                                  (returned, {"simulated": True}), (returned, {"input_id": 2}),
                                  (returned, {"point": [1238, 1282]}), (events[0], {"reused_foreground": True})):
                with self.subTest(change=changes), patch.dict(item, changes), self.assertRaises(Refused):
                    replay()
            with patch.dict(evidence, pending="other"), self.assertRaises(Refused):
                replay()
            events.append(returned)
            with self.assertRaises(Refused):
                replay()
            events.pop()
            frames[0].screenshot_path.write_bytes(b"changed")
            with self.assertRaises(Refused):
                replay()
            frames[0].screenshot_path.write_bytes(b"1")
            (session/"events.jsonl").write_bytes(b"changed")
            with self.assertRaises(Refused):
                replay()

    def test_reconciliation_cannot_accept_other_stages_or_model_access(self):
        from autococ import returned_ground as rg
        for options in (dict(games="current"), dict(allow_games=True), dict(allow_scout=True),
                        dict(project_frames=True), dict(replace_failed=self.run_id)):
            with self.subTest(options=options), self.assertRaises(Refused):
                sr.campaign.run(rg.SCOUT_STAGE, Path("unused"), reviewed=self.run_id, live=True, **options)
        with patch.object(rg.campaign, "directory", return_value=self.root), patch.object(
                rg.campaign.prior, "_config", return_value=(Mock(), None)), patch.object(
                rg, "replace", return_value=Mock()), patch.object(rg.recovery, "offline", return_value=dict(
                blockers=["存在未核清的操作"], fingerprint="1"*64)), patch.object(
                rg.campaign, "historical"), patch.object(rg, "run_lock"), patch.object(
                rg, "replay") as replay, patch.object(rg, "archive") as archive:
            for stage, kind in ((rg.STAGE, rg.SCOUT_KIND), (rg.SCOUT_STAGE, rg.ZOOM_KIND)):
                replay.return_value = {"kind": kind}
                with self.subTest(stage=stage), self.assertRaises(Refused):
                    rg.run(Path("unused"), self.run_id, stage=stage, live=True, check_ledger=False)
            replay.return_value = {"kind": rg.SCOUT_KIND}
            check = rg.run(Path("unused"), self.run_id, stage=rg.SCOUT_STAGE, live=False, check_ledger=True)
            self.assertFalse(check["archived"])
            archive.assert_not_called()
            saved = rg.run(Path("unused"), self.run_id, stage=rg.SCOUT_STAGE, live=True, check_ledger=False)
            self.assertFalse(saved["device"])
            self.assertEqual(saved["inputs"], 0)
            archive.assert_called_once_with(self.root, replay.return_value)

    def test_cli_refuses_other_operations_and_no_mode(self):
        for extra in (dict(allow_scout=True), dict(allow_games=True), dict(games="current"),
                      dict(project_frames=True), dict(replace_failed=self.run_id), dict()):
            with self.subTest(options=extra), self.assertRaises(Refused):
                sr.campaign.run(sr.STAGE, Path("unused"), reviewed=self.run_id, **extra)
