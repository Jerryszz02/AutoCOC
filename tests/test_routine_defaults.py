"""Task defaults are the same for direct construction and saved routines."""

import unittest

from autococ.errors import ConfigError
from autococ.routine_config import TaskSpec, routine_from_dict, routine_to_dict


class RoutineFilterDefaultsTests(unittest.TestCase):
    def test_ore_inventory_is_separate_disabled_task_and_round_trips(self):
        disabled = routine_from_dict({"tasks": [{"id": "ores", "kind": "ore_inventory",
                                                 "enabled": False}]})
        self.assertFalse(disabled.tasks[0].enabled)
        self.assertEqual(routine_from_dict(routine_to_dict(disabled)), disabled)
        enabled = routine_from_dict({"tasks": [{"id": "ores", "kind": "ore_inventory"}]})
        self.assertEqual(enabled.tasks[0].kind, "ore_inventory")
        with self.assertRaises(ConfigError):
            routine_from_dict({"tasks": [{"id": "ores", "kind": "ore_inventory",
                                          "free_reward_target": "shiny"}]})

    def test_obsolete_tasks_are_rejected_before_the_queue_can_start(self):
        for kind in ("donate", "event_reward"):
            with self.subTest(kind=kind), self.assertRaises(ConfigError):
                routine_from_dict({"tasks": [{"id": "old", "kind": kind}]})

    def test_default_filter_is_disabled_for_all_battle_goals(self):
        for kind, options in (("resources", {}), ("event", {"event_track": "battle_treasure", "goal": {"target": 3}}),
                              ("clan_games", {"games_mode": "current"})):
            with self.subTest(kind=kind):
                task = {"id": "battle", "kind": kind, "strategy": "edrag_hybrid", **options}
                parsed = routine_from_dict({"tasks": [task]})
                self.assertNotIn("resource_filter", routine_to_dict(parsed)["tasks"][0])
                self.assertEqual(routine_from_dict(routine_to_dict(parsed)), parsed)
                task["resource_filter"] = {"enabled": True, "min_dark_elixir": 9000}
                with self.assertRaises(ConfigError):
                    routine_from_dict({"tasks": [task]})

    def test_empty_removed_fields_are_read_only_compatibility_data(self):
        old = {"id": "collect", "kind": "collect", "strategy": "two_edge",
               "free_reward_target": "", "strategy_file": "",
               "goal": {"adapter_path": "", "building_type": ""}}
        plan = routine_from_dict({"tasks": [old]})
        assert plan.tasks == (TaskSpec("collect", "collect"),)
        modern = routine_to_dict(plan)["tasks"][0]
        assert not {"free_reward_target", "strategy_file"}.intersection(modern)
        assert not {"adapter_path", "building_type"}.intersection(modern["goal"])

    def test_read_only_has_no_implicit_battle_strategy(self):
        task = TaskSpec("board", "clan_games", games_mode="read_only")
        task.validate()
        self.assertFalse(task.strategy)
        self.assertFalse(hasattr(task, "resource_filter"))

    def test_filter_removed_during_import_and_never_reactivated(self):
        row = {"id": "farm", "kind": "resources", "strategy": "edrag_hybrid"}
        for value in (None, {"enabled": "false"}, "disabled", {"enabled": False, "min_gold": 20}):
            with self.subTest(value=value), self.assertRaises(ConfigError):
                routine_from_dict({"tasks": [dict(row, resource_filter=value)]})
        task = dict(row, resource_filter={"enabled": False, "min_gold": None})
        parsed = routine_from_dict({"tasks": [task]})
        self.assertEqual(routine_to_dict(parsed), routine_to_dict(routine_from_dict({"tasks": [row]})))
