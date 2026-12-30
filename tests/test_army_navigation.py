from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock

from autococ.army_navigation import open_current_army
from autococ.errors import FlowError
from autococ.scene import SceneSnapshot


class ArmyNavigationTests(TestCase):
    def test_new_client_opens_edit_army_without_search_purchase(self):
        home = SceneSnapshot("village", .95, Path("home.png"))
        menu = SceneSnapshot("search", .95, Path("menu.png"))
        army = SceneSnapshot("training", .95, Path("army.png"))
        session = Mock(client_version="19.32.21")
        session.wait_for.side_effect = [menu, army]
        evidence = []
        self.assertIs(open_current_army(session, home, evidence), army)
        self.assertEqual([call.args[1] for call in session.click.call_args_list], ["attack", "edit_army"])
        self.assertEqual(evidence, [menu.screenshot_path])
        session.click_template.assert_not_called()

    def test_missing_edit_button_never_falls_back_to_find_match(self):
        home = SceneSnapshot("village", .95, Path("home.png"))
        session = Mock(client_version="19.32.21")
        session.wait_for.return_value = SceneSnapshot("search", .95, Path("menu.png"))
        session.click.side_effect = [None, FlowError("edit_army missing")]
        with self.assertRaises(FlowError):
            open_current_army(session, home, [])
        self.assertEqual([call.args[1] for call in session.click.call_args_list], ["attack", "edit_army"])
        session.click_template.assert_not_called()

    def test_unsupported_client_never_clicks(self):
        home = SceneSnapshot("village", .95, Path("home.png"))
        for version in (None, "unknown", "18.647.2"):
            with self.subTest(version=version):
                session = Mock(client_version=version)
                with self.assertRaises(FlowError):
                    open_current_army(session, home, [])
                session.click.assert_not_called()
                session.click_template.assert_not_called()
