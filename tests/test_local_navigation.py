from pathlib import Path

import pytest

from autococ.errors import FlowError
from autococ.local_navigation import DANGER, WAIT, Intent, Layout, Navigation, Page, recognize
from autococ.scene import SceneSnapshot

HOME = Page("home", Intent("tap", (82, 628)))
MENU = Page("menu", Intent("tap", (195, 518)))
LEAGUE = Page("league", Intent("tap", (1237, 72)), ("verified",))
ARMY = Page("army", signature=((352, 352),))


@pytest.mark.parametrize("after", [HOME, MENU])
def test_league(after):
    nav = Navigation("menu")
    pages = [HOME, HOME, WAIT, LEAGUE, WAIT, LEAGUE, LEAGUE, LEAGUE, after]
    actions = [nav.step(p, n) for n, p in enumerate(pages)]
    assert actions == [HOME.action, None, None, None, None, None, LEAGUE.action, None,
                       MENU.action if after == MENU else None]
    assert nav.phase == ("done" if after == HOME else "army")


def test_regular_and_stale_menu():
    nav = Navigation("menu")
    pages = [HOME, MENU, MENU, WAIT, ARMY, Page("army"), ARMY, ARMY]
    assert list(filter(None, [nav.step(p, n) for n, p in enumerate(pages)])) == [HOME.action, MENU.action]
    assert nav.phase == "done"
    with pytest.raises(FlowError):
        nav.step(HOME, 9)


@pytest.mark.parametrize("time,page", [(30, MENU), (0, MENU), (-1, WAIT), (2, ARMY), (1, DANGER)])
def test_stop_is_terminal(time, page):
    nav = Navigation("menu")
    nav.step(HOME, 0)
    with pytest.raises(FlowError):
        nav.step(page, time)
    with pytest.raises(FlowError):
        nav.step(MENU, 31)


@pytest.mark.parametrize("bad", [{"account_in_use": {}}, {"request_dialog": {}}, {"surrender_dialog": {}},
                                  {"ocr": [{"text": "确认购买"}]}, {"source_resolution": [1280, 720]}])
def test_block_overlay_before_background(bad):
    obs = dict(baseline_resolution=[1280, 720], source_resolution=[2560, 1440], ocr=[])
    assert recognize(SceneSnapshot("village", 1, Path("absent"), obs | bad), Layout(), "menu") == DANGER


def test_scroll_and_moving_button_then_return():
    nav = Navigation("games")
    swipe = Intent("swipe", (390, 526), (390, 246), 800)
    listing = Page("list", swipe, ("event", 420))
    open_button = Page("open", Intent("tap", (946, 324)))
    board = Page("board", Intent("back"), ("board", 0))
    pages = [HOME, listing, listing, Page("open", Intent("tap", (947, 342))), open_button, open_button,
             board, board, board, board, HOME]
    assert [a for n, p in enumerate(pages) if (a := nav.step(p, n))] == [
        HOME.action, swipe, open_button.action, board.action]
    assert nav.phase == "done"


def test_settlement_click_once():
    nav = Navigation("return")
    result = Page("settlement", Intent("tap", (641, 620)))
    assert [nav.step(p, n) for n, p in enumerate([result, result, WAIT, HOME])] == [result.action, None, None, None]
    assert nav.phase == "done"
