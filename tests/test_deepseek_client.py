"""Offline only. No service, API key, device or private image required."""
import base64
from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
from threading import Event
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from autococ import deepseek_client as api, deepseek_images as images, deepseek_protocol as protocol
from autococ.errors import ConfigError, FlowError


CONFIG = api.HybridAIConfig(battle_enabled=True, activity_enabled=True)
VALID = dict(entry=["B", "A"], threat=["Z2"], reason="avoid_sweeper")
CARD = dict(village="home", mode="multiplayer", objective="loot_gold", cumulative=True,
            target=50000, points=200, duration_sec=7200, requires_win=False)
CHOSEN = dict(page="board", choice="C1", cards=[dict(CARD, id="C1")], reason="efficiency")
SECRET = "do-not-log-or-send"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*a, **kw):
        pytest.fail("Real HTTPS is forbidden")
    monkeypatch.setattr(api.http.client, "HTTPSConnection", forbidden)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(images, "_text_boxes", lambda image, recognize: (
        [((30, 30, 160, 60), "可接取挑战"), ((35, 80, 175, 101), SECRET),
         ((190, 180, 290, 207), "累计掠夺金币50000")] if recognize else
        [((610, 240, 720, 260), "")]))


@pytest.fixture
def frame(tmp_path):
    path = tmp_path / (SECRET + ".png")
    cv2.imencode(".png", np.full((720, 1280, 3), 91, np.uint8))[1].tofile(path)
    return path


def envelope(answer=VALID, **message):
    content = answer if type(answer) is str else json.dumps(answer)
    return json.dumps(dict(choices=[dict(finish_reason="stop", message=dict(
        content=content, role="assistant", **message))],
        usage=dict(prompt_tokens=2800, completion_tokens=120))).encode()


def fake(answer=VALID, sent=None):
    def transport(payload, ticket, key_env):
        if sent is not None:
            sent.append(payload)
        return envelope(answer)
    return api.DeepSeekClient(CONFIG, transport=transport)


def battle(client, frame, **overrides):
    return client.start_battle(**(dict(image_path=frame, request_id=SECRET, deadline=time.monotonic()+5,
                                       directions={"A": (.25, .30), "B": (.25, .60)},
                                       zones={"Z2": (.36, .55)}) | overrides))


def activity(client, frame, **overrides):
    return client.choose_activity(**(dict(
        image_path=frame, request_id="board", deadline=time.monotonic()+5,
        roi=(.1, .1, .9, .9), candidates={"C1": dict(CARD, bbox=(.2, .3, .4, .5),
                                                    estimated_sec=600, text=SECRET)},
        context=dict(remaining_points=100, remaining_sec=650, chat=SECRET)) | overrides))


def unpack(payload):
    text, image = payload["messages"][0]["content"]
    prefix, data = image["image_url"]["url"].split(",")
    assert prefix == "data:image/png;base64"
    return text["text"], cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR)


def test_defaults_and_config_integration():
    from autococ.config import AppConfig
    config = api.load_hybrid_ai({})
    assert config == AppConfig.__dataclass_fields__["hybrid_ai"].default_factory()
    assert config == api.HybridAIConfig(False, False, 20, 1., "DEEPSEEK_API_KEY")
    assert api.load_hybrid_ai(dict(battle_enabled=True, max_cost_cny=2)).battle_enabled
    with pytest.raises(FrozenInstanceError):
        config.max_requests = 1


@pytest.mark.parametrize("raw", [None, [], {"api_key": SECRET}, {"endpoint": "https://example.org"},
                                  {"battle_enabled": 1}, {"activity_enabled": "true"}, {"max_requests": True},
                                  {"max_requests": 0}, {"max_cost_cny": float("nan")}, {"max_cost_cny": -1},
                                  {"max_cost_cny": float("inf")}, {"api_key_env": "sk-not-a-name"},
                                  {"max_cost_cny": "2"}, {"max_cost_cny": True}, {"api_key_env": ""}])
def test_invalid_config(raw):
    with pytest.raises(ConfigError) as error:
        api.load_hybrid_ai(raw)
    assert SECRET not in str(error.value)


def test_session_permissions_and_missing_key(frame):
    session = SimpleNamespace(config=SimpleNamespace(hybrid_ai=replace(CONFIG, activity_enabled=False)))
    client = api.get_client(session)
    assert client is api.get_client(session)
    with pytest.raises(FlowError, match="disabled"):
        activity(client, frame)
    with pytest.raises(FlowError, match="missing API key"):
        battle(client, frame).result()
    session.config.hybrid_ai = CONFIG
    with pytest.raises(FlowError, match="changed"):
        api.get_client(session)
    dry = SimpleNamespace(config=SimpleNamespace(hybrid_ai=CONFIG, runtime=SimpleNamespace(dry_run=True)))
    with pytest.raises(FlowError, match="disabled"):
        battle(api.get_client(dry), frame)
    with pytest.raises(FlowError, match="disabled"):
        battle(api.DeepSeekClient(replace(CONFIG, battle_enabled=False)), frame)


def test_real_session_guard(frame):
    session = SimpleNamespace(config=SimpleNamespace(hybrid_ai=CONFIG), last_snapshot=None)
    with pytest.raises(FlowError, match="frame"):
        battle(api.get_client(session), frame)
    session.last_snapshot = SimpleNamespace(screenshot_path=frame, scene="battle", observations={})
    with pytest.raises(FlowError, match="scout"):
        battle(api.get_client(session), frame)


def test_battle_payload_and_redaction(frame):
    sent = []
    client = fake(sent=sent)
    ticket = battle(client, frame)
    assert ticket.result() == VALID and ticket.done()
    payload, = sent
    assert payload["model"] == "deepseek-flash" and payload["thinking"] == {"type": "disabled"}
    assert payload["response_format"] == {"type": "json_object"} and "tools" not in payload
    text, crop = unpack(payload)
    assert all(s in text for s in (protocol.RULE_VERSION, "同一侧两端", "8条", "10雷龙", "逆风", "分流",
                                   "投石炮", "建筑连续", '"skip"', '"directions":["A","B"]', '"zones":["Z2"]'))
    assert SECRET not in text and "0.25" not in text and "Z1" not in text
    assert '["avoid_sweeper","chain","core","funnel"]' in text and "原样选一个字符串" in text
    assert crop.shape == (418, 1080, 3)
    assert not crop[0:140, :160].any() and not crop[130:150, 510:620].any()
    assert (crop[240, 620] == 91).all()
    assert (crop == images._YELLOW).all(axis=2).any() and (crop == images._RED).all(axis=2).any()
    record, = client.records
    assert record["estimated_cny"] == .00656 and record["reserved_cny"] == .05
    assert SECRET not in str(record)
    ticket.cancel()
    with pytest.raises(FlowError):
        ticket.result()


def test_explicit_skip(frame):
    skip = dict(entry=[], threat=[], reason="skip")
    assert battle(fake(skip), frame).result() == skip


@pytest.mark.parametrize("bad", [
    dict(VALID, reason="skip"), dict(VALID, reason=SECRET), dict(VALID, entry=["X"]),
    dict(VALID, entry=[]), dict(VALID, entry=["A", "A"]), dict(VALID, threat=["Z3"]),
    dict(VALID, threat=[.5]), dict(VALID, coordinates=[1, 2]), dict(VALID, tool_calls=[]),
    "", '{"entry":["A"],"entry":[],"reason":"skip","threat":[]}', "not json",
])
def test_invalid_battle_response(frame, bad):
    with pytest.raises(FlowError, match="invalid response"):
        battle(fake(bad), frame).result()


@pytest.mark.parametrize("raw", [
    b" ", pytest.param(b"x"*32769, id="oversized"), b'{"choices":[]}', envelope().replace(b"stop", b"length"),
    envelope(tool_calls=[{"name": "tap"}]), envelope(function_call={}), envelope(refusal="no"),
    envelope().replace(b"2800", b"false"), envelope().replace(b"2800", b"999999"),
])
def test_bad_envelopes(frame, raw):
    with pytest.raises(FlowError, match="invalid response"):
        battle(api.DeepSeekClient(CONFIG, transport=lambda *_: raw), frame).result()


@pytest.mark.parametrize("raw,part", [
    (b"{", "envelope"), (envelope().replace(b"2800", b"true"), "usage"),
    (envelope(SECRET), "message"), (envelope(refusal=SECRET), "message"),
    (envelope(dict(VALID, reason=SECRET)), "schema"),
])
def test_invalid_reply_records_only_a_local_category_without_retry(frame, raw, part):
    sent = []
    def transport(*args):
        sent.append(True)
        return raw
    client = api.DeepSeekClient(CONFIG, transport=transport)
    with pytest.raises(FlowError, match="invalid response"):
        battle(client, frame).result()
    record, = client.records
    assert record["rejected_part"] == part and record["phase"] == "parse"
    assert record["reserved_cny"] == .05 and SECRET not in str(record)
    with pytest.raises(FlowError, match="Duplicate"):
        battle(client, frame, request_id="another")
    assert sent == [True]


@pytest.mark.parametrize("change,code", [
    ({SECRET: 0}, "fields"), (dict(entry=[{}]), "entry_type"),
    (dict(entry=["A", "A"]), "entry_duplicate"), (dict(entry=[SECRET]), "entry_unknown"),
    (dict(threat=SECRET), "threat_type"), (dict(threat=["Z2", "Z2"]), "threat_duplicate"),
    (dict(threat=[SECRET]), "threat_unknown"), (dict(reason=SECRET), "reason"),
    (dict(entry=[], reason="skip"), "skip"),
])
def test_rejected_scout_records_fixed_code_without_using_the_reply(frame, change, code):
    sent = []
    client = fake(dict(VALID, **change), sent)
    with pytest.raises(FlowError, match="invalid response"):
        battle(client, frame).result()
    record, = client.records
    assert record["rejected_part"] == "schema" and record["schema_rejection"] == code
    assert code in protocol.SCOUT_REJECTIONS and SECRET not in str(record)
    assert len(sent) == 1 and record["reserved_cny"] == .05


def test_invalid_geometry_and_empty_ocr(frame, monkeypatch):
    sent = []
    for points in ({}, {"A": (1.1, .5)}, {"A": (float("nan"), .5)}, {SECRET: (.5, .5)},
                   {"A": (.5, .5), "B": (.5, .5)}, {"A": (.01, .52)}):
        with pytest.raises(FlowError):
            battle(fake(sent=sent), frame, directions=points).result()
    with pytest.raises(FlowError):
        activity(fake(sent=sent), frame, roi=(0, 0, 1, 1))
    monkeypatch.setattr(images, "_text_boxes", lambda *a, **kw: [])
    with pytest.raises(FlowError):
        activity(fake(sent=sent), frame)
    assert not sent


def test_activity_numbered_private_terms_only(frame):
    sent = []
    assert activity(fake(CHOSEN, sent), frame) == CHOSEN
    text, crop = unpack(sent[0])
    assert "C1" in text and "remaining_points" in text and "estimated_sec" in text
    assert SECRET not in text and "bbox" not in text and "50000" not in text and "chat" not in text
    assert not crop[80:101, 35:175].any() and (crop[185:205, 200:289] == 91).all()
    assert (crop == images._YELLOW).all(axis=2).any()


@pytest.mark.parametrize("page", ["board", "detail", "active", "completed", "other"])
def test_page_only(frame, page):
    response = dict(page=page, choice=None, cards=[], reason="read_only")
    assert activity(fake(response), frame, candidates={}, context={"read_only": True}) == response


@pytest.mark.parametrize("bad", [
    dict(CHOSEN, choice="C2"), dict(CHOSEN, page="active"), dict(CHOSEN, reason=SECRET),
    dict(CHOSEN, cards=[]), dict(CHOSEN, cards=CHOSEN["cards"]*2), dict(CHOSEN, tap=True),
    *[dict(CHOSEN, cards=[dict(CARD, id="C1", **change)]) for change in (
        {"points": 201}, {"duration_sec": 0}, {"requires_win": 0}, {"cumulative": False},
        {"target": 50000.0}, {"objective": "destruction"}, {"village": "builder"}, {"x": .2})],
])
def test_contradictory_or_unsafe_activity(frame, bad):
    with pytest.raises(FlowError, match="invalid response"):
        activity(fake(bad), frame)


def test_activity_readonly_and_deadlines(frame):
    for context in ({"read_only": True}, {"remaining_sec": 599}, {"remaining_battles": 0}):
        with pytest.raises(FlowError):
            activity(fake(CHOSEN), frame, context=context)
    detail = dict(CHOSEN, choice=None, page="detail", reason="read_only")
    assert activity(fake(detail), frame, context={"read_only": True}) == detail


def test_budget_shared_even_on_failure(frame):
    for limit in (dict(max_cost_cny=.09), dict(max_requests=1)):
        client = api.DeepSeekClient(replace(CONFIG, **limit), transport=lambda *_: b"")
        with pytest.raises(FlowError, match="invalid response"):
            battle(client, frame).result()
        with pytest.raises(FlowError, match="budget"):
            activity(client, frame)
        assert len(client.records) == 1


def test_no_duplicate_or_stale_result(frame):
    client = fake()
    first = battle(client, frame)
    assert first.result() == VALID
    with pytest.raises(FlowError, match="Duplicate"):
        battle(client, frame, request_id="new-id")
    with pytest.raises(FlowError, match="Duplicate"):
        battle(client, Path("other.png"))
    with pytest.raises(FlowError):
        activity(client, frame)
    with pytest.raises(FlowError, match="cancelled"):
        first.result()


def test_async_cancel_busy_and_stop(frame):
    entered, release, stopped = Event(), Event(), Event()

    def delayed(payload, ticket, key_env):
        entered.set()
        assert release.wait(2)
        return envelope()
    client = api.DeepSeekClient(CONFIG, transport=delayed, stop_event=stopped)
    first = battle(client, frame)
    try:
        assert entered.wait(2) and not first.done()
        with pytest.raises(FlowError, match="busy"):
            activity(client, frame)
        assert first.done()
        with pytest.raises(FlowError, match="cancelled"):
            first.result()
    finally:
        release.set()
    assert first._finished.wait(2)
    stopped.set()
    with pytest.raises(FlowError, match="cancelled"):
        activity(client, frame)


@pytest.mark.parametrize(("latency", "valid"), [(12, True), (14.999, True), (15, False), (18, False)])
def test_monotonic_window_and_stale_read(monkeypatch, frame, latency, valid):
    stamp = [100.]
    monkeypatch.setattr(api, "time", SimpleNamespace(monotonic=lambda: stamp[0]))

    def delayed(*_):
        stamp[0] += latency
        return envelope()
    client = api.DeepSeekClient(CONFIG, transport=delayed)
    with pytest.raises(FlowError):
        battle(client, frame, deadline=100.)
    ticket = battle(client, frame, deadline=115.)
    assert ticket._finished.wait(2)
    if valid:
        assert ticket.result() == VALID
    stamp[0] = 115.
    with pytest.raises(FlowError, match="timeout"):
        ticket.result()
    assert client.records[0]["outcome"] == ("ok" if valid else "timeout")


def test_scout_privacy_failure_is_local_and_never_sent(frame, monkeypatch):
    sent = []
    client = fake(sent=sent)
    monkeypatch.setattr(images, "_text_boxes", lambda *a, **kw: [])
    with pytest.raises(FlowError, match="local redaction refused") as error:
        battle(client, frame).result()
    assert not sent and "http_status" not in client.records[0]
    assert client.records[0]["outcome"] == "local redaction refused"
    assert SECRET not in str(error.value) + repr(client.records)


def test_transport_exception_redaction(frame):
    def fail(*_):
        raise RuntimeError(SECRET)
    client = api.DeepSeekClient(CONFIG, transport=fail)
    with pytest.raises(FlowError, match="transport failed") as error:
        battle(client, frame).result()
    assert SECRET not in str(error.value) + repr(client.records)


@pytest.mark.parametrize(("status", "remaining"), [(200, 0), (200, 1), (302, 0), (401, 0), (402, 0), (429, 0), (500, 0)])
def test_fixed_https_no_redirect_or_retry(frame, monkeypatch, status, remaining):
    requests = []
    closed = []

    class FakeHTTPS:
        def __init__(self, host, timeout):
            assert host == "api.deepseek.com" and 0 < timeout <= 5
            self.sock = self
            self.status = status
            self.length = remaining
            self.pending = [b"\n", envelope()]

        def connect(self):
            pass

        def settimeout(self, seconds):
            assert 0 < seconds <= 5

        def request(self, method, path, body, headers):
            assert (method, path) == ("POST", "/chat/completions")
            assert headers["Authorization"] == "Bearer " + SECRET
            assert SECRET.encode() not in body
            requests.append(path)

        def getresponse(self):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read1(self, limit):
            return self.pending.pop(0)

        def isclosed(self):
            return not self.pending

        def close(self):
            closed.append(True)

    monkeypatch.setenv("DEEPSEEK_API_KEY", SECRET)
    monkeypatch.setattr(api.http.client, "HTTPSConnection", FakeHTTPS)
    # Exercise the HTTP implementation under the simulated transport boundary.
    client = api.DeepSeekClient(CONFIG, transport=lambda *args: api._post(*args))
    ticket = battle(client, frame)
    if status == 200 and not remaining:
        assert ticket.result() == VALID and ticket.first_body_ms is not None
    else:
        with pytest.raises(FlowError):
            ticket.result()
    assert len(requests) == len(closed) == 1
    assert client.records[0]["http_status"] == status
    assert SECRET not in repr(client.records)


def test_battle_and_games_real_callers(frame):
    from autococ.hybrid_battle import DIRECTIONS, ZONES, _advice
    from autococ.clan_games import _check_model
    from autococ.clan_games_scene import Card, Reading
    scout = SimpleNamespace(screenshot_path=frame, scene="enemy_village", observations={"battle": {"phase": "scout"}})
    session = SimpleNamespace(config=SimpleNamespace(hybrid_ai=CONFIG), last_snapshot=scout)
    client = api.get_client(session)
    client._transport = lambda *args: envelope(VALID)
    ticket = battle(client, frame, directions=DIRECTIONS, zones=ZONES)
    assert ticket._finished.wait(3)
    assert _advice(ticket, ticket.deadline) == VALID
    ticket.cancel()
    session.last_snapshot = SimpleNamespace(screenshot_path=frame, scene="goal_panel")
    client._transport = lambda *args: envelope(CHOSEN)
    result = activity(api.get_client(session), frame)
    assert _check_model(result, Reading("board"), {"C1": Card("loot_gold", 50000, 200, 7200)}) == "C1"
    assert [record["kind"] for record in client.records] == ["battle", "activity"]


def test_cancel_or_changed_phase_during_image_processing(frame, monkeypatch):
    session = SimpleNamespace(config=SimpleNamespace(hybrid_ai=CONFIG))
    session.last_snapshot = SimpleNamespace(screenshot_path=frame, scene="enemy_village",
                                            observations={"battle": {"phase": "scout"}})
    client = api.get_client(session)
    sent = []
    client._transport = lambda *args: sent.append(True)

    def change_scene(*args):
        session.last_snapshot.scene = "battle"
        return b"not sent"
    monkeypatch.setattr(protocol, "render", change_scene)
    with pytest.raises(FlowError):
        battle(client, frame).result()
    assert not sent


def test_no_payload_after_cancel_during_image_processing(frame, monkeypatch):
    started, resume = Event(), Event()
    sent = []

    def pending(*args):
        started.set()
        resume.wait(2)
        return b"not sent"
    monkeypatch.setattr(protocol, "render", pending)
    ticket = battle(fake(sent=sent), frame)
    try:
        assert started.wait(2)
        ticket.cancel()
        with pytest.raises(FlowError):
            ticket.result()
    finally:
        resume.set()
    assert ticket._finished.wait(2) and not sent


def test_missing_card_geometry_and_overlapping_boxes(frame):
    sent = []
    box = dict(CARD, bbox=(.2, .3, .4, .5))
    for candidates in ({"C1": CARD}, {"C1": box, "C2": box}, {SECRET: box}):
        with pytest.raises(FlowError):
            activity(fake(sent=sent), frame, candidates=candidates)
    assert not sent


def test_no_budget_reset_when_unexpected_usage(frame):
    raw = envelope().replace(b"2800", b"999999")
    client = api.DeepSeekClient(CONFIG, transport=lambda *_: raw)
    with pytest.raises(FlowError):
        battle(client, frame).result()
    with pytest.raises(FlowError, match="budget"):
        activity(client, frame)


@pytest.mark.parametrize("condition", [
    "public", "strict", "another", "stale", "popup", "error", "通知", "#P2YQRV", "聊天",
    "登录", "付款", "账号ID", "supercell", "验证码", "支付", "密钥", "missing_hud", "changed",
    "duplicate_button", "unbound", "frozen",
])
def test_bound_scout_wire_policy(frame, monkeypatch, condition):
    import hashlib
    from autococ import hybrid_redaction as redaction
    from autococ.scene import SceneSnapshot
    cv2.imencode(".png", np.full((1440, 2560, 3), (65, 135, 47), np.uint8))[1].tofile(frame)
    sent = []
    cfg = replace(CONFIG, strict_scout_names=condition == "strict")
    obs = dict(battle={"phase": "scout"}, source_resolution=[2560, 1440], resource_source="enemy_available",
               buttons=[dict(name="next"), dict(name="end_battle")], ocr=[dict(text="下一个")],
               scout_sha256=hashlib.sha256(frame.read_bytes()).hexdigest())
    session = SimpleNamespace(capture=object(), config=SimpleNamespace(hybrid_ai=cfg),
                              battle_id="battle", searches_left=1,
                              last_snapshot=SceneSnapshot("enemy_village", .99, frame, obs))
    def labels(*args, **kwargs):
        if condition == "error":
            raise ValueError("unknown error")
        if condition == "another":
            session.searches_left = 0
        raise redaction.PublicLabelUncertain("public name")
    def boxes(*args, **kwargs):
        rows = [((1152, 480, 1232, 519), "下一个"), ((60, 527, 126, 552), "结束战斗"),
                ((62, 38, 168, 63), "公开名称"), ((400, 300, 490, 313), "公开部落名")]
        if condition == "missing_hud":
            return rows[1:]
        if condition not in {"public", "strict", "another", "error", "changed", "stale", "popup"}:
            rows.append(((340, 260, 440, 290), condition))
        return rows
    monkeypatch.setattr(images, "_text_boxes", boxes)
    monkeypatch.setattr(redaction, "_castle_label", labels)
    if condition == "stale":
        obs["scout_sha256"] = "0"*64
    if condition == "popup":
        obs["event_panel"] = {"status": "unknown"}
    if condition == "unbound":
        session.battle_id = None
    if condition == "duplicate_button":
        obs["buttons"].append(dict(name="next"))
    if condition == "frozen":
        obs["repeated_pixels"] = True
    if condition == "changed":
        session.last_snapshot = replace(session.last_snapshot, scene="battle")
    def transport(payload, *args):
        sent.append(payload)
        return envelope()
    client = api.DeepSeekClient(cfg, transport=transport, session=session)
    if condition == "public":
        battle(client, frame).result()
        assert len(sent) == 1
        prompt, pixels = unpack(sent[0])
        assert pixels.shape == (418, 1080, 3) and pixels[200, 600].any()
        assert not pixels[190:203, 300:390].any() and not pixels[-26:].any()
        assert "公开" not in prompt and SECRET not in str(sent[0])
        with pytest.raises(FlowError, match="Duplicate"):
            battle(client, frame, request_id="other")
    else:
        with pytest.raises(FlowError):
            battle(client, frame).result()
        assert not sent
