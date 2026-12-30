"""Offline only. No service, API key, device or private image required."""
import base64
from dataclasses import FrozenInstanceError, replace
import json
from threading import Event
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from autococ import deepseek_client as api, deepseek_images as images
from autococ.errors import ConfigError, FlowError


CONFIG = api.HybridAIConfig(battle_enabled=True, activity_enabled=True, strict_scout_names=True)
VALID = dict(d="skip")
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
    cv2.imencode(".png", np.full((1440, 2560, 3), (65, 135, 47), np.uint8))[1].tofile(path)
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


def battle(client, frame, *, request_id="battle-1", deadline=None, mutate=None):
    import hashlib
    from autococ.scene import SceneSnapshot
    from autococ.battle_timeline import Card, Scout
    from autococ.timeline_protocol import LiveGrid
    digest = hashlib.sha256(frame.read_bytes()).hexdigest()
    obs = dict(battle={"phase": "scout"}, scout_sha256=digest, source_resolution=(2560, 1440),
               buttons=[dict(name="next"), dict(name="end_battle")],
               ocr=[dict(text="下一个", bbox=(1152, 480, 1232, 519)),
                    dict(text="结束战斗", bbox=(60, 527, 126, 552)),
                    dict(text=SECRET, bbox=(62, 38, 168, 63))])
    shot = SceneSnapshot("enemy_village", .99, frame, obs)
    if client._session is None:
        client._session = SimpleNamespace(config=SimpleNamespace(hybrid_ai=client.config))
    session = client._session
    session.battle_id, session.searches_left, session.last_snapshot = "battle", 1, shot
    now = api.time.monotonic()
    mark = now+5 if deadline is None else deadline
    scout = Scout(request_id, digest, (Card("electro_dragon", "troop", 10, (60,653)),),
                  now, mark+5, now+600, 1, grid=LiveGrid())
    if mutate:
        mutate(session, obs)
    return client.start_timeline(scout, shot)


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
    assert config == api.HybridAIConfig(True, True, 20, 1., "DEEPSEEK_API_KEY", True)
    assert not api.load_hybrid_ai(dict(battle_enabled=False)).battle_enabled
    assert not api.load_hybrid_ai(dict(activity_enabled=False)).activity_enabled
    assert api.load_hybrid_ai(dict(strict_scout_names=False)).strict_scout_names
    preview = SimpleNamespace(config=SimpleNamespace(hybrid_ai=config, runtime=SimpleNamespace(dry_run=True)))
    client = api.get_client(preview)
    assert not client.config.battle_enabled and not client.config.activity_enabled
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
        activity(api.get_client(dry), frame)
    with pytest.raises(FlowError, match="disabled"):
        battle(api.DeepSeekClient(replace(CONFIG, battle_enabled=False)), frame)


def test_real_session_guard(frame):
    client = api.DeepSeekClient(CONFIG)
    with pytest.raises(FlowError, match="private scout"):
        battle(client, frame, mutate=lambda s, obs: setattr(s, "last_snapshot", None))
    with pytest.raises(FlowError, match="scout frame"):
        battle(client, frame, mutate=lambda s, obs: obs.update(battle={"phase": "active"}))


def test_battle_payload_and_redaction(frame):
    sent = []
    client = fake(sent=sent)
    ticket = battle(client, frame)
    assert ticket.result().kind == "skip" and ticket.done()
    payload, = sent
    assert payload["model"] == "deepseek-flash" and payload["thinking"] == {"type": "disabled"}
    assert payload["response_format"] == {"type": "json_object"} and "tools" not in payload
    text, crop = unpack(payload)
    assert "按" in text and '"skip"' in text
    assert SECRET not in text and "min_gold_plus_elixir" not in text and "loot" not in text
    assert crop.shape == (408, 1152, 3)
    assert not crop[:90, :160].any() and not crop[:90, -160:].any()
    assert client.records[0]["resource_render"] == "omitted"
    record, = client.records
    assert record["estimated_cny"] == .00656 and record["reserved_cny"] == .05
    assert SECRET not in str(record)
    ticket.cancel()
    with pytest.raises(FlowError):
        ticket.result()


@pytest.mark.parametrize("kind", ["skip", "unknown"])
def test_explicit_skip_or_unknown(frame, kind):
    assert battle(fake(dict(d=kind)), frame).result().kind == kind


@pytest.mark.parametrize("bad", [
    dict(VALID, reason=SECRET), dict(VALID, d="anything"), dict(VALID, r=[True, .5, 0]),
    dict(VALID, coordinates=[1, 2]), dict(VALID, tool_calls=[]),
    "", '{"d":"attack","d":"skip","r":null}', "not json",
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


def test_invalid_geometry_and_empty_ocr(frame, monkeypatch):
    sent = []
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
    assert not crop[80:101, 35:175].any() and (crop[185:205, 200:289] == (65,135,47)).all()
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
    assert first.result().kind == "skip"
    with pytest.raises(FlowError, match="Duplicate"):
        battle(client, frame, request_id="new-id")
    with pytest.raises(FlowError, match="Duplicate"):
        battle(client, frame)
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
        assert ticket.result().kind == "skip"
    stamp[0] = 115.
    with pytest.raises(FlowError, match="timeout"):
        ticket.result()

    assert client.records[0]["outcome"] == ("ok" if valid else "timeout")


def test_scout_privacy_failure_is_local_and_never_sent(frame):
    sent = []
    client = fake(sent=sent)
    def missing_hud(session, obs):
        obs["ocr"].pop(0)
    with pytest.raises(FlowError, match="local redaction refused") as error:
        battle(client, frame, mutate=missing_hud).result()
    assert not sent and "http_status" not in client.records[0]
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
        assert ticket.result().kind == "skip" and ticket.first_body_ms is not None
    else:
        with pytest.raises(FlowError):
            ticket.result()
    assert len(requests) == len(closed) == 1
    assert client.records[0]["http_status"] == status
    assert SECRET not in repr(client.records)


def test_battle_and_games_real_callers(frame):
    from autococ.clan_games import _check_model
    from autococ.clan_games_scene import Card, Reading
    client = fake()
    assert battle(client, frame).result().kind == "skip"
    session = client._session
    session._hybrid_client = client
    session.last_snapshot = SimpleNamespace(screenshot_path=frame, scene="goal_panel")
    client._transport = lambda *args: envelope(CHOSEN)
    result = activity(api.get_client(session), frame)
    assert _check_model(result, Reading("board"), {"C1": Card("loot_gold", 50000, 200, 7200)}) == "C1"
    assert [record["kind"] for record in client.records] == ["battle", "activity"]


@pytest.mark.parametrize("change", ["missing", "file", "hash", "phase"])
def test_cancel_or_changed_phase_during_image_processing(frame, monkeypatch, change):
    from autococ import timeline_protocol
    sent = []
    client = fake(sent=sent)
    def change_scene(*args):
        shot = client._session.last_snapshot
        client._session.last_snapshot = {
            "missing": None,
            "file": replace(shot, screenshot_path=frame.with_name("different.png")),
            "hash": replace(shot, observations=dict(shot.observations, scout_sha256="different")),
            "phase": replace(shot, scene="battle"),
        }[change]
        return "not sent"
    monkeypatch.setattr(timeline_protocol, "diagram", change_scene)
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
    from autococ import timeline_protocol
    monkeypatch.setattr(timeline_protocol, "diagram", pending)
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
    "public", "stale", "popup", "通知", "#P2YQRV", "聊天", "登录", "付款",
    "账号ID", "supercell", "验证码", "支付", "密钥", "duplicate_button", "unbound", "frozen",
])
def test_bound_scout_wire_policy(frame, condition):
    sent = []
    config = replace(CONFIG, strict_scout_names=condition != "public")
    client = api.DeepSeekClient(config, transport=lambda *args: sent.append(True))

    def mutate(session, obs):
        if condition == "stale":
            obs["scout_sha256"] = "0"*64
        elif condition == "popup":
            obs["event_panel"] = {"status": "unknown"}
        elif condition == "unbound":
            session.battle_id = None
        elif condition == "duplicate_button":
            obs["buttons"].append(dict(name="next"))
        elif condition == "frozen":
            obs["repeated_pixels"] = True
        elif condition != "public":
            obs["ocr"].append(dict(text=condition, bbox=(340, 260, 440, 290)))

    with pytest.raises(FlowError):
        battle(client, frame, mutate=mutate).result()
    assert not sent
