"""A storage tooltip may look like a normal village with perfectly legible wrong balances."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock
import time

import pytest

from autococ.agent.device import Device
from autococ.errors import FlowError
from autococ.resource_capacity import verified_overstock
from autococ.single_round import inventory


def snapshot(key, label="最大储量："):
    return SimpleNamespace(scene="village", confidence=.98, screenshot_path=Mock(), observations={
        "frame_id": key, "source_resolution": [2560, 1440], "observed_at_monotonic": time.monotonic(),
        "buttons": [{"name": "attack"}, {"name": "shop"}], "village_type": "home",
        "ocr": [{"text": label}], "resources": dict(gold=32498200, elixir=320000007, dark_elixir=1552, gems=10),
    })


@pytest.mark.parametrize("label", ["最大储量", "每 小时产量：", "宝库中:"])
def test_detail_is_not_inventory(label):
    frame = snapshot("a", label)
    with pytest.raises(FlowError):
        inventory(frame)
    frame.observations["ocr"] = []
    frame.observations["resources"].update(elixir=33000000, dark_elixir=504519)
    assert inventory(frame)["elixir"] == 33000000


@pytest.mark.parametrize("value,accepted", [
    (32000000, False), (32000001, True), (32498200, True), (32500000, True), (32500001, False),
    (32000000.1, False), (True, False),
])
def test_agent_gold_surplus_requires_verified_build_and_known_capacity(value, accepted):
    session = SimpleNamespace(client_version="19.32.21", client_version_code=190032022, agent_daily=True)
    assert verified_overstock(session, "gold", value, 32000000) is accepted
    assert not verified_overstock(session, "elixir", value, 32000000)
    assert not verified_overstock(session, "gold", value, 31999999)
    session.agent_daily = False
    assert not verified_overstock(session, "gold", value, 32000000)
    session.agent_daily = True
    session.client_version_code -= 1
    assert not verified_overstock(session, "gold", value, 32000000)


@pytest.fixture
def detail(monkeypatch):
    d = Mock()
    d.stop.is_set.return_value = False
    session = d.session
    session.client_version, session.client_version_code = "19.32.21", 190032022
    session.pending.action = None
    session.observe.return_value = snapshot("b")
    d.store.change.return_value = nullcontext(dict(action={"id": "one"}, status="running"))
    monkeypatch.setattr("autococ.device_reader._check_home", lambda ref, current: None)
    monkeypatch.setattr("autococ.resource_capacity.read_tooltip_capacity", lambda p, name, *a:
                        {"capacity": 32000000} if name == "gold" else None)
    monkeypatch.setattr("autococ.resource_capacity.verified_tooltip", lambda *a: True)
    return d


def test_two_fresh_proofs_allow_one_close_only(detail):
    Device.dismiss_storage_detail(detail, snapshot("a"))
    detail.session.tap.assert_called_once_with(detail.session.observe.return_value, (980, 12),
                                                reason="Close reverified storage detail")
    with pytest.raises(FlowError):
        Device.dismiss_storage_detail(detail, snapshot("a"))
    assert detail.session.tap.call_count == 1


@pytest.mark.parametrize("case", ["mismatch", "same", "stale", "repeated", "lost", "wrong_account",
                                  "changed", "invalid", "ambiguous", "stop", "marker"])
def test_no_input_on_uncertainty(detail, monkeypatch, case):
    b = detail.session.observe.return_value
    if case == "mismatch":
        detail.session.client_version_code += 1
    elif case == "same":
        b.observations["frame_id"] = "a"
    elif case == "stale":
        b.observations["observed_at_monotonic"] -= 15
    elif case == "repeated":
        b.observations["repeated_pixels"] = True
    elif case == "lost":
        b.scene = "unknown"
    elif case == "wrong_account":
        monkeypatch.setattr("autococ.device_reader._check_home", Mock(side_effect=FlowError("account")))
    elif case == "changed":
        monkeypatch.setattr("autococ.resource_capacity.read_tooltip_capacity", Mock(side_effect=[
            {"capacity": 32000000}, None, None, {"capacity": 31000000}, None, None]))
    elif case == "invalid":
        monkeypatch.setattr("autococ.resource_capacity.verified_tooltip", lambda *a: False)
    elif case == "ambiguous":
        monkeypatch.setattr("autococ.resource_capacity.read_tooltip_capacity", lambda *a: {"capacity": 10})
    elif case == "stop":
        detail.stop.is_set.return_value = True
    elif case == "marker":
        detail.session.pending.action = "battle"
        detail.session.pending._check_owner.side_effect = FlowError("marker")
    with pytest.raises(FlowError):
        Device.dismiss_storage_detail(detail, snapshot("a"))
    detail.session.tap.assert_not_called()
