"""Session-scoped DeepSeek vision advice. Both switches default to off.

start_battle(*, image_path, directions, zones, request_id, deadline) -> BattleTicket
(done(), result(), cancel()). IDs are short ASCII labels e.g. A, B, Z1.
Result: entry (ordered direction IDs, [] means skip), threat (zone IDs), reason.

choose_activity(*, image_path, roi, candidates, context, request_id, deadline)
returns {page: board/detail/active/completed/other, choice: card ID or None,
cards: list[dict], reason: str}. Card IDs e.g. C1. Card fields: id, village
(home), mode (multiplayer), objective (loot_gold/loot_elixir/destruction),
cumulative (bool), target, points, duration_sec (positive ints), requires_win
(bool). Pass {} candidates for page-only identification (choice=None, cards=[]).
Each candidate includes 'bbox' (normalized full-frame LTRB, local only),
verified card fields and optionally 'estimated_sec'.
Context supports 'read_only' (bool), 'remaining_points', 'remaining_sec',
'remaining_battles' (ints). Unknown fields never go on the wire.
Deadlines are absolute monotonic seconds. Request IDs stay local, unique per run.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, fields
from decimal import Decimal
import http.client
import json
import math
import os
from pathlib import Path
import re
import socket
from threading import Event, Lock, Thread
import time

from .errors import ConfigError, FlowError


@dataclass(frozen=True)
class HybridAIConfig:
    battle_enabled: bool = False
    activity_enabled: bool = False
    max_requests: int = 20
    max_cost_cny: float = 1.0
    api_key_env: str = "DEEPSEEK_API_KEY"
    strict_scout_names: bool = False

    def validate(self) -> None:
        if type(self.strict_scout_names) is not bool:
            raise ConfigError("hybrid_ai.strict_scout_names must be boolean")
        if type(self.battle_enabled) is not bool or type(self.activity_enabled) is not bool:
            raise ConfigError("hybrid_ai switches must be booleans")
        if type(self.max_requests) is not int or not 1 <= self.max_requests <= 10000:
            raise ConfigError("hybrid_ai.max_requests must be an integer in 1..10000")
        if type(self.max_cost_cny) not in (int, float) or not 0 < self.max_cost_cny <= 10000:
            raise ConfigError("hybrid_ai.max_cost_cny must be positive and at most 10000")
        if type(self.api_key_env) is not str or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}", self.api_key_env):
            raise ConfigError("hybrid_ai.api_key_env must be an environment variable name")


def load_hybrid_ai(raw: dict) -> HybridAIConfig:
    if type(raw) is not dict or set(raw) - {f.name for f in fields(HybridAIConfig)}:
        raise ConfigError("Invalid [hybrid_ai] table or unknown option")
    config = HybridAIConfig(**raw)
    config.validate()
    return config


# Peak, uncached CNY per million tokens per the reviewed plan. Reserve for
# every attempt, including lost/invalid responses. Never recycle a reservation.
RESERVE_CNY = Decimal("0.05")
MAX_RESPONSE = 32768
_SESSION_LOCK = Lock()


class BattleTicket:
    """Polling is nonblocking. Only result() waits, at most until the deadline."""

    def __init__(self, kind, started, deadline, stop_event):
        self.kind = kind
        self.started = started
        self.deadline = deadline
        self.stop_event = stop_event
        self._cancelled = Event()
        self._finished = Event()
        self._error = "unavailable"
        self._value = None
        self._socket = None
        self.first_body_ms = None
        self.http_status = None
        self.privacy = {}

    def _inactive(self):
        if time.monotonic() >= self.deadline:
            return "timeout"
        if self._cancelled.is_set() or (self.stop_event is not None and self.stop_event.is_set()):
            return "cancelled"
        return None

    def remaining(self):
        error = self._inactive()
        remaining = self.deadline - time.monotonic()
        if error or remaining <= 0:
            raise FlowError(error or "timeout")
        return remaining

    def done(self) -> bool:
        return self._finished.is_set() or self._inactive() is not None

    def cancel(self) -> None:
        self._cancelled.set()
        sock = self._socket
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _watch(self):
        # A server may trickle headers indefinitely despite per-read socket timeouts.
        while not self._finished.wait(.05):
            if self._inactive():
                self.cancel()
                return

    def result(self) -> dict:
        while not self.done():
            self._finished.wait(min(.05, max(0, self.deadline - time.monotonic())))
        error = self._inactive()
        if error:
            self.cancel()
            raise FlowError("DeepSeek " + error)
        if self._value is None:
            raise FlowError("DeepSeek " + self._error)
        return deepcopy(self._value)


def _post(payload, ticket, key_env):
    key = os.environ.get(key_env, "")
    if not re.fullmatch(r"[!-~]{1,512}", key):
        raise FlowError("missing API key")
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
    conn = http.client.HTTPSConnection("api.deepseek.com", timeout=ticket.remaining())
    try:
        conn.connect()
        ticket._socket = conn.sock
        Thread(target=ticket._watch, daemon=True, name="autococ-vision-timeout").start()
        conn.sock.settimeout(ticket.remaining())
        conn.request("POST", "/chat/completions", body, {
            "Authorization": "Bearer " + key, "Content-Type": "application/json"})
        conn.sock.settimeout(ticket.remaining())
        with conn.getresponse() as response:
            if type(response.status) is int and 100 <= response.status <= 599:
                ticket.http_status = response.status
            if response.status != 200:
                raise FlowError("HTTP error")
            raw = bytearray()
            while not response.isclosed():
                ticket._socket.settimeout(ticket.remaining())
                chunk = response.read1(min(4096, MAX_RESPONSE + 1 - len(raw)))
                if not chunk:
                    break
                if not raw:
                    ticket.first_body_ms = round((time.monotonic() - ticket.started) * 1000)
                raw.extend(chunk)
                if len(raw) > MAX_RESPONSE:
                    raise FlowError("response too large")
            if response.length not in (0, None):
                raise FlowError("Truncated response")
            return bytes(raw)
    finally:
        ticket._socket = None
        conn.close()


class DeepSeekClient:
    """One in-flight request per session, no retries. transport returns JSON bytes."""

    def __init__(self, config: HybridAIConfig, *, transport=None, stop_event=None, session=None):
        config.validate()
        self.config = config
        self._transport = transport or _post
        self._stop_event = stop_event
        self._session = session
        self._lock = Lock()
        self._seen = set()
        self._scouts = set()
        self._current = None
        self._blocked = False
        self.records = []

    def start_battle(self, *, image_path: Path, directions: dict[str, tuple[float, float]],
                     zones: dict[str, tuple[float, float]], request_id: str,
                     deadline: float) -> BattleTicket:
        return self._start("battle", image_path, request_id, deadline, (directions, zones))

    def start_timeline(self, scout, frame):
        from .timeline_protocol import amounts, private_rows
        if (self._session is None or self._session.last_snapshot is not frame
                or not self.config.strict_scout_names or scout.view != frame.observations.get("scout_sha256")):
            raise FlowError("Timeline requires a current private scout")
        try:
            rows = private_rows([(r.get("bbox"), r["text"]) for r in frame.observations["ocr"]])
        except ValueError:
            raise FlowError("Sensitive or missing scout evidence") from None
        return self._start("battle", frame.screenshot_path, scout.opponent, scout.deadline,
                           (scout, rows, amounts(frame.observations)))

    def choose_activity(self, *, image_path: Path, roi: tuple[float, float, float, float],
                        candidates: dict[str, dict], context: dict, request_id: str,
                        deadline: float) -> dict:
        return self._start("activity", image_path, request_id, deadline, (roi, candidates, context)).result()

    def _start(self, kind, image_path, request_id, deadline, args):
        started = time.monotonic()
        enabled = self.config.battle_enabled if kind == "battle" else self.config.activity_enabled
        if not enabled:
            raise FlowError("DeepSeek disabled")
        if (type(request_id) is not str or not request_id.strip() or len(request_id) > 512
                or type(deadline) not in (float, int) or not 0 < deadline < math.inf):
            raise FlowError("Invalid DeepSeek request")
        ticket = BattleTicket(kind, started, min(deadline, started + 25), self._stop_event)
        ticket.remaining()
        path = Path(image_path)
        if self._session is not None:
            frame = self._session.last_snapshot
            if frame is None or path != frame.screenshot_path:
                raise FlowError("DeepSeek frame changed")
            if kind == "battle" and (frame.scene != "enemy_village"
                                     or (frame.observations.get("battle") or {}).get("phase") != "scout"):
                raise FlowError("DeepSeek requires a scout frame")
            if kind == "battle" and hasattr(self._session, "capture"):
                from .deepseek_images import check_scout
                obs = frame.observations
                try:
                    rows = [(r.get("bbox"), r["text"]) for r in obs.get("ocr", ())]
                    if len(args) == 3:
                        from .timeline_protocol import private_rows
                        if args[1] != private_rows(rows):
                            raise ValueError("Changed scout crop")
                    else:
                        check_scout(rows)
                except ValueError:
                    raise FlowError("Sensitive or missing scout evidence") from None
                if (not .8 <= frame.confidence <= 1 or obs.get("resource_source") != "enemy_available"
                        or obs.get("surrender_dialog") or obs.get("event_panel")
                        or obs.get("account_in_use") or not obs.get("scout_sha256")
                        or tuple(obs.get("source_resolution", ())) != (2560, 1440)
                        or (obs.get("cloud_cover") or {}).get("obscured")
                        or obs.get("repeated_pixels") or len(obs.get("buttons", ())) != 2
                        or {b["name"] for b in obs["buttons"]} != {"next", "end_battle"}):
                    raise FlowError("Unverified scout provenance")
                ticket.battle_id = getattr(self._session, "battle_id", None)
                ticket.opponent = getattr(self._session, "searches_left", None)
                if (not isinstance(ticket.battle_id, str) or not ticket.battle_id
                        or type(ticket.opponent) is not int or ticket.opponent < 0):
                    raise FlowError("Unbound scout opponent")
                ticket.privacy = dict(public_names=not self.config.strict_scout_names,
                                      digest=obs["scout_sha256"])
        with self._lock:
            opponent = (ticket.battle_id, ticket.opponent) if ticket.privacy else path
            if request_id in self._seen or (kind == "battle" and opponent in self._scouts):
                raise FlowError("Duplicate DeepSeek request")
            if self._current is not None:
                self._current.cancel()
                if not self._current._finished.is_set():
                    raise FlowError("DeepSeek busy")
            if (self._blocked or len(self._seen) >= self.config.max_requests
                    or (len(self._seen) + 1) * RESERVE_CNY > Decimal(str(self.config.max_cost_cny))):
                raise FlowError("DeepSeek budget exhausted")
            allowance = getattr(self._session, "desktop_allowance", None)
            reservation = allowance.reserve(kind) if allowance is not None else None
            self._seen.add(request_id)
            if kind == "battle":
                self._scouts.add(opponent)
            self._current = ticket
            record = dict(kind=kind, outcome="pending", reserved_cny=float(RESERVE_CNY),
                          window_ms=round((ticket.deadline - started) * 1000))
            record.update(phase="local", transport_started=False, sequence=len(self.records)+1)
            if reservation is not None:
                record["reservation"] = reservation
            if ticket.privacy:
                record.update(public_names=ticket.privacy["public_names"], battle_id=ticket.battle_id,
                              opponent=ticket.opponent)
                ticket.privacy["audit"] = record
            self.records.append(record)
            try:
                Thread(target=self._run, args=(ticket, path, deepcopy(args), record),
                       daemon=True, name="autococ-vision").start()
            except Exception:
                record["outcome"] = "worker unavailable"
                ticket._finished.set()
                raise FlowError("DeepSeek worker unavailable") from None
        return ticket

    def _run(self, ticket, path, args, record):
        usage = {}
        outcome = "invalid request"
        response_part = None
        try:
            from .deepseek_protocol import RULE_VERSION, prepare, parse, decode

            if ticket.kind == "battle":
                record["rules"] = RULE_VERSION

            ticket.remaining()
            if self._transport is _post and not os.environ.get(self.config.api_key_env):
                outcome = "missing API key"
                raise FlowError(outcome)
            if ticket.kind == "battle" and self._transport is _post and not ticket.privacy:
                outcome = "unverified scout"
                raise FlowError(outcome)
            from .deepseek_images import ScoutRedactionError
            try:
                if ticket.kind == "battle" and len(args) == 3:
                    from .timeline_protocol import prepare as timeline_payload
                    payload, validate = timeline_payload(path, *args, **ticket.privacy)
                else:
                    payload, validate = prepare(ticket.kind, path, *args, **ticket.privacy)
                record.update(phase="prepared", prepared_ms=round((time.monotonic()-ticket.started)*1000))
            except ScoutRedactionError:
                outcome = "local redaction refused"
                raise
            ticket.remaining()
            if self._session is not None:
                current = self._session.last_snapshot
                if self._session.config.hybrid_ai != self.config:
                    raise FlowError("Permission changed")
                if ticket.kind == "activity" and (current is None or current.screenshot_path != path):
                    raise FlowError("Activity frame changed")
                if ticket.privacy and (getattr(self._session, "searches_left", None) != ticket.opponent
                                       or getattr(self._session, "battle_id", None) != ticket.battle_id):
                    raise FlowError("Scout changed")
                if ticket.kind == "battle" and current is not None and (
                        current.scene != "enemy_village"
                        or (current.observations.get("battle") or {}).get("phase") != "scout"):
                    raise FlowError("Scout ended")
            outcome = "transport failed"
            ticket.remaining()
            record.update(phase="transport_unknown", transport_started=True)
            raw = self._transport(payload, ticket, self.config.api_key_env)
            record["phase"] = "response"
            ticket.remaining()
            outcome = "invalid response"
            record["phase"] = "parse"
            response_part = "envelope"
            response = decode(raw)
            if "usage" in response:
                response_part = "usage"
                info = response["usage"]
                prompt, completion = info["prompt_tokens"], info["completion_tokens"]
                if (type(prompt) is not int or type(completion) is not int
                        or not 0 < prompt <= 16384 or not 0 <= completion <= payload["max_tokens"]):
                    self._blocked = True
                    raise FlowError("unexpected usage")
                usage = dict(prompt_tokens=prompt, completion_tokens=completion,
                             estimated_cny=(prompt * 2 + completion * 8) / 1_000_000)
            response_part = "message"
            answer = parse(response)
            response_part = "schema"
            result = validate(answer)
            response_part = None
            ticket.remaining()
            record["phase"] = "validated"
            ticket._value = result
            outcome = "ok"
        except Exception as exc:
            # Neither transport exceptions nor model-controlled text are printable evidence.
            outcome = ticket._inactive() or outcome
            if outcome == "invalid response" and response_part is not None:
                record["rejected_part"] = response_part
                if ticket.kind == "battle" and response_part == "schema":
                    from .deepseek_protocol import SCOUT_REJECTIONS, InvalidScoutAdvice
                    if isinstance(exc, InvalidScoutAdvice) and exc.code in SCOUT_REJECTIONS:
                        record["schema_rejection"] = exc.code
        finally:
            ticket._error = outcome
            if ticket.http_status is not None:
                record["http_status"] = ticket.http_status
                if record["phase"] == "transport_unknown":
                    record["phase"] = "http_response"
            record.update(outcome=outcome, **usage,
                          elapsed_ms=round((time.monotonic() - ticket.started) * 1000),
                          first_body_ms=ticket.first_body_ms)
            ticket._finished.set()


def get_client(session) -> DeepSeekClient:
    """Reuse the budget across battle and activity in this GameSession."""
    with _SESSION_LOCK:
        config = session.config.hybrid_ai
        if getattr(getattr(session.config, "runtime", None), "dry_run", False):
            config = HybridAIConfig()
        client = getattr(session, "_hybrid_client", None)
        if client is None:
            client = DeepSeekClient(config, stop_event=getattr(session, "stop_event", None),
                                    session=session if hasattr(session, "last_snapshot") else None)
            session._hybrid_client = client
        elif client.config != config:
            if client._current is not None:
                client._current.cancel()
            raise FlowError("DeepSeek configuration changed during session")
        return client
