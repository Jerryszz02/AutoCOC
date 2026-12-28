"""One optional stock-icon advisory at a verified non-combat checkpoint."""
import json
import os
import time

from .battle_timeline import require
from .deepseek_client import RESERVE_CNY
from .errors import FlowError
from .home_evidence import home_navigation_verified
from .overlay import Recovery as Announcement, candidate, parse
from .panel_recovery import Context, Recovery, inspect
from .tool_campaign import prior


class HomePanel(Announcement):
    """Never expose panel pixels. The only wire image is a known catalog X."""

    def __init__(self, folder, records):
        super().__init__(enabled=True)
        self.folder = folder
        self.records = records
        self.policy = Recovery()

    def recover(self, session, frame):
        require(session.boundary == "battle" and getattr(session, "verified_home", False)
                and session.live_timeline and session.last_snapshot is frame,
                "No verified pre-search Home checkpoint")
        session.pending.check()
        session.check_device()
        context = Context("home", "home", session.capture.serial)
        deadline = min(session.deadline, session.task_deadline)
        require(deadline - time.monotonic() >= 28, "No time for panel verification")

        def sample(current):
            session.pending.check()
            require(session.boundary == "battle" and session.capture.serial == context.device
                    and current.scene == "popup", "Panel context changed")
            # A stock X alone cannot distinguish a notice from payment or identity UI.
            notice = candidate(current)
            point = inspect(current, known=False, safe_crop=True) if notice else None
            require(point and point.close == notice[1] and point.digest == notice[2],
                    "Unverified announcement")
            return point

        panels = [sample(frame)]
        for _ in range(2):
            time.sleep(.21)
            session.check_device()
            frame = session.observe("panel-stability")
            if home_navigation_verified(frame):
                return self.confirm_home(session, frame)
            panels.append(sample(frame))

        def refresh():
            nonlocal frame
            session.check_device()
            frame = session.observe("panel-recheck")
            return context, sample(frame)

        def ask(payload, limit):
            session.check_device()
            session.pending.check()
            key = os.environ.get(session.config.hybrid_ai.api_key_env)
            require(key and time.monotonic() < limit and len(self.records) == 0,
                    "Panel advice unavailable")
            # One durable reservation for this panel across process restarts,
            # capped at three distinct notices over the entire acceptance.
            require(len(list(self.folder.glob("panel-*.hold.json"))) < 3, "Panel limit reached")
            path = self.folder / ("panel-" + panels[0].digest + ".hold.json")
            require(not path.exists(), "Duplicate panel")
            entry = dict(kind="panel", requested=True, clicked=False, usage=None,
                         status="unverified", reserved_cny=float(RESERVE_CNY))
            prior._save(path, dict(run=session.pending.run_id, reserved=str(RESERVE_CNY)))
            self.records.append(entry)
            session.event("panel_reserved", **entry)
            started = time.monotonic()
            try:
                response = self.advise(session, key, payload["controls"]["A"], "home")
                usage = response["usage"]
                prompt, completion = usage["prompt_tokens"], usage["completion_tokens"]
                require(type(prompt) is int and 0 < prompt <= 16384 and type(completion) is int
                        and 0 <= completion <= 100, "Invalid panel usage")
                entry.update(usage=[prompt, completion],
                             estimated_cny=(prompt*2+completion*8)/1_000_000)
                action = parse(response)
                if action == "dismiss":
                    return json.dumps(dict(page="notice", action="close", control="A"))
                return json.dumps(dict(page="unknown", action=action, control=None))
            except (KeyError, ValueError, TypeError, AttributeError, IndexError):
                raise FlowError("Invalid panel response") from None
            finally:
                entry["elapsed_sec"] = round(time.monotonic()-started, 3)
                session.event("panel_model", **entry)

        intent = self.policy.suggest(context, panels, budget=True, reply=ask, refresh=refresh,
                                     deadline=deadline, now=time.monotonic)
        require(intent and intent.operation == "tap" and frame is session.last_snapshot,
                "No revalidated panel action")
        session.pending.check()
        session.tap(frame, intent.point, reason="Revalidated Home notice X")
        self.records[-1]["clicked"] = True
        time.sleep(.6)
        return self.confirm_home(session, session.observe("panel-home"), self.records[-1])
