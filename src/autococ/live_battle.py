"""Execute one locked pre-battle plan on the verified 19.32.21 toolbar."""
from dataclasses import asdict
import time
import re
from .images import read_frame

import cv2
import numpy as np

from .battle_timeline import Scout, Card, require
from .battle_vision import selected_card_bbox
from .deepseek_client import get_client
from .deployment import _remaining
from .errors import FlowError, DeploymentError
from .hybrid_battle import (_Attack, _TransientShift, Window, _motion, _preview, _clear_view, _input_window,
                            _roster, _verify_scout_clock)
from .hybrid_battle_map import image_at
from .session import issue_zoom
from .single_round import ROOT, ROSTER, PRICE
from .terrain import camera_feature_scope
from .timeline_protocol import LiveGrid, amounts

# The currently visible clan cards, siege and conditional revival spell are
# never inferred from order. Only the full, positively matched army cards enter.
EXTRA = ((5, 565, "dragon_duke", 1), (6, 662, "grand_warden", 1),
         (8, 856, "archer_queen", 1), (9, 964, "totem_spell", 9))


def portrait(im, name, x, *, selected=False):
    path = ROOT/"assets/catalogs/units"/(name+"_battle_18_647_2.png")
    template = cv2.imread(str(path))
    require(template is not None, "Missing portrait")
    if selected:
        template = cv2.resize(template, None, fx=1.08, fy=1.08, interpolation=cv2.INTER_CUBIC)
    scores = cv2.matchTemplate(im[600:695,x-42:x+42], template, cv2.TM_CCOEFF_NORMED)
    return cv2.minMaxLoc(scores)[1]


def roster(frame):
    slots = _roster(frame)
    result = [Card(s["unit_id"], "troop", s["count"], tuple(s["point"])) for s in slots]
    image = image_at(frame.screenshot_path)
    shift = slots[0]["point"][0]-60
    require(shift in (-1, 0, 1, 96, 97), "Unexpected event toolbar offset")
    # The temporary event card can appear before or after the four troops.
    # Resolve the second group independently from its own portraits.
    offsets = [dx for dx in (0, 96)
               if all(portrait(image, name, x + dx) >= .95 for _, x, name, _ in EXTRA)]
    require(len(offsets) == 1, "Hero and spell group not identified")
    shift, = offsets
    for index, x, name, count in EXTRA:
        x += shift
        match = [s for s in frame.observations["battle"]["slots"] if abs(s["point"][0]-x)<=4]
        if not match and not name.endswith("_spell") and portrait(image,name,x)>=.95:
            match = [dict(point=(x,653))]
        if len(match)!=1 or portrait(image,name,x)<.95:
            continue
        slot = match[0]
        spell = name.endswith("_spell")
        if (slot.get("unit_id") not in (None,name) or abs(slot["point"][1]-653)>5
                or spell and (slot["kind"]!="spell" or slot.get("count")!=count)):
            continue
        result.append(Card(name,"spell" if spell else "hero",count,tuple(slot["point"]),skill=not spell))
    return tuple(result)


def hero_status(image, x):
    """A deployed hero has an enclosed, horizontal HP fill above its portrait."""
    # Dragon Duke's raised portrait puts the HP bar at y=569. Keep its
    # dark top rim in the crop as well as the lower Warden bar at y=574.
    roi = image[560:617,x-46:x+46]
    hsv = cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
    stats = cv2.connectedComponentsWithStats(cv2.inRange(hsv,(33,125,150),(87,255,255)))[2]
    for l,t,w,h,area in stats[1:]:
        if (6 <= t <= 25 and t+h+3<len(roi) and 13<=w<=82 and 3<=h<=11 and area>=.75*w*h and l<20
                and max((gray[t-3:t,l:l+w]<100).mean(axis=1))>.75
                and max((gray[t+h:t+h+3,l:l+w]<100).mean(axis=1))>.75):
            sat = cv2.cvtColor(image[625:690,x-29:x+29], cv2.COLOR_BGR2HSV)[:,:,1]
            return "ready" if np.median(sat)>60 else "used" if np.median(sat)<25 else "deployed"
    return "unknown"


def read_stack(frame, slot, recognizer):
    """Read the native header, which shifts up when outlined. Never impute zero."""
    x = slot["point"][0]
    cache = frame.observations.setdefault("timeline_counts", {})
    if x in cache:
        return cache[x]
    im = read_frame(frame.screenshot_path)
    outlined = selected_card_bbox(frame.screenshot_path,slot["bbox"]) is not None
    top = 590 if outlined else 595
    gray = cv2.cvtColor(im[1240:1370, 2*x-56:2*x+56],cv2.COLOR_BGR2HSV)[:,:,1]
    exhausted = np.percentile(gray,90)<24
    values = []
    for a,b,l in ((-2,25,-5),(-4,29,-14),(-2,26,-1)):
        patch = im[2*(top+a):2*(top+b),2*(x+l):2*(x+48)]
        lines = recognizer.provider.recognize_line_image(patch)
        if len(lines)==1 and re.fullmatch("[xX×][0-9]{1,2}",lines[0].text):
            n = int(lines[0].text[1:])
            if lines[0].confidence >= (.65 if exhausted and n==0 else .90):
                values.append(n)
    if len(set(values))>1:
        raise FlowError("Conflicting native stack reads")
    if len(values)>=2 and (values[0]==0)==exhausted:
        count = values[0]
    else:
        count = _remaining(frame,slot,recognizer=recognizer)
    if count is not None:
        require(not values or values[0]==count,"Stack confirmation disagrees")
        cache[x] = count
    return count


def same_card(left, right):
    # The rim may merge into terrain on one side. The measured center can
    # move by 4px within the same 88px face. Always tap the newer center.
    return (left.unit == right.unit and left.kind == right.kind and left.count == right.count
            and left.skill == right.skill and left.source == right.source
            and abs(left.point[0]-right.point[0]) <= 5 and abs(left.point[1]-right.point[1]) <= 3)


def incomplete_loot(obs, expected):
    """A single absent row can be reread. A conflicting value cannot."""
    values = [obs["resources"].get(k) for k in ("gold", "elixir", "dark_elixir")]
    return (values.count(None) == 1 and
            all(v is None or type(v) is int and v == n for v, n in zip(values, expected)))


def same_loot_glyphs(first, second, expected, actual):
    """Allow one fresh read of unchanged white digits after an OCR deletion."""
    changed = [i for i, pair in enumerate(zip(expected, actual)) if pair[0] != pair[1]]
    if len(changed) != 1:
        return False
    i, = changed
    a, b = sorted([str(expected[i]), str(actual[i])], key=len)
    if not any(a == b[:j] + b[j+1:] for j in range(len(b))):
        return False
    y = (88, 128, 168)[i]
    right = 64 + 16*len(b)
    masks = [cv2.inRange(im[y:y+26, 58:right], (200,)*3, (255,)*3) for im in (first, second)]
    return (min(map(cv2.countNonZero, masks)) >= 120 and
            cv2.matchTemplate(*masks, cv2.TM_CCOEFF_NORMED)[0, 0] >= .985)


def verify_alignment(base, previous, current):
    """Only the original scout may authorize input. An adjacent-frame
    match can justify waiting for a new frame, never accepting this one.
    """
    try:
        _motion(base, current, timeline=True)
    except _TransientShift:
        raise
    except FlowError as error:
        if previous is None or previous.scene != "battle" or current.scene != "battle":
            raise
        _motion(previous, current, timeline=True)
        raise _TransientShift("Require fresh alignment to scout") from error


class Battle:
    def __init__(self, session, scout, receipt, start):
        self.s = session
        self.scout = scout
        self.log = receipt
        self.start = start
        self.zero = None
        self.current = None

    def prepare(self, previous):
        s = self.s
        a = _Attack(s,self.scout,self.log,self.start)
        first, left = _preview(previous)
        second, right = _preview(self.scout)
        require(first < second <= self.start and left > right and abs(first+left-second-right)<=2
                and previous.observations["frame_id"]!=self.scout.observations["frame_id"],
                "Scout timer changed")
        _motion(previous,self.scout)
        expires = min(first+left,second+right)
        from .hybrid_battle import decision_deadline
        a.window = window = Window(expires,decision_deadline(first,expires,min(s.task_deadline,s.deadline)),
                                   second,right)
        missing_latest = any(self.scout.observations["resources"].get(k) is None
                             for k in ("gold", "elixir", "dark_elixir"))
        full, other = (previous, self.scout) if missing_latest else (self.scout, previous)
        expected = amounts(full.observations)
        if incomplete_loot(other.observations, expected):
            a.observe("first-loot-reread")
            _verify_scout_clock(s, a.frame, window)
            window.tighten(a.frame)
            _motion(self.scout, a.frame)
            require(amounts(a.frame.observations) == expected, "Unverified scout loot")
        else:
            require(amounts(other.observations) == expected, "Scout amount changed")
        self.log["expires"] = window.expires
        a.verify_cards()
        manifest = self.scout.observations.get("expected_army_manifest") or {}
        require(manifest.get("complete") and tuple((r["unit_id"],r["count"]) for r in manifest["troops"])==ROSTER,
                "No verified army manifest")
        for _ in range(4):
            before = a.frame
            with _input_window(s,window.deadline):
                s._validate_snapshot(before)
                issue_zoom(s)
            time.sleep(.25)
            a.observe("zoom")
            _verify_scout_clock(s,a.frame,window)
            window.tighten(a.frame)
            missing = incomplete_loot(a.frame.observations, expected)
            actual = None if missing else amounts(a.frame.observations)
            if expected != actual:
                suspect = a.frame
                require(missing or same_loot_glyphs(image_at(self.scout.screenshot_path),
                                         image_at(suspect.screenshot_path), expected, actual),
                        "Opponent changed during zoom")
                a.observe("loot-reread")
                _verify_scout_clock(s, a.frame, window)
                window.tighten(a.frame)
                _motion(suspect, a.frame)
                require(amounts(a.frame.observations) == expected, "Unstable zoom loot")
            if _motion(before,a.frame,zoom=True):
                break
        else:
            raise FlowError("Minimum zoom not confirmed")
        self.base = a.frame
        self.slots = {slot["point"][0]:slot for slot in a.frame.observations["battle"]["slots"]}
        prior_cards = roster(before)
        cards = tuple(c for c in roster(a.frame)
                      if any(same_card(c, p) for p in prior_cards))
        require(len(cards)==4+len(EXTRA) and all(c.kind=="troop" for c in cards[:4]) and amounts(before.observations)==amounts(a.frame.observations),
                "Scout roster or loot changed")
        for card in cards:
            x = card.point[0]
            if card.kind == "hero":
                # Floating equipment can merge with the idle hero rim.
                # Use the calibrated idle height, not the equipment's top,
                # when testing all four sides of the expanded selection.
                self.slots[x] = dict(point=card.point, bbox=[x-44, 595, x+44, 711])
        self.log.update(expires=window.expires, decision_window_sec=window.deadline-self.start,
                        roster=[asdict(c) for c in cards], minimum_zoom=True)
        first = previous.observations["observed_at_monotonic"]
        scout = Scout(f"{s.battle_id}-{s.searches_left}",a.frame.observations["scout_sha256"],cards,
                      first,min(first+30,window.expires),min(s.task_deadline,s.deadline),s.searches_left,
                      s.config.battle.resource_filter,
                      LiveGrid.calibrated(image_at(before.screenshot_path), image_at(a.frame.screenshot_path)))
        self.log["opponent"] = scout.opponent
        s.event("timeline_attempt",opponent=scout.opponent,view=scout.view,deadline=scout.deadline)
        ticket = get_client(s).start_timeline(scout,a.frame)
        try:
            # Check display again while the single in-flight request is running.
            s.check_device()
            plan = ticket.result()
        finally:
            ticket.cancel()
            s.event("timeline_model",record=get_client(s).records[-1])
        self.log.update(decision_sec=time.monotonic()-self.start, decision=plan.kind, estimates=plan.resources)
        require(plan.scout==scout and time.monotonic()<scout.deadline, "Late or stale plan")
        if plan.kind=="skip":
            self.log.update(retryable=True,advice=dict(reason="skip"))
            raise FlowError("Model requested another opponent")
        from .battle import BattleTarget, score_target
        local = tuple(amounts(a.frame.observations))
        self.log["local_loot"] = local
        require(plan.kind=="attack" and score_target(BattleTarget(*local),s.config.battle).should_attack
                and all(abs(x-y)<=max(10,y*.01) for x,y in zip(plan.resources,local)),
                "Undecided, below goal or incompatible estimate")
        self.plan = plan
        self.log["plan"] = [asdict(item) for item in plan.actions]
        s.event("timeline_locked",plan=self.log["plan"],opponent=scout.opponent)
        self.remaining = {c.unit:c.count for c in cards}
        self.by_name = {c.unit:c for c in cards}
        self.current = self.observe(False)
        self.bound_at = time.monotonic()

    def observe(self, active, *, opening=False, effect=None, rereads=2):
        frame = self.s.observe("timeline-hud",purpose="battle_hud")
        self.log["evidence"].append(str(frame.screenshot_path))
        transitioning = (opening and active and self.zero is not None
                         and time.monotonic() - self.zero < 2 and frame.scene == "enemy_village")
        require((transitioning or frame.scene == ("battle" if active else "enemy_village"))
                and frame.confidence >= .8
                and not frame.observations.get("repeated_pixels") and not frame.observations.get("modal_visible")
                and not frame.observations.get("account_in_use"), "Battle HUD changed or stale")
        _clear_view(frame)
        try:
            verify_alignment(self.base, self.current, frame)
        except _TransientShift:
            # The command is already acknowledged. A new capture can confirm
            # camera recovery, never replace a contradictory slot observation.
            if effect is None or not active or rereads <= 0:
                raise
            self.current = frame
            require(self.check(effect, True), "Unconfirmed effect during camera shake")
            self.s.event("timeline_camera_reread", action=effect.action_id)
            time.sleep(.12)
            return self.observe(True, effect=effect, rereads=rereads - 1)
        if (not active or transitioning) and frame.observations.get("recognition_scope")=="full":
            require(amounts(self.base.observations)==amounts(frame.observations), "Opponent changed")
        if transitioning:
            time.sleep(.25)
            return self.observe(True)
        return frame

    def check(self, command, after):
        card = self.by_name[command.unit_id]
        x = card.point[0]
        slot = self.slots[x]
        frame = self.current
        image = image_at(frame.screenshot_path)
        ability = command.kind=="activate_ability"
        if card.kind=="hero" and (ability or after and command.kind=="deploy_hero"):
            state = hero_status(image,x)
            if ability:
                return state==("used" if after else "ready")
            return state in ("ready","deployed")
        if (command.kind=="select")==after and selected_card_bbox(frame.screenshot_path,slot["bbox"]) is None:
            return False
        if card.kind=="hero":
            outlined = (command.kind == "select") == after
            return max(portrait(image, card.unit, x),
                       portrait(image, card.unit, x, selected=outlined)) >= .94
        expected = self.remaining[card.unit] - int(after and command.kind!="select")
        count = read_stack(frame,slot,self.s.recognizer)
        if count!=expected:
            self.log["last_count"] = dict(unit=card.unit, expected=expected, observed=count)
            return False
        return True

    def before_action(self, command):
        for attempt in range(3):
            try:
                return self.observe(self.zero is not None)
            except _TransientShift:
                if self.zero is None or attempt == 2:
                    raise
                # Rereads never extend the input deadline or replay a command.
                self.s.event("timeline_before_reread", action=command.action_id)
                time.sleep(.12)

    def action(self, command, at):
        s = self.s
        select = command.kind=="select"
        ability = command.kind=="activate_ability"
        due = None if self.zero is None else self.zero+at/1000
        if due is not None and due-time.monotonic()>.85:
            time.sleep(max(0,due-time.monotonic()-.8))
        self.guard()
        if time.monotonic()-self.current.observations["observed_at_monotonic"]>1.6 or ability:
            self.current = self.before_action(command)
        if ability and hero_status(image_at(self.current.screenshot_path),command.point[0])=="used":
            self.log["actions"].append(dict(**asdict(command),status="unavailable",planned_ms=at))
            return
        require(self.check(command,False),"Card not confirmed before "+command.action_id)
        if due is not None:
            time.sleep(max(0,due-time.monotonic()))
        s.check_deadline()
        self.guard()
        stamp = time.monotonic()
        deadline = (self.plan.scout.deadline if due is None else due+self.plan.timing.tolerance_ms/1000)
        require(stamp<deadline and s.last_snapshot is self.current and not s._uncertain_input,
                "Timeline expired at "+command.action_id)
        if self.zero is None and not select:
            self.zero = stamp
            self.log["zero"] = stamp
        row = dict(**asdict(command),status="prepared",planned_ms=at,stamp=stamp,
                   before_frame=str(self.current.screenshot_path))
        self.log["actions"].append(row)
        s.event("timeline_command",command=row)
        if not select:
            self.log["attempted_placements"]+=1
        s._active_frozen_plan = (self.plan.scout.opponent,deadline,command.point)
        try:
            s.frozen_battle_tap(command.point,timeout_sec=.75,reason=command.kind,plan_id=self.plan.scout.opponent)
        finally:
            s._active_frozen_plan = None
        row.update(status="issued",input_id=s._input_attempt_generation)
        if not select:
            self.log["issued_placements"]+=1
        opening = self.zero == stamp
        hero_effect = command.kind in ("deploy_hero", "activate_ability")
        time.sleep(.65 if opening else .50 if hero_effect else .26)
        for attempt in range(3 if hero_effect else 2):
            self.current = self.observe(self.zero is not None, opening=opening and attempt == 0, effect=command)
            row["after_frame"] = str(self.current.screenshot_path)
            if self.check(command,True):
                break
            time.sleep(.18)
        else:
            raise FlowError("Unconfirmed effect "+command.action_id)
        row["status"]="confirmed"
        if not select:
            self.log["offensive_actions"]+=1
            if not ability:
                self.remaining[command.unit_id]-=1
                row["remaining"]=self.remaining[command.unit_id]
            key={"deploy_troop":"deployed_units","deploy_hero":"heroes","cast_spell":"spells_used",
                 "activate_ability":"hero_abilities"}[command.kind]
            self.log[key]+=1
        s.event("timeline_effect",command=row)

    def guard(self):
        if self.watch.done():
            self.watch.result()
            raise FlowError("Display monitor stopped")
        require(time.monotonic()-self.bound_at<4, "Foreground verification expired")

    def verify_display(self, done):
        while not done.is_set():
            self.s.check_device()
            self.bound_at = time.monotonic()
            done.wait(.35)

    def run(self, previous):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        self.prepare(previous)
        done = Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            self.watch = pool.submit(self.verify_display,done)
            try:
                return self.execute()
            finally:
                done.set()
                self.watch.result()

    def execute(self):
        for item in self.plan.actions:
            if item.select:
                self.action(item.select,item.at_ms-self.plan.timing.select_ms)
            self.action(item.command,item.at_ms)
        require(all(row["status"]=="confirmed" for row in self.log["actions"]), "Skill unavailable")
        self.log.update(verified=True,completed=True)
        self.current.observations["deployment"]=self.log
        return self.current


def deploy(session, scout, previous, *, screened_at):
    receipt = dict(strategy="timeline-1",completed=False,verified=False,attempted_placements=0,
                   issued_placements=0,deployed_units=0,offensive_actions=0,spells_used=0,heroes=0,
                   hero_abilities=0,actions=[],evidence=[str(scout.screenshot_path)])
    try:
        require(previous is not None and session.pending.action=="battle","Missing bound search")
        with camera_feature_scope():
            return Battle(session,scout,receipt,screened_at).run(previous)
    except Exception as exc:
        if getattr(session.last_snapshot,"scene",None)=="account_in_use":
            receipt["interruption"]="account_in_use"
        reason = str(exc) if isinstance(exc,FlowError) else type(exc).__name__
        session.event("timeline_stopped", reason=reason, confirmed=receipt["offensive_actions"])
        raise DeploymentError(reason,partial_receipt=receipt) from exc


def verified(metrics, max_searches):
    d=metrics.get("deployment") or {}
    if (not d.get("completed") or not d.get("verified") or d.get("strategy")!="timeline-1"
            or not metrics.get("returned_home") or not metrics.get("inventory_reconciled")
            or metrics.get("rounds_completed")!=1 or type(metrics.get("victory")) is not bool
            or metrics.get("search_cost_gold") not in [PRICE*i for i in range(1,max_searches+1)]):
        return False
    expected=[cmd for batch in d["plan"] for cmd in (batch["select"],batch["command"]) if cmd]
    return (bool(expected) and len(expected)==len(d["actions"]) and all(
        row["status"]=="confirmed" and row["before_frame"]!=row["after_frame"]
        and all(row[k]==v for k,v in cmd.items()) for cmd,row in zip(expected,d["actions"])))
