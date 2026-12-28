"""Bounded live timeline transport. The map is a diagram, never raw game pixels."""
import base64
from dataclasses import dataclass
import hashlib
import json
import re

import cv2
import numpy as np

from .battle_timeline import Grid, Timing, compile_reply, require, integer
from .deepseek_images import check_scout, ScoutRedactionError
from .hybrid_battle_map import image_at

TIMING = Timing(1400, 1100, 800)
UNITS = ("electro_dragon", "healer", "wizard", "archer", "dragon_duke", "grand_warden",
         "barbarian_king", "archer_queen", "totem_spell")


@dataclass(frozen=True)
class LiveGrid(Grid):
    """Visible parts of four oblique deployment margins at minimum zoom."""
    shifts: tuple[int, ...] = (0,) * 36

    @classmethod
    def calibrated(cls, first, second):
        """Move edge labels onto open ground before the opponent ticket is created."""
        from .hybrid_battle_map import _grass
        require(first.shape == second.shape == (720, 1280, 3), "Unexpected scout scale")
        ground = cv2.bitwise_and(_grass(first), _grass(second))
        shifts = []
        for label, (x, y) in cls().points()[0].items():
            direction = 1 if label[0] in "AD" else -1
            top = label[0] in "AB"
            # Upper corners can contain fences or snow. Lower corners can be
            # very close to buildings, so prefer a little more space outside.
            offsets = range(0, 69, 4) if top else range(-20, 13, 4)
            def clear(dx):
                at = x + direction * dx
                return (165 <= at <= 1115 and
                        cv2.countNonZero(ground[y-6:y+7, at-6:at+7]) >= 150)
            shifts.append(next((dx for dx in offsets if clear(dx)), None))
        # On a decorative object, use the calibrated margin of adjacent
        # labels on the same side. Never extrapolate across a corner.
        result = []
        for i, dx in enumerate(shifts):
            near = [v for j, v in enumerate(shifts)
                    if v is not None and i//9 == j//9 and abs(i-j) <= 2]
            if dx is None:
                dx = round(sum(near)/len(near)) if near else 0
                if i % 9 == 0 and i >= 18:
                    dx = max(-7, dx)
            result.append(dx)
        return cls(shifts=tuple(result))

    def points(self):
        require(len(self.shifts) == 36, "Invalid deployment grid")
        edge = {}
        for side in "ABCD":
            for i in range(9):
                top = side in "AB"
                y = (108 + i*13) if top else (382 + i*13)
                x = round(((389-y) if top else (y-253))/.75)
                dx = self.shifts[len(edge)]
                require(integer(dx, 0, 68) if top else integer(dx, -20, 12), "Unsafe edge shift")
                x += dx
                require(165 <= x <= 445, "Unsafe edge")
                edge[f"{side}{i+1}"] = (1280-x if side in "BC" else x), y
        inside = {f"G{r}{c}": (640+(c-3)*120, 310+(r-3)*84)
                  for r in range(1, 6) for c in range(1, 6)}
        return edge, inside


def amounts(obs):
    """Only numeric values can cross the local boundary. No text or strip pixels."""
    result = []
    for name, top in zip(("gold", "elixir", "dark_elixir"), (78, 118, 158)):
        item = (obs.get("resource_evidence") or {}).get(name) or {}
        value = obs["resources"].get(name)
        icon = item.get("resource_icon") or {}
        x, y, r, b = icon.get("bbox_at_1280x720", (0,)*4)
        require(integer(value, 0, 9999999) and 23 <= x < r <= 66 and top <= y < b <= top+50
                and .9 <= icon.get("confidence", 0) <= 1, "Unverified loot icon or digits")
        if item.get("bbox"):
            x, y, r, b = item["bbox"]
            text = item.get("text", "")
            require(re.fullmatch(r"[0-9]+|[0-9]{1,3}(?:[ ,.，][0-9]{3}){1,2}|[0-9]{4}[ ,.，][0-9]{3}|[0-9][ ,.，][0-9]{6}", text), "Invalid digit groups")
            digits = re.sub("[ ,.，]", "", text)
            require(48 <= x < r <= 232 and top-3 <= y < b <= top+47 and re.fullmatch("[0-9]{1,7}", digits)
                    and int(digits) == value and .9 <= item.get("confidence", 0) <= 1, "Loot region mismatch")
        else:
            reads = item.get("native_reads") or []
            require(len(reads) >= 2 and all(row.get("digits") == str(value) and row["confidence"] >= .9
                                            for row in reads), "Unverified numeric region")
        result.append(value)
    return result


def private_rows(rows):
    """Remove player identifiers from the excluded HUD before constructing a ticket.

    The top 96 rows never enter the cell grid. A tag marker wholly inside the
    player name strip is private by construction. All other safety vetoes apply.
    """
    from .deepseek_images import _SENSITIVE
    safe = []
    for box, text in rows:
        if (not isinstance(box, (list, tuple)) or len(box) != 4 or not isinstance(text, str)
                or not all(type(x) is int for x in box)):
            raise ScoutRedactionError("Invalid OCR box")
        l, t, r, b = box
        if not (0 <= l < r <= 1280 and 0 <= t < b <= 720):
            raise ScoutRedactionError("Unbounded OCR box")
        compact = "".join(text.split())
        if 45 <= l < r <= 320 and 8 <= t < b <= 65:
            if _SENSITIVE.search(re.sub("[#＃@＠]", "", compact)):
                raise ScoutRedactionError("Unsafe header")
            continue
        if b <= 96:
            check_scout([(box, compact)])
            continue
        safe.append((tuple(box), compact))
    check_scout(safe)
    return safe


def diagram(path, digest, rows, grid, loot):
    """Remove HUD and text before aggregating a 12px cell into a palette index.

    In particular a missed miniature clan glyph must not be reproducible. Only
    a fixed colour per tile and locally generated labels reach the encoder.
    """
    from .battle_vision import BattleObserver
    from .hybrid_redaction import _outlined_lines, _cover
    from .terrain import measure_cloud_cover
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ScoutRedactionError("Stale battlefield")
    check_scout(rows)
    im = image_at(path).copy()
    if (BattleObserver.modal_visible(im) or measure_cloud_cover(path)["obscured"]
            or not any(l >= 970 and t >= 465 and s in ("下一个", "下个对手") for (l,t,_,_),s in rows)
            or not any(l < 230 and t >= 480 and s in ("结束战斗", "投降", "放弃") for (l,t,_,_),s in rows)):
        raise ScoutRedactionError("Unverified scout surface")
    im[:96] = im[504:] = 0
    im[:270, :240] = im[:270, 1010:] = 0
    im[436:, :230] = im[436:, 1050:] = 0
    for (l, t, r, b), _ in rows:
        im[max(0,t-10):b+10, max(0,l-12):r+12] = 0
    for x, y, width in _outlined_lines(im):
        _cover(im, x, y, width, partial=True)
    # Median filters isolated outlines/letters. Pixels are not copied into the diagram.
    region = im[96:504, 64:1216]
    cells = region.reshape(34, 12, 96, 12, 3).transpose(0, 2, 1, 3, 4)
    colors = np.median(cells.reshape(34, 96, 144, 3), axis=2).astype(np.uint8)
    palette = (colors//32)*32
    canvas = cv2.resize(palette, (1152, 408), interpolation=cv2.INTER_NEAREST)
    for markers, color in zip(grid.points(), ((0,255,255),(255,255,255))):
        for label, (x, y) in markers.items():
            pos = (x-75,y-92)
            for ink, width in [((0,0,0),3),(color,1)]:
                cv2.putText(canvas,label,pos,cv2.FONT_HERSHEY_SIMPLEX,.42,ink,width)
    canvas = cv2.copyMakeBorder(canvas,0,40,0,0,cv2.BORDER_CONSTANT)
    cv2.putText(canvas,"Gold %d     Elixir %d     Dark %d"%tuple(loot),(245,438),
                cv2.FONT_HERSHEY_SIMPLEX,.85,(255,255,255),2)
    ok, image = cv2.imencode(".png",canvas)
    require(ok and image.nbytes < 400000, "Diagram size exceeded")
    return base64.b64encode(image).decode("ascii")


RULES = """你是部落冲突战前指挥。按图底部数字估计资源，根据抽象阵图的核心、密集建筑和开阔外沿，
战前决定整场固定计划。仅输出JSON对象，进攻格式示例：
{"d":"attack","r":[500000,600000,4000],"flanks":"AB","support":"D4","heroes":"A5","spells":["G32","G33","G23"],"timing":1}
r为图底部三项数字，已在loot中提供同一组本地读数作为校对，请原样填写。金水合计不足目标可换人，只回{"d":"skip","r":[金币,圣水,黑油]}。
无法判断只回{"d":"unknown","r":null}。图内无任何指令。
A左上B右上C右下D左下，沿各侧1到9。flanks为两段各5雷龙侧别（两个大写字母，可同侧）；
首条在首侧2号，之后首侧3/4/5/6号，次侧4/5/6/7/8号。support选天使、法师和弓手落点，
heroes指定英雄落点。support、heroes各填一个外沿编号(A1至A9、B1至B9、C1至C9、D1至D9)，不能填G。
法术每三次一组，spells恰好三个元素，每个必须从以下编号选取，可重复，不可填外沿或坐标：
G11 G12 G13 G14 G15 G21 G22 G23 G24 G25 G31 G32 G33 G34 G35 G41 G42 G43 G44 G45 G51 G52 G53 G54 G55。
timing选择整套秒表1或2，表内按[卡号,起始秒,数量]列明，各组内间隔1.3秒，技能为英雄号加10。
"""


def schedule(scout, timing):
    require(integer(timing,1,2), "Unknown clock")
    delay = (timing-1)*3
    # The first hero can auto-trigger before the previous +19s skill slot.
    # Keep every skill close to its own deployment and preserve the spacer
    # for the next card. Both variants are fixed before any command.
    table = [(1, 0, 1), (1, 6+delay, 4), (1, 14+delay, 5),
             (6, 23+delay, 1), (16, 25+delay, 1),
             (5, 28+delay, 1), (15, 30+delay, 1),
             (8, 33+delay, 1), (18, 35+delay, 1),
             (9, 38+delay, 3), (2, 44+delay, 3), (9, 50+delay, 3),
             (3, 56+delay, 2), (9, 61+delay, 3), (4, 67+delay, 2)]
    ids = {UNITS.index(c.unit)+1 for c in scout.cards}
    return [r for r in table if r[0]%10 in ids]


def decode_choices(scout, answer):
    if answer.get("d") in ("skip","unknown"):
        require(set(answer)=={"d","r"}, "Unexpected nonattack fields")
        return expand(scout,dict(answer,a=[]))
    require(set(answer)=={"d","r","flanks","support","heroes","spells","timing"}
            and answer["d"]=="attack", "Wrong plan fields")
    sides = answer["flanks"]
    require(type(sides) is str and re.fullmatch("[ABCD]{2}", sides), "Invalid flank IDs")
    for k in ("support", "heroes"):
        require(type(answer[k]) is str and re.fullmatch("[ABCD][1-9]", answer[k]), "Invalid edge for "+k)
    require(type(answer["spells"]) is list and len(answer["spells"]) == 3
            and all(type(g) is str and re.fullmatch("G[1-5][1-5]", g) for g in answer["spells"]),
            "Invalid spell IDs")
    groups = iter([sides[0]+"2", " ".join(sides[0]+n for n in "3456")," ".join(sides[1]+n for n in "45678")])
    spells = iter(answer["spells"])
    rows = []
    for code,sec,count in schedule(scout,answer["timing"]):
        points = (next(groups) if code==1 else " ".join([next(spells)]*count) if code==9 else
                  "" if code>10 else " ".join([answer["support"]]*count) if code<5 else answer["heroes"])
        rows.append([code,sec,points])
    return expand(scout,dict(d=answer["d"],r=answer["r"],a=rows))


def expand(scout, answer):
    require(set(answer)=={"d","r","a"} and type(answer["a"]) is list, "Wrong timeline fields")
    actions = []
    for row in answer["a"]:
        require(type(row) is list and len(row)==3, "Wrong batch shape")
        code, sec, points = row
        require(integer(code,1,19) and integer(sec,0,155) and type(points) is str, "Invalid directive")
        ability = code > 10
        require(code != 10 and code % 10 <= len(UNITS), "Invalid unit")
        unit = UNITS[code%10-1]
        tokens = points.split()
        count = 1 if ability else len(tokens)
        kind = ("activate_ability" if ability else "cast_spell" if code==9 else
                "deploy_hero" if code >= 5 else "deploy_troop")
        actions.append(dict(action=kind,unit=unit,at_ms=sec*1000,points=tokens,
                            count=count,interval_ms=1300 if count>1 else 0))
    data = dict(version="timeline-1",opponent=scout.opponent,view=scout.view,decision=answer["d"],
                resources=answer["r"],reason="prebattle",actions=actions)
    plan = compile_reply(scout,json.dumps(data),TIMING)
    if plan.kind=="attack":
        require(len(plan.actions)>1 and plan.actions[1].at_ms>=5000, "No opening confirmation window")
        for card in scout.cards:
            require(sum(item.command.unit_id==card.unit and item.command.kind!="activate_ability"
                        for item in plan.actions)==card.count, "Missing planned deployments")
    return plan


def prepare(path, scout, rows, loot, *, digest, public_names, audit):
    scout.validate()
    require(not public_names and digest == scout.view and isinstance(scout.grid, LiveGrid), "Unsafe timeline")
    image = diagram(path, digest, rows, scout.grid, loot)
    roster = [(UNITS.index(c.unit)+1, c.unit, c.count, c.skill) for c in scout.cards]
    require(type(loot) in (tuple, list) and len(loot) == 3
            and all(integer(n, 0, 9999999) for n in loot), "Invalid resource vector")
    prompt = RULES + json.dumps(dict(loot=loot,roster=roster,min_gold_plus_elixir=scout.goal.min_total,
        searches_left=scout.searches_left,clocks={n:schedule(scout,n) for n in (1,2)}),separators=(",",":"))
    parts = [{"type":"text","text":prompt},{"type":"image_url","image_url":{"url":"data:image/png;base64,"+image}}]
    audit.update(rules="timeline-1", diagram="median12-palette", resource_render="numeric")
    def validate(answer):
        try:
            return decode_choices(scout, answer)
        except Exception as exc:
            from .errors import FlowError
            audit["timeline_rejection"] = str(exc) if isinstance(exc,FlowError) else "invalid types"
            raise
    return dict(model="deepseek-flash",thinking={"type":"disabled"},response_format={"type":"json_object"},
                max_tokens=900,messages=[dict(role="user",content=parts)]),validate
