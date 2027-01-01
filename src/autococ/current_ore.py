"""Single, read-only blacksmith visit on the pinned 19.32.21 desktop session."""
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np

from .errors import FlowError
from .images import read_frame, read_template
from .ore_inventory import (close_ore_inventory, read_ore_inventory_snapshot,
                            verify_stable_ore_inventory)
from .ore_navigation import (_TEMPLATES, _exact, _home, _inside, _looks_selected,
                             _ocr_digest, _overlaps, _sha256)
from .single_round import inventory


def _gradient_signature(region):
    gray = cv2.resize(cv2.cvtColor(region, cv2.COLOR_BGR2GRAY), (13, 13), interpolation=cv2.INTER_AREA)
    base = gray[:-1, :-1]
    bits = np.concatenate(((gray[1:, :-1] > base).ravel(), (gray[:-1, 1:] > base).ravel()))
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


# A close-up left after manual village navigation. The wall and both ends
# of the existing native pinch must all be visible. No map tap is inferred.
_CLOSE_VIEW = (
    (510, 298, 64, 50, 0xfd30600ccf1ffad60602c3f33fb86081203f5ced6cfc6f87ce42de86c878cccf27787385),
    (594, 291, 34, 35, 0xe389d72ff7fd0bb016c4c700fc3be1f1263320f80722cd2ccabf547743f8e7391e716216),
    (314, 345, 12, 10, 0xa7c81c9086301011e11e01f861cf9ef9f77fb14b883902300e10c1087386387b83301230),
    (952, 342, 16, 16, 0xcc7c05c7127cc1fde130c600c6187703c03856154c31a11e4921b3336610d1199738c78),
)


def _grass_shadow(contact, distance):
    # The grass darkens under a passing shadow. A troop, building or
    # collector in front of it must still veto the gesture.
    if contact.shape != (10, 12, 3) or distance > 10:
        return False
    b, g, red = cv2.split(contact.astype(np.int16))
    return (bool(np.all(g >= red + 7)) and bool(np.all(g >= b - 5))
            and 61 <= b.mean() <= 65 and 144 <= g.mean() <= 151 and 104 <= red.mean() <= 109)


def close_view(frame, expected):
    if not _home(frame) or _looks_selected(frame) or inventory(frame) != expected:
        return False
    o = frame.observations
    if (o.get("repeated_pixels") or not o.get("frame_id")
            or any(word in row["text"] for row in o["ocr"]
                   for word in ("确认", "支付", "购买", "账号", "取消", "信息", "强化英雄"))
            or any(_overlaps(row["bbox"], (x - 20, 330, x + 20, 370))
                   for x in (320, 960) for group in ("collectibles", "ocr", "buttons") for row in o[group])):
        return False
    native = read_frame(frame.screenshot_path)
    if native is None or native.shape != (1440, 2560, 3):
        return False
    image = cv2.resize(native, (1280, 720), interpolation=cv2.INTER_AREA)
    for x, y, w, h, signature in _CLOSE_VIEW:
        patch = image[y:y+h, x:x+w]
        found = _gradient_signature(patch)
        # A second static shadow on unobstructed grass at the left contact.
        if (x, y) == (314, 345) and (
                found == 0xa7c81c9086301c11e01f01f96dcf9ef9f7ffa14908000010000000000006206b03201220
                or _grass_shadow(patch, (found ^ signature).bit_count())):
            continue
        if found != signature:
            return False
    return True


# A sixth post-battle zoom. Require both independently located landmarks, each
# at its pinned position and with a matching 288-bit edge signature.
_RETURN = {
    "roof": ((729, 164), .83, 13, 2, 0xce93e4e17f0e8c78f31f806e80781700c210e69b86f43cc787101c18e3833812943c83d8),
    "chimney": ((734, 159), .80, 18, 4, 0x7f7fa9f98265742f190bd3e6983dcfe7ee3c2ac3ac33632654b88d8e4863cc965c33e99c),
}

# After an idle reconnect, the same blacksmith can land between two known
# zooms. A moving hero can obscure just one of the two required landmarks.
_IDLE = {
    "roof": ((726, 170), .84, 12, 2, 0xa789d461fd8e8638f813c023c0703f808100b659c6783ce38308dc1871c12c038c1880f8),
    "chimney": ((731, 165), .81, 16.5, 5, 0x7f7f89f90267702f990fe1e39c34ffe7cf1c2acaac1165234cb8c5866ce1c4961c39c9cc),
}


# Additional stable post-battle crops. Entry order is template family,
# then exact location, minimum score, maximum deviation, bit errors, signature.
_VIEWS = {
    "return": ("start", _RETURN),
    "idle": ("near", _IDLE),
    "pinch": ("near", {
        "roof": ((726, 165), .823, 14.9, 2, 0xa789f461fd8e8638f107c027c0701f808100a6d9c67c3ce787001c1871c12c039c3c81f0),
        "chimney": ((731, 160), .80, 18.3, 5, 0x7f7fa9f90265702f9807d1e69834df67cf1c2ac2ac1163265cacd5864ce3c4965c31c9dc),
    }),
    "near169": ("near", {
        "roof": ((726, 169), .84, 13.5, 0, 0xa789f461fd8e8638f913c027c0701f808100a659c6783ce783085c1871c12c039c1e80f8),
        "chimney": ((731, 164), .82, 17.1, 5, 0x7f7f89f90267702f9907e1e39c34ff67cf1c2ac2ac13652348acd5866ce1c4961c39cdcc),
    }),
    "cold": ("near", {
        "roof": ((724, 173), .821, 16, 3, 0xa7895670fcc78738f803c003c0703f808100b65dc3683c63c388ce1871c12c03ac1c80f0),
        "chimney": ((729, 168), .805, 18.4, 5, 0x7f7f89f90267702f9d0fe1e3cc367e77cf1c2acaac11652348acc5862ce164931c19c9c8),
    }),
    "midrange": ("reconnect", {
        "roof": ((724, 175), .84, 12, 3, 0xee19e861ff8e8c78f1078066c0702f818304a699c6743ce787001c18f3833813883d81f0),
        "chimney": ((729, 170), .82, 17, 6, 0xfffff99a29647f102bd3e7982cd767cf385c15d8b8c32454788e8e4863ccb65d33c998),
    }),
    "distant": ("far", {
        "roof": ((720, 181), .85, 12, 2, 0xa799f471fe8e8638f803c007c0782c100100a6d5c6783ce78388cc1871c12c03ac1d80f1),
        "chimney": ((725, 176), .83, 15, 4, 0xffdff11269745f181fd1c69c74ffe7cf385c85d833c364546c8e8e4ce345963c39c9d9),
    }),
    # The chimney at this scale is a weaker colour match. Require an
    # exact roof gradient and the independently located chimney as well.
    "reload": ("far", {
        "roof": ((721, 179), .824, 17.3, 0, 0xe78d7470fec6873cf803e003c0f82c100180d655c2283e63c388ce1871c11cc9ac0c80f8),
        "chimney": ((726, 174), .72, 25, 7, 0xc07ffff98265702f980fd1e3cc367e73cf1c58818c59c1264c2cc4865c6164931c19c8c0),
    }),
    "intermediate": ("far", {
        "roof": ((722, 177), .84, 14.2, 0, 0xa789d471fc8e8638f803c003c0702c900100b6ddc6783ce78388cc1871c12c43ac1d80f8),
        "chimney": ((727, 172), .74, 22.5, 5, 0x7c7f9bf9026f706f980fd1c69c767ee7cf385c858c33c5675c688c864ce345971c19c9c8),
    }),
    "far178": ("far", {
        "roof": ((722, 178), .815, 16.4, 1, 0xef99f461fd8e8638f103c007c0702ca08100a699c67c3ce78708dc1871c32803ac1d80f0),
        "chimney": ((727, 173), .797, 18.5, 7, 0x40ffdff9126d744f180fd1c69874ffe7cf385c8598bbc32654688e8e4ce3cd963c33c998),
    }),
    "near174": ("near", {
        "roof": ((724, 174), .82, 15.4, 3, 0xaf89d461fc8e4638f803c003c0702ca0810096d9c6783ce38388cc1871c12c03ac1d80f0),
        "chimney": ((729, 169), .77, 20.6, 6, 0x7f7f89fb0267702f981fd1e29c36fee7cf3c4acbac3345675ca8cd864ce344961c19c9d8),
    }),
    "far180": ("far", {
        "roof": ((720, 180), .855, 12, 1, 0xa78df471fc8e8638f813c403c0f82c100180a6d5c6783ce78388cc1871c12c41ac1d80f9),
        "chimney": ((725, 175), .818, 16.9, 4, 0x40ffdffb126d704f180fd1c69c76fee7cf385c859839c3265c6c8e864ce345963c19c9c9),
    }),
}


def _match(image, name, area=(300, 115, 1000, 470)):
    scale, _, landmark = name.partition("_")
    family, variants = _VIEWS.get(scale, (None, {}))
    variant = variants.get(landmark)
    if variant:
        name = family + "_" + landmark
    tile = read_template(_TEMPLATES / f"ore_{name}_19_32_21.png")
    left, top, right, bottom = area
    if variant:
        (x, y), minimum, max_mad, distance, signature = variant
        patch = image[y:y + tile.shape[0], x:x + tile.shape[1]]
        if (patch.shape != tile.shape or cv2.absdiff(patch, tile).mean() > max_mad
                or (_gradient_signature(patch) ^ signature).bit_count() > distance):
            return None
    if name.endswith("_roof"):
        # Discard impossible scales cheaply before the one-second motion veto.
        # Positive matches still have to beat every other peak in the full map.
        roi = image[148:193 + tile.shape[0], 705:746 + tile.shape[1]]
        if cv2.matchTemplate(roi, tile, cv2.TM_CCOEFF_NORMED).max() < (minimum if variant else .98):
            return None
    scores = cv2.matchTemplate(image[top:bottom, left:right], tile, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (x, y) = cv2.minMaxLoc(scores)
    scores[max(y - 25, 0):y + 26, max(x - 25, 0):x + 26] = -1
    runner = float(scores.max())
    x += left
    y += top
    region = image[y:y + tile.shape[0], x:x + tile.shape[1]]
    mad = float(cv2.absdiff(region, tile).mean())
    if variant:
        if (x, y) == variant[0] and peak >= minimum and peak - runner >= .30:
            return dict(x=x, y=y, peak=peak, runner=runner, mad=mad)
        return None
    limit, deviation = (.995, 5) if name == "equipment" else (.985, 3)
    if peak >= limit and peak - runner >= .15 and mad <= deviation:
        return dict(x=x, y=y, peak=peak, runner=runner, mad=mad)


def _roof(image, observations):
    rows = observations["ocr"]
    if any("铁匠铺" in r["text"] or r["text"] in
           {"信息", "装备", "确认", "购买", "取消", "是否", "花费", "升级"} for r in rows):
        return None
    candidates = []
    for scale in ("far", "near", "start", "reconnect", "defense", *_VIEWS):
        roof = _match(image, scale + "_roof")
        if not roof:
            continue
        x, y = roof["x"], roof["y"]
        chimney = _match(image, scale + "_chimney")
        if (not 705 <= x <= 746 or not 148 <= y <= 193 or not chimney
                or (chimney["x"], chimney["y"]) != (x + 5, y - 5)):
            continue
        x, y = x + 10, y + 11
        if any(_overlaps(t["bbox"], (x - 7, y - 7, x + 7, y + 7))
               for t in observations.get("collectibles", ())):
            continue
        if any(_overlaps(t["bbox"], (x - 3, y - 3, x + 3, y + 3)) for t in rows):
            continue
        candidates.append(dict(scale=scale, roof=roof, chimney=chimney, point=[x, y]))
    if len(candidates) == 1:
        return candidates[0]


def _blacksmith_title(image, rows):
    titles = [r for r in rows if "铁匠铺" in r["text"]]
    if len(titles) != 1:
        return False
    title = titles[0]["text"]
    if title in ("铁匠铺（10级", "铁匠铺（10级）"):
        if _exact(rows, title, (525, 450, 757, 508), .90):
            return True
        wide = _exact(rows, title, (500, 456, 720, 502), .95)
        if wide and wide["bbox"][0] < 525 and wide["bbox"][2] >= 710:
            return True
    # OCR can alternate between parentheses on the same reconnect menu.
    # Also check the lettering and level separately in the original title.
    if title not in ("铁匠铺（10级", "铁匠铺（10级）", "铁匠铺(10级", "铁匠铺(10级)"):
        return False
    label = _exact(rows, title, (500, 456, 720, 502), .90)
    if not label or label["bbox"][0] > 548 or label["bbox"][2] < 710:
        return False
    ref = read_template(_TEMPLATES / "ore_title_19_32_21.png")
    if ref is None or ref.shape != (25, 109, 3):
        return False
    # Binary masks contain only the building name and the digits 10.
    for region, mask in ((image[467:492, 547:622], ref[:, :75, 0]),
                         (image[467:492, 648:682], ref[:, 75:, 0])):
        glyphs = cv2.inRange(region, (100, 191, 203), (255, 255, 255))
        if cv2.countNonZero(cv2.absdiff(glyphs, mask)) > .005 * mask.size:
            return False
    return True


def _level_eleven_labels(image):
    # The translucent menu varies with the village behind it.
    # Require exact strokes, never just a pixel count or a fuzzy match.
    for left, right, expected in (
            (548, 593, {"3d3c740b7211f50f8ee5f6518381e14a9e93657fb0875952fe794066ea6c5325",
                        "960e8b47af7f2bac5a2c965b7b9dac0d34afdf6c723dad61347c96447b045ef7",
                        "f2ad1f893ca2f7de3456d2f7abb05de64c3d8bf33ac2db9206d99c52284a39b6",
                        "fde8284153ec8999c8da5fbd36f1e83c88c3dad581269466c81eae60650a41fc",
                        "80391ed530a002b552dcd4c050c1a84e0060ad078b84242a342b57707094507b"}),
            (689, 731, {"ba6d9284381cef7829eed11e6532730f34aae73cd0c04d71a44895a0c98954a5",
                        "b1279a071f5a958cc75aaf8771bf8ff9e4361302e84df53de9164f746515cf22",
                        "6c8b98cad66c35080270323e35168c80f3d3551e1de176bca997ac8eeff71e50"})):
        mask = cv2.inRange(image[585:611, left:right], (195, 195, 195), (255, 255, 255))
        if hashlib.sha256(mask).hexdigest() not in expected:
            return False
    return True


def _anvil_score(scores):
    # On a translucent cold-start menu the left neighbour can win by
    # 0.001. Score the fixed position itself and never move the tap.
    _, peak, _, (x, y) = cv2.minMaxLoc(scores)
    px, py = 684 - 372, 527 - 502
    pinned = float(scores[py, px])
    if y != py or x not in (px - 1, px) or pinned < .955 or peak - pinned > .002:
        return None
    scores[py - 25:py + 26, px - 25:px + 26] = -1
    if pinned - scores.max() >= .25:
        return pinned


def _unsafe_label(row, image=None):
    # A pet house status badge on the map is outside the selected building
    # menu. Never exempt a button, a partial label or a confirmation dialog.
    if (row["text"] == "战宠升级" and .98 <= row.get("confidence", 0) <= 1
            and _inside(row["bbox"], (920, 380, 1010, 442))):
        return False
    if (image is not None and row["text"] == "战宠升级" and .90 <= row.get("confidence", 0) < .98
            and _inside(row["bbox"], (945, 395, 1013, 425))):
        # Only the precise out-of-menu glyph strokes at the pinched zoom
        # may corroborate a weak full-screen reading.
        mask = cv2.inRange(image[395:425, 945:1013], (195,) * 3, (255,) * 3)
        if hashlib.sha256(mask).hexdigest() == "62bc0adfb0e63ced5069659a3e54b4fd542be7ede2d5816a0457c61a55e8bd49":
            return False
    return any(word in row["text"] for word in ("升级", "购买", "花费", "确认"))


def _eleven_title(text):
    return text.replace("(", "（").replace(")", "）") in ("铁匠铺（11级）", "铁匠铺（11级")


def _level_eleven(image, rows):
    # On level 10 this position is an upgrade. The two-button menu must
    # independently prove its title, both labels and the unique anvil icon.
    titles = [r["text"] for r in rows if "铁匠铺" in r["text"]]
    if (len(titles) != 1 or not _eleven_title(titles[0])
            or not _exact(rows, titles[0], (535, 450, 730, 508), .90)
            or not _exact(rows, "信息", (544, 575, 603, 620), .99)
            or any(_unsafe_label(r, image)
                   or (_overlaps(r["bbox"], (400, 510, 910, 625)) and r["text"] not in ("信息", "装备"))
                   for r in rows)):
        return None
    # The small Equipment caption often has no OCR row. Match its actual
    # white glyph strokes as well as Information, even when OCR is available.
    if not _level_eleven_labels(image):
        return None
    tile = read_template(_TEMPLATES / "ore_equipment_19_32_21.png")
    scores = cv2.matchTemplate(image[502:608, 372:917], tile, cv2.TM_CCOEFF_NORMED)
    peak = _anvil_score(scores)
    if peak is None:
        return None
    actual = image[527:575, 684:736]
    if (cv2.absdiff(actual, tile).mean() > 9
            or (_gradient_signature(actual) ^ 0xfee01903702a022c00c00ac107e77f9e1b30c781980b2022872c5c25834331b7b9de4784
                ).bit_count() > 3):
        return None
    return dict(icon=dict(x=684, y=527, peak=peak), point=[710, 551], scale="level11")


def _menu(image, observations):
    # The old Equipment position is now an upgrade. Require both upgrade labels
    # elsewhere, as well as the unique rightmost Equipment label AND icon.
    rows = observations["ocr"]
    if any(_eleven_title(r["text"]) for r in rows):
        return _level_eleven(image, rows)
    if (not _blacksmith_title(image, rows)
            or not _exact(rows, "信息", (400, 570, 472, 622), .99)
            or not _exact(rows, "升级", (535, 570, 605, 622), .99)
            or not _exact(rows, "升级", (675, 570, 744, 622), .99)
            or not _exact(rows, "装备", (818, 575, 882, 620), .99)
            or sum(r["text"] == "装备" or _inside(r["bbox"], (790, 506, 907, 617))
                   for r in rows) != 1):
        return None
    icon = _match(image, "equipment", (372, 502, 917, 608))
    if icon and (icon["x"], icon["y"]) == (823, 527):
        return dict(icon=icon, point=[848, 551])


def _proof(frame, detector):
    o = frame.observations
    if (not _home(frame) or not o.get("frame_id") or o.get("repeated_pixels")
            or detector is _roof and _looks_selected(frame)
            or any(o.get(key) is not None for key in (
                "event_panel", "battle_reward", "unit_detail", "hero_detail", "cloud_cover",
                "startup_logo", "event_reward_track", "request_dialog", "spell_detail"))):
        return None
    path = frame.screenshot_path
    before = _sha256(path)
    source = read_frame(path)
    if source is None or source.shape != (1440, 2560, 3):
        return None
    found = detector(cv2.resize(source, (1280, 720), interpolation=cv2.INTER_AREA), o)
    if found and _sha256(path) == before:
        return dict(**found, frame=str(path), frame_id=o["frame_id"], sha256=before,
                    captured=o["observed_at_monotonic"], ocr_digest=_ocr_digest(o["ocr"]))


def _moving(a, b, point):
    # The hero and its level badge can approach the roof without hiding either landmark.
    # Compare a 58 x 41 area in baseline coordinates on the native frames.
    if any(image is None or image.shape != (1440, 2560, 3) for image in (a, b)):
        raise FlowError("铁匠铺附近画面尺寸不符")
    x, y = point
    area = (slice(2 * (y - 29), 2 * (y + 12)), slice(2 * (x - 29), 2 * (x + 29)))
    changed = (cv2.absdiff(a[area], b[area]).max(axis=2) > 45).astype("uint8")
    _, _, stats, _ = cv2.connectedComponentsWithStats(changed)
    if (cv2.countNonZero(changed) > .04 * changed.size
            or (stats[1:, cv2.CC_STAT_AREA] > .025 * changed.size).any()):
        return True
    # A hero may still intercept the tap while its body is below the
    # roof. A separate strip keeps the original roof veto undiluted.
    below = (slice(2 * (y + 12), 2 * (y + 28)), slice(2 * (x - 19), 2 * (x + 19)))
    lower = (cv2.absdiff(a[below], b[below]).max(axis=2) > 45).astype("uint8")
    _, _, stats, _ = cv2.connectedComponentsWithStats(lower)
    return (cv2.countNonZero(lower) > .18 * lower.size
            or bool((stats[1:, cv2.CC_STAT_AREA] > .12 * lower.size).any()))


def _clear_approach(session, frame, previous, item, end):
    """An extra native capture may veto an authorized pair, never authorize a tap."""
    from .device_reader import _check_home

    first = Path(previous["frame"])
    if _sha256(first) != previous["sha256"]:
        raise FlowError("铁匠铺定位原图已变化")
    current = read_frame(frame.screenshot_path)
    if _moving(read_frame(first), current, item["point"]):
        session.event("ore_motion", stage="pair", frame=item["frame"])
        return False

    path = frame.screenshot_path.with_suffix(".approach.png")
    if path.exists():
        raise FlowError("铁匠铺复核图已存在")
    started = time.monotonic()
    artifact = session.capture.capture_screenshot_artifact(path)
    now = time.monotonic()
    if (artifact.path != path or (artifact.width, artifact.height) != (2560, 1440)
            or not artifact.frame_id or artifact.frame_id in (previous["frame_id"], item["frame_id"])
            or type(artifact.requested_at_monotonic) not in (float, int)
            or not started <= artifact.requested_at_monotonic <= now):
        raise FlowError("铁匠铺复核图缺少新鲜截图凭据")
    sha = _sha256(path)
    fresh = read_frame(path)
    clear = not _moving(current, fresh, item["point"])
    if clear:
        _check_home(frame.screenshot_path.read_bytes(), path.read_bytes())
        roof = _roof(cv2.resize(fresh, (1280, 720), interpolation=cv2.INTER_AREA), frame.observations)
        clear = bool(roof and roof["scale"] == item["scale"] and roof["point"] == item["point"])
    if (sha in (previous["sha256"], item["sha256"]) or sha != _sha256(path)
            or frame is not session.last_snapshot or time.monotonic() >= min(end, started + 1)):
        raise FlowError("铁匠铺复核图重复、变化或已过期")
    session.event("ore_approach", frame=str(path), sha256=sha, frame_id=artifact.frame_id,
                  captured=artifact.requested_at_monotonic, clear=clear)
    return clear


def _missing_gems_only(session, frame):
    return frame.observations.get("resources") == dict(session.expected_balance, gems=None)


def _home_pair(session, end):
    # Only new observations are allowed here. Never repeat the close operation.
    homes = []
    missing_gems = 0
    for attempt in range(5):
        session.check_device()
        if time.monotonic() >= end:
            break
        frame = session.observe("ore-home-again") if attempt else session.last_snapshot
        if (not _home(frame) or frame.observations.get("repeated_pixels")
                or not frame.observations.get("frame_id") or time.monotonic() >= end):
            raise FlowError("读取后主村或库存未核验")
        if _missing_gems_only(session, frame):
            missing_gems += 1
            if missing_gems > 2:
                break
            session.event("ore_home_unreadable", missing="gems", attempt=missing_gems)
            homes.clear()
            continue
        if inventory(frame) != session.expected_balance:
            raise FlowError("读取后主村或库存未核验")
        homes.append(dict(frame=str(frame.screenshot_path), frame_id=frame.observations["frame_id"],
                          sha256=_sha256(frame.screenshot_path)))
        if len(homes) == 2:
            if homes[0]["frame_id"] == homes[1]["frame_id"] or homes[0]["frame"] == homes[1]["frame"]:
                raise FlowError("回村证据重复")
            return homes
    raise FlowError("读取后主村或库存未核验")


def _unreadable_hud(frame):
    """An animated shop can hide its text. Only permit a new observation."""
    from .vision import recognize_village_type

    o = frame.observations
    if (getattr(frame, "scene", None) != "unknown" or not o.get("frame_id")
            or o.get("buttons") or o.get("repeated_pixels") or o.get("account_in_use") is not None
            or o.get("resources") != dict(gold=None, elixir=None, dark_elixir=None, gems=None)
            or not any(r["text"] == "建造" and r["confidence"] >= .95
                       and _inside(r["bbox"], (1150, 645, 1250, 715)) for r in o.get("ocr", ()))
            or any(word in r["text"] for r in o["ocr"]
                   for word in ("确认", "支付", "购买", "其他设备", "账号", "充值"))):
        return False
    return recognize_village_type(frame.screenshot_path, client_version="19.32.21")["type"] == "home"


def _open(session, detector, label, end):
    previous = None
    missing_gems = 0
    missed_hud = 0
    # A patrolling hero may hide the roof for several observations. Only the
    # pre-input map wait can use extra frames. Keep time to inspect and exit.
    limit = 42 if detector is _roof else 10
    vetoed = False
    for attempt in range(limit):
        session.check_device()
        # Use the last twelve observations only if we already located this
        # building twice and the pre-tap motion check stopped us.
        if (attempt >= 30 and not vetoed) or time.monotonic() >= end - (45 if attempt >= 10 else 0):
            break
        frame = session.observe(label)
        if not _home(frame):
            if missed_hud < 4 and _unreadable_hud(frame):
                previous = None
                missed_hud += 1
                session.event("ore_hud_unreadable", attempt=missed_hud)
                continue
            raise FlowError("铁匠铺识别期间主村或库存变化")
        if any(r["text"] in ("强化英雄", "英雄殿堂") and _inside(r["bbox"], (380, 552, 910, 630))
               for r in frame.observations.get("ocr", ())):
            raise FlowError("当前为英雄菜单，未点击装备或升级")
        # A missing gem count invalidates the entire pair. Only on the map
        # may we wait for fresh complete balances, never accept a changed value.
        if (detector is _roof and missing_gems < 2 and not _looks_selected(frame)
                and _missing_gems_only(session, frame)):
            missing_gems += 1
            session.event("ore_inventory_unreadable", missing="gems", attempt=missing_gems)
            previous = None
            continue
        if inventory(frame) != session.expected_balance:
            raise FlowError("铁匠铺识别期间主村或库存变化")
        # Closing Equipment can leave the blacksmith selected on Home. In that
        # case use a fresh pair of menu proofs instead of touching the map.
        if detector is _roof and _looks_selected(frame):
            if _proof(frame, _menu):
                return []
            previous = None
            continue
        item = _proof(frame, detector)
        # Check while the roof is out of view, after the normal balance
        # and menu checks. A passing troop may obscure the first frame.
        if (detector is _roof and not item
                and getattr(session, "inspect_ore_zoom", None) is not None):
            session.inspect_ore_zoom()
        if (item and previous and item["point"] == previous["point"]
                and item.get("scale") == previous.get("scale")):
            session.pending.check()
            session.check_device()
            if (frame is not session.last_snapshot or _proof(frame, detector) != item
                    or previous["frame_id"] == item["frame_id"] or previous["frame"] == item["frame"]
                    or not 0 < item["captured"] - previous["captured"] <= 12
                    or not 0 <= time.monotonic() - item["captured"] < 8 or time.monotonic() >= end):
                raise FlowError("铁匠铺定位帧已过期或发生变化")
            if detector is _roof and not _clear_approach(session, frame, previous, item, end):
                vetoed = True
                previous = None
                continue
            session.event("ore_navigation", target=label, previous=previous, current=item)
            session.tap(frame, tuple(item["point"]), reason=label)
            return [previous, item]
        previous = item
    raise FlowError("未连续确认铁匠铺位置" if detector is _roof else "未连续确认装备按钮，禁止点击升级")


def _read_pair(session, end):
    # The initial zoom can already show legible text while the icons and
    # close button are displaced. No tap or count is based on that frame.
    time.sleep(min(.65, max(0, end - time.monotonic())))
    readings = []
    for _ in range(4):
        session.check_device()
        if time.monotonic() >= end:
            break
        frame = session.observe("ore-inventory")
        o = frame.observations
        if (not readings and frame.scene == "unknown" and o.get("account_in_use") is None
                and not o.get("ore_inventory") and any(
                    r.get("text") == "英雄装备" for r in o.get("ocr", ()))):
            continue
        if frame.scene != "popup" or not o.get("ore_inventory") or o.get("repeated_pixels"):
            raise FlowError("未确认完整的英雄装备页面")
        item = read_ore_inventory_snapshot(frame, client_version=session.client_version)
        if not item:
            raise FlowError("三种矿石未全部识别")
        readings.append(item)
        if len(readings) == 2:
            verified = verify_stable_ore_inventory(*readings)
            if not verified:
                raise FlowError("两帧矿石库存不一致")
            return frame, verified
    raise FlowError("装备页面未稳定，未确认三种矿石")


def read(session, *, timeout_sec):
    if ((session.client_version, session.client_version_code) != ("19.32.21", 190032022)
            or tuple(session.config.game.baseline_resolution) != (1280, 720)
            or session.live_timeline is not True or not session.verified_home
            or session.searches_left != 0):
        raise FlowError("读取矿石需要已核验的指定账号、版本及独立免费任务")
    end = min(time.monotonic() + timeout_sec, session.task_deadline, session.deadline)
    roof = _open(session, _roof, "ore-blacksmith", end)
    menu = _open(session, _menu, "ore-equipment", end)
    session.recognizer.read_current_ores = True
    try:
        frame, verified = _read_pair(session, end)
        session.pending.check()
        session.check_device()
        if time.monotonic() >= end:
            raise FlowError("读取矿石超时")
        closed = close_ore_inventory(session, frame, timeout_sec=min(30, end - time.monotonic()))
    finally:
        session.recognizer.read_current_ores = False
    homes = _home_pair(session, end)
    return dict(status="stable_inventory_read", roof=roof, menu=menu, selected=menu[-1],
                inventory=verified, close=closed, home_evidence=homes, returned_home=True,
                account_verified=True, reward_inventory_verified=False)
