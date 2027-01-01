"""Read a free victory scroll only when the original battle proves its origin."""
import hashlib
import json
from pathlib import Path
import re
import time

import cv2

from ..battle_rewards import _exact
from ..campaign_recovery import UNSAFE
from ..errors import FlowError, Refused
from ..images import read_frame
from ..task_startup import check_maa


def fingerprint(image, x, y, right, bottom):
    return hashlib.sha256(image[y:bottom, x:right].tobytes()).hexdigest()


def stage(path, obs):
    rows = obs.get("ocr") or []
    if (obs.get("account_in_use") or list(obs.get("source_resolution", [])) != [2560, 1440]
            or list(obs.get("baseline_resolution", [])) != [1280, 720]
            or re.search(UNSAFE, "".join("".join(r["text"].split()) for r in rows))):
        return None
    claim = _exact(rows, "领取奖励", (565, 598, 673, 646))
    hint = _exact(rows, "点击！", (580, 66, 720, 147))
    proceed = _exact(rows, "继续", (624, 603, 698, 653))
    if rows and not (claim or hint or proceed):
        return None
    source = read_frame(path)
    if source is None or source.shape != (1440, 2560, 3):
        return None
    image = cv2.resize(source, (1280, 720), interpolation=cv2.INTER_AREA)
    if (len(proceed) == 1 and len(rows) == 6
            and len(_exact(rows, "治疗胡须", (586, 335, 722, 384))) == 1
            and len(_exact(rows, "新", (628, 508, 686, 559))) == 1
            and sum(510 <= r["bbox"][0] < r["bbox"][2] <= 811
                    and 410 <= r["bbox"][1] < r["bbox"][3] <= 501
                    and re.fullmatch("[一-龥。，]{8,22}", r["text"]) is not None for r in rows) == 3
            and fingerprint(image, 10, 20, 170, 340)
            == "ceadd6334f9e92dec05b5372b333484cc510beee5d23e09c71dae7dd1712288e"
            and fingerprint(image, 1070, 430, 1240, 665)
            == "8bd22524adf6a06c6adba2b6789c23132acb13d88125ba6b39c6cb35da4c7c05"):
        b, g, r = image[603:649, 580:748].astype(int).transpose(2, 0, 1)
        if ((g > 160) & (g-r > 35) & (g-b > 55)).mean() > .90:
            return "continue"
    if (len(claim) == 1 and not hint
            and len(_exact(rows, "胜利", (588, 181, 692, 245))) == 1
            and len(_exact(rows, "损耗的部队", (565, 445, 723, 499))) == 1
            and sum(len(_exact(rows, label, (568, 267, 720, 330)))
                    for label in ("您得到了", "您得到了：")) == 1
            and not any(r["bbox"][1] >= 570 and r != claim[0] for r in rows)
            and fingerprint(image, 538, 594, 745, 644)
            == "a67b0039090a8d70a3900371ebceac03d3c78ef9083d83774710ec243c498328"):
        return "claim"
    if (len(rows) == len(hint) == 1
            and fingerprint(image, 10, 20, 170, 340)
            == "27bcbbdedb646fd178b3ba1cecc4ddb5d16cc58994a93c3ed270ced931330479"
            and fingerprint(image, 1070, 430, 1240, 665)
            == "d6d36685e579e36e971b288f678b1ed7552b0068dbaa89d391100091704aeb43"
            and fingerprint(image, 445, 175, 815, 570)
            == "7747010707a0ec997bb0426d5f3f2b5633cb37df2a846665149ce5afc0b1425f"
            and fingerprint(image, 545, 585, 760, 665)
            == "d693e70a6d73a1cbf2f9efb478f965f900ab761fd4d0c079fdde2223ae7dab1f"):
        return "three"
    if (not rows
            and fingerprint(image, 10, 20, 170, 340)
            == "da14b0483290e20dc6c328e98b52f424b59761ff111e5439c7da76b07098e0f2"
            and fingerprint(image, 1070, 430, 1240, 665)
            == "d6d36685e579e36e971b288f678b1ed7552b0068dbaa89d391100091704aeb43"):
        rim = fingerprint(image, 464, 475, 807, 537)
        swords = fingerprint(image, 545, 585, 760, 665)
        if (rim == "c02a0af8f742f42456acaaee2f1579a2721e96bfd0fbbeaf0c1c84b79d676a9c"
                and swords == "1f6ca67afd99c4146c1ee0e1dfcfc6674b8530e6e4a15fc6bf9032210da52326"
                and fingerprint(image, 522, 160, 651, 535)
                == "257e32d7eaf35e4818227efb479dd8c334d2722ed0c341b43d518210203d9842"):
            return "two"
        if (rim == "5aebc4c06c2c45e1f24c51b49a49072474d222d77ce695947aac5403d887eca0"
                and swords == "564d14321cf15696b1f183b09d09505b00732f2547814e83c94a868b786f8b6b"
                and fingerprint(image, 545, 333, 681, 470)
                == "9632f777af001fca78fd6f72482002cc9d848fdba7885e84b9a491b9985b6600"):
            return "one"
    return None


def settlement(folder, action):
    run = action["run"]
    if not re.fullmatch("[a-f0-9]{32}", run):
        return False
    root = folder / run
    journal = root / "events.jsonl"
    if not journal.is_file() or journal.resolve() != journal or journal.stat().st_size > 16_000_000:
        return False
    ready = deployed = False
    proofs = set()
    for line in journal.read_bytes().splitlines():
        e = json.loads(line)
        if e.get("run") != run or e["kind"] == "input_unknown":
            return False
        if e["kind"] == "desktop_ready" and e.get("verified") is True:
            ready = True
        if e.get("battle_id") != action["id"]:
            if deployed:
                return False
            continue
        if ready and e["kind"] == "timeline_effect" and e["command"]["kind"] in ("deploy_troop", "deploy_hero"):
            deployed = True
        if not deployed:
            continue
        if e["kind"].startswith("input_") or e["kind"] == "tap":
            proofs.clear()
        if (e["kind"] != "observation" or e["scene"] != "unknown" or len(proofs) >= 2
                or not 0 <= time.time() - e["time"] < 7200):
            continue
        path = Path(e["frame"])
        if (path.is_file() and not path.is_symlink() and path.resolve().parent == root / "frames"
                and stage(path, e["observations"]) == "claim"):
            proofs.add(path)
    return len(proofs) == 2


def recover(device, frame, action):
    session = device.session
    session.pending._check_owner("battle")
    if (session.client_version != "19.32.21" or not action.get("sent") or not action.get("deployed")
            or action.get("kind") != "regular" or session.directory.name != action["run"]
            or action.get("bonus_step") or not settlement(device.folder, action)):
        raise Refused("卷轴奖励缺少原战斗或胜利结算证据")
    for _ in range(20):
        if device.stop.is_set():
            raise FlowError("已停止卷轴复核")
        if frame.scene == "village":
            return
        obs = frame.observations
        step = obs.get("victory_scroll")
        if frame.scene not in ("unknown", "popup") or obs.get("account_in_use"):
            raise FlowError("卷轴页已变化，重新核实")
        if frame.scene != "popup" or not step or obs.get("repeated_pixels"):
            frame = session.observe("scroll-animation")
            continue
        again = session.observe("scroll-check")
        now = again.observations
        if (again.scene != "popup" or now.get("victory_scroll") != step
                or not obs.get("frame_id") or not now.get("frame_id")
                or now["frame_id"] == obs["frame_id"] or again.screenshot_path == frame.screenshot_path
                or now.get("account_in_use") or now.get("repeated_pixels")
                or not 0 < now["observed_at_monotonic"] - obs["observed_at_monotonic"] <= 10):
            frame = again
            continue
        previous = action.get("scroll_step")
        if (previous, step) not in ((None, "claim"), (None, "three"), ("claim", "three"),
                                    ("three", "two"), ("two", "one"), ("one", "continue")):
            raise Refused("卷轴未前进，禁止重复点击")
        check_maa()
        session.check_device()
        session.pending._check_owner("battle")
        session._validate_snapshot(again)
        if stage(again.screenshot_path, now) != step or time.monotonic() - now["observed_at_monotonic"] > 6:
            raise FlowError("卷轴复核已过期")
        with device.store.change(device.task) as state:
            if (state["status"] != "running" or state["action"] != action or device.stop.is_set()
                    or session.last_snapshot is not again):
                raise FlowError("卷轴复核期间任务已改变")
            state["action"]["scroll_step"] = step
            state["action"]["scroll_frames"] = [obs["frame_id"], now["frame_id"]]
            action = state["action"].copy()
        point = {"claim": (612, 620), "continue": (664, 627)}.get(step, (640, 338))
        session.tap(again, point, reason="victory-scroll-" + step)
        device.log("战后免费卷轴", step=step, token=action["id"])
        device.stop.wait(2)
        if step == "continue":
            return
        frame = session.observe("scroll-result")
    raise FlowError("等待确认卷轴下一步")
