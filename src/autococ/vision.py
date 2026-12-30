"""Screenshot observations in one baseline coordinate system."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import partial
import hashlib
import math
from pathlib import Path
import re
import time

from .config import OCRConfig
from .history_resources import current_history
from .images import read_frame, read_template
from .errors import LocatorError, OCRError, SceneError
from .locator import find_color_feature, find_template, scale_box
from .ocr import OCRProvider, OCRText, create_ocr_provider, filter_ocr_results
from .scene import SCENE_ACCOUNT_IN_USE, SCENE_BATTLE, SCENE_BATTLE_REWARD, SCENE_CLAN_CHAT, SCENE_DISCONNECTED, SCENE_ENEMY_VILLAGE, SCENE_MAINTENANCE, SCENE_POPUP, SCENE_REQUEST, SCENE_SEARCH, SCENE_SETTLEMENT, SCENE_STARTING, SCENE_TRAINING, SCENE_UNKNOWN, SCENE_VILLAGE, SceneSnapshot, account_in_use_dialog_evidence, classify_scene_text, surrender_dialog_evidence
from .model_vision import ModelUnavailable, SceneModel, BuildingModel
from .home_evidence import CURRENT_ICON_FILES, RESOURCE_NAMES, RESOURCE_ROIS, ocr_sha256


BUTTON_LABELS: dict[str, tuple[str, ...]] = {
    "attack": ("进攻", "attack"),
    "find_match": ("搜索对手", "寻找对手", "find a match"),
    "next": ("下一个", "下个对手", "next"),
    "return_home": ("返回村庄", "回到村庄", "回营", "return home"),
    "end_battle": ("结束战斗", "投降", "放弃", "end battle", "surrender"),
    "confirm": ("确定", "确认", "是", "okay", "confirm", "yes"),
    "cancel": ("取消", "否", "cancel", "no"),
    "donate": ("捐赠", "增援", "donate"),
    "request": ("请求增援", "请求援军", "请求部队", "请求", "request"),
    "send": ("发送", "send"),
    "collect": ("收集", "领取", "collect"),
    "shop": ("商店", "shop"),
    "army": ("军队", "army"),
    "edit_army": ("编辑军队", "编辑", "edit army"),
    "retry": ("重试", "retry", "重新载入游戏"),
}


def _match_templates(pool, image, paths, roi, scales=(1.0,), *, mask_kind=None):
    """Finish independent OpenCV scans in template order before interpreting any hit."""
    from .hero_state import _match

    scan = partial(_match, image, roi=roi, scales=scales, mask_kind=mask_kind)
    return list(pool.map(scan, paths))


def normalize_label(text: str) -> str:
    return re.sub(r"[\s!！.。:：,，?？]", "", text.lower())


def parse_resource_number(text: str) -> int | None:
    """Accept digit groups only; timers, fractions and mixed text are not amounts."""
    normalized = text.strip().replace("，", ",")
    if not re.fullmatch(r"[0-9]+(?:[ ,.-][0-9]+)*", normalized):
        return None
    return int(re.sub(r"\D", "", normalized))


def _segmented_hud_number(
    candidates: list[tuple[float, int, OCRText]],
    line_roi: tuple[int, int, int, int],
    min_confidence: float,
) -> tuple[str, tuple[int, int, int, int]] | None:
    """Locate two complete, aligned OCR fragments for an independent line read."""
    if len(candidates) != 2:
        return None
    if any(item.bbox is None for _, _, item in candidates):
        return None
    first, second = sorted((item for _, _, item in candidates), key=lambda item: item.bbox[0])
    if first.bbox is None or second.bbox is None:
        return None
    if any(item.confidence < min_confidence or re.fullmatch(r"[0-9]+", item.text) is None
           for item in (first, second)):
        return None
    left, top, right, bottom = first.bbox
    next_left, next_top, next_right, next_bottom = second.bbox
    hud_left = min(line_roi[0], 998)  # The fixed gem crop may clip a split leading digit.
    if not (hud_left <= left < right <= line_roi[2]
            and hud_left <= next_left < next_right <= line_roi[2]
            and line_roi[1] <= top < bottom <= line_roi[3]
            and line_roi[1] <= next_top < next_bottom <= line_roi[3]):
        return None
    height = min(bottom - top, next_bottom - next_top)
    if (min(bottom, next_bottom) - max(top, next_top) < .6 * height
            or abs((top + bottom) - (next_top + next_bottom)) > 12):
        return None
    gap = next_left - right
    if gap > 12 or -gap > .35 * min(right - left, next_right - next_left):
        return None
    # These are OCR box paddings, not inferred missing digits. The result must
    # be read independently and agree exactly with both fragments below.
    tight_roi = (max(hud_left, left - 4), max(line_roi[1], min(top, next_top) - 3),
                 min(line_roi[2], next_right + 4), min(line_roi[3], max(bottom, next_bottom) + 3))
    return first.text + second.text, tight_roi


def parse_capacity(text: str) -> tuple[int, int] | None:
    match = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", text)
    if match is None:
        return None
    used, capacity = map(int, match.groups())
    return (used, capacity) if used <= capacity else None


def parse_countdown(text: str) -> int | None:
    value = re.sub(r"\s+", "", text)
    match = re.fullmatch(r"(?:(\d+)分(?:钟)?)?(\d+)秒", value)
    if match:
        minutes, seconds = match.groups()
        return int(minutes or 0) * 60 + int(seconds) if int(seconds) < 60 else None
    match = re.fullmatch(r"(\d+):(\d{2})", value)
    if match and int(match.group(2)) < 60:
        return int(match.group(1)) * 60 + int(match.group(2))
    return None


def recognize_village_type(screenshot_path: str | Path, *, client_version: str | None = None) -> dict[str, object]:
    """Require a positive Home/Builder Base attack-icon match on this frame."""
    import cv2

    path = Path(screenshot_path)
    source = read_frame(path, cv2.IMREAD_COLOR)
    result: dict[str, object] = {"type": "unknown", "frame": str(path), "scores": {}}
    if source is None:
        return result
    image = cv2.resize(source, (1280, 720), interpolation=cv2.INTER_AREA)
    region = image[570:700, 25:145]
    root = Path(__file__).resolve().parents[2] / "assets" / "catalogs"
    scores = {}
    matched_templates = {}
    for village_type, filename, method in (
        ("home", "village_home_attack.png", cv2.TM_CCOEFF_NORMED),
        ("home", "village_home_attack_stars.png", cv2.TM_CCOEFF_NORMED),
        ("home", "village_home_battle_18_647_2.png", cv2.TM_SQDIFF_NORMED),
        ("home", "village_home_battle_checklist_18_647_2.png", cv2.TM_SQDIFF_NORMED),
        ("home", "village_home_battle_18_647_5.png", cv2.TM_SQDIFF_NORMED),
        ("builder_base", "village_builder_attack.png", cv2.TM_CCOEFF_NORMED),
    ):
        if (filename.endswith(("_18_647_2.png", "_18_647_5.png"))
                and filename not in CURRENT_ICON_FILES.get(client_version, ())):
            continue
        template = read_template(root / filename)
        if template is None or template.shape[0] > region.shape[0] or template.shape[1] > region.shape[1]:
            continue
        minimum, maximum, minimum_point, maximum_point = cv2.minMaxLoc(cv2.matchTemplate(region, template, method))
        score = 1.0 - minimum if method == cv2.TM_SQDIFF_NORMED else maximum
        point = minimum_point if method == cv2.TM_SQDIFF_NORMED else maximum_point
        if method == cv2.TM_SQDIFF_NORMED and score < .92:
            continue
        if math.isfinite(score) and score > scores.get(village_type, -1):
            scores[village_type] = round(score, 5)
            matched_templates[village_type] = (filename, point, template.shape[:2])
    result["scores"] = scores
    if scores:
        selected = max(scores, key=scores.get)
        runner_up = max((score for name, score in scores.items() if name != selected), default=-1)
        if scores[selected] >= .92 and scores[selected] - runner_up >= .1:
            result["type"] = selected
            filename, (left, top), (height, width) = matched_templates[selected]
            result["template"] = str(root / filename)
            result["bbox"] = [left + 25, top + 570, left + 25 + width, top + 570 + height]
            result["point"] = [left + 25 + width // 2, top + 570 + height // 2]
    return result


def _current_home_full_ocr_resources(
    texts: list[OCRText], path: Path, source_resolution: tuple[int, int],
    line_reader,
) -> dict[str, dict] | None:
    """Require four complete HUD numbers; independently verify one weak row."""
    anchors: dict[str, dict] = {}
    supplemented = 0
    for name in RESOURCE_NAMES:
        roi = RESOURCE_ROIS[name]
        row_items = []
        for item in texts:
            if (item.bbox is None or type(item.confidence) not in (int, float)
                    or not .9 <= item.confidence <= 1
                    or not (roi[0] <= item.bbox[0] < item.bbox[2] <= roi[2]
                            and roi[1] <= item.bbox[1] < item.bbox[3] <= roi[3])):
                continue
            row_items.append(item)
        if len(row_items) != 1:
            return None
        item = row_items[0]
        value = parse_resource_number(item.text)
        if value is None:
            return None
        anchors[name] = {"ocr": asdict(item), "value": value}
        if item.confidence >= .95:
            continue
        supplemented += 1
        if supplemented != 1 or not callable(line_reader):
            return None
        native_roi = scale_box(roi, from_resolution=(1280, 720), to_resolution=source_resolution)
        # RapidOCR's line bbox is the requested crop, not glyph localization.
        # The independent tight full-image OCR bbox above provides geometry.
        line_items = line_reader(path, native_roi)
        if not isinstance(line_items, list) or len(line_items) != 1:
            return None
        line = line_items[0]
        if (not isinstance(line, OCRText) or type(line.confidence) not in (int, float)
                or not .95 <= line.confidence <= 1
                or parse_resource_number(line.text) != value
                or line.bbox != native_roi):
            return None
        anchors[name]["line_verification"] = {
            "roi_baseline": list(roi), "roi_native": list(native_roi),
            "ocr": asdict(line),
        }
    return anchors


def detect_collectibles(
    screenshot_path: str | Path,
    *,
    baseline_resolution: tuple[int, int] = (1280, 720),
    template_dir: str | Path | None = None,
    threshold: float = 0.88,
) -> list[dict[str, object]]:
    """Match resource bubbles, excluding HUD and building action controls.

    Templates were extracted from the observed village at a 1280x720 baseline.
    Resolution scaling is independent of the small scale search for bubble size.
    Call this only for a confirmed village scene.
    """
    import cv2
    import numpy as np

    path = Path(screenshot_path)
    source = read_frame(path, cv2.IMREAD_COLOR)
    if source is None:
        raise SceneError(f"Unable to decode screenshot: {path}")
    image = cv2.resize(source, baseline_resolution, interpolation=cv2.INTER_AREA)
    width, height = baseline_resolution
    template_root = Path(template_dir) if template_dir is not None else Path(__file__).resolve().parents[2] / "assets" / "templates"
    # Screen-edge HUD buttons and the bottom building menu cannot be resource bubbles.
    x0, y0, x1, y1 = round(width * 0.09), round(height * 0.1), round(width * 0.94), round(height * 0.69)
    region = image[y0:y1, x0:x1]
    candidates: list[dict[str, object]] = []
    for resource in ("gold", "elixir", "dark_elixir"):
        template_path = template_root / f"collect_{resource}.png"
        if not template_path.is_file():
            raise SceneError(f"Missing collection template: {template_path}")
        original = read_template(template_path)
        if original is None:
            raise SceneError(f"Unable to decode collection template: {template_path}")
        for size in (0.8, 0.82, 0.9, 1.0, 1.1, 1.2):
            target = (
                max(2, round(original.shape[1] * width / 1280 * size)),
                max(2, round(original.shape[0] * height / 720 * size)),
            )
            template = cv2.resize(original, target, interpolation=cv2.INTER_LINEAR)
            if template.shape[0] > region.shape[0] or template.shape[1] > region.shape[1]:
                continue
            result = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
            maxima = cv2.dilate(result, np.ones((5, 5), dtype=np.uint8))
            rows, columns = np.where((result >= threshold) & (result == maxima))
            for top, left in zip(rows.tolist(), columns.tolist(), strict=True):
                box = [left + x0, top + y0, left + x0 + target[0], top + y0 + target[1]]
                # The resource balance HUD occupies this corner; matches touching it are unsafe.
                if box[2] >= width * 0.78 and box[1] <= height * 0.38:
                    continue
                candidates.append({
                    "resource": resource, "bbox": box,
                    "point": [(box[0] + box[2]) // 2, (box[1] + box[3]) // 2],
                    "confidence": round(float(result[top, left]), 5),
                    "template": str(template_path), "scale": size,
                })
    kept: list[dict[str, object]] = []
    for candidate in sorted(candidates, key=lambda item: float(item["confidence"]), reverse=True):
        a = candidate["bbox"]
        overlaps = False
        for previous in kept:
            b = previous["bbox"]
            intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
            area = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
            if intersection / area > 0.3:
                overlaps = True
                break
        if not overlaps:
            kept.append(candidate)
    return sorted(kept, key=lambda item: (item["point"][1], item["point"][0]))


def _colliding_card_groups(boxes: list[tuple[int, int, int, int]]) -> list[list[tuple[int, int, int, int]]]:
    """Return horizontal-overlap components, independent of contour order."""
    remaining = list(boxes)
    groups = []
    while remaining:
        group = [remaining.pop(0)]
        expanded = True
        while expanded:
            expanded = False
            for candidate in list(remaining):
                if any(min(candidate[2], member[2]) > max(candidate[0], member[0])
                       for member in group):
                    group.append(candidate)
                    remaining.remove(candidate)
                    expanded = True
        if len(group) > 1:
            groups.append(group)
    return groups


class ScreenshotRecognizer:
    def __init__(
        self,
        ocr_config: OCRConfig | None = None,
        baseline_resolution: tuple[int, int] = (1280, 720),
        *,
        provider: OCRProvider | None = None,
        scene_model: SceneModel | None = None,
        building_model: BuildingModel | None = None,
    ) -> None:
        self.ocr_config = ocr_config or OCRConfig()
        self.baseline_resolution = baseline_resolution
        self.provider = provider or create_ocr_provider(self.ocr_config)
        self.scene_model = scene_model
        self.building_model = building_model
        self.client_version = "unknown"
        self.recognize_announcements = False
        from .battle_vision import BattleObserver

        self.battle_observer = BattleObserver(self)
        self._tracked_buildings: list[dict] = []

    def recognize_battle(self, screenshot_path: str | Path, *, purpose: str,
                         slot: dict | None = None, previous: SceneSnapshot | None = None) -> SceneSnapshot:
        if purpose not in {"troop_count", "mixed_selection_wait", "line_boundary_wait",
                           "hero", "settlement", "battle_hud"}:
            raise ValueError(f"Unknown battle observation purpose: {purpose}")
        if purpose in {"troop_count", "mixed_selection_wait"} and slot is None:
            raise ValueError("Troop observation requires a known card")
        return self.battle_observer.observe(Path(screenshot_path), purpose=purpose, slot=slot, previous=previous)

    def recognize(self, screenshot_path: str | Path, *, battle_details: bool = True,
                  captured_at: float | None = None) -> SceneSnapshot:
        started = time.monotonic()
        path = Path(screenshot_path)
        resolution = self._resolution(path)
        decoded = time.monotonic()
        results = filter_ocr_results(self.provider.recognize(path), self.ocr_config.confidence_threshold)
        ocr_finished = time.monotonic()
        texts = [self._baseline_result(result, resolution) for result in results]
        scene, confidence, reasons = classify_scene_text("\n".join(result.text for result in texts))
        account_in_use = account_in_use_dialog_evidence([asdict(item) for item in texts])
        account_claim_visible = any(
            normalize_label(item.text) == normalize_label("另一个设备正在连接这个村庄。")
            and math.isfinite(item.confidence) and item.confidence >= .95
            and self._in_observed_roi(item, (310, 325, 680, 385)) for item in texts)
        if account_in_use is not None:
            scene, confidence, reasons = SCENE_ACCOUNT_IN_USE, .95, ["account_in_use_dialog_anchored"]
        elif account_claim_visible:
            # A partial account-ownership dialog must not inherit an ordinary
            # disconnect's retry button or the village HUD behind the modal.
            scene, confidence, reasons = SCENE_UNKNOWN, 0.0, ["account_in_use_dialog_incomplete"]
        event_panel = None
        # The event page remains visible behind an idle-disconnection modal.
        check_event_background = self.client_version == "19.32.21" and scene in {SCENE_UNKNOWN, SCENE_VILLAGE}
        if ((self.client_version == "18.647.2" or check_event_background) and account_in_use is None
                and not account_claim_visible and scene != SCENE_DISCONNECTED):
            anchors = {}
            for name, label, roi in (("title", "活动", (590, 25, 690, 90)),
                                     ("close", "X", (1010, 15, 1100, 100)),
                                     ("section", "今日活动", (195, 85, 310, 145))):
                # The stylized red close glyph can score below the two crisp
                # text headings (.922 on a held-out panel). It is still bound
                # to its small top-right ROI and both headings remain required.
                minimum = .9 if name == "close" else .95
                matches = [item for item in texts if normalize_label(item.text) == normalize_label(label)
                           and math.isfinite(item.confidence) and minimum <= item.confidence <= 1
                           and self._in_observed_roi(item, roi)]
                if len(matches) == 1:
                    anchors[name] = asdict(matches[0])
            if check_event_background and "title" in anchors and len(anchors) >= 2:
                # Passive veto only. The games navigator independently verifies
                # the list. Do not expose the legacy panel's close action.
                event_panel = anchors
                scene, confidence, reasons = SCENE_UNKNOWN, 0.0, ["event_panel_over_home"]
            elif len(anchors) == 3:
                event_panel = anchors
                scene, confidence, reasons = SCENE_POPUP, .95, ["current_event_panel_title_close_and_section"]
        hero_detail = self._hero_detail_close(path, texts) if scene in {
            SCENE_UNKNOWN, SCENE_TRAINING, SCENE_POPUP} else None
        unit_detail = self._unit_detail_close(path, texts) if hero_detail is None and scene in {
            SCENE_UNKNOWN, SCENE_TRAINING, SCENE_POPUP} else None
        spell_detail = None
        if hero_detail is None and unit_detail is None and scene in {
                SCENE_UNKNOWN, SCENE_TRAINING, SCENE_POPUP}:
            spell_detail = (self._lightning_detail_close(path, texts)
                            or self._totem_detail_close(path, texts))
        if hero_detail is not None:
            scene, confidence, reasons = SCENE_POPUP, .95, ["hero_detail_title_stats_and_close"]
        elif unit_detail is not None:
            scene, confidence, reasons = SCENE_POPUP, .95, ["unit_detail_title_stats_and_close"]
        elif spell_detail is not None:
            scene, confidence, reasons = SCENE_POPUP, .95, [
                "lightning_detail_title_stats_and_close" if spell_detail["unit_id"] == "lightning_spell"
                else "totem_detail_title_stats_and_close"]
        event_reward_track = None
        if (self.client_version == "18.647.2" and not account_claim_visible
                and account_in_use is None and hero_detail is None and unit_detail is None
                and spell_detail is None and scene in {SCENE_UNKNOWN, SCENE_POPUP}):
            from .event_rewards import observe_reward_track
            event_reward_track = observe_reward_track(
                path, [asdict(item) for item in texts], client_version=self.client_version,
                baseline_resolution=self.baseline_resolution)
            if event_reward_track is not None:
                scene, confidence, reasons = SCENE_POPUP, .95, ["current_event_reward_track_verified"]
        ore_inventory = None
        ore_page = (self.client_version == "18.647.2" or self.client_version == "19.32.21"
                    and getattr(self, "read_current_ores", False) is True)
        if (ore_page and not account_claim_visible
                and account_in_use is None and hero_detail is None and unit_detail is None
                and spell_detail is None and event_panel is None and event_reward_track is None
                and scene in {SCENE_UNKNOWN, SCENE_POPUP}
                and any(normalize_label(item.text) == "英雄装备" for item in texts)):
            from .ore_inventory import observe_ore_inventory
            ore_inventory = observe_ore_inventory(
                path, [asdict(item) for item in texts], client_version=self.client_version,
                baseline_resolution=self.baseline_resolution,
                line_reader=lambda frame, roi: [asdict(item) for item in
                                                self.recognize_region(frame, roi, single_line=True)])
            if ore_inventory is not None:
                scene, confidence, reasons = SCENE_POPUP, .95, ["current_ore_inventory_verified"]
        battle_reward_claim = None
        battle_reward = None
        if ((self.client_version == "18.647.2" or self.client_version == "19.32.21"
             and getattr(self, "live_timeline", False) is True) and not account_claim_visible
                and account_in_use is None and scene == SCENE_UNKNOWN):
            from .battle_rewards import observe_battle_reward_claim, observe_battle_chest
            current_ocr = [asdict(item) for item in texts]
            if any(normalize_label(item.text) == "领取奖励" for item in texts):
                battle_reward_claim = observe_battle_reward_claim(
                    path, current_ocr, client_version=self.client_version,
                    baseline_resolution=self.baseline_resolution)
                if battle_reward_claim is not None:
                    scene, confidence, reasons = SCENE_SETTLEMENT, .95, ["current_battle_chest_claim_settlement"]
            elif any(normalize_label(item.text) in {"普通", "稀有", "英雄药水", "跳过开箱动画"}
                     for item in texts):
                battle_reward = observe_battle_chest(
                    path, current_ocr, client_version=self.client_version,
                    baseline_resolution=self.baseline_resolution)
                if battle_reward is not None:
                    scene, confidence, reasons = SCENE_BATTLE_REWARD, .95, ["current_battle_chest_page"]
        if (self.client_version == "19.32.21" and scene in {SCENE_UNKNOWN, SCENE_POPUP}
                and not account_claim_visible and account_in_use is None):
            from .star_bonus import observe_star_bonus
            battle_reward = observe_star_bonus(path, [asdict(item) for item in texts],
                                               self.client_version, self.baseline_resolution)
            if battle_reward:
                scene, confidence, reasons = SCENE_BATTLE_REWARD, .96, ["star_bonus"]
        village_type_evidence = None
        home_hud_proof = None
        current_home_resources = None
        if scene == SCENE_UNKNOWN and event_panel is None and not account_claim_visible and account_in_use is None:
            shop = [item for item in texts if normalize_label(item.text) == "商店"
                    and self._in_observed_roi(item, (1160, 340, 1255, 420))]
            builder_seen = any(normalize_label(item.text) == "建造"
                               and self._in_observed_roi(item, (1150, 645, 1250, 715))
                               for item in texts)
            builder = [item for item in texts if normalize_label(item.text) == "建造"
                       and math.isfinite(item.confidence) and .95 <= item.confidence <= 1
                       and self._in_observed_roi(item, (1150, 645, 1250, 715))]
            if builder_seen:
                village_type_evidence = recognize_village_type(path, client_version=self.client_version)
                if village_type_evidence["type"] == "home" and shop:
                    scene, confidence, reasons = SCENE_VILLAGE, .9, ["home_battle_icon", "shop_and_build_hud"]
                elif (village_type_evidence["type"] == "home" and not shop and len(builder) == 1
                      and Path(str(village_type_evidence.get("template", ""))).name in
                      CURRENT_ICON_FILES.get(self.client_version, ())):
                    with path.open("rb") as source:
                        frame_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
                    anchors = _current_home_full_ocr_resources(
                        texts, path, resolution, getattr(self.provider, "recognize_line", None))
                    hud_recheck = None
                    if (anchors is None and self.client_version == "19.32.21"
                            and resolution == (2560, 1440)):
                        hud_recheck = self._recheck_home_hud(path, texts, resolution)
                        if hud_recheck:
                            anchors, extra, regions = hud_recheck
                    if anchors is not None:
                        resources, evidence = self._village_resources(
                            path, texts, resolution, new_home_hud=True)
                        if (all(resources.get(name) == anchors[name]["value"] and name in evidence
                                for name in RESOURCE_NAMES) and
                                hashlib.sha256(path.read_bytes()).hexdigest() == frame_sha256):
                            if hud_recheck:
                                texts = [*texts, *extra]
                            template = Path(str(village_type_evidence["template"]))
                            with template.open("rb") as source:
                                template_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
                            home_hud_proof = {
                                "method": "current_icon_builder_four_full_ocr",
                                "client_version": self.client_version,
                                "frame": str(path), "frame_sha256": frame_sha256,
                                "source_resolution": list(resolution),
                                "baseline_resolution": list(self.baseline_resolution),
                                "attack_icon": village_type_evidence,
                                "attack_template_sha256": template_sha256,
                                "ocr_sha256": ocr_sha256([asdict(item) for item in texts]),
                                "builder": asdict(builder[0]), "resources": anchors,
                            }
                            if hud_recheck:
                                home_hud_proof["hud_roi_recheck"] = regions
                            current_home_resources = (resources, evidence)
                            scene, confidence, reasons = SCENE_VILLAGE, .9, [
                                "home_battle_icon", "builder_hud", "four_full_resource_rows"]
        model_scene_evidence: dict[str, object] | None = None
        if (self.scene_model is not None and not (check_event_background and event_panel)
                and not account_claim_visible and battle_reward_claim is None and battle_reward is None):
            if captured_at is None:
                model_scene_evidence = {"status": "unavailable", "reason": "capture_time_missing"}
            else:
                image = read_frame(path, 1)
                if image is None:
                    model_scene_evidence = {"status": "unavailable", "reason": "frame_decode_failed"}
                else:
                    try:
                        prediction = self.scene_model.classify(image, captured_at=captured_at)
                        model_scene_evidence = {"status": "unknown" if prediction.unknown else "recognized",
                            "scene": prediction.scene, "confidence": prediction.confidence,
                            "reason": prediction.reason, "model_sha256": prediction.model_sha256,
                            "frame_captured_at": prediction.frame_captured_at}
                        if scene == SCENE_UNKNOWN and not prediction.unknown:
                            scene, confidence, reasons = prediction.scene, prediction.confidence, ["scene_model"]
                        elif scene != SCENE_UNKNOWN and not prediction.unknown and scene != prediction.scene:
                            # Two positive but conflicting classifiers cannot authorize an action.
                            scene, confidence, reasons = SCENE_UNKNOWN, 0.0, ["scene_model_ocr_conflict"]
                    except ModelUnavailable as exc:
                        model_scene_evidence = {"status": "unavailable", "reason": str(exc)}
        surrender_dialog = None
        if scene in {SCENE_BATTLE, SCENE_ENEMY_VILLAGE, SCENE_POPUP, SCENE_UNKNOWN}:
            surrender_dialog = surrender_dialog_evidence([asdict(item) for item in texts])
            if surrender_dialog is not None:
                # The pale dialog is not cloud cover and its background HUD is
                # not an active battle surface while confirmation is pending.
                scene, confidence, reasons = SCENE_POPUP, .95, ["surrender_dialog_geometry_verified"]
        startup_logo = self._startup_logo(path) if scene == SCENE_UNKNOWN and not account_claim_visible else None
        if startup_logo is not None:
            scene, confidence, reasons = SCENE_STARTING, 0.65, ["supercell_startup_logo"]
        # The active challenge also says "放弃". Its pale detail card is not
        # an enemy map. Only a complete board and detail match may veto the
        # battle classifier. This does not authorize any interaction.
        if (self.client_version == "19.32.21" and scene in {SCENE_ENEMY_VILLAGE, SCENE_BATTLE}
                and any(normalize_label(t.text) == "部落竞赛" for t in texts)):
            from .clan_games_scene import observed_detail
            candidate = SceneSnapshot(SCENE_UNKNOWN, 0, path, {
                "source_resolution": list(resolution), "baseline_resolution": list(self.baseline_resolution),
                "ocr": [asdict(t) for t in texts]})
            if observed_detail(candidate):
                scene, confidence, reasons = SCENE_UNKNOWN, 0.0, ["active_games_detail_over_home"]
        cloud_cover = None
        if scene in {SCENE_ENEMY_VILLAGE, SCENE_BATTLE}:
            from .terrain import measure_cloud_cover

            cloud_cover = measure_cloud_cover(path)
            if cloud_cover["obscured"]:
                # HUD text can be legible before the cloud transition has cleared.
                scene, confidence, reasons = SCENE_UNKNOWN, 0.0, ["cloud_transition_obscures_interaction"]
        request_dialog = None
        current_chat = (
            self.client_version == "19.32.21" and scene in {SCENE_UNKNOWN, SCENE_CLAN_CHAT}
            and not account_claim_visible and account_in_use is None
            and all(any(item.text.rstrip("：:") == label and item.confidence >= .95
                        and self._in_observed_roi(item, roi) for item in texts)
                    for label, roi in (("在线", (280, 10, 345, 48)), ("部落消息", (12, 650, 125, 710)))))
        if current_chat:
            scene, confidence, reasons = SCENE_CLAN_CHAT, .9, ["online_and_clan_message_field"]
        elif scene == SCENE_CLAN_CHAT:
            # The chat text appears before the sliding panel reaches its final
            # position; its fixed navigation regions are not usable yet.
            panel_open = any(normalize_label(item.text) in {"友谊战", "friendlychallenge", "friendlybattle"}
                             and self._in_observed_roi(item, (302, 660, 322, 712)) for item in texts)
            if not panel_open:
                scene, confidence, reasons = SCENE_UNKNOWN, 0.0, ["clan_chat_panel_position_unverified"]
        if scene == SCENE_REQUEST:
            title_seen = any(normalize_label(item.text) in {"请求增援", "请求援军", "请求部队", "requestreinforcements"}
                             and self._in_observed_roi(item, (500, 45, 790, 120)) for item in texts)
            controls = {name for item in texts if item.bbox is not None for name in ("cancel", "send")
                        if normalize_label(item.text) in {normalize_label(label) for label in BUTTON_LABELS[name]}
                        and self._request_dialog_button(name, item.bbox)}
            if not title_seen or controls != {"cancel", "send"}:
                scene, confidence, reasons = SCENE_UNKNOWN, 0.0, ["request_dialog_geometry_unverified"]
            else:
                request_dialog = self._request_dialog_appearance(path)
                if not request_dialog["ready"]:
                    scene, confidence, reasons = SCENE_UNKNOWN, 0.0, ["request_dialog_opacity_unverified"]
        regular_search = scene == SCENE_SEARCH and any(
            normalize_label(item.text) == "常规战" and self._in_observed_roi(item, (100, 420, 350, 490))
            for item in texts
        )
        buttons = []
        for result in texts:
            if hero_detail is not None or unit_detail is not None or spell_detail is not None or event_panel is not None:
                # Background My Army controls and upgrade text are inert under the dialog.
                continue
            if result.bbox is None:
                continue
            normalized = normalize_label(result.text)
            for name, labels in BUTTON_LABELS.items():
                if surrender_dialog is not None and (
                    name not in {"confirm", "cancel"} or
                    list(result.bbox) != list(surrender_dialog[name]["bbox"])
                ):
                    continue
                if scene in {SCENE_UNKNOWN, SCENE_MAINTENANCE, SCENE_ACCOUNT_IN_USE}:
                    continue
                if scene == SCENE_DISCONNECTED and not (
                    name == "retry" and self._in_observed_roi(result, (305, 380, 975, 460))
                ):
                    continue
                if scene == SCENE_SETTLEMENT and not (
                    name == "return_home" and self._in_observed_roi(result, (520, 570, 760, 675))
                ):
                    continue
                if scene == SCENE_VILLAGE and name not in {"attack", "shop"}:
                    continue
                if scene == SCENE_REQUEST and not self._request_dialog_button(name, result.bbox):
                    continue
                if scene == SCENE_CLAN_CHAT and (
                    name != "donate" or result.bbox[2] > self.baseline_resolution[0] * 0.38
                ):
                    continue
                if scene == SCENE_SEARCH and (
                    not regular_search or not (
                        (name == "find_match" and self._in_observed_roi(result, (100, 490, 350, 570)))
                        or (name == "edit_army" and self._in_observed_roi(result, (100, 650, 250, 710)))
                    )
                ):
                    continue
                if scene in {SCENE_ENEMY_VILLAGE, SCENE_BATTLE} and not (
                    (name == "next" and scene == SCENE_ENEMY_VILLAGE and self._in_observed_roi(result, (1040, 450, 1275, 570)))
                    or (name == "end_battle" and self._in_observed_roi(result, (0, 480, 180, 590)))
                ):
                    continue
                if any(normalized == normalize_label(label) for label in labels):
                    left, top, right, bottom = result.bbox
                    buttons.append({
                        "name": "find_match_regular" if scene == SCENE_SEARCH and name == "find_match" else name,
                        "text": result.text, "confidence": result.confidence,
                        "bbox": list(result.bbox), "point": [(left + right) // 2, (top + bottom) // 2],
                    })
        if scene == SCENE_CLAN_CHAT:
            for name in ("request_open", "chat_latest"):
                navigation = self._chat_navigation(name, path, resolution)
                if navigation is not None:
                    buttons.append(navigation)
        if hero_detail is not None and scene == SCENE_POPUP:
            buttons.append(hero_detail["button"])
        if unit_detail is not None and scene == SCENE_POPUP:
            buttons.append(unit_detail["button"])
        if spell_detail is not None and scene == SCENE_POPUP:
            buttons.append(spell_detail["button"])
        if event_reward_track is not None and scene == SCENE_POPUP:
            # Claiming is only available through the explicitly enabled reward
            # executor. General popup navigation can only close this surface.
            buttons = [event_reward_track["button"]]
        if ore_inventory is not None and scene == SCENE_POPUP:
            # This read-only inventory page exposes no equip or upgrade action.
            buttons = [ore_inventory["button"]]
        if battle_reward_claim is not None and scene == SCENE_SETTLEMENT:
            buttons = [battle_reward_claim["button"]]
        if battle_reward is not None and scene == SCENE_BATTLE_REWARD:
            buttons = [battle_reward["button"]]
        if (scene == SCENE_VILLAGE and village_type_evidence is not None
                and village_type_evidence.get("type") == "home"
                and not any(button["name"] == "attack" for button in buttons)):
            buttons.append({
                "name": "attack", "text": "战斗（图标）",
                "confidence": village_type_evidence["scores"]["home"],
                "bbox": village_type_evidence["bbox"],
                "point": village_type_evidence["point"],
            })
        observations: dict[str, object] = {
            "ocr": [asdict(result) for result in texts],
            "buttons": buttons,
            "source_resolution": list(resolution),
            "baseline_resolution": list(self.baseline_resolution),
            "matched_reasons": reasons,
            "recognition_seconds": round(time.monotonic() - started, 3),
            "resource_source": None,
            "resources": {"gold": None, "elixir": None, "dark_elixir": None, "gems": None},
            "resource_capacities": {"gold": None, "elixir": None, "dark_elixir": None},
            "village_type": "unknown",
            "village_type_evidence": None,
            "home_hud_proof": home_hud_proof,
            "event_panel": event_panel,
            "event_reward_track": event_reward_track,
            "ore_inventory": ore_inventory,
            "battle_reward_claim": battle_reward_claim,
            "battle_reward": battle_reward,
            "account_in_use": account_in_use,
            "resource_evidence": {},
            "collectibles": [],
            "army": None,
            "army_editor": None,
            "mode": "regular" if regular_search else None,
            "search_cost_gold": None,
            "search_cost_evidence": None,
            "battle": None,
            "buildings": [],
            "settlement": None,
            "request_dialog": request_dialog,
            "surrender_dialog": surrender_dialog,
            "cloud_cover": cloud_cover,
            "startup_logo": startup_logo,
            "hero_detail": hero_detail,
            "unit_detail": unit_detail,
            "spell_detail": spell_detail,
            "scene_model": model_scene_evidence,
        }
        if scene == SCENE_VILLAGE:
            village_type = village_type_evidence or recognize_village_type(path, client_version=self.client_version)
            observations["village_type"] = village_type["type"]
            observations["village_type_evidence"] = village_type
            new_home_hud = (Path(str(village_type.get("template", ""))).name in
                            CURRENT_ICON_FILES.get(self.client_version, ()))
            resources, evidence = (current_home_resources if current_home_resources is not None else
                                   self._village_resources(path, texts, resolution, new_home_hud=new_home_hud))
            observations["resources"] = resources
            observations["resource_evidence"] = evidence
            observations["resource_source"] = "village_inventory"
            observations["resource_capacities"] = self._village_resource_capacities(
                texts, new_home_hud=new_home_hud)
            # Archived battle checks use the village HUD, account and balances.
            # They neither inspect nor authorize resource collector actions.
            if current_history.get() is None:
                observations["collectibles"] = detect_collectibles(path, baseline_resolution=self.baseline_resolution)
        elif scene == SCENE_TRAINING:
            observations["army"] = self._army_capacities(path, texts, resolution)
            from .army_manifest import recognize_army_manifest

            observations["army"]["manifest"] = recognize_army_manifest(
                path, self.provider, texts, baseline_resolution=self.baseline_resolution,
                client_version=self.client_version, capacities=observations["army"])
        elif scene == SCENE_SETTLEMENT:
            settlement = self._settlement_observation(path, texts, resolution)
            observations["settlement"] = settlement
            observations["resources"] = {**settlement["loot"], "gems": None}
            observations["resource_evidence"] = settlement["evidence"]["loot"]
            observations["resource_source"] = "settlement_gained"
        elif scene in {SCENE_ENEMY_VILLAGE, SCENE_BATTLE} and battle_details:
            resources, evidence = self._enemy_resources(path, texts, resolution, scout=scene == SCENE_ENEMY_VILLAGE)
            observations["resources"] = resources
            observations["resource_evidence"] = evidence
            observations["resource_source"] = "enemy_available" if scene == SCENE_ENEMY_VILLAGE else "enemy_remaining"
            observations["battle"] = self._battle_observation(path, texts, scene)
            from .building_vision import detect_buildings

            buildings = detect_buildings(path, previous=self._tracked_buildings,
                                         baseline_resolution=self.baseline_resolution,
                                         client_version=self.client_version)
            observations["buildings"] = buildings
            observations["battle"]["buildings"] = buildings
            if self.building_model is not None:
                from .building_vision import detect_model_buildings
                model_result = detect_model_buildings(path, model=self.building_model,
                    captured_at=captured_at, baseline_resolution=self.baseline_resolution)
                observations["model_buildings"] = model_result
                observations["battle"]["model_buildings"] = model_result
            self._tracked_buildings = buildings
            if scene == SCENE_ENEMY_VILLAGE:
                price_roi = (1098, 515, 1250, 560)
                prices = [item for item in texts if self._in_observed_roi(item, price_roi)
                          and parse_resource_number(item.text) is not None]
                if prices:
                    price = max(prices, key=lambda item: item.confidence)
                    observations["search_cost_gold"] = parse_resource_number(price.text)
                    with path.open("rb") as handle:
                        frame_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
                    observations["search_cost_evidence"] = {**asdict(price), "frame": str(path),
                        "frame_sha256": frame_sha256, "expected_roi_at_1280x720": list(price_roi),
                        "candidate_count": len(prices)}
        elif regular_search:
            price_roi = (145, 530, 245, 573)
            prices = [item for item in texts if self._in_observed_roi(item, price_roi)
                      and parse_resource_number(item.text) is not None]
            if prices:
                price = max(prices, key=lambda item: item.confidence)
                observations["search_cost_gold"] = parse_resource_number(price.text)
                with path.open("rb") as handle:
                    frame_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
                observations["search_cost_evidence"] = {**asdict(price), "frame": str(path),
                    "frame_sha256": frame_sha256, "expected_roi_at_1280x720": list(price_roi),
                    "candidate_count": len(prices)}
        if scene not in {SCENE_ENEMY_VILLAGE, SCENE_BATTLE, SCENE_UNKNOWN}:
            self._tracked_buildings = []
        if scene in {SCENE_TRAINING, SCENE_UNKNOWN}:
            from .army_editor import recognize_army_editor

            observations["army_editor"] = recognize_army_editor(
                path, self.provider, texts, baseline_resolution=self.baseline_resolution,
                client_version=self.client_version)
            editor = observations["army_editor"]
            if (scene == SCENE_TRAINING and editor.get("surface") == "current"
                    and isinstance(observations.get("army"), dict)
                    and observations["army"].get("manifest", {}).get("supported_layout") is True):
                from .army_manifest import recognize_army_heroes, recognize_army_siege
                from .army_editor import recognize_hero_loadout

                army = observations["army"]
                heroes = recognize_army_heroes(
                    path, army.get("heroes"), baseline_resolution=self.baseline_resolution,
                    client_version=self.client_version)
                siege = recognize_army_siege(
                    path, self.provider, army.get("siege"),
                    baseline_resolution=self.baseline_resolution,
                    client_version=self.client_version)
                army["identity_cards"] = heroes["cards"] + siege["cards"]
                army["identity_coverage"] = {"hero": heroes["complete"],
                                             "siege": siege["complete"]}
                army["heroes_complete"] = heroes["complete"]
                army["hero_evidence"] = heroes
                army["siege_evidence"] = siege
                army["hero_loadout_complete"] = False
                army["hero_loadout"] = {}
                if heroes["complete"]:
                    loadout = recognize_hero_loadout(
                        path, texts, heroes["cards"],
                        baseline_resolution=self.baseline_resolution)
                    army["hero_loadout_evidence"] = loadout
                    if loadout["complete"]:
                        army["hero_loadout_complete"] = True
                        army["hero_loadout"] = loadout["hero_loadout"]
            if (scene == SCENE_UNKNOWN and editor.get("surface") in {"picker", "current_picker"}
                    and editor.get("ready") is True
                    and isinstance(editor.get("capacities"), dict)
                    and "troop" in editor["capacities"]):
                # The expanded picker can obscure its title. Its independently
                # read troop capacity plus the two-row visual picker anchor
                # establish this training surface without inferring card IDs.
                scene, confidence = SCENE_TRAINING, .88
                observations["matched_reasons"] = ["army_picker_visual_and_capacity_anchors"]
        observations["recognition_seconds"] = round(time.monotonic() - started, 3)
        observations["recognition_timings_sec"] = {"decode": decoded - started,
            "ocr": ocr_finished - decoded, "details": time.monotonic() - ocr_finished}
        from .battle_vision import attach_preparation_countdown
        snapshot = SceneSnapshot(scene, confidence, path, observations)
        if (self.recognize_announcements and self.client_version == "19.32.21"
                and scene == SCENE_UNKNOWN and not account_claim_visible):
            # Only local geometry, title and icon checks can establish a popup.
            from .overlay import candidate
            if candidate(snapshot) is not None:
                observations["matched_reasons"] = ["bounded_announcement_with_close_icon"]
                snapshot = SceneSnapshot(SCENE_POPUP, .95, path, observations)
        self._recover_preparation_timer(snapshot, resolution)
        self._recover_preparation_heading(snapshot, resolution)
        attach_preparation_countdown(snapshot, self.baseline_resolution)
        observations["recognition_seconds"] = round(time.monotonic() - started, 3)
        observations["recognition_timings_sec"]["details"] = time.monotonic() - ocr_finished
        return snapshot

    def _recover_preparation_timer(self, snapshot: SceneSnapshot,
                                   resolution: tuple[int, int]) -> None:
        """Read one intact timer line on this frame if full OCR added a stray dot."""
        if (self.client_version != "18.647.2" or type(snapshot.confidence) not in (int, float)
                or not math.isfinite(snapshot.confidence) or snapshot.confidence < .8):
            return
        from .battle_vision import preparation_timer_line_recovery_candidate, _preparation_seconds

        candidate = preparation_timer_line_recovery_candidate(snapshot, self.baseline_resolution)
        if candidate is None:
            return
        receipt = {**candidate, "trigger": candidate["reason"], "status": "unproved",
                   "source": "current_frame_timer_line_roi"}
        snapshot.observations["preparation_timer_recovery"] = receipt
        read_line = getattr(self.provider, "recognize_line", None)
        if not callable(read_line):
            receipt["reason"] = "line_reader_unavailable"
            return
        roi = tuple(candidate["baseline_roi"])
        native_roi = scale_box(roi, from_resolution=self.baseline_resolution,
                               to_resolution=resolution)
        receipt["native_roi"] = list(native_roi)
        try:
            reads = read_line(snapshot.screenshot_path, native_roi)
        except OCRError:
            receipt["reason"] = "line_reader_failed"
            return
        receipt["readings"] = ([asdict(item) for item in reads]
                               if isinstance(reads, list) and all(isinstance(item, OCRText) for item in reads)
                               else [])
        if not isinstance(reads, list) or len(reads) != 1 or not isinstance(reads[0], OCRText):
            receipt["reason"] = "line_reader_not_unique"
            return
        local = self._baseline_result(reads[0], resolution)
        if (local.text.strip() != candidate["expected_full_text"]
                or _preparation_seconds(local.text.strip()) is None
                or not math.isfinite(local.confidence)
                or not max(.9, self.ocr_config.confidence_threshold) <= local.confidence <= 1
                or local.bbox is None or any(abs(a - b) > 1 for a, b in zip(local.bbox, roi))):
            receipt["reason"] = "line_reader_not_exact_strong_timer"
            return
        corrected = {**asdict(local), "frame": str(snapshot.screenshot_path),
                     "source": "current_frame_timer_line_roi"}
        snapshot.observations["ocr"].append(corrected)
        receipt.update(status="exact_current_frame_timer", correction=corrected)

    def _recover_preparation_heading(self, snapshot: SceneSnapshot,
                                     resolution: tuple[int, int]) -> None:
        """Read one fixed current-frame title crop when full OCR merged a weak heading."""
        if (self.client_version != "18.647.2" or type(snapshot.confidence) not in (int, float)
                or not math.isfinite(snapshot.confidence)
                or snapshot.confidence < .8):
            return
        from .battle_vision import preparation_label_line_recovery_candidate

        candidate = preparation_label_line_recovery_candidate(snapshot, self.baseline_resolution)
        if candidate is None:
            return
        receipt = {**candidate, "trigger": candidate["reason"],
                   "status": "unproved", "source": "current_frame_heading_line_roi"}
        snapshot.observations["preparation_label_recovery"] = receipt
        read_line = getattr(self.provider, "recognize_line", None)
        if not callable(read_line):
            receipt["reason"] = "line_reader_unavailable"
            return
        roi = tuple(candidate["baseline_roi"])
        native_roi = scale_box(roi, from_resolution=self.baseline_resolution,
                               to_resolution=resolution)
        receipt["native_roi"] = list(native_roi)
        try:
            reads = read_line(snapshot.screenshot_path, native_roi)
        except OCRError:
            receipt["reason"] = "line_reader_failed"
            return
        receipt["readings"] = ([asdict(item) for item in reads]
                               if isinstance(reads, list) and all(isinstance(item, OCRText) for item in reads)
                               else [])
        if not isinstance(reads, list) or len(reads) != 1 or not isinstance(reads[0], OCRText):
            receipt["reason"] = "line_reader_not_unique"
            return
        local = self._baseline_result(reads[0], resolution)
        title = local.text.strip()
        if (candidate.get("allow_one_trailing_colon") is True and
                title in {"开战倒计时：", "开战倒计时:"}):
            title = "开战倒计时"
        if (title != "开战倒计时" or not math.isfinite(local.confidence)
                or not max(.9, self.ocr_config.confidence_threshold) <= local.confidence <= 1
                or local.bbox is None or any(abs(a - b) > 1 for a, b in zip(local.bbox, roi))):
            receipt["reason"] = "line_reader_not_exact_strong_heading"
            return
        corrected = {**asdict(local), "text": title, "frame": str(snapshot.screenshot_path),
                     "source": "current_frame_heading_line_roi"}
        snapshot.observations["ocr"].append(corrected)
        receipt.update(status="exact_current_frame_heading", correction=corrected)

    @staticmethod
    def _startup_logo(path: Path) -> dict | None:
        import cv2
        import numpy as np

        source = read_frame(path, cv2.IMREAD_COLOR)
        if source is None:
            raise SceneError(f"Unable to decode screenshot: {path}")
        image = cv2.resize(source, (1280, 720), interpolation=cv2.INTER_AREA)
        outside = np.ones((720, 1280), dtype=bool)
        outside[160:560, 420:860] = False
        dark_fraction = float((image.max(axis=2)[outside] < 20).mean())
        if dark_fraction < .99:
            return None
        template_path = Path(__file__).resolve().parents[2] / "assets/templates/startup_supercell.png"
        if not template_path.is_file():
            return None
        template = cv2.imdecode(np.fromfile(template_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if template is None:
            raise SceneError(f"Unable to decode startup template: {template_path}")
        region = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[160:560, 420:860]
        matches = []
        for scale in (.95, 1.0, 1.05):
            resized = cv2.resize(template, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            if resized.shape[0] > region.shape[0] or resized.shape[1] > region.shape[1]:
                continue
            score = float(cv2.matchTemplate(region, resized, cv2.TM_CCOEFF_NORMED).max())
            if math.isfinite(score) and score >= .92:
                matches.append((score, scale))
        if not matches:
            return None
        score, scale = max(matches)
        return {"template": str(template_path), "match_score": round(score, 6), "scale": scale,
                "outside_dark_fraction": round(dark_fraction, 6), "roi_at_1280x720": [420, 160, 860, 560]}

    def recognize_region(
        self, screenshot_path: str | Path, roi: tuple[int, int, int, int],
        *, single_line: bool = False,
    ) -> list[OCRText]:
        """Read a baseline ROI; returned boxes remain relative to the full baseline frame."""
        path = Path(screenshot_path)
        resolution = self._resolution(path)
        source_roi = scale_box(roi, from_resolution=self.baseline_resolution, to_resolution=resolution)
        read = self.provider.recognize_line if single_line else self.provider.recognize
        results = filter_ocr_results(read(path, source_roi), self.ocr_config.confidence_threshold)
        return [self._baseline_result(result, resolution) for result in results]

    def _baseline_result(self, result: OCRText, resolution: tuple[int, int]) -> OCRText:
        bbox = None if result.bbox is None else scale_box(
            result.bbox, from_resolution=resolution, to_resolution=self.baseline_resolution,
        )
        return OCRText(result.text, result.confidence, bbox)

    def recognize_slot_count(self, screenshot_path: str | Path, bbox: tuple[int, int, int, int],
                             *, count_bbox: tuple[int, int, int, int] | None = None) -> dict[str, object]:
        """Read an existing card's header, including explicit counts on gray cards."""
        import cv2
        import numpy as np
        from tempfile import TemporaryDirectory

        path = Path(screenshot_path)
        resolution = self._resolution(path)
        left, top, right, bottom = bbox
        width, height = self.baseline_resolution
        pad_top, pad_bottom = round(16 * height / 720), round(40 * height / 720)
        roi = (max(0, left), max(0, top - pad_top), min(width, right), min(height, top + pad_bottom))
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise SceneError(f"Army card bbox is outside the baseline frame: {bbox}")
        line_roi = roi
        if count_bbox is not None:
            cl, ct, cr, cb = count_bbox
            if not (roi[0] <= cl < cr <= roi[2] and roi[1] <= ct < cb <= roi[3]):
                raise SceneError(f"Army count bbox is outside its card header: {count_bbox}")
            # The last deployment shifts the gray x0 glyph toward the card's
            # right edge. Keep enough left context for line OCR even when the
            # previous x10 detection was narrow; the crop stays inside this card.
            px, py = max(1, round(10 * width / 1280)), max(1, round(4 * height / 720))
            # A prior x1 box is narrower than x0, and deselection can move the
            # glyphs down. Anchor to it without clipping the new two-character count.
            line_right = min(roi[2], cr + px)
            line_left = max(roi[0], min(cl - px, line_right - 2 * (cb - ct)))
            line_roi = (line_left, max(roi[1], ct - py), line_right, min(roi[3], cb + 2 * py))
        native_roi = scale_box(roi, from_resolution=self.baseline_resolution, to_resolution=resolution)
        if self.battle_observer.cards:
            image = cv2.resize(read_frame(path), (1280, 720), interpolation=cv2.INTER_AREA)
            fast = self.battle_observer.count(path, image, {"point": [(left + right) // 2, (top + bottom) // 2],
                                                         "bbox": list(bbox)})
            if fast is not None:
                return fast
        reads = []
        for item in self.provider.recognize(path, native_roi):
            item = self._baseline_result(item, resolution)
            if item.bbox is not None:
                cx, cy = (item.bbox[0] + item.bbox[2]) / 2, (item.bbox[1] + item.bbox[3]) / 2
                if roi[0] <= cx <= roi[2] and roi[1] <= cy <= roi[3]:
                    reads.append({**asdict(item), "source": "header_region_ocr"})

        if count_bbox is not None:
            current_boxes = [item["bbox"] for item in reads if math.isfinite(item["confidence"])
                             and 0 < item["confidence"] <= 1
                             and re.fullmatch(r"[xX×]\s*[0-9]+", item["text"].strip())]
            if len(current_boxes) == 1:
                # A weak detection may locate glyphs without proving their value.
                # Include that current extent, then require a high-confidence read.
                cl, ct, cr, cb = current_boxes[0]
                line_roi = (max(roi[0], min(line_roi[0], cl - px)), max(roi[1], min(line_roi[1], ct - py)),
                            min(roi[2], max(line_roi[2], cr + px)), min(roi[3], max(line_roi[3], cb + py)))

        read_line = getattr(self.provider, "recognize_line", None)
        if read_line is not None:
            image = read_frame(path, cv2.IMREAD_GRAYSCALE)
            x0, y0, x1, y1 = scale_box(line_roi, from_resolution=self.baseline_resolution, to_resolution=resolution)
            # Exhausted cards dim both the portrait and count. Preserve explicit
            # glyphs while separating their gray fill from the dark header.
            binary = cv2.threshold(image[y0:y1, x0:x1], 120, 255, cv2.THRESH_BINARY)[1]
            with TemporaryDirectory(prefix="autococ-card-count-") as directory:
                crop_path = Path(directory) / "header.png"
                ok, encoded = cv2.imencode(".png", binary)
                if not ok:
                    raise SceneError("Unable to encode army count header")
                encoded.tofile(crop_path)
                for item in read_line(crop_path, (0, 0, x1 - x0, y1 - y0)):
                    reads.append({"text": item.text, "confidence": item.confidence,
                                  "bbox": list(line_roi), "source": "count_bbox_threshold_line" if count_bbox else "header_threshold_line",
                                  "threshold": 120})

        # A current 18.647.2 exhausted card keeps its x0 header but dims the
        # glyph. The already verified card geometry locates a narrow header
        # without treating weak full-frame OCR (or an older x1 box) as proof.
        # Only a high-confidence read from this frame and a gray portrait can
        # confirm zero; conflicting confident reads are rejected below.
        if self.client_version in {"18.647.2", "19.32.21"}:
            narrow_reader = getattr(self.provider, "recognize_line_image", None)
            if callable(narrow_reader):
                color = cv2.resize(read_frame(path), self.baseline_resolution,
                                   interpolation=cv2.INTER_AREA)
                portrait = color[top + round(38 * height / 720):top + round(78 * height / 720),
                                 left + round(20 * width / 1280):right - round(15 * width / 1280)]
                if (portrait.size and float(np.mean(cv2.cvtColor(portrait, cv2.COLOR_BGR2HSV)[:, :, 1] < 24)) >= .9):
                    narrow_roi = (max(roi[0], right - round(48 * width / 1280)),
                                  max(roi[1], top - round(9 * height / 720)), right,
                                  min(roi[3], top + round(30 * height / 720)))
                    a, b, c, d = scale_box(narrow_roi, from_resolution=self.baseline_resolution,
                                           to_resolution=resolution)
                    gray = read_frame(path, cv2.IMREAD_GRAYSCALE)[b:d, a:c]
                    refined = narrow_reader(cv2.threshold(gray, 95, 255, cv2.THRESH_BINARY)[1])
                    zero_conflict = any(row.confidence >= .9 and row.text.strip().lower() != "x0" for row in refined)
                    if (len(refined) == 1 and refined[0].text.strip().lower() == "x0"
                            and math.isfinite(refined[0].confidence)
                            and max(.9, self.ocr_config.confidence_threshold) <= refined[0].confidence <= 1):
                        reads.append({"text": refined[0].text, "confidence": refined[0].confidence,
                                      "bbox": list(narrow_roi), "source": "gray_card_current_glyph_threshold_line",
                                      "threshold": 95})
                    elif (self.client_version == "19.32.21" and len(refined) == 1
                          and refined[0].text.strip().lower() == "x0"
                          and .75 <= refined[0].confidence < .9):
                        # The dimmed portrait and a weak x0 locate the header.
                        # Two stronger current-frame reads must agree on zero.
                        retry = []
                        for threshold in (100, 110):
                            rows = narrow_reader(cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)[1])
                            zero_conflict |= any(row.confidence >= .9 and row.text.strip().lower() != "x0" for row in rows)
                            if (len(rows) != 1 or rows[0].text.strip().lower() != "x0"
                                    or not max(.9, self.ocr_config.confidence_threshold) <= rows[0].confidence <= 1):
                                break
                            retry.append({"text": rows[0].text, "confidence": rows[0].confidence,
                                          "bbox": list(narrow_roi), "source": "gray_card_zero_recheck",
                                          "threshold": threshold})
                        if len(retry) == 2:
                            reads.extend(retry)
                    if (self.client_version == "19.32.21" and resolution == (2560, 1440)
                            and self.baseline_resolution == (1280, 720) and 588 <= top <= 596
                            and right - left >= 80 and not zero_conflict
                            and not any(row["confidence"] >= .9 for row in reads)):
                        # Ignore the moving map above a spent card. Locate the two
                        # dim glyphs at native scale, then double-read those pixels.
                        x = right * 2 - 90
                        raw = read_frame(path, cv2.IMREAD_GRAYSCALE)
                        header = raw[1188:1236, x:x+84]
                        components = cv2.connectedComponentsWithStats((header > 100).astype(np.uint8))[2][1:]
                        glyphs = sorted((int(u), int(w), int(h)) for u, _, w, h, _ in components
                                        if 22 <= h <= 36 and 22 <= w <= 34)
                        if (len(glyphs) == 2 and 26 <= glyphs[1][0] - glyphs[0][0] <= 34
                                and glyphs[0][2] < glyphs[1][2] and 9 <= glyphs[0][0] <= 21):
                            start = x + glyphs[0][0]
                            end = x + glyphs[1][0] + glyphs[1][1]
                            # Use blank padding, not the live map or the adjacent card.
                            patch = np.pad(raw[1197:1229, start:end], ((18, 18), (12, 12)))
                            results = [narrow_reader(cv2.threshold(patch, t, 255, cv2.THRESH_BINARY)[1])
                                       for t in (100, 110)]
                            if all(len(rows) == 1 and rows[0].text.strip().lower() == "x0"
                                   and max(.9, self.ocr_config.confidence_threshold) <= rows[0].confidence <= 1
                                   for rows in results):
                                reads.append({"text": "x0", "confidence": min(rows[0].confidence for rows in results),
                                              "bbox": [start//2, 598, (end+1)//2, 615],
                                              "source": "gray_card_localized_zero", "thresholds": [100, 110]})

        confident = [item for item in reads if math.isfinite(item["confidence"])
                     and max(.9, self.ocr_config.confidence_threshold) <= item["confidence"] <= 1]
        # On a spent card, the padded selection ROI can include map text
        # entirely above the glyphs. Preserve every numeric or overlapping
        # conflict, and require both current gray-card threshold reads.
        if (self.client_version == "19.32.21" and self.baseline_resolution == (1280, 720)
                and resolution == (2560, 1440) and top == 595
                and {item["threshold"] for item in confident
                     if item["source"] == "gray_card_zero_recheck"} == {100, 110}):
            confident = [item for item in confident if not (
                item["source"] == "header_region_ocr" and item["bbox"][3] <= top + 1
                and re.fullmatch(r"[\u4e00-\u9fff]", item["text"].strip()))]
        matches = [re.fullmatch(r"[xX×]\s*([0-9]+)", item["text"].strip()) for item in confident]
        counts = {int(match[1]) for match in matches if match is not None}
        # A thresholded selected-card border can read as a standalone line.
        # Only those explicit line shapes are decoration; every other
        # unparsed high-confidence read still makes the quantity uncertain.
        decorative_lines = {"一", "-", "—", "─"}
        ambiguous = any(match is None and item["text"].strip() not in decorative_lines
                        for item, match in zip(confident, matches, strict=True))
        count = next(iter(counts)) if len(counts) == 1 and not ambiguous else None
        confidence = (max((item["confidence"] for item, match in zip(confident, matches, strict=True)
                           if match is not None and int(match[1]) == count), default=0.0)
                      if count is not None else max((item["confidence"] for item in confident), default=0.0))
        return {"count": count, "confidence": confidence,
                "frame": str(path), "slot_bbox": list(bbox), "roi": list(roi), "readings": reads,
                "count_bbox": list(count_bbox) if count_bbox is not None else None, "line_roi": list(line_roi),
                "reason": "explicit_header_count" if count is not None else "header_count_unverified"}

    def _hero_detail_close(self, path: Path, texts: list[OCRText]) -> dict[str, object] | None:
        """Require the current hero detail title, stat labels and its own close icon."""
        if self.client_version != "18.647.2":
            return None
        titles = [item for item in texts
                  if item.confidence >= .9
                  and re.fullmatch(r"\d{1,3}级[\u4e00-\u9fff]{2,8}", normalize_label(item.text))
                  and self._in_observed_roi(item, (530, 15, 750, 95))]
        if len(titles) != 1 or not all(
            any(item.confidence >= .9 and normalize_label(item.text) == label
                and self._in_observed_roi(item, roi) for item in texts)
            for label, roi in (("生命值", (650, 110, 830, 180)),
                               ("每秒伤害值", (900, 110, 1090, 180)))
        ):
            return None
        import cv2

        image = read_frame(path, cv2.IMREAD_COLOR)
        template = read_template(Path(__file__).resolve().parents[2] /
                                 "assets/catalogs/hero_detail_close_18_647_2.png")
        if image is None or template is None:
            return None
        image = cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA)
        region = image[15:100, 1080:1170]
        minimum, _, position, _ = cv2.minMaxLoc(cv2.matchTemplate(region, template, cv2.TM_SQDIFF_NORMED))
        score = 1.0 - minimum
        if not math.isfinite(score) or score < .92:
            return None
        left, top = position[0] + 1080, position[1] + 15
        box = scale_box((left, top, left + template.shape[1], top + template.shape[0]),
                        from_resolution=(1280, 720), to_resolution=self.baseline_resolution)
        button = {"name": "close_hero_details", "text": "英雄详情关闭图标",
                  "confidence": round(score, 5), "bbox": list(box),
                  "point": [(box[0] + box[2]) // 2, (box[1] + box[3]) // 2]}
        return {"title": asdict(titles[0]), "close_score": round(score, 5), "button": button}

    def _lightning_detail_close(self, path: Path, texts: list[OCRText]) -> dict[str, object] | None:
        """Recognize only the sampled 18.647.2 lightning detail; expose its X."""
        if self.client_version != "18.647.2":
            return None
        anchors = (
            ("12级雷电法术", (530, 15, 750, 95)),
            ("总伤害", (650, 105, 790, 155)),
            ("680", (650, 140, 790, 190)),
            ("击晕/瘫痪时间（秒）", (900, 105, 1140, 155)),
            ("0.1", (900, 140, 1050, 190)),
        )
        evidence = []
        for label, roi in anchors:
            hits = [item for item in texts if math.isfinite(item.confidence)
                    and .9 <= item.confidence <= 1
                    and (item.text.strip() == label if label in {"680", "0.1"}
                         else normalize_label(item.text) == normalize_label(label))
                    and self._in_observed_roi(item, roi)]
            if len(hits) != 1:
                return None
            evidence.append(asdict(hits[0]))
        import cv2

        image = read_frame(path, cv2.IMREAD_COLOR)
        template = read_template(Path(__file__).resolve().parents[2] /
                                 "assets/catalogs/hero_detail_close_18_647_2.png")
        if image is None or template is None:
            return None
        image = cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA)
        region = image[15:100, 1080:1170]
        minimum, _, position, _ = cv2.minMaxLoc(cv2.matchTemplate(region, template, cv2.TM_SQDIFF_NORMED))
        score = 1.0 - minimum
        if not math.isfinite(score) or score < .92:
            return None
        left, top = position[0] + 1080, position[1] + 15
        box = scale_box((left, top, left + template.shape[1], top + template.shape[0]),
                        from_resolution=(1280, 720), to_resolution=self.baseline_resolution)
        button = {"name": "close_spell_details", "text": "雷电法术详情关闭图标",
                  "confidence": round(score, 5), "bbox": list(box),
                  "point": [(box[0] + box[2]) // 2, (box[1] + box[3]) // 2]}
        return {"unit_id": "lightning_spell", "title": evidence[0],
                "damage": evidence[2], "stun_seconds": evidence[4],
                "anchors": evidence, "close_score": round(score, 5), "button": button}

    def _totem_detail_close(self, path: Path, texts: list[OCRText]) -> dict[str, object] | None:
        """Expose only the sampled level-2 Totem detail's close control."""
        if self.client_version != "18.647.2":
            return None
        anchors = (
            ("2级图腾法术", (530, 15, 750, 95)),
            ("击晕/瘫痪时间（秒）", (650, 105, 900, 155)),
            ("0.2", (650, 140, 770, 190)),
            ("生命值", (900, 105, 1070, 155)),
            ("11000", (900, 140, 1080, 190)),
            ("所需空间", (595, 190, 760, 250)),
        )
        evidence = []
        for label, roi in anchors:
            def matches_label(item: OCRText) -> bool:
                if label == "0.2":
                    return item.text.strip() == label
                if label == "11000":
                    # The original and anonymized OCR return these two exact
                    # spellings; other separators have not been observed here.
                    return item.text.strip() in {"11 000", "11000"}
                return normalize_label(item.text) == normalize_label(label)

            hits = [item for item in texts if math.isfinite(item.confidence)
                    and .9 <= item.confidence <= 1
                    and matches_label(item)
                    and self._in_observed_roi(item, roi)]
            if len(hits) != 1:
                return None
            evidence.append(asdict(hits[0]))
        import cv2

        image = read_frame(path, cv2.IMREAD_COLOR)
        template = read_template(Path(__file__).resolve().parents[2] /
                                 "assets/catalogs/hero_detail_close_18_647_2.png")
        if image is None or template is None:
            return None
        image = cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA)
        region = image[15:100, 1080:1170]
        minimum, _, position, _ = cv2.minMaxLoc(cv2.matchTemplate(region, template, cv2.TM_SQDIFF_NORMED))
        score = 1.0 - minimum
        if not math.isfinite(score) or score < .92:
            return None
        left, top = position[0] + 1080, position[1] + 15
        box = scale_box((left, top, left + template.shape[1], top + template.shape[0]),
                        from_resolution=(1280, 720), to_resolution=self.baseline_resolution)
        button = {"name": "close_spell_details", "text": "图腾法术详情关闭图标",
                  "confidence": round(score, 5), "bbox": list(box),
                  "point": [(box[0] + box[2]) // 2, (box[1] + box[3]) // 2]}
        return {"unit_id": "totem_spell", "title": evidence[0],
                "stun_seconds": evidence[2], "hitpoints": evidence[4],
                "anchors": evidence, "close_score": round(score, 5), "button": button}

    def _unit_detail_close(self, path: Path, texts: list[OCRText]) -> dict[str, object] | None:
        """Expose only the close icon on a sampled current unit detail dialog."""
        if self.client_version != "18.647.2":
            return None
        anchors = {
            "4级攻城训练营": (("生命值", (650, 110, 830, 180)),
                          ("持续时间（秒）", (900, 110, 1110, 180)),
                          ("皮卡超人数量", (650, 190, 840, 250)),
                          ("法师数量", (900, 190, 1080, 250))),
            "2级空中战车": (("生命值", (650, 110, 830, 180)),
                         ("攻击次数", (900, 110, 1080, 180)),
                         ("亡灵数量", (650, 190, 840, 250)),
                         ("气球兵数量", (900, 190, 1080, 250))),
            "1级部队发射器": (("生命值", (650, 110, 830, 180)),
                           ("持续时间（秒）", (900, 110, 1110, 180)),
                           ("攻击次数", (650, 190, 840, 250)),
                           ("巨人数量", (900, 190, 1080, 250))),
            "4级烈焰熔炉": (("生命值", (650, 110, 830, 155)),
                          ("1800", (650, 145, 830, 185)),
                          ("持续时间（秒）", (900, 110, 1110, 155)),
                          ("60", (900, 145, 1110, 185)),
                          ("小火怪数量", (650, 190, 840, 235)),
                          ("22", (650, 220, 840, 260)),
                          ("小火怪等级", (900, 190, 1080, 235)),
                          ("4", (900, 220, 1080, 260)),
                          ("所需空间", (595, 275, 760, 320)),
                          ("18", (595, 310, 760, 350))),
        }
        titles = [item for item in texts if math.isfinite(item.confidence)
                  and .9 <= item.confidence <= 1
                  and normalize_label(item.text) in anchors
                  and self._in_observed_roi(item, (530, 15, 750, 95))]
        if len(titles) != 1:
            return None
        title = normalize_label(titles[0].text)
        if title == "4级烈焰熔炉" and titles[0].text.strip() != title:
            return None
        for label, roi in anchors[title]:
            if title == "4级烈焰熔炉" and label in {"1800", "60", "22", "4", "18"}:
                # Do not turn 180.0 or 1.8 into a verified integer by
                # punctuation normalization. Conflicting OCR in the same
                # numeric cell also makes the detail unsafe to act on.
                reads = [item for item in texts if math.isfinite(item.confidence)
                         and .9 <= item.confidence <= 1
                         and re.search(r"[0-9]", item.text)
                         and self._in_observed_roi(item, roi)]
                if len(reads) != 1 or reads[0].text.strip() != label:
                    return None
                continue
            hits = [item for item in texts if math.isfinite(item.confidence)
                    and .9 <= item.confidence <= 1
                    and normalize_label(item.text) == label
                    and self._in_observed_roi(item, roi)]
            if not hits or (title == "4级烈焰熔炉" and len(hits) != 1):
                return None
        import cv2

        image = read_frame(path, cv2.IMREAD_COLOR)
        template = read_template(Path(__file__).resolve().parents[2] /
                                 "assets/catalogs/hero_detail_close_18_647_2.png")
        if image is None or template is None:
            return None
        image = cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA)
        region = image[15:100, 1080:1170]
        minimum, _, position, _ = cv2.minMaxLoc(cv2.matchTemplate(region, template, cv2.TM_SQDIFF_NORMED))
        score = 1.0 - minimum
        if not math.isfinite(score) or score < .92:
            return None
        left, top = position[0] + 1080, position[1] + 15
        box = scale_box((left, top, left + template.shape[1], top + template.shape[0]),
                        from_resolution=(1280, 720), to_resolution=self.baseline_resolution)
        button = {"name": "close_unit_details",
                  "text": ("烈焰熔炉详情关闭图标" if title == "4级烈焰熔炉" else "攻城器械详情关闭图标"),
                  "confidence": round(score, 5), "bbox": list(box),
                  "point": [(box[0] + box[2]) // 2, (box[1] + box[3]) // 2]}
        return {"title": asdict(titles[0]), "close_score": round(score, 5), "button": button}

    def _in_observed_roi(self, item: OCRText, roi: tuple[int, int, int, int]) -> bool:
        if item.bbox is None:
            return False
        box = scale_box(roi, from_resolution=(1280, 720), to_resolution=self.baseline_resolution)
        cx, cy = (item.bbox[0] + item.bbox[2]) / 2, (item.bbox[1] + item.bbox[3]) / 2
        return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]

    def _request_dialog_appearance(self, path: Path) -> dict[str, object]:
        import cv2
        import numpy as np

        image = cv2.resize(read_frame(path, cv2.IMREAD_COLOR), (1280, 720), interpolation=cv2.INTER_AREA)
        panel_coverage = {}
        # These empty margins are opaque cream in every observed settled dialog.
        # During fade-in, map/chat pixels remain visible and contaminate body OCR.
        for name, (left, top, right, bottom) in {
            "left": (334, 110, 354, 548), "right": (925, 110, 945, 548),
            "bottom": (345, 555, 935, 565),
        }.items():
            patch = image[top:bottom, left:right].astype(np.int16)
            panel_coverage[name] = float(np.all(np.abs(patch - (225, 234, 234)) <= 3, axis=2).mean())
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        border_coverage = {}
        for name, (left, top, right, bottom), axis in (
            ("left", (368, 314, 375, 419), 1), ("right", (907, 314, 914, 419), 1),
            ("top", (380, 300, 905, 310), 0), ("bottom", (380, 423, 905, 431), 0),
        ):
            border_coverage[name] = float((gray[top:bottom, left:right].min(axis=axis) < 70).mean())
        body = image[312:421, 378:906].astype(np.int16)
        white_fraction = float(((body.min(axis=2) >= 240) & (np.ptp(body, axis=2) <= 12)).mean())
        # Reserve ample foreground for multiple request-text lines; no line is cropped.
        ready = min(panel_coverage.values()) >= .98 and min(border_coverage.values()) >= .98 and white_fraction >= .70
        return {"ready": ready, "method": "opaque_panel_and_closed_input_border",
                "panel_coverage": panel_coverage, "input_border_coverage": border_coverage,
                "input_white_fraction": white_fraction, "coordinate_resolution": [1280, 720]}

    def _enemy_resources(
        self, path: Path, texts: list[OCRText], resolution: tuple[int, int], *, scout: bool = False,
    ) -> tuple[dict[str, int | None], dict[str, object]]:
        import cv2
        import numpy as np

        native = read_frame(path, cv2.IMREAD_COLOR)
        image = cv2.resize(native, (1280, 720), interpolation=cv2.INTER_AREA)
        verify_native = (scout and self.client_version == "19.32.21" and resolution == (2560, 1440)
                         and native.shape == (1440, 2560, 3))
        values: dict[str, int | None] = {"gold": None, "elixir": None, "dark_elixir": None, "gems": None}
        evidence: dict[str, object] = {}
        # These offsets follow the actual icon crops, including the smaller dark
        # elixir crop. They locate text relative to the icon, not a fixed row.
        for name, offsets, center_offset in (
            ("gold", (29, -3, 193, 23), 12),
            ("elixir", (29, -3, 193, 23), 12),
            ("dark_elixir", (26, -6, 190, 20), 9),
        ):
            template_path = Path(__file__).resolve().parents[2] / "assets/templates" / f"enemy_{name}.png"
            if not template_path.is_file():
                continue
            template = read_template(template_path)
            if template is None:
                continue
            strip = image[85:220, 20:72]
            scores = cv2.matchTemplate(strip, template, cv2.TM_CCOEFF_NORMED)
            # The ground is visible through the corners of the drop's bounding box.
            # Require the opaque core to agree on position with the full silhouette.
            if self.client_version == "19.32.21" and name in {"elixir", "dark_elixir"}:
                _, whole, _, anchor = cv2.minMaxLoc(scores)
                if .78 <= whole < .9:
                    h, w = template.shape[:2]
                    mask = np.zeros((h, w), np.uint8)
                    cv2.ellipse(mask, (w // 2, h * 3 // 5), (w * 3 // 8, h // 3), 0, 0, 360, 255, -1)
                    core = cv2.matchTemplate(strip, template, cv2.TM_CCOEFF_NORMED, mask=mask)
                    core[~np.isfinite(core)] = -1
                    _, score, _, match = cv2.minMaxLoc(core)
                    if score >= .97 and math.dist(anchor, match) <= 2:
                        scores = core
            _, score, _, location = cv2.minMaxLoc(scores)
            if not math.isfinite(score) or score < .9:
                continue
            x, y = location
            other_scores = scores.copy()
            other_scores[max(0, y - 15):y + 16, :] = -1
            if float(other_scores.max()) >= .9:
                continue
            left, top = x + 20, y + 85
            icon = {"bbox_at_1280x720": (left, top, left + template.shape[1], top + template.shape[0]),
                    "confidence": float(score), "template": str(template_path)}
            roi = (left + offsets[0], top + offsets[1], left + offsets[2], top + offsets[3])
            if (verify_native and any(r.bbox and 45 <= r.bbox[0] <= 80 and 55 <= r.bbox[1] <= 75
                                      and r.text.replace(" ", "") == "可获得2倍战利品"
                                      and r.confidence >= .95 for r in texts)):
                bonus = self._double_loot(native, name, top)
                if bonus:
                    values[name] = int(bonus["text"])
                    evidence[name] = dict(bonus, resource_icon=icon, source="native_scout_amount",
                                          line_roi_at_1280x720=roi)
                    continue
            candidates = []
            adjacent = []
            row_items = []
            for item in texts:
                if item.bbox is None:
                    continue
                box = scale_box(item.bbox, from_resolution=self.baseline_resolution, to_resolution=(1280, 720))
                l, t, r, b = box
                if (verify_native and name == "gold" and roi[0]-6 <= l < roi[2]
                        and (abs((t+b)/2 - (top+center_offset)) <= 7
                             or 35 <= b-t <= 44 and abs((t+b)/2 - (top+center_offset)) <= 10
                             and re.fullmatch("[0-9]{3}", item.text))):
                    row_items.append((item, box))
                if parse_resource_number(item.text) is None:
                    continue
                # Defender levels are smaller and can sit just below the amount.
                # A center-in-broad-ROI test admits them even at higher confidence.
                if (math.isfinite(item.confidence) and self.ocr_config.confidence_threshold <= item.confidence <= 1
                        and roi[0] - 3 <= l < r <= roi[2] and 20 <= b - t <= 34
                        and abs((t + b) / 2 - (top + center_offset)) <= 4):
                    candidates.append(item)
                elif (verify_native and self.ocr_config.confidence_threshold <= item.confidence <= 1
                      and roi[0]-6 <= l < r <= roi[2] and 20 <= b-t <= 34
                      and abs((t+b)/2 - (top+center_offset)) <= 6):
                    adjacent.append(item)
            source = "full_ocr"
            # A slightly shifted box may nominate a region, never an amount.
            # Confirm every such row, even with a high original confidence.
            if not candidates and adjacent:
                candidates, source = adjacent, "adjacent_row"
            if not candidates:
                read_line = getattr(self.provider, "recognize_line", None)
                if read_line is not None:
                    native_roi = scale_box(roi, from_resolution=(1280, 720), to_resolution=resolution)
                    lines = read_line(path, native_roi)
                    candidates = [self._baseline_result(item, resolution) for item in
                                  filter_ocr_results(lines, max(0.9, self.ocr_config.confidence_threshold))
                                  if math.isfinite(item.confidence) and item.confidence <= 1
                                  and parse_resource_number(item.text) is not None]
                    source = "line_roi"
                    # Background artwork can add letters beyond the last digit.
                    # Nominate the row only. All three digit strings must agree.
                    if (verify_native and not candidates and len(lines) == 1
                            and max(.80, self.ocr_config.confidence_threshold) <= lines[0].confidence < .90
                            and re.fullmatch(r"[1-9][0-9]{3,8}[^\W\d_]{1,2}", lines[0].text.strip())):
                        candidates = [self._baseline_result(lines[0], resolution)]
                        source = "line_with_suffix"
            # Two complete triplets may nominate a gold row. Only independent
            # native reads of the groups AND the whole row supply the amount.
            if (verify_native and name == "gold" and score >= .94 and source == "full_ocr"
                    and len(candidates) == len(row_items) == 2):
                split = self._split_scout_gold(native, roi, row_items, triplets=True)
                if split is not None:
                    amount, proof = split
                    values[name] = int(amount.text)
                    evidence[name] = dict(asdict(amount), source="native_scout_amount",
                                          resource_icon=icon, line_roi_at_1280x720=roi, **proof)
                continue
            if len(candidates) == 1:
                item = candidates[0]
                if (source == "full_ocr" and len(row_items) > 1 and re.fullmatch("[1-9][0-9]{2}", item.text)
                        and any(other is not item and re.fullmatch("[0-9]{3}", other.text)
                                for other, _ in row_items)):
                    # A vertically shifted second triplet must not make the
                    # leading triplet look like a complete, smaller amount.
                    continue
                detail = {}
                cropped = source in {"line_roi", "line_with_suffix"}
                if not cropped:
                    box = scale_box(item.bbox, from_resolution=self.baseline_resolution, to_resolution=(1280, 720))
                    if (verify_native and getattr(self, "live_timeline", False) is True
                            and source == "full_ocr" and .95 <= item.confidence <= 1
                            and len(row_items) <= 1 and roi[0]+8 <= box[0] <= roi[0]+19
                            and re.fullmatch(r"[0-9]{3}(?: ?[0-9]{3})?", item.text)):
                        # A narrow leading digit can be entirely outside the
                        # full-OCR box. Require a complete native glyph run,
                        # two agreeing reads and an exact suffix match.
                        run = self._icon_run(native, name, top, double=False)
                        tail = item.text.replace(" ", "")
                        if (run and run["confidence"] >= .95 and run["text"][1:] == tail
                                and abs(run["bbox"][2] - box[2]) <= 6):
                            values[name] = int(run["text"])
                            evidence[name] = dict(run, original=asdict(item), resource_icon=icon,
                                                  source="native_scout_amount", line_roi_at_1280x720=roi)
                            continue
                        if not run or run["text"] != tail:
                            continue
                    if box[0] > roi[0] + 10:
                        # Never use the tail alone or concatenate fragments.
                        if len(row_items) == 2 and source == "full_ocr" and score >= .94:
                            split = self._split_scout_gold(native, roi, row_items)
                            if split is not None:
                                amount, proof = split
                                values[name] = int(amount.text)
                                evidence[name] = dict(asdict(amount), source="native_scout_amount",
                                                      resource_icon=icon, line_roi_at_1280x720=roi, **proof)
                        continue
                else:
                    box = (roi[0], roi[1]-2, roi[2], roi[3]+5)
                broken_group = re.fullmatch(r"[1-9][0-9]{3}-[0-9]{3}", item.text.strip())
                if verify_native and (source != "full_ocr" or item.confidence < .95 or broken_group):
                    detail["original"] = dict(asdict(item), source=source)
                    confirmed = self._confirm_scout_amount(
                        native, box, item, trim=cropped,
                        grouped_gold=(name == "gold" and source == "full_ocr" and score >= .94 and len(row_items) == 1))
                    if (confirmed is not None and source == "line_with_suffix"
                            and (confirmed[0].confidence < .98
                                 or confirmed[0].text != re.sub(r"\D", "", item.text))):
                        confirmed = None
                    if confirmed is None and source in ("full_ocr", "adjacent_row"):
                        # Do not outvote a conflicting high-confidence row. When OCR
                        # merged the icon into the box require an exact digit match.
                        run = self._icon_run(native, name, top, double=False)
                        original = re.sub(r"\D", "", item.text)
                        if run and (run["text"] == original or
                                    source == "full_ocr" and item.confidence < .9 and score >= .94
                                    and len(run["text"]) > len(original)):
                            values[name] = int(run["text"])
                            evidence[name] = dict(run, **detail, resource_icon=icon, source="native_scout_amount",
                                                  line_roi_at_1280x720=roi)
                            continue
                    if confirmed is None:
                        # A disputed dark-elixir value must not become a
                        # missing optional amount and bypass opponent checks.
                        evidence[name] = dict(detail, source="unverified_scout_amount", resource_icon=icon)
                        continue
                    item, reads = confirmed
                    source = "native_scout_amount"
                    detail["native_reads"] = reads
                values[name] = parse_resource_number(item.text)
                evidence[name] = {**asdict(item), **detail, "source": source, "resource_icon": icon,
                                  "line_roi_at_1280x720": roi}
        return values, evidence

    def _digit_groups(self, patch, white, glyphs, *, triplets=False):
        """Verify two triplets, optionally preceded by a single millions digit."""
        import cv2

        read = getattr(self.provider, "recognize_line_image", None)
        if not callable(read) or len(glyphs) != (6 if triplets else 7):
            return None
        if (not 4 <= glyphs[0][0] <= 24 or max(y for _, y, _, _ in glyphs)-min(y for _, y, _, _ in glyphs) > 4
                or any(not (4 <= x and x+w+4 <= patch.shape[1] and 4 <= y and y+h+4 <= patch.shape[0]
                            and 7 <= w <= 34 and 24 <= h <= 36) for x, y, w, h in glyphs)):
            return None
        breaks = (2,) if triplets else (0, 3)
        for i, (first, second) in enumerate(zip(glyphs, glyphs[1:])):
            gap = second[0] - first[0] - first[2]
            if not (12 <= gap <= 22 if i in breaks else 1 <= gap <= 8):
                return None
            if i in breaks:
                y0 = min(first[1], second[1])
                y1 = max(first[1]+first[3], second[1]+second[3])
                space = patch[y0:y1, first[0]+first[2]+1:second[0]-1].min(axis=2)
                if (space > 195).sum() > 2 or (space > 170).sum(axis=1).max() >= 4:
                    return None
        reads = []
        groups = (glyphs[:3], glyphs[3:]) if triplets else (glyphs[:1], glyphs[1:4], glyphs[4:])
        for group in groups:
            left = group[0][0] - 4
            right = group[-1][0]+group[-1][2]+4
            top = min(y for _, y, _, _ in group)-4
            bottom = max(y+h for _, y, _, h in group)+4
            pair = []
            for view in (patch, white):
                try:
                    rows = read(view[top:bottom, left:right].copy())
                except (OCRError, cv2.error, OSError, ValueError):
                    return None
                if (len(rows) != 1 or not max(.98, self.ocr_config.confidence_threshold) <= rows[0].confidence <= 1
                        or not re.fullmatch(r"[1-9]" if len(group) == 1 else r"[0-9]{3}", rows[0].text.strip())):
                    return None
                pair.append(dict(digits=rows[0].text.strip(), confidence=rows[0].confidence))
            if pair[0]["digits"] != pair[1]["digits"]:
                return None
            reads.extend(pair)
        return "".join(item["digits"] for item in reads[::2]), reads

    def _split_scout_gold(self, image, roi, items, *, triplets=False):
        """Corroborate two high-confidence fragments against all native digits."""
        import cv2
        import numpy as np

        (head, a), (tail, b) = sorted(items, key=lambda item: item[1][0])
        if (not all(max(.98, self.ocr_config.confidence_threshold) <= item.confidence <= 1 for item in (head, tail))
                or not re.fullmatch("[0-9]{3}", tail.text) or not 20 <= b[3]-b[1] <= 34):
            return None
        if triplets:
            if (not re.fullmatch("[1-9][0-9]{2}", head.text) or not 20 <= a[3]-a[1] <= 34
                    or not -3 <= b[0]-a[2] <= 10):
                return None
        elif not re.fullmatch("[1-9]", head.text) or not 17 <= a[3]-a[1] < 20 or a[2] >= b[0]:
            return None
        left, top, right, bottom = roi[0], roi[1]-2, roi[2], roi[3]+5
        patch = image[2*top:2*bottom, 2*left:2*right]
        white = (patch.min(axis=2) > 195).astype(np.uint8)*255
        glyphs = sorted((int(x), int(y), int(w), int(h))
                        for x, y, w, h, area in cv2.connectedComponentsWithStats(white)[2][1:]
                        if h >= 20 and area >= 100)
        if len(glyphs) != (6 if triplets else 7):
            return None
        for box, group in ((a, glyphs[:3] if triplets else glyphs[:1]), (b, glyphs[-3:])):
            if (abs(2*(box[0]-left)-group[0][0]) > 14
                    or abs(2*(box[2]-left)-group[-1][0]-group[-1][2]) > 14):
                return None
        checked = self._complete_grouped_row(patch, white, glyphs, triplets=triplets)
        if checked is None:
            return None
        digits, groups, reads = checked
        if not digits.startswith(head.text) or digits[-3:] != tail.text:
            return None
        bbox = (head.bbox[0], min(head.bbox[1], tail.bbox[1]), tail.bbox[2], max(head.bbox[3], tail.bbox[3]))
        return (OCRText(digits, min(item["confidence"] for item in reads+groups), bbox),
                dict(fragments=[asdict(head), asdict(tail)], native_reads=reads, group_reads=groups))

    def _complete_grouped_row(self, patch, white, glyphs, *, triplets=False):
        """Read every group separately and both tightly cropped full rows."""
        import cv2

        checked = self._digit_groups(patch, white, glyphs, triplets=triplets)
        if checked is None:
            return None
        digits, groups = checked
        x0 = glyphs[0][0]-6
        x1 = glyphs[-1][0]+glyphs[-1][2]+6
        y0 = min(y for _, y, _, _ in glyphs)-6
        y1 = max(y+h for _, y, _, h in glyphs)+6
        if x0 < 0 or y0 < 0 or x1 > patch.shape[1] or y1 > patch.shape[0]:
            return None
        pattern = (r"[1-9][0-9]{2}[ ,.，]?[0-9]{3}" if triplets else
                   r"(?:[1-9][0-9]{6}|[1-9](?:[ ,.，][0-9]{3}){2})")
        reads = []
        for view in (patch, white):
            try:
                rows = self.provider.recognize_line_image(view[y0:y1, x0:x1].copy())
            except (OCRError, cv2.error, OSError, ValueError):
                return None
            if (len(rows) != 1 or not max(.98, self.ocr_config.confidence_threshold) <= rows[0].confidence <= 1
                    or not re.fullmatch(pattern, rows[0].text.strip())
                    or re.sub(r"\D", "", rows[0].text) != digits):
                return None
            reads.append(dict(digits=digits, confidence=rows[0].confidence))
        return digits, groups, reads

    def _double_loot(self, native, name, icon_top):
        return self._icon_run(native, name, icon_top, double=True)

    def _icon_run(self, native, name, icon_top, *, double):
        """Check the number of isolated glyphs against two independent line reads."""
        import cv2
        read = getattr(self.provider, "recognize_line_image", None)
        top = {"gold": 181, "elixir": 264, "dark_elixir": 342}[name]
        if not callable(read) or abs(icon_top*2-top)>10:
            return None
        patch = native[top:top+48, 121:395]
        if double:
            mask = cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), (19, 60, 190), (34, 255, 255))
        else:
            mask = cv2.inRange(patch, (191, 191, 191), (255, 255, 255))
        strokes = []
        bounds = []
        for x, y, w, h, area in sorted(map(tuple, cv2.connectedComponentsWithStats(mask)[2][1:])):
            if h < 20 or area < 90:
                continue
            if strokes and x-sum(strokes[-1])>26:
                if not double:
                    return None
                break
            if not (0 < x and x+w < 255 and (5 if double else 2) <= y <= 14 and 7 <= w <= 34 and 24 <= h <= 36):
                return None
            strokes.append((int(x), int(w)))
            bounds.append((int(y), int(y+h)))
        if not 1 <= len(strokes) <= 7 or strokes[0][0]>20:
            return None
        right = sum(strokes[-1])+7
        reads = []
        for view in (patch, mask):
            rows = read(view[:, :right])
            if len(rows) != 1 or not max(.9, self.ocr_config.confidence_threshold) <= rows[0].confidence <= 1:
                return None
            digits = rows[0].text.replace(" ", "")
            if (double and name == "dark_elixir" and len(strokes) == 4 and reads
                    and re.fullmatch(r"[1-9]-[0-9]{3}", digits) and reads[0]["confidence"] >= .98
                    and digits.replace("-", "") == reads[0]["digits"]):
                # The black/yellow boundary can turn a thousands gap into a dash.
                # Require the visible 1+3 geometry and two new exact, high-confidence reads.
                gaps = [b[0] - sum(a) for a, b in zip(strokes, strokes[1:])]
                y0, y1 = min(t for t, b in bounds), max(b for t, b in bounds)
                x0 = strokes[0][0] - 7
                if (not 10 <= gaps[0] <= 22 or any(not 1 <= g <= 8 for g in gaps[1:])
                        or x0 < 0 or y0 < 7 or y1+7 > patch.shape[0] or y1-y0 > 36):
                    return None
                digits = reads[0]["digits"]
                reads = []
                for tight in (patch, mask):
                    again = read(tight[y0-7:y1+7, x0:right].copy())
                    if (len(again) != 1 or again[0].text.strip() != digits
                            or not max(.98, self.ocr_config.confidence_threshold) <= again[0].confidence <= 1):
                        return None
                    reads.append(dict(digits=digits, confidence=again[0].confidence))
                break
            if (not re.fullmatch("0|[1-9][0-9]*", digits) or len(digits)!=len(strokes)
                    or reads and reads[0]["digits"]!=digits):
                return None
            reads.append(dict(digits=digits, confidence=rows[0].confidence))
        return dict(text=digits, confidence=min(r["confidence"] for r in reads),
                    bbox=[61, top//2, (121+right)//2, top//2+24], native_reads=reads,
                    layout="double_loot_yellow" if double else "regular_loot")

    def _confirm_scout_amount(self, image, box, original, *, trim=False, grouped_gold=False):
        """Resolve a weak, icon-anchored scout amount before filtering or comparing targets."""
        import cv2
        import numpy as np

        read = getattr(self.provider, "recognize_line_image", None)
        if not callable(read):
            return None
        l, t, r, b = (2*n for n in box)
        patch = image[t:b, l:r]
        white = (patch.min(axis=2) > 195).astype(np.uint8) * 255
        glyphs = sorted((int(x), int(y), int(w), int(h))
                        for x, y, w, h, area in cv2.connectedComponentsWithStats(white)[2][1:]
                        if h >= 20 and area >= 100)
        if (not 1 <= len(glyphs) <= 9 or len(glyphs) != len(re.sub(r"\D", "", original.text))
                or glyphs[0][0] > (24 if trim else 36)
                or any(not (0 < x and x+w < r-l and 0 < y and y+h < b-t and 7 <= w <= 34 and 24 <= h <= 36)
                       for x, y, w, h in glyphs)
                or any(not 0 <= x-a-w <= 25 or abs(y-z) > 5
                       for (a, z, w, _), (x, y, _, _) in zip(glyphs, glyphs[1:]))):
            return None
        if trim:
            x, _, w, _ = glyphs[-1]
            patch, white = patch[:, :x+w+12], white[:, :x+w+12]
        reads = []
        partial_groups = 0
        color_dash = False
        for view in (patch, white):
            if color_dash:
                # Bound the independent binary read by the actual glyphs. Full
                # OCR boxes can vary by a few pixels on successive frames.
                left = glyphs[0][0]-6
                right = glyphs[-1][0]+glyphs[-1][2]+6
                top = min(y for _, y, _, _ in glyphs)-6
                bottom = max(y+h for _, y, _, h in glyphs)+6
                if left < 0 or top < 0 or right > view.shape[1] or bottom > view.shape[0]:
                    return None
                view = view[top:bottom, left:right].copy()
            try:
                rows = read(view)
            except (OCRError, cv2.error, OSError, ValueError):
                return None
            if len(rows) != 1 or not max(.90, self.ocr_config.confidence_threshold) <= rows[0].confidence <= 1:
                return None
            raw = rows[0].text.strip()
            if not reads:
                first_raw = raw
            if not re.fullmatch(r"(?:0|[1-9][0-9]*|[1-9][0-9]{0,2}(?:[ ,.，][0-9]{3})+)", raw):
                # A single missing separator in a seven-to-nine digit amount.
                # Keep only a correctly positioned thousands/millions boundary,
                # with an independent complete read and the original agreeing.
                if (not reads and self.client_version == "19.32.21" and not trim
                        and re.fullmatch(r"[1-9][0-9]{3}-[0-9]{3}", raw)):
                    color_dash = True
                elif not re.fullmatch(r"(?:[1-9][0-9]{3,5}[ ,.，][0-9]{3}|[1-9][0-9]{0,2}[ ,.，][0-9]{6})", raw):
                    return None
                partial_groups += 1
            digits = re.sub(r"\D", "", raw)
            if len(digits) != len(glyphs) or reads and reads[0]["digits"] != digits:
                return None
            reads.append(dict(digits=digits, confidence=rows[0].confidence))
        confidence = min(row["confidence"] for row in reads)
        if (trim and not partial_groups and .95 <= reads[0]["confidence"] < .98
                and reads[1]["confidence"] >= .98 and .80 <= original.confidence < .90
                and re.fullmatch(r"[1-9][0-9]{3,8}[^\W\d_]{1,2}", original.text.strip())
                and re.sub(r"\D", "", original.text) == digits):
            # A noisy wide crop may include scenery beyond the digit row.
            # Both full-row reads must already agree on every digit. Verify
            # the complete glyph extent in colour and binary at full quality.
            left = min(x for x, _, _, _ in glyphs) - 6
            top = min(y for _, y, _, _ in glyphs) - 6
            right = max(x+w for x, _, w, _ in glyphs) + 6
            bottom = max(y+h for _, y, _, h in glyphs) + 6
            if left < 0 or top < 0 or right > patch.shape[1] or bottom > patch.shape[0]:
                return None
            for view in (patch, white):
                try:
                    rows = read(view[top:bottom, left:right].copy())
                except (OCRError, cv2.error, OSError, ValueError):
                    return None
                if (len(rows) != 1 or not max(.98, self.ocr_config.confidence_threshold) <= rows[0].confidence <= 1
                        or not re.fullmatch(r"(?:[1-9][0-9]*|[1-9][0-9]{0,2}(?:[ ,.，][0-9]{3})+)",
                                            rows[0].text.strip())
                        or re.sub(r"\D", "", rows[0].text) != digits):
                    return None
                reads.append(dict(digits=digits, confidence=rows[0].confidence, crop="glyphs"))
            confidence = min(row["confidence"] for row in reads[2:])
        if color_dash:
            # A bright background between triplets can look like a dash. A
            # dashed string never supplies an amount. Require blank glyph gaps,
            # two clean binary rows and both independent reads of every group.
            if (partial_groups != 1 or not .90 <= original.confidence <= 1 or reads[1]["confidence"] < .98
                    or not re.fullmatch(r"[1-9][0-9]{3}[ -][0-9]{3}", original.text.strip())
                    or not re.fullmatch(r"[1-9](?: [0-9]{3}){2}", raw)
                    or int(digits) != parse_resource_number(original.text)):
                return None
            checked = self._digit_groups(patch, white, glyphs)
            if checked is None or checked[0] != digits:
                return None
            left, right = glyphs[0][0]-4, glyphs[-1][0]+glyphs[-1][2]+4
            top = min(y for _, y, _, _ in glyphs)-4
            bottom = max(y+h for _, y, _, h in glyphs)+4
            strict = (patch[top:bottom, left:right].min(axis=2) > 220).astype(np.uint8)*255
            try:
                rows = read(strict)
            except (OCRError, cv2.error, OSError, ValueError):
                return None
            if (len(rows) != 1 or not max(.98, self.ocr_config.confidence_threshold) <= rows[0].confidence <= 1
                    or not re.fullmatch(r"[1-9](?: [0-9]{3}){2}|[1-9][0-9]{6}", rows[0].text.strip())
                    or rows[0].text.strip().replace(" ", "") != digits):
                return None
            reads.append(dict(digits=digits, confidence=rows[0].confidence, crop="strict"))
            reads.extend(dict(group, crop="triplet" if len(group["digits"]) == 3 else "leading")
                         for group in checked[1])
            confidence = min(row["confidence"] for row in reads[1:])
        elif (grouped_gold and self.client_version == "19.32.21" and not trim and partial_groups == 1
              and .90 <= original.confidence < .95 and .90 <= reads[0]["confidence"] < .95
              and reads[1]["confidence"] >= .95 and first_raw == original.text.strip()
              and re.fullmatch(r"[1-9][0-9]{3} [0-9]{3}", first_raw)
              and re.fullmatch(r"[1-9](?: [0-9]{3}){2}", raw)):
            # Both wide reads agree on all seven digits, but the colour crop
            # lost a space. Neither weak reading can authorize the amount.
            checked = self._complete_grouped_row(patch, white, glyphs)
            if checked is None or checked[0] != digits:
                return None
            reads.extend(dict(row, crop="group") for row in checked[1])
            reads.extend(dict(row, crop="glyphs") for row in checked[2])
            confidence = min(row["confidence"] for row in reads[2:])
        elif partial_groups and (partial_groups != 1 or confidence < .95 or original.confidence < .90
                                 or int(digits) != parse_resource_number(original.text)):
            return None
        if int(digits) != parse_resource_number(original.text) and (original.confidence >= .90 or confidence < .98):
            return None
        return OCRText(digits, confidence, original.bbox), reads

    def _native_amount(self, path, center, right, *, hud=False, double=False):
        """Count bright glyphs next to a verified HUD/loot icon before line OCR."""
        import cv2
        import numpy as np
        read = getattr(self.provider, "recognize_line", None)
        if not callable(read) or not path.is_file():
            return None
        image = read_frame(path, cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (1440, 2560):
            return None
        height = 24 if hud else 32
        left = right - (440 if hud else 375)
        crop = image[center-height:center+height, left:right]
        if double and not hud:
            mask = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), (19, 60, 190), (34, 255, 255))
        else:
            mask = (crop.min(axis=2) > 215).astype(np.uint8)
        boxes = sorted((int(x), int(w)) for x, _, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]
                       if height < h < height * 2 and 7 <= w <= height * 1.5 and area > 160)
        if not 1 <= len(boxes) <= 9:
            return None
        start, end = left + boxes[0][0], left + sum(boxes[-1])
        # Adjacent sloped 7 and 4 glyphs can overlap by one column while
        # remaining two disconnected components. Still require two full reads.
        min_gap = -1 if hud and len(boxes) == 8 and self.client_version == "19.32.21" else 0
        if not 2 <= right - end <= 28 or any(not min_gap <= x - a - w <= 25
                                              for (a, w), (x, _) in zip(boxes, boxes[1:])):
            return None
        readings = []
        for pad in (4, 10, 7):
            region = (start-pad, center-height+2, end+pad, center+height-2)
            rows = read(path, region)
            if len(rows) != 1 or not max(.9, self.ocr_config.confidence_threshold) <= rows[0].confidence <= 1:
                continue
            digits = re.sub(r"\s", "", rows[0].text)
            if len(digits) != len(boxes) or not re.fullmatch("0|[1-9][0-9]*", digits):
                continue
            if readings and readings[0].text != digits:
                return None
            readings.append(OCRText(digits, rows[0].confidence, region))
            if len(readings) == 2:
                item = min(readings, key=lambda row: row.confidence)
                return self._baseline_result(item, (2560, 1440)), {
                    "digit_count": len(boxes), "native_reads": [asdict(row) for row in readings]}
        return None

    def _settlement_observation(
        self, path: Path, texts: list[OCRText], resolution: tuple[int, int],
    ) -> dict[str, object]:
        import cv2
        import numpy as np

        image = cv2.resize(read_frame(path, cv2.IMREAD_COLOR), (1280, 720), interpolation=cv2.INTER_AREA)
        resources = ("gold", "elixir", "dark_elixir")
        loot = {name: None for name in resources}
        bonus = {name: None for name in resources}
        evidence: dict[str, object] = {"loot": {}, "bonus": None, "percentage": None, "stars": None}
        icons = {}
        icon_scores = {}
        for name in resources:
            template_path = Path(__file__).resolve().parents[2] / "assets/templates" / f"settlement_{name}.png"
            if not template_path.is_file():
                continue
            template = read_template(template_path)
            if template is None:
                continue
            mask = None
            if name == "dark_elixir":
                # This observed 41x45 drop has transparent corners over the map.
                # Compare its opaque body, preserving the full box for row geometry.
                mask = np.zeros(template.shape[:2], dtype=np.uint8)
                cv2.ellipse(mask, (21, 26), (14, 16), 0, 0, 360, 255, -1)
            scores = cv2.matchTemplate(image[290:455, 655:735], template, cv2.TM_CCOEFF_NORMED, mask=mask)
            scores[~np.isfinite(scores)] = -1
            _, score, _, location = cv2.minMaxLoc(scores)
            comparison = "opaque_drop_body" if mask is not None else "full_template"
            if (self.client_version == "19.32.21" and name in {"gold", "elixir"}
                    and .84 <= score < .9 and template.shape[:2] == (45, 41)):
                # Transparent corners pick up buildings. The opaque centre
                # must independently nominate the same row and position.
                body = np.zeros(template.shape[:2], dtype=np.uint8)
                cv2.ellipse(body, (20, 22), (17, 18), 0, 0, 360, 255, -1)
                refined = cv2.matchTemplate(image[290:455, 655:735], template, cv2.TM_CCOEFF_NORMED, mask=body)
                refined[~np.isfinite(refined)] = -1
                _, peak, _, point = cv2.minMaxLoc(refined)
                if peak >= .94 and point == location:
                    score, scores, comparison = peak, np.maximum(scores, refined), "opaque_loot_body"
            icon_scores[name] = float(score)
            if score < .9:
                continue
            x, y = location
            # Multiple separated matches could be a bonus/changed layout. Refuse an
            # ambiguous icon rather than bind its numeric value to the wrong row.
            other_scores = scores.copy()
            other_scores[max(0, y - 25):y + 26, :] = -1
            if float(other_scores.max()) >= .9:
                continue
            box = (x + 655, y + 290, x + 655 + template.shape[1], y + 290 + template.shape[0])
            icons[name] = {"bbox_at_1280x720": box, "confidence": float(score), "template": str(template_path),
                           "comparison": comparison}
        for name, icon in icons.items():
            left, top, right, bottom = icon["bbox_at_1280x720"]
            roi = (left - 195, top - 4, left - 2, bottom + 2)

            def amount(item: OCRText) -> int | None:
                if (not math.isfinite(item.confidence) or not max(.9, self.ocr_config.confidence_threshold) <= item.confidence <= 1
                        or item.bbox is None or not self._in_observed_roi(item, roi)):
                    return None
                number_box = scale_box(item.bbox, from_resolution=self.baseline_resolution,
                                       to_resolution=(1280, 720))
                # The map remains visible behind settlement. Small troop/hero
                # levels can fall inside the broad OCR row, but a loot amount
                # ends immediately to the left of its resource icon.
                if not 0 <= left - number_box[2] <= 20 or number_box[3] - number_box[1] < 12:
                    return None
                return parse_resource_number(item.text)

            if self.client_version == "19.32.21" and resolution == (2560, 1440):
                double = any(row.bbox and row.text.strip()=="2倍" and row.confidence>=.9
                             and 750<=row.bbox[0]<row.bbox[2]<=840
                             and abs(sum(row.bbox[1::2])-top-bottom)<=20 for row in texts)
                native = self._native_amount(path, top + bottom, 2 * left - 8, double=double)
                if native and amount(native[0]) is not None:
                    item, proof = native
                    loot[name] = amount(item)
                    evidence["loot"][name] = {**asdict(item), **proof, "source": "native_digits",
                                              "resource_icon": icon}
                    continue
            candidates = [item for item in texts if amount(item) is not None]
            source = "full_ocr"
            if not candidates:
                read_line = getattr(self.provider, "recognize_line", None)
                if read_line is not None:
                    from .settlement import locate_number_line

                    # Line OCR reports the requested crop as its bbox. The broad
                    # row crop cannot prove that its text came from the amount
                    # beside this icon; only localized glyphs can do that.
                    tight_roi = locate_number_line(image, roi)
                    if tight_roi is not None:
                        native_roi = scale_box(tight_roi, from_resolution=(1280, 720), to_resolution=resolution)
                        line = [self._baseline_result(item, resolution) for item in read_line(path, native_roi)]
                        candidates = [item for item in line if amount(item) is not None]
                        source = "glyph_line_roi"
                    if (not candidates and name == "gold"
                            and self.client_version == "18.647.2"
                            and any(normalize_label(item.text) == "失败" for item in texts)
                            and any(normalize_label(item.text) == "领取奖励" for item in texts)):
                        # The first bright gold digit on this claim layout lies
                        # just outside the tight white-component box. Keep the
                        # pixel-localized row, but reread its full icon-anchored
                        # current line rather than repairing the OCR string.
                        wide_roi = (left - 127, top, left - 4, bottom - 4)
                        wide_glyph_roi = locate_number_line(image, wide_roi)
                        if (wide_glyph_roi is not None
                                and wide_roi[0] <= wide_glyph_roi[0] < wide_glyph_roi[2] <= wide_roi[2]
                                and wide_roi[1] <= wide_glyph_roi[1] < wide_glyph_roi[3] <= wide_roi[3]):
                            native_roi = scale_box(wide_roi, from_resolution=(1280, 720), to_resolution=resolution)
                            wide_line = [self._baseline_result(item, resolution)
                                         for item in read_line(path, native_roi)]
                            candidates = [item for item in wide_line if amount(item) is not None]
                            source = "current_claim_icon_anchored_full_glyph_line_roi"
            if len(candidates) == 1:
                item = candidates[0]
                loot[name] = amount(item)
                evidence["loot"][name] = {**asdict(item), "source": source, "resource_icon": icon}
                if source == "current_claim_icon_anchored_full_glyph_line_roi":
                    evidence["loot"][name]["line_roi_at_1280x720"] = wide_roi
                    evidence["loot"][name]["localized_glyph_roi_at_1280x720"] = wide_glyph_roi
        percentages = [item for item in texts if self._in_observed_roi(item, (570, 95, 715, 145))
                       and re.fullmatch(r"\s*\d{1,3}\s*[%％]\s*", item.text)]
        percentage = None
        if percentages:
            item = max(percentages, key=lambda candidate: candidate.confidence)
            value = int(re.sub(r"\D", "", item.text))
            if 0 <= value <= 100:
                percentage, evidence["percentage"] = value, asdict(item)
        anchors = {}
        for name, labels, roi in (
            ("defeat", {"失败", "defeat"}, (545, 175, 745, 260)),
            ("victory", {"胜利", "victory"}, (545, 175, 745, 260)),
            ("received", {"您得到了", "您得到", "lootgained"}, (555, 275, 730, 330)),
            ("losses", {"损耗的部队", "损耗部队"}, (550, 450, 735, 495)),
            ("return", {"回营", "returnhome"}, (520, 570, 760, 675)),
            ("claim", {"领取奖励"}, (525, 580, 760, 660)),
        ):
            matches = []
            for item in texts:
                if not self._in_observed_roi(item, roi):
                    continue
                label = normalize_label(item.text)
                # Current OCR appends d/nd to the Chinese received title in this ROI.
                if label in labels or (name == "received" and re.fullmatch(r"您得到了?(?:d|nd)", label)):
                    matches.append(item)
            if matches:
                anchors[name] = asdict(max(matches, key=lambda item: item.confidence))
        if (self.client_version == "19.32.21" and anchors.keys() == {"defeat", "received", "return"}
                and callable(getattr(self.provider, "recognize_line", None))):
            # A clan name or a background stroke can join the foreground
            # label. Neither authorizes the layout without an exact reread.
            merged = [item for item in texts if self._in_observed_roi(item, (550, 450, 735, 495))
                      and ((.95 <= item.confidence <= 1
                            and re.fullmatch(r"[a-z]+损耗的部队", normalize_label(item.text)))
                           or (.9 <= item.confidence <= 1 and normalize_label(item.text) == "损耗的部队一"))]
            if len(merged) == 1:
                roi = (589, 463, 692, 486)
                native = scale_box(roi, from_resolution=(1280, 720), to_resolution=resolution)
                reads = self.provider.recognize_line(path, native)
                if (len(reads) == 1 and reads[0].bbox == native and .95 <= reads[0].confidence <= 1
                        and normalize_label(reads[0].text) == "损耗的部队"):
                    anchors["losses"] = {**asdict(self._baseline_result(reads[0], resolution)),
                                         "source": "current_title_line_roi", "frame": str(path),
                                         "line_roi_at_1280x720": roi}
        if ("received" not in anchors and {"defeat", "losses", "return"} <= anchors.keys()
                and "victory" not in anchors):
            # In the current two-row defeat layout, a clan name behind the title
            # can be merged into the same OCR box. Read only the foreground title
            # from this frame; an arbitrary ASCII suffix is not a valid anchor.
            merged_titles = [item for item in texts if item.bbox is not None
                             and math.isfinite(item.confidence)
                             and max(.9, self.ocr_config.confidence_threshold) <= item.confidence <= 1
                             and self._in_observed_roi(item, (555, 275, 730, 330))
                             and re.fullmatch(r"(?:您得到了?[a-z]+|[a-z]+您得到了?)", normalize_label(item.text))]
            read_line = getattr(self.provider, "recognize_line", None)
            if len(merged_titles) == 1 and callable(read_line):
                box = scale_box(merged_titles[0].bbox, from_resolution=self.baseline_resolution,
                                to_resolution=(1280, 720))
                prefix = re.fullmatch(r"[a-z]+您得到了?", normalize_label(merged_titles[0].text))
                aligned = (555 <= box[0] < 595 and 665 <= box[2] <= 675 if prefix else
                           595 <= box[0] <= 604 and 667 < box[2] <= 730)
                if aligned and 300 <= box[1] <= 307 and 323 <= box[3] <= 330:
                    roi = (597, 302, 667, 328)
                    native_roi = scale_box(roi, from_resolution=(1280, 720), to_resolution=resolution)
                    line = [self._baseline_result(item, resolution) for item in read_line(path, native_roi)]
                    evidence["received_title_recheck"] = {
                        "frame": str(path), "line_roi_at_1280x720": roi,
                        "merged_full_ocr": asdict(merged_titles[0]), "readings": [asdict(item) for item in line],
                    }
                    if len(line) == 1:
                        item = line[0]
                        line_box = None if item.bbox is None else scale_box(
                            item.bbox, from_resolution=self.baseline_resolution, to_resolution=(1280, 720))
                        if (line_box == roi and math.isfinite(item.confidence)
                                and max(.9, self.ocr_config.confidence_threshold) <= item.confidence <= 1
                                and normalize_label(item.text) in {"您得到了", "您得到"}):
                            anchors["received"] = {**asdict(item), "source": "current_title_line_roi",
                                                   "frame": str(path), "line_roi_at_1280x720": roi}
        stars = 0 if "defeat" in anchors and "victory" not in anchors and percentage is not None and percentage < 50 else None
        if stars == 0:
            evidence["stars"] = {"source": "explicit_defeat_result", "result": anchors["defeat"]}
        if "victory" in anchors and "defeat" not in anchors:
            from .settlement import recognize_earned_stars

            star_result = recognize_earned_stars(image, client_version=self.client_version,
                                                 percentage=percentage)
            stars = star_result["count"]
            evidence["stars"] = {"source": "explicit_victory_star_shapes", "result": anchors["victory"],
                                 **star_result["evidence"]}
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        separator_rows = []
        # The one-pixel translucent separators fragment under Canny on busy maps.
        # Verify their long, locally brighter horizontal ridge directly instead.
        for y in range(322, 457):
            line = gray[y:y + 2, 340:940].max(axis=0)
            above = gray[y - 4:y - 2, 340:940].mean(axis=0)
            below = gray[y + 3:y + 5, 340:940].mean(axis=0)
            # The current two-row defeat has a real gold divider whose ridge
            # covers 72% of this span against a busy map; the old 75% gate
            # discarded that row and invalidated the otherwise anchored layout.
            if float(((line - np.maximum(above, below)) > 40).mean()) >= .7:
                separator_rows.append(y)
        row_groups = []
        for y in sorted(set(separator_rows)):
            if row_groups and y - row_groups[-1][-1] <= 5:
                row_groups[-1].append(y)
            else:
                row_groups.append([y])
        separators = [sum(group) / len(group) for group in row_groups]
        ordered_icons = sorted(icons, key=lambda name: icons[name]["bbox_at_1280x720"][1])
        icon_rows = [icons[name]["bbox_at_1280x720"] for name in ordered_icons]
        rows_complete = len(separators) == len(icon_rows) and all(
            abs(row[3] - separator) <= 5 for row, separator in zip(icon_rows, separators)
        )
        bonus_marker = any(any(word in item.text.lower() for word in ("奖励", "bonus", "额外")) for item in texts)
        layout = None
        complete_result = len(anchors) == 4 and stars == 0 and rows_complete and not bonus_marker
        if complete_result and ordered_icons == list(resources) and all(value is not None for value in loot.values()):
            layout = "regular_defeat_three_rows_v1"
        elif ({"defeat", "received", "losses", "claim"} == anchors.keys()
              and stars == 0 and rows_complete and ordered_icons == list(resources)
              and all(value is not None for value in loot.values())
              and not any(("bonus" in item.text.lower() or "额外" in item.text or
                           ("奖励" in item.text and normalize_label(item.text) != "领取奖励"))
                          for item in texts)):
            layout = "defeat_with_claim_three_rows_v1"
        elif (complete_result and ordered_icons == ["gold", "elixir"]
              and all(loot[name] is not None for name in ("gold", "elixir"))
              and icon_scores.get("dark_elixir", 1) < .75
              and abs(icon_rows[0][1] - 332) <= 4 and abs(icon_rows[1][1] - 385) <= 4):
            layout = "regular_defeat_gold_elixir_only_v1"
            # The settled two-row layout omits unearned dark elixir. This provisional
            # zero is valid for success only after combat's exact inventory reconciliation.
            loot["dark_elixir"] = 0
            evidence["loot"]["dark_elixir"] = {
                "source": "verified_absent_resource_row_layout", "layout": layout,
                "requires_inventory_reconciliation": True, "resource_icon_scores": icon_scores,
                "anchors": anchors, "separator_rows": separators,
            }
        if layout is not None:
            bonus = {name: 0 for name in resources}
            evidence["bonus"] = {"source": "verified_no_bonus_layout", "layout": layout,
                                 "requires_inventory_reconciliation": True,
                                 "anchors": anchors, "separator_rows": separators}
        event_reward = None
        if layout == "defeat_with_claim_three_rows_v1":
            labels = [item for item in texts if normalize_label(item.text) == "酸腐圣水"
                      and math.isfinite(item.confidence) and item.confidence >= .95
                      and self._in_observed_roi(item, (265, 355, 370, 395))]
            amounts = [item for item in texts if re.fullmatch(r"\d+", item.text.strip())
                       and math.isfinite(item.confidence) and item.confidence >= .95
                       and self._in_observed_roi(item, (290, 382, 360, 425))]
            hsv = cv2.cvtColor(image[388:422, 260:300], cv2.COLOR_BGR2HSV)
            teal_fraction = float(((hsv[:, :, 0] >= 75) & (hsv[:, :, 0] <= 105)
                                   & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 100)).mean())
            if len(labels) == len(amounts) == 1 and teal_fraction >= .2:
                event_reward = {"kind": "acid_elixir", "amount": int(amounts[0].text),
                                "inventory_verified": False, "formal_acceptance": False,
                                "label": asdict(labels[0]), "number": asdict(amounts[0]),
                                "teal_icon_fraction": teal_fraction,
                                "frame": str(path), "frame_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        evidence["event_reward"] = event_reward
        if {"victory", "received", "losses"} <= anchors.keys() and ({"return", "claim"} & anchors.keys()) and "defeat" not in anchors:
            bonus, bonus_evidence = self._settlement_bonus(path, image, texts, resolution)
            evidence["bonus"] = bonus_evidence
            if (stars is not None and rows_complete and ordered_icons == list(resources)
                    and all(value is not None for value in (*loot.values(), *bonus.values()))):
                layout = "victory_with_bonus_three_rows_v1"
        evidence["resource_icons"] = icons
        evidence["resource_icon_scores"] = icon_scores
        evidence["anchors"] = anchors
        evidence["separator_rows"] = separators
        evidence["layout"] = layout
        return {"loot": loot, "bonus": bonus, "percentage": percentage, "stars": stars,
                "event_reward": event_reward, "evidence": evidence}

    def _settlement_bonus(self, path: Path, image, texts: list[OCRText], resolution: tuple[int, int]) -> tuple[dict, dict]:
        from .settlement import recognize_bonus_icons

        values = {name: None for name in ("gold", "elixir", "dark_elixir")}
        evidence = {"source": "explicit_bonus_panel", "marker": None, "resources": {}}
        markers = [item for item in texts if self._in_observed_roi(item, (895, 305, 1025, 350))
                   and math.isfinite(item.confidence) and .9 <= item.confidence <= 1
                   and re.fullmatch(r"(?:[0-9]{1,3}[%％])?(?:奖励|bonus)", normalize_label(item.text))]
        if len(markers) != 1:
            return values, evidence
        evidence["marker"] = asdict(markers[0])
        for name, icon in recognize_bonus_icons(image).items():
            left, top, right, bottom = icon["bbox_at_1280x720"]
            roi = (left - 130, top - 3, left - 1, bottom + 2)

            def amount(item: OCRText) -> int | None:
                if (not math.isfinite(item.confidence) or not .9 <= item.confidence <= 1
                        or not self._in_observed_roi(item, roi)):
                    return None
                text = item.text.strip()
                return parse_resource_number(text[1:].strip()) if text.startswith(("+", "＋")) else None

            if self.client_version == "19.32.21" and resolution == (2560, 1440):
                native = self._native_amount(path, top + bottom, 2 * left - 8)
                if native and amount(native[0]) is not None:
                    item, proof = native
                    loot[name] = amount(item)
                    evidence["loot"][name] = {**asdict(item), **proof, "source": "native_digits",
                                              "resource_icon": icon}
                    continue
            candidates = [item for item in texts if amount(item) is not None]
            source = "full_ocr"
            if not candidates:
                read_line = getattr(self.provider, "recognize_line", None)
                if read_line is not None:
                    native_roi = scale_box(roi, from_resolution=(1280, 720), to_resolution=resolution)
                    line = [self._baseline_result(item, resolution) for item in read_line(path, native_roi)]
                    candidates = [item for item in line if amount(item) is not None]
                    source = "line_roi"
            if len(candidates) == 1:
                item = candidates[0]
                values[name] = amount(item)
                evidence["resources"][name] = {**asdict(item), "source": source, "resource_icon": icon}
        return values, evidence

    def _selected_electro_count(self, path, image, resolution, box, count, identity):
        """Recheck a clipped x1 only when the selected card has ink beyond the OCR box."""
        import cv2
        import numpy as np
        from .battle_vision import selected_card_bbox

        if (self.client_version != "19.32.21" or identity.get("unit_id") != "electro_dragon"
                or not re.fullmatch(r"[xX×]\s*1", count.text.strip())):
            return count, None
        left, top, right, bottom = scale_box(
            count.bbox, from_resolution=self.baseline_resolution, to_resolution=(1280, 720))
        if not (12 <= box[2] - right <= 25 and 24 <= right - left <= 42
                and 585 <= top <= 597 and 611 <= bottom <= 621):
            return count, None
        selected = selected_card_bbox(path, box)
        if selected is None:
            return count, None
        # Exclude the white selection rim. A genuine single digit has no
        # digit-sized white component to the right of its full-frame box.
        _, y, end, _ = selected
        x1 = end - 5
        if x1 <= right:
            return count, None
        tail = cv2.cvtColor(image[y + 4:y + 22, right:x1], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(tail, np.array([0, 0, 190]), np.array([180, 95, 255]))
        stats = cv2.connectedComponentsWithStats(mask)[2][1:]
        if not any(w >= 7 and h >= 10 and area >= 60 for _, _, w, h, area in stats):
            return count, None
        reader = getattr(self.provider, "recognize_line", None)
        if (not callable(reader) or identity.get("version_verified") is not True
                or identity.get("template_client_version") != self.client_version
                or not .97 <= identity["confidence"] <= 1):
            return None, None
        rois = [(end - 60, y, end - 2, y + 28), (end - 56, y + 1, end - 3, y + 27)]
        if any(x0 < box[0] or x0 > left or x1 > box[2] for x0, _, x1, _ in rois):
            return None, None
        native = [scale_box(roi, from_resolution=(1280, 720), to_resolution=resolution) for roi in rois]
        readings = []
        for roi in native:
            try:
                line = reader(path, roi)
            except OCRError:
                return None, None
            if (not isinstance(line, list) or len(line) != 1 or not isinstance(line[0], OCRText)
                    or line[0].bbox != roi or not max(.97, self.ocr_config.confidence_threshold) <= line[0].confidence <= 1
                    or not re.fullmatch(r"[xX×]10", line[0].text.strip())):
                return None, None
            readings.append(line[0])
        return self._baseline_result(readings[0], resolution), {
            "source": "selected_electro_header", "frame": str(path), "clipped": asdict(count),
            "selected_at_1280x720": list(selected), "native_rois": native,
            "readings": [asdict(item) for item in readings]}

    def _battle_observation(self, path: Path, texts: list[OCRText], scene: str) -> dict[str, object]:
        # Only template matching runs in workers. OCR, card arbitration and
        # all state changes stay on the caller, with no work across frames.
        with ThreadPoolExecutor(max_workers=4) as pool:
            return self._battle_details(path, texts, scene, pool)

    def _battle_details(self, path: Path, texts: list[OCRText], scene: str, pool) -> dict[str, object]:
        import cv2
        import numpy as np

        timers = [item for item in texts if self._in_observed_roi(item, (530, 30, 750, 95)) and parse_countdown(item.text) is not None]
        timer = max(timers, key=lambda item: item.confidence) if timers else None
        original = read_frame(path, cv2.IMREAD_COLOR)
        resolution = (original.shape[1], original.shape[0])
        image = cv2.resize(original, (1280, 720), interpolation=cv2.INTER_AREA)
        count_texts = list(texts)
        local_count_proofs: dict[OCRText, dict[str, object]] = {}
        local_count_conflicts: set[OCRText] = set()
        threshold = max(.9, self.ocr_config.confidence_threshold)
        line_reader = getattr(self.provider, "recognize_line_image", None)
        if self.client_version in {"18.647.2", "19.32.21"} and callable(line_reader):
            for anchor in texts:
                if (anchor.bbox is None or type(anchor.confidence) not in (int, float)
                        or not math.isfinite(anchor.confidence)
                        or not self.ocr_config.confidence_threshold <= anchor.confidence < threshold
                        or not self._in_observed_roi(anchor, (60, 588, 1230, 627))
                        or not re.fullmatch(r"[xX×]\s*[1-9][0-9]*", anchor.text.strip())):
                    continue
                left, top, right, bottom = scale_box(
                    anchor.bbox, from_resolution=self.baseline_resolution, to_resolution=(1280, 720))
                if not (15 <= right - left <= 60 and 18 <= bottom - top <= 40):
                    continue
                roi = (max(0, left - 6), max(585, top - 6), min(1280, right + 6), min(632, bottom + 6))
                x0, y0, x1, y1 = roi
                if not (20 <= x1 - x0 <= 72 and 20 <= y1 - y0 <= 47):
                    continue
                try:
                    reads = line_reader(image[y0:y1, x0:x1])
                except OCRError:
                    continue
                if not isinstance(reads, list) or len(reads) != 1:
                    continue
                local = reads[0]
                if (not isinstance(local, OCRText) or type(local.confidence) not in (int, float)
                        or not math.isfinite(local.confidence) or not threshold <= local.confidence <= 1
                        or not re.fullmatch(r"[xX×]\s*[1-9][0-9]*", local.text.strip())):
                    continue
                proof = OCRText(local.text, local.confidence, anchor.bbox)
                strong_near = [item for item in texts if item.bbox is not None
                               and type(item.confidence) in (int, float)
                               and math.isfinite(item.confidence) and threshold <= item.confidence <= 1
                               and self._in_observed_roi(item, roi)]
                if strong_near and all(item.text.strip() == local.text.strip() for item in strong_near):
                    continue  # Existing high-confidence OCR already proves this header.
                count_texts.append(proof)
                local_count_proofs[proof] = {"source": "same_frame_local_header_ocr", "frame": str(path),
                                             "roi": list(roi), "weak_anchor": asdict(anchor)}
                if strong_near:
                    local_count_conflicts.add(proof)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([75, 65, 60]), np.array([170, 255, 255]))
        contours, _ = cv2.findContours(mask[585:720], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        edge_gradient = cv2.Sobel(cv2.cvtColor(image[625:695], cv2.COLOR_BGR2GRAY),
                                  cv2.CV_32F, 1, 0, ksize=3)
        edge_strength = np.median(np.abs(edge_gradient), axis=0)
        edge_direction = np.median(edge_gradient, axis=0)

        def supported_sides(left: int, right: int) -> bool:
            if left < 3 or right > 1277:
                return False
            # The first battle card's left edge meets the screen-side map
            # strip. Its cyan border loses a few pixels against the map in
            # some camera positions, although the independent quantity,
            # edge gradients and closed bottom still locate that card.
            minimum = .70 if left < 30 else .75
            return all(max(float((mask[625:695, start + shift:start + shift + 3] > 0).mean())
                           for shift in (-2, -1, 0, 1, 2)) >= minimum
                       for start in (left, right - 3))

        def colored_bottom(left: int, right: int) -> int | None:
            rows = (mask[699:716, left + 7:right - 7] > 0).mean(axis=1)
            return next((y for y in range(706, 716) if rows[y - 699] < .3
                         and np.all(rows[y - 702:y - 699] >= .8)), None)

        def edge_backed_card(left: int, right: int) -> bool:
            """Recover a bordered card whose moving art masks cyan side pixels.

            This stricter alternative needs both partial colour sides, its own
            opposite-directed long edges, a closed bottom and one exact count
            on the current frame. The count never supplies card identity.
            """
            if left < 3 or right > 1277 or not 80 <= right - left <= 105:
                return False
            sides = [max(float((mask[625:695, start + shift:start + shift + 3] > 0).mean())
                         for shift in (-2, -1, 0, 1, 2)) for start in (left, right - 3)]
            if min(sides) < .4 or edge_direction[left] < 250 or edge_direction[right - 1] > -250:
                return False
            if colored_bottom(left, right) is None:
                return False
            counts = []
            for item in count_texts:
                if (item.bbox is None or not math.isfinite(item.confidence)
                        or not max(.9, self.ocr_config.confidence_threshold) <= item.confidence <= 1
                        or not re.fullmatch(r"[xX×]\s*[0-9]+", item.text.strip())):
                    continue
                box = scale_box(item.bbox, from_resolution=self.baseline_resolution,
                                to_resolution=(1280, 720))
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                if left <= cx <= right and 588 <= cy <= 627:
                    counts.append(item)
            if len(counts) == 1:
                return True
            if counts:
                return False
            # A transient low-confidence quantity should not erase a card
            # with its own borders and a verified versioned portrait. Its
            # quantity remains unknown until a later fresh OCR observation.
            from .unit_catalog import recognize_card_identity

            identities = [recognize_card_identity(
                image, (left, 595, right, 711), kind, surface="battle",
                client_version=self.client_version) for kind in ("troop", "spell")]
            return sum(identity["unit_id"] is not None and
                       isinstance(identity["confidence"], (int, float)) and
                       identity["confidence"] >= .97 for identity in identities) == 1

        for contour in contours:
            left, top, width, height = cv2.boundingRect(contour)
            if not (80 <= width <= 105 and 105 <= height <= 125 and
                    (supported_sides(left, left + width) or edge_backed_card(left, left + width))):
                continue
            boxes.append((left, max(590, top + 585), left + width, min(715, top + 585 + height)))

        # Map colors can join multiple cards below their headers. Recover actual
        # header edges and the bottom border; never divide a connected width into cards.
        headers, _ = cv2.findContours(mask[595:619], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # A cyan siege header can connect to purple hero headers through map
        # colors. Its observed hue separates that header, still requiring borders.
        siege_header = cv2.inRange(hsv[595:619], np.array([75, 65, 60]), np.array([98, 255, 255]))
        siege_header = cv2.morphologyEx(siege_header, cv2.MORPH_OPEN, np.ones((8, 1), dtype=np.uint8))
        siege_headers, _ = cv2.findContours(siege_header, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        headers = list(headers) + list(siege_headers)
        for contour in headers:
            left, top, width, height = cv2.boundingRect(contour)
            right = left + width
            if not (80 <= width <= 105 and height >= 12 and supported_sides(left, right)):
                continue
            if width >= 96:
                # Map colour can extend a header a few pixels into the next
                # card. Use its own strong right-edge gradient and long side
                # border to recover the actual card boundary before overlap
                # filtering, rather than dropping two valid neighbours.
                refined = min(range(max(left + 80, right - 20), right),
                              key=lambda x: edge_direction[x - 1])
                if (refined <= right - 5 and edge_direction[refined - 1] < -150
                        and supported_sides(left, refined)):
                    right = refined
            if any(abs(left - box[0]) <= 4 and abs(right - box[2]) <= 4 for box in boxes):
                continue
            bottom = colored_bottom(left, right)
            if bottom is not None:
                boxes.append((left, top + 595, right, bottom))

        if self.client_version in {"18.647.2", "19.32.21"}:
            # A connected blue toolbar can start a card at the preceding
            # card's *right* border. That edge has the wrong direction, yet
            # its wide coloured contour and count still look plausible.
            # Refine only a complete, independently named troop card with one
            # current strong header, its own opposite long edges and bottom.
            from .unit_catalog import recognize_card_identity

            corrected = []
            for left, top, right, bottom in boxes:
                box = (left, top, right, bottom)
                headers_here = []
                for item in count_texts:
                    if (item.bbox is None or type(item.confidence) not in (int, float) or
                            not math.isfinite(item.confidence) or
                            not threshold <= item.confidence <= 1 or
                            not re.fullmatch(r"[xX×]\s*[1-9][0-9]*", item.text.strip())):
                        continue
                    header = scale_box(item.bbox, from_resolution=self.baseline_resolution,
                                       to_resolution=(1280, 720))
                    center = (header[0] + header[2]) / 2
                    if left < center < right and 588 <= (header[1] + header[3]) / 2 <= 627:
                        headers_here.append(item)
                if not (590 <= top <= 605 and bottom == 711):
                    corrected.append(box)
                    continue
                if len(headers_here) != 1:
                    if edge_direction[left] >= 150:
                        corrected.append(box)
                    continue
                identity = recognize_card_identity(image, box, "troop", surface="battle",
                                                   client_version=self.client_version)
                if (identity.get("unit_id") is None or identity.get("version_verified") is not True or
                        identity.get("template_client_version") != self.client_version or
                        type(identity.get("confidence")) not in (int, float) or
                        not math.isfinite(identity["confidence"]) or identity["confidence"] < .97):
                    if edge_direction[left] >= 150:
                        corrected.append(box)
                    continue
                candidates = []
                for actual_left in range(left, min(left + 11, right - 79)):
                    if (edge_direction[actual_left] < 150 or edge_direction[right - 1] > -150 or
                            not supported_sides(actual_left, right) or
                            colored_bottom(actual_left, right) != bottom):
                        continue
                    actual = (actual_left, top, right, bottom)
                    candidates.append((float(edge_direction[actual_left]), actual))
                if candidates:
                    actual = max(candidates, key=lambda row: row[0])[1]
                    named = recognize_card_identity(image, actual, "troop", surface="battle",
                                                    client_version=self.client_version)
                    if (named.get("unit_id") == identity["unit_id"] and
                            named.get("version_verified") is True and
                            named.get("template_client_version") == self.client_version and
                            type(named.get("confidence")) in (int, float) and
                            math.isfinite(named["confidence"]) and named["confidence"] >= .97):
                        corrected.append(actual)
                elif edge_direction[left] >= 150:
                    corrected.append(box)
                # A named contour beginning at its neighbour's negative
                # right edge is not a card when no own left edge survives.
            # Header and body contours can converge on the exact same
            # four edges. Keep one box so it cannot collide with itself.
            # Different bounds and conflicting counts still fail closed.
            boxes = list(dict.fromkeys(corrected))

        # Adjacent spell art can extend a coloured contour a few pixels into
        # its neighbour. Rebuild only collided groups from independent current
        # quantities; otherwise the final overlap guard rejects the whole group.
        collision_groups = []
        for group in _colliding_card_groups(boxes):
            left, right = min(box[0] for box in group), max(box[2] for box in group)
            anchors = [item for item in count_texts if item.bbox is not None
                       and math.isfinite(item.confidence)
                       and threshold <= item.confidence <= 1
                       and re.fullmatch(r"[xX×]\s*[1-9][0-9]*", item.text.strip())
                       and self._in_observed_roi(item, (left, 588, right, 627))]
            centers = [sum(scale_box(item.bbox, from_resolution=self.baseline_resolution,
                                     to_resolution=(1280, 720))[x] for x in (0, 2)) / 2
                       for item in anchors]
            if len(anchors) < 2 or any(abs(a - b) < 40 for index, a in enumerate(centers)
                                       for b in centers[index + 1:]):
                continue
            boxes = [box for box in boxes if box not in group]
            collision_groups.append((left, right, anchors))

        from .hero_state import _match

        hero_templates = sorted(
            path for path in (Path(__file__).resolve().parents[2] / "assets/templates").glob(
                "battle_hero_pet_*.png")
            if not path.name.endswith("_18_647_2.png") or self.client_version == "18.647.2")

        # A known pet icon can locate a header obscured by map colors, but the
        # card still needs its own two long side borders and a complete bottom.
        # Blue map backgrounds can join both card bodies and headers. Explicit
        # quantities provide independent anchors, still requiring actual borders.
        for item in count_texts:
            if (not self._in_observed_roi(item, (60, 588, 1230, 627))
                    or not math.isfinite(item.confidence) or not max(.9, self.ocr_config.confidence_threshold) <= item.confidence <= 1
                    or not re.fullmatch(r"[xX×]\s*[0-9]+", item.text.strip())):
                continue
            text_box = scale_box(item.bbox, from_resolution=self.baseline_resolution, to_resolution=(1280, 720))
            center = (text_box[0] + text_box[2]) / 2
            if any(box[0] <= center <= box[2] for box in boxes):
                continue
            # A short x2 can end seven pixels before the right border.
            # Still require both sides, bottom and an independent portrait.
            margin = 10 if self.client_version == "19.32.21" else 7
            right = max(range(max(4, text_box[2] - 4), min(1277, text_box[2] + margin)),
                        key=lambda x: -edge_direction[x - 1])
            # The strongest left gradient may be the right border of an
            # already located neighbour. Try the remaining observed edges in
            # strength order, while keeping every independent card check.
            left_candidates = sorted(range(max(3, right - 105), right - 79),
                                     key=lambda x: edge_direction[x], reverse=True)
            for left in left_candidates:
                if (any(box[0] <= left < box[2] for box in boxes)
                        or not left < center < right
                        or edge_direction[left] < 150 or edge_direction[right - 1] > -150):
                    continue
                if not (supported_sides(left, right) or edge_backed_card(left, right)):
                    continue
                bottom = colored_bottom(left, right)
                if bottom is None or any(min(right, box[2]) > max(left, box[0]) for box in boxes):
                    continue
                if left != left_candidates[0]:
                    # A secondary edge needs a versioned portrait as well as
                    # its own sides, bottom and current-frame quantity.
                    from .unit_catalog import recognize_card_identity
                    identities = [recognize_card_identity(
                        image, (left, 595, right, bottom), kind, surface="battle",
                        client_version=self.client_version) for kind in ("troop", "spell")]
                    if sum(identity["unit_id"] is not None and identity["confidence"] >= .97
                           and identity.get("version_verified") is True for identity in identities) != 1:
                        continue
                boxes.append((left, 595, right, bottom))
                break

        if collision_groups:
            from .unit_catalog import recognize_card_identity

            for group_left, group_right, anchors in collision_groups:
                recovered = sorted(box for box in boxes if group_left < (box[0] + box[2]) / 2 < group_right)
                # Each quantity and each portrait needs its own non-overlapping
                # pair of measured edges. Do not infer missing slots from pitch.
                widths = [b[2]-b[0] for b in recovered]
                width = float(np.median(widths)) if widths else 0
                tolerance = round(.035*width) if self.client_version == "19.32.21" else 0
                valid = (len(recovered) == len(anchors)
                         and all(abs(w-width) <= width*.1 for w in widths)
                         and all(0 <= b[0]-a[2] <= .25*width for a, b in zip(recovered, recovered[1:])))
                valid = valid and all(
                    group_left - tolerance <= box[0] and box[2] <= group_right + tolerance
                    and not any(min(box[2], other[2]) > max(box[0], other[0])
                            for other in recovered if other != box)
                    and supported_sides(box[0], box[2])
                    and colored_bottom(box[0], box[2]) is not None
                    and edge_direction[box[0]] >= 150 and edge_direction[box[2] - 1] <= -150
                    and sum(1 for item in anchors if box[0] <
                            sum(scale_box(item.bbox, from_resolution=self.baseline_resolution,
                                          to_resolution=(1280, 720))[x] for x in (0, 2)) / 2
                            < box[2]) == 1
                    and sum(identity["unit_id"] is not None and identity["version_verified"] is True
                            and identity.get("template_client_version") == self.client_version
                            and identity["confidence"] >= .97
                            for identity in (recognize_card_identity(
                                image, box, kind, surface="battle", client_version=self.client_version)
                                for kind in ("troop", "spell"))) == 1
                    for box in recovered)
                if not valid:
                    boxes = [box for box in boxes if box not in recovered]

        for match in _match_templates(pool, image, hero_templates, (0, 595, 1280, 646), mask_kind="pet"):
            if match is None:
                continue
            anchor = match["bbox"][0]
            if not 8 <= anchor <= 1180:
                continue
            left = max((x for x in range(anchor - 8, anchor) if (mask[625:695, x:x + 3] > 0).mean() >= .75),
                       key=lambda x: edge_strength[x], default=None)
            right = max((x for x in range(anchor + 76, anchor + 94) if (mask[625:695, x - 3:x] > 0).mean() >= .75),
                        key=lambda x: edge_strength[x - 1], default=None)
            if left is None or right is None or not 80 <= right - left <= 105:
                continue
            if min(edge_strength[left], edge_strength[right - 1]) < 150:
                continue
            if any(abs(left - box[0]) <= 4 and abs(right - box[2]) <= 4 for box in boxes):
                continue
            bottom = colored_bottom(left, right)
            if bottom is not None:
                boxes.append((left, 595, right, bottom))

        # Selection enlarges a card and replaces its colored side border
        # with a closed white outline. This locates a card, not a deployed hero.
        white = cv2.inRange(hsv, np.array([0, 0, 210]), np.array([180, 65, 255]))
        outlines, _ = cv2.findContours(white[570:720], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in outlines:
            left, top, width, height = cv2.boundingRect(contour)
            top += 570
            right, bottom = left + width, top + height
            if not (80 <= width <= 110 and 105 <= height <= 140 and bottom <= 716):
                continue
            # Anti-aliasing can leave a one-pixel white side. Require vertical
            # continuity per row instead of two fully white columns.
            sides = [(white[625:695, x:x + 2] > 0).any(axis=1).mean() for x in (left, right - 2)]
            top_edge = max((white[y, left + 12:right - 12] > 0).mean() for y in range(top, top + 3))
            bottom_edge = max((white[y, left + 12:right - 12] > 0).mean() for y in range(bottom - 3, bottom))
            if min(sides) < .75 or min(top_edge, bottom_edge) < .8:
                continue
            overlaps = [box for box in boxes if min(right, box[2]) > max(left, box[0])]
            if overlaps:
                # A selected card can retain its colored inner contour. Only
                # replace it when the raised white outline encloses the same
                # single card, with no overlap into a neighbouring slot.
                if len(overlaps) == 1:
                    old = overlaps[0]
                    if (old[1] == 595 and 5 <= old[1] - top <= 10
                            and abs(old[0] - left) <= 1 and abs(old[2] - right) <= 1
                            and 0 <= old[3] - bottom <= 4 and min(*sides, top_edge, bottom_edge) >= .95):
                        boxes[boxes.index(old)] = (left, top, right, old[3])
                continue
            boxes.append((left, top, right, colored_bottom(left, right) or bottom))

        # This event troop is added by the battle screen, outside My Army. Its
        # gray card has no blue/purple header; identify the sampled portrait.
        event_portrait = _match(image, Path(__file__).resolve().parents[2] / "assets/templates/battle_event_super_pekka.png",
                                (20, 620, 1250, 695), (1.0, .95, 1.05, 1.1))
        event_box = None
        if event_portrait is not None and event_portrait["confidence"] >= .95:
            left = round(event_portrait["bbox"][0] - 6 * event_portrait["scale"])
            right = round(left + 90 * event_portrait["scale"])
            if (3 <= left < right <= 1277 and
                    any(self._in_observed_roi(item, (left, 585, right, 630))
                        and item.confidence >= .9 and re.fullmatch(r"[xX×]\s*\d+", item.text.strip()) for item in texts)):
                event_box = (left, 595, right, 711)
                if not any(min(right, box[2]) > max(left, box[0]) for box in boxes):
                    boxes.append(event_box)

        # Deployed or used hero cards can lose the coloured header and their
        # pet icon. A versioned, hero-specific face proposes a card, but its
        # own opposing side edges and bottom boundary must also be present.
        from .hero_state import HERO_PHASE_TEMPLATE_IDS, _health_bar
        from .unit_catalog import CATALOG_ROOT, recognize_card_identity, template_manifest

        phase_cards = []
        catalog = template_manifest(client_version=self.client_version)
        if self.client_version == catalog["client"]:
            # Duke's unequipped card can lose the top-left coloured icon, which
            # splits its contour. Its versioned face only proposes a location;
            # both long card sides and the closed bottom must confirm it.
            duke_entries = [entry for entry in catalog["templates"]
                            if entry.get("unit_id") == "dragon_duke"
                            and entry.get("surface") == "battle"
                            and entry.get("client_version") == self.client_version]
            for entry in duke_entries:
                relative = entry.get("path")
                if not isinstance(relative, str):
                    continue
                template_path = (CATALOG_ROOT / relative).resolve()
                if not template_path.is_relative_to(CATALOG_ROOT.resolve()) or not template_path.is_file():
                    continue
                portrait = read_template(template_path)
                if portrait is None:
                    continue
                region = image[625:690]
                score_map = cv2.matchTemplate(region, portrait, cv2.TM_CCOEFF_NORMED)
                score_map[~np.isfinite(score_map)] = -1
                _, score, _, point = cv2.minMaxLoc(score_map)
                anchor_x, anchor_y = point[0], point[1] + 625
                deployed_variant = entry.get("state") == "deployed"
                if score < .97 or not 632 <= anchor_y <= 640 or anchor_x < (40 if deployed_variant else 20):
                    continue
                # The observed deployed portrait shifts right within the card;
                # its enclosed HP frame replaces the now incomplete cyan edge.
                offset = 39 if deployed_variant else 20
                left_candidates = range(max(3, anchor_x - offset - 4), anchor_x - offset + 4)
                if not left_candidates:
                    continue
                left = max(left_candidates, key=lambda x: edge_direction[x])
                right = left + 90
                box = (left, 595, right, 711)
                if not (80 <= right - left <= 105 and right <= 1277
                        and edge_direction[left] >= 250
                        and min(edge_direction[right - 4:right]) <= -150):
                    continue
                if deployed_variant:
                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    colored_sides = [max(float((mask[625:695, start + shift:start + shift + 3] > 0).mean())
                                         for shift in (-2, -1, 0, 1, 2))
                                     for start in (left, right - 3)]
                    bottom_supported = (gray[709:711, left + 8:right - 8].mean()
                                        - gray[712, left + 8:right - 8].mean() >= 40)
                    health = _health_bar(hsv, gray, [left + 5, 592])
                    if min(colored_sides) < .5 or not bottom_supported or health is None:
                        continue
                elif not supported_sides(left, right) or colored_bottom(left, right) != 711:
                    continue
                identity = recognize_card_identity(image, box, "hero", surface="battle",
                                                   client_version=self.client_version)
                if identity["unit_id"] != "dragon_duke" or identity["confidence"] < .97:
                    continue
                if not any(min(right, old[2]) > max(left, old[0]) for old in boxes):
                    boxes.append(box)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            phases = [(hero_id, phase) for hero_id in HERO_PHASE_TEMPLATE_IDS for phase in ("ready", "used")]
            folder = Path(__file__).resolve().parents[2] / "assets/templates"
            paths = [folder / f"hero_{HERO_PHASE_TEMPLATE_IDS[hero]}_{phase}_portrait.png"
                     for hero, phase in phases]
            portraits = _match_templates(pool, image, paths, (20, 590, 1250, 650))
            for (hero_id, phase), portrait in zip(phases, portraits, strict=True):
                if portrait is None or not 590 <= portrait["bbox"][1] <= 599:
                    continue
                left = portrait["bbox"][0] - 40
                right = left + 89
                if not (3 <= left < right <= 1277
                        and max(edge_direction[left - 2:left + 3]) >= 150
                        and min(edge_direction[right - 4:right]) <= -150
                        and gray[709:711, left + 8:right - 8].mean()
                        - gray[712, left + 8:right - 8].mean() >= 40):
                    continue
                phase_cards.append({"hero": hero_id, "phase": phase,
                                    "portrait": portrait, "box": (left, 595, right, 711)})
            for candidate in phase_cards:
                left, _, right, _ = candidate["box"]
                if any(abs(left - other["box"][0]) <= 4 and other["hero"] != candidate["hero"]
                       for other in phase_cards):
                    continue
                if not any(abs(left - box[0]) <= 4 and abs(right - box[2]) <= 4 for box in boxes):
                    if not any(min(right, box[2]) > max(left, box[0]) for box in boxes):
                        boxes.append(candidate["box"])

        spent_neighbors = {}
        if self.client_version == "19.32.21":
            # A cyan map can join the last troop to the siege header. Require
            # independent edges, a current portrait and two native readings
            # even when full OCR already found the quantity but lost its box.
            from .unit_catalog import recognize_card_identity
            if scene in {SCENE_ENEMY_VILLAGE, SCENE_BATTLE} and callable(getattr(self.provider, "recognize_line", None)):
                for x in np.flatnonzero(edge_direction >= 450):
                    left, right = int(x), int(x) + 88
                    box = (left, 595, right, 711)
                    # A contour can include one extra pixel on the right. Keep
                    # that box, but bind the portrait and both reads to the
                    # independent vertical edges of the card.
                    overlaps = [b for b in boxes if min(b[2], right) > max(b[0], left)]
                    if (right > 1277 or edge_direction[right - 1] > -450
                            or len(overlaps) > 1
                            or any(b not in (box, (left, 595, right + 1, 711)) for b in overlaps)
                            or not supported_sides(left, right) or colored_bottom(left, right) != 711):
                        continue
                    present = [t for t in count_texts if self._in_observed_roi(t, (left, 588, right, 627))]
                    if present:
                        anchor = present[0]
                        if (scene != SCENE_BATTLE or overlaps or len(present) != 1
                                or anchor in local_count_conflicts or not threshold <= anchor.confidence <= 1
                                or not re.fullmatch(r"[xX×]2", anchor.text.strip())):
                            continue
                        x0, y0, x1, y1 = scale_box(anchor.bbox, from_resolution=self.baseline_resolution,
                                                   to_resolution=(1280, 720))
                        if not (right - 44 <= x0 < x1 <= right and 588 <= y0 < y1 <= 627):
                            continue
                    portrait = recognize_card_identity(image, box, "troop", surface="battle",
                                                       client_version=self.client_version)
                    if (not portrait.get("version_verified") or portrait["unit_id"] != "archer"
                            or portrait["confidence"] < .97):
                        continue
                    rois = [(right - width, 595, right, 619) for width in (44, 36)]
                    native = [scale_box(roi, from_resolution=(1280, 720), to_resolution=resolution)
                              for roi in rois]
                    lines = [self.provider.recognize_line(path, roi) for roi in native]
                    if not all(len(line) == 1 and line[0].bbox == roi and .97 <= line[0].confidence <= 1
                               and re.fullmatch(r"[xX×]2", line[0].text.strip())
                               for line, roi in zip(lines, native)):
                        continue
                    if present:
                        count = present[0]
                    else:
                        count = self._baseline_result(lines[0][0], resolution)
                        count_texts.append(count)
                    local_count_proofs[count] = {"source": "bordered_archer_header", "frame": str(path),
                                                 "native_rois": native, "readings": [asdict(v[0]) for v in lines]}
                    if not overlaps:
                        boxes.append(box)

            def spent_left_neighbor(strip_left):
                # The last placement dims the preceding card and removes
                # it from the colour mask. Require all four gray edges and
                # two explicit current x0 reads before using it as a border.
                end = strip_left - 1
                start = end - 88
                if (scene != SCENE_BATTLE or start < 3 or not callable(line_reader)
                        or edge_direction[start] < 200 or edge_direction[end - 1] > -200
                        or np.mean(hsv[625:695, start + 2:end - 2, 1] < 24) < .95):
                    return None
                gray = cv2.cvtColor(image[594:712, start + 10:end - 10], cv2.COLOR_BGR2GRAY)
                gradient = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
                if np.median(gradient[1]) < 200 or np.median(gradient[-2]) > -130:
                    return None
                roi = (end - 48, 586, end, 625)
                if any(self._in_observed_roi(item, roi) and item.confidence >= threshold
                       and not re.fullmatch(r"[xX×]\s*0", item.text.strip()) for item in count_texts):
                    return None
                native = scale_box(roi, from_resolution=(1280, 720), to_resolution=resolution)
                x0, y0, x1, y1 = native
                header = cv2.cvtColor(original[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
                readings = []
                for level in (100, 110):
                    try:
                        line = line_reader(cv2.threshold(header, level, 255, cv2.THRESH_BINARY)[1])
                    except OCRError:
                        return None
                    if (not isinstance(line, list) or len(line) != 1 or not isinstance(line[0], OCRText)
                            or not threshold <= line[0].confidence <= 1
                            or not re.fullmatch(r"[xX×]0", line[0].text.strip())):
                        return None
                    readings.append({**asdict(line[0]), "threshold": level})
                return {"frame": str(path), "native_roi": native, "readings": readings}

            # A map-coloured strip can extend a header to its neighbour's
            # edge. Collapse only a nested pair for the same current card.
            for inner in tuple(boxes):
                left, top, right, bottom = inner
                if not 86 <= right - left <= 90 or not supported_sides(left, right):
                    continue
                overlaps = [b for b in boxes if b != inner and min(b[2], right) > max(b[0], left)]
                if len(overlaps) != 1:
                    continue
                outer = overlaps[0]
                # When the outer contour joins the next card, its right
                # edge can be weak. Require the next card's independent
                # rising edge and both strong sides of the inner portrait.
                joined = (edge_direction[left] >= 450 and edge_direction[right - 1] <= -450
                          and any(0 <= b[0] - outer[2] <= 2 and b[1::2] == inner[1::2]
                                  and edge_direction[b[0]] >= 450 and supported_sides(b[0], b[2])
                                  for b in boxes))
                extends_right = (0 <= left - outer[0] <= 2 and 5 <= outer[2] - right <= 10
                                 and (joined or edge_direction[right-1] < edge_direction[outer[2]-1] <= -150))
                # A strip against the preceding card can also produce a stronger
                # rising edge than the true left side. Require the same right
                # edge, both inner sides, and the preceding card's closed border.
                extends_left = (5 <= left - outer[0] <= 10 and outer[2] == right
                                and edge_direction[left] >= 300 and edge_direction[right-1] <= -300)
                if not ((extends_right or extends_left) and outer[1::2] == inner[1::2]
                        and colored_bottom(left, right) == bottom):
                    continue
                headers = [item for item in count_texts if self._in_observed_roi(item, (outer[0], 588, outer[2], 627))
                           and re.fullmatch(r"[xX×]\s*[0-9]+", item.text.strip()) and .9 <= item.confidence <= 1]
                if len(headers) != 1 or not self._in_observed_roi(headers[0], (left, 588, right, 627)):
                    continue
                portraits = [recognize_card_identity(image, box, "troop", surface="battle",
                                                      client_version=self.client_version) for box in (inner, outer)]
                if (all(p.get("version_verified") and p["unit_id"] and p["confidence"] >= .97 for p in portraits)
                        and portraits[0]["unit_id"] == portraits[1]["unit_id"]):
                    if extends_left and not any(
                            0 <= outer[0] - b[2] <= 2 and b[1::2] == inner[1::2]
                            and edge_direction[b[2]-1] <= -450 and supported_sides(b[0], b[2])
                            and colored_bottom(b[0], b[2]) == bottom for b in boxes):
                        if (top, bottom) != (595, 711):
                            continue
                        spent = spent_left_neighbor(outer[0])
                        if spent is None:
                            continue
                        spent_neighbors[inner] = spent
                    boxes.remove(outer)

        # An unresolved overlap is not two independently located cards.
        boxes = [box for index, box in enumerate(boxes) if not any(
            min(box[2], other[2]) > max(box[0], other[0])
            for other_index, other in enumerate(boxes) if index != other_index)]
        badge_path = Path(__file__).resolve().parents[2] / "assets/templates/battle_clan_badge.png"
        badge = read_template(badge_path) if badge_path.is_file() else None
        slots = []
        for index, box in enumerate(sorted(boxes)):
            baseline_box = scale_box(box, from_resolution=(1280, 720), to_resolution=self.baseline_resolution)
            count_roi = (box[0], 588, box[2], 627)
            counts = [item for item in count_texts if self._in_observed_roi(item, count_roi)
                      and math.isfinite(item.confidence) and max(.9, self.ocr_config.confidence_threshold) <= item.confidence <= 1
                      and re.fullmatch(r"[xX×]\s*[0-9]+", item.text.strip())]
            count = counts[0] if len(counts) == 1 else None
            strip_top = 597
            if scene == SCENE_ENEMY_VILLAGE and self.client_version == "19.32.21" and box[1] > 597:
                strip_top = box[1]+2
            strip = hsv[strip_top:strip_top+6, box[0] + 4:box[2] - 4]
            selected = (strip[:, :, 1] > 60) & (strip[:, :, 0] > 70) & (strip[:, :, 0] < 170)
            hue = float(np.median(strip[:, :, 0][selected])) if selected.any() else None
            kind = "unknown"
            hero_evidence = None
            if hue is not None:
                if hue < 99:
                    kind = "siege"
                elif hue < 118:
                    kind = "troop"
                elif count is not None:
                    kind = "spell"
                else:
                    roi = (box[0], max(560, box[1]), box[2], 646)
                    for match in _match_templates(pool, image, hero_templates, roi, (1.0, 1.05, 1.1), mask_kind="pet"):
                        if match is not None and (hero_evidence is None or match["confidence"] > hero_evidence["confidence"]):
                            kind, hero_evidence = "hero", match
            clan_evidence = None
            is_event = event_box is not None and abs(box[0] - event_box[0]) < 10
            if is_event:
                kind = "troop"
            if kind in {"troop", "spell"} and badge is not None:
                header = image[588:628, box[0]:min(box[0] + 45, box[2])]
                for scale in (1.0, 1 / 1.1, 1.1):
                    candidate = badge if scale == 1 else cv2.resize(badge, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                    score = cv2.minMaxLoc(cv2.matchTemplate(header, candidate, cv2.TM_CCOEFF_NORMED))[1]
                    if score >= .95 and (clan_evidence is None or score > clan_evidence["confidence"]):
                        clan_evidence = {"template": str(badge_path), "confidence": score, "scale": scale}
            from .unit_catalog import recognize_card_identity

            identity = recognize_card_identity(image, box, kind, surface="battle",
                                               client_version=self.client_version)
            if kind == "unknown":
                spell_identity = recognize_card_identity(
                    image, box, "spell", surface="battle",
                    client_version=self.client_version)
                # A hero's pet and equipment can change independently of the
                # hero. A sampled face may establish hero identity even when
                # the old pet-icon classifier has no matching template.
                hero_identity = recognize_card_identity(image, box, "hero", surface="battle",
                                                        client_version=self.client_version)
                if (spell_identity["unit_id"] is not None
                        and spell_identity["confidence"] >= .97
                        and hero_identity["unit_id"] is None):
                    kind, identity = "spell", spell_identity
                elif hero_identity["unit_id"] is not None:
                    kind, identity = "hero", hero_identity
            phases = [candidate for candidate in phase_cards
                      if abs(box[0] - candidate["box"][0]) <= 4
                      and abs(box[2] - candidate["box"][2]) <= 4]
            if (count is None and clan_evidence is None and not is_event and phases
                    and len({candidate["hero"] for candidate in phases}) == 1
                    and (identity["unit_id"] is None or identity["unit_id"] == phases[0]["hero"])):
                phase = max(phases, key=lambda candidate: candidate["portrait"]["confidence"])
                kind = "hero"
                identity = {"unit_id": phase["hero"],
                            "confidence": phase["portrait"]["confidence"],
                            "reason": "versioned_hero_phase_portrait",
                            "evidence": [phase["portrait"]], "version_verified": True}
            if is_event and identity["unit_id"] is None:
                # The legacy event portrait is not in the versioned unit
                # manifest. It can classify a card as event-sourced, but must
                # never bypass client-version or named-identity verification.
                identity = {"unit_id": None, "confidence": event_portrait["confidence"],
                            "reason": "unversioned_event_portrait_anonymous",
                            "evidence": [event_portrait], "version_verified": False}
            if count in local_count_proofs and (
                count in local_count_conflicts or kind not in {"troop", "spell"}
                or identity.get("unit_id") is None or identity.get("version_verified") is not True
                or identity.get("template_client_version") != self.client_version
                or type(identity.get("confidence")) not in (int, float)
                or not math.isfinite(identity["confidence"]) or identity["confidence"] < .97
                or colored_bottom(box[0], box[2]) is None
                or not (supported_sides(box[0], box[2]) or edge_backed_card(box[0], box[2]))
            ):
                count = None
            count_proof = local_count_proofs.get(count, {})
            if count is not None and kind == "troop" and not is_event and clan_evidence is None:
                count, reread = self._selected_electro_count(path, image, resolution, box, count, identity)
                if reread is not None:
                    count_proof = reread
            slots.append({
                "index": index, "kind": kind, "bbox": list(baseline_box),
                "unit_id": identity["unit_id"], "confidence": identity["confidence"],
                "source": "event" if is_event else "clan_reinforcement" if clan_evidence is not None else "army",
                "point": [(baseline_box[0] + baseline_box[2]) // 2, (baseline_box[1] + baseline_box[3]) // 2],
                "count": int(re.sub(r"\D", "", count.text)) if count is not None else None,
                "level": None, "available": None,
                "evidence": {"method": "independent_card_border", "header_hue": hue,
                             "hero_pet_icon": hero_evidence,
                             "clan_badge": clan_evidence,
                             "event_portrait": event_portrait if is_event else None,
                             "count": ({**asdict(count), **count_proof}
                                       if count is not None else None)},
            })
            slots[-1]["evidence"]["identity"] = identity
            if kind == "troop":
                slots[-1]["evidence"]["header_conflict"] = len(counts) > 1
                slots[-1]["evidence"]["selection_outline"] = any(
                    abs(cv2.boundingRect(c)[0]-box[0]) <= 3 and cv2.boundingRect(c)[3] >= 105
                    and abs(cv2.boundingRect(c)[2]-(box[2]-box[0])) <= 4 for c in outlines)
            if (getattr(self, "live_timeline", False) is True and self.client_version == "19.32.21"
                    and tuple(self.baseline_resolution) == (1280, 720) and not counts
                    and kind == "troop" and scene in {SCENE_ENEMY_VILLAGE, SCENE_BATTLE}):
                from .toolbar import missing_stack
                header = missing_stack(original, slots[-1], texts, line_reader, threshold)
                if header:
                    slots[-1]["count"] = header["count"]
                    slots[-1]["evidence"]["count"] = dict(header, frame=str(path))
            if box in spent_neighbors:
                slots[-1]["evidence"]["spent_left_neighbor"] = spent_neighbors[box]
        if scene == SCENE_ENEMY_VILLAGE and tuple(self.baseline_resolution) == (1280, 720):
            from .toolbar import fuse_toolbar
            slots = fuse_toolbar(image, texts, slots, self.client_version,
                                 line_reader=line_reader, threshold=threshold)
        unassigned = False
        if self.client_version == "19.32.21" and scene in {SCENE_ENEMY_VILLAGE, SCENE_BATTLE}:
            # A touching/occluded extra card may disappear during overlap
            # filtering. A surviving blue header is a veto, never a new slot.
            blue = cv2.inRange(hsv[592:618], (99, 65, 60), (117, 255, 255))
            for slot in slots:
                if slot["kind"] == "troop":
                    left, _, right, _ = slot["bbox"]
                    blue[:, max(0, left-4):right+4] = 0
            dense = (blue > 0).mean(axis=0) >= .48
            for start in np.flatnonzero(np.convolve(dense, np.ones(28), "valid") >= 26):
                sides = (mask[630:691, max(0, start-18):start+2], mask[630:691, start+56:start+93])
                if all(side.size and (side > 0).mean(axis=0).max() >= .65 for side in sides):
                    from .toolbar import blank_gap
                    if blank_gap(hsv, slots, texts, int(start)):
                        continue
                    unassigned = True
                    break
        return {"phase": "scout" if scene == SCENE_ENEMY_VILLAGE else "active",
                "unmatched_troop_header": unassigned,
                "countdown_seconds": parse_countdown(timer.text) if timer is not None else None,
                "countdown_evidence": asdict(timer) if timer is not None else None,
                "slots": slots, "missing_slot_means": "unknown_not_zero"}

    def _army_capacities(
        self, path: Path, texts: list[OCRText], source_resolution: tuple[int, int],
    ) -> dict[str, object]:
        # Numeric headers in the observed "My Army" panel, not troop-card levels/counts.
        rois = {
            "heroes": (40, 145, 103, 180),
            "troops": (577, 152, 667, 182),
            "spells": (577, 325, 638, 362),
            "siege": (1033, 330, 1081, 362),
            "clan_troops": (586, 520, 651, 548),
            "clan_spells": (709, 518, 756, 550),
            "clan_siege": (799, 520, 842, 548),
        }
        values: dict[str, object] = {name: None for name in rois}
        values["clan_received_unknown"] = True
        values["heroes_available"] = None
        for name, original_roi in rois.items():
            roi = scale_box(original_roi, from_resolution=(1280, 720), to_resolution=self.baseline_resolution)
            candidates = [item for item in texts if item.bbox is not None and parse_capacity(item.text) is not None
                          and roi[0] <= (item.bbox[0] + item.bbox[2]) / 2 <= roi[2]
                          and roi[1] <= (item.bbox[1] + item.bbox[3]) / 2 <= roi[3]]
            source = "full_ocr"
            if not candidates:
                source_roi = scale_box(roi, from_resolution=self.baseline_resolution, to_resolution=source_resolution)
                read_line = getattr(self.provider, "recognize_line", None)
                if read_line is None:
                    continue
                line_results = filter_ocr_results(read_line(path, source_roi), self.ocr_config.confidence_threshold)
                candidates = [self._baseline_result(item, source_resolution) for item in line_results if parse_capacity(item.text) is not None]
                source = "line_roi"
            if candidates:
                item = max(candidates, key=lambda candidate: candidate.confidence)
                used, capacity = parse_capacity(item.text)
                meaning = "requested_or_configured_capacity" if name.startswith("clan_") else "displayed_capacity_ratio"
                if name == "heroes":
                    meaning = "selected_hero_slots"
                values[name] = {"used": used, "capacity": capacity, "meaning": meaning,
                                "evidence": {**asdict(item), "source": source}}
        return values

    def _request_dialog_button(self, name: str, box: tuple[int, int, int, int]) -> bool:
        if name not in {"cancel", "send"}:
            return False
        width, height = self.baseline_resolution
        cx, cy = (box[0] + box[2]) / 2 / width, (box[1] + box[3]) / 2 / height
        if not 0.62 <= cy <= 0.78:
            return False
        return 0.3 <= cx <= 0.49 if name == "cancel" else 0.52 <= cx <= 0.71

    def _chat_navigation(self, name: str, path: Path, resolution: tuple[int, int]) -> dict[str, object] | None:
        current_request = name == "request_open" and self.client_version == "19.32.21"
        filename, region = {
            "request_open": ("chat_request.png", (374, 640, 484, 715)),
            "chat_latest": ("chat_latest.png", (0, 530, 100, 650)),
        }[name]
        if current_request:
            # The two states share the castle-plus glyph at this client's new size.
            # Match its shape, then require green inside that exact button.
            filename = "chat_disabled_19_32_21.png"
        template = Path(__file__).resolve().parents[2] / "assets/templates" / filename
        if not template.is_file():
            return None
        roi = scale_box(region, from_resolution=(1280, 720), to_resolution=self.baseline_resolution)
        try:
            match = find_template(path, template, threshold=.95 if current_request else .9,
                                  grayscale=current_request, roi=roi,
                                  roi_base_resolution=self.baseline_resolution, template_base_resolution=(1280, 720))
            if match.bounds is None:
                return None
            if current_request:
                green = find_color_feature(path, name="request_green", lower=(33, 105, 125),
                                           upper=(56, 255, 255), threshold=.30, roi=match.bounds)
        except LocatorError:
            return None
        bounds = match.bounds
        box = scale_box((bounds.left, bounds.top, bounds.right, bounds.bottom),
                        from_resolution=resolution, to_resolution=self.baseline_resolution)
        return {"name": name, "text": {"request_open": "请求增援（图标）", "chat_latest": "回到最新消息（图标）"}[name],
                "method": "template", "semantic": "navigation_only",
                **({"green_fraction": green.confidence} if current_request else {}),
                "bbox": list(box), "point": [(box[0] + box[2]) // 2, (box[1] + box[3]) // 2],
                "confidence": match.confidence, "template": str(template)}

    def _recheck_home_hud(self, path, texts, resolution):
        """Recover a single missing row from four independently located HUD labels."""
        regions = []
        candidates = {}
        split = None
        for name, roi in RESOURCE_ROIS.items():
            original = [item for item in texts if item.bbox and self._in_observed_roi(item, roi)
                        and item.confidence >= .9]
            if (name == "dark_elixir" and len(original) == 2 and self.client_version == "19.32.21"
                    and resolution == (2560, 1440)):
                # Whole-frame detection sometimes separates the thousands group.
                # Require the glyph count, two native reads and a complete HUD row.
                if not all(re.fullmatch("[0-9]{3}", item.text) and .95 <= item.confidence <= 1
                           for item in original):
                    return None
                groups = _segmented_hud_number(
                    [(item.confidence, int(item.text), item) for item in original], roi, .95)
                native = self._native_amount(path, 272, 2440, hud=True)
                if (not groups or not native or not .95 <= native[0].confidence <= 1
                        or native[0].text != groups[0]):
                    return None
                split = groups[0]
                continue
            if len(original) > 1 or (original and parse_resource_number(original[0].text) is None):
                return None
            if original:
                candidates[name] = original[0]
        if len(candidates) < 3:
            return None
        for region in ((1950, 0, 2560, 550), (1970, 0, 2560, 510)):
            regions.append(list(region))
            rows = [self._baseline_result(row, resolution) for row in self.provider.recognize(path, region)]
            for name, roi in RESOURCE_ROIS.items():
                located = [row for row in rows if row.bbox and self._in_observed_roi(row, roi)
                           and .9 <= row.confidence <= 1]
                if not located:
                    # A weak crop cannot replace a strong whole-frame row.
                    # Require all four strong rows before returning below.
                    continue
                if len(located) != 1 or parse_resource_number(located[0].text) is None:
                    return None
                item = located[0]
                if split and name == "dark_elixir" and (
                        item.confidence < .95 or str(parse_resource_number(item.text)) != split):
                    return None
                if name in candidates:
                    previous = candidates[name]
                    if parse_resource_number(previous.text) != parse_resource_number(item.text):
                        return None
                    if previous.confidence >= item.confidence:
                        continue
                candidates[name] = item
            line_reader = None
            for name, center in (("gold", 75), ("elixir", 173), ("dark_elixir", 272)):
                item = candidates.get(name)
                if item is None or item.confidence >= .95:
                    continue
                native = self._native_amount(path, center, 2440, hud=True)
                if native and (native[0].confidence >= .95 or split and name == "gold"):
                    if parse_resource_number(item.text) != parse_resource_number(native[0].text):
                        return None
                    if native[0].confidence >= .95:
                        candidates[name] = native[0]
                    elif .9 <= native[0].confidence < .95:
                        # The split dark row already has independent strong reads.
                        # For weak gold, require both glyph-counted native reads
                        # plus the same fixed-ROI proof as a regular full frame.
                        line_reader = getattr(self.provider, "recognize_line", None)
            anchors = _current_home_full_ocr_resources(list(candidates.values()), path, resolution, line_reader)
            if anchors:
                break
        else:
            return None
        extra = []
        for name in RESOURCE_ROIS:
            item = OCRText(**anchors[name]["ocr"])
            if item not in texts:
                extra.append(item)
        return anchors, extra, regions

    def _village_resources(
        self, path: Path, results: list[OCRText], source_resolution: tuple[int, int],
        *, new_home_hud: bool = False,
    ) -> tuple[dict[str, int | None], dict[str, object]]:
        width, height = self.baseline_resolution
        # These HUD bands are proportional to the screenshot, independent of village pan/zoom.
        if new_home_hud:
            bands = {"gold": (.025, .085), "elixir": (.095, .155),
                     "dark_elixir": (.165, .22), "gems": (.235, .29)}
            line_rois = {
                "gold": (1008, 19, 1240, 60), "elixir": (1008, 69, 1240, 111),
                "dark_elixir": (1064, 115, 1240, 158), "gems": (1130, 164, 1240, 208),
            }
        else:
            bands = {"gold": (.025, .085), "elixir": (.12, .18),
                     "dark_elixir": (.215, .28), "gems": (.305, .365)}
            line_rois = {
                "gold": (1008, 19, 1210, 60), "elixir": (1008, 87, 1210, 128),
                "dark_elixir": (1064, 153, 1210, 195), "gems": (1130, 220, 1210, 262),
            }
        values: dict[str, int | None] = {name: None for name in bands}
        evidence: dict[str, object] = {}
        for name, (top, bottom) in bands.items():
            candidates = []
            source = "full_ocr"
            tight_evidence = None
            row_items = []
            for item in results:
                if item.bbox is None:
                    continue
                left, y1, right, y2 = item.bbox
                # The green plus sits in the same band, outside the gem
                # number ROI. It is a button, not a broken numeric fragment.
                if (new_home_hud and name == "gems" and self.client_version == "19.32.21"
                        and item.text.strip() == "+" and 1030 <= left < right <= 1110):
                    continue
                if (new_home_hud and item.confidence >= max(.9, self.ocr_config.confidence_threshold)
                        and width * .78 <= left < right <= line_rois[name][2]
                        and top * height <= (y1 + y2) / 2 <= bottom * height):
                    row_items.append(item)
                value = parse_resource_number(item.text)
                if value is None and name != "gems":
                    ratio = parse_capacity(item.text)
                    value = ratio[0] if ratio is not None else None
                if value is not None and left >= width * 0.78 and top * height <= (y1 + y2) / 2 <= bottom * height:
                    candidates.append((item.confidence, value, item))
            # An adjacent malformed fragment cannot make the remaining numeric
            # fragment a complete balance by itself.
            malformed = new_home_hud and len(row_items) > len(candidates)
            if malformed:
                # Only a complete native glyph count and two agreeing crops
                # can recover this row. Never accept its remaining fragments.
                candidates = []
            elif not candidates or (new_home_hud and (name == "gold" or len(candidates) > 1)):
                read_line = getattr(self.provider, "recognize_line", None)
                if read_line is not None:
                    source_roi = scale_box(line_rois[name], from_resolution=(1280, 720), to_resolution=source_resolution)
                    line_candidates = []
                    fixed_reads = read_line(path, source_roi)
                    for result in filter_ocr_results(fixed_reads, max(0.9, self.ocr_config.confidence_threshold)):
                        value = parse_resource_number(result.text)
                        if value is None and name != "gems":
                            ratio = parse_capacity(result.text)
                            value = ratio[0] if ratio is not None else None
                        if value is not None:
                            line_candidates.append((result.confidence, value, self._baseline_result(result, source_resolution)))
                    segmented = (_segmented_hud_number(candidates, line_rois[name],
                                                       max(.9, self.ocr_config.confidence_threshold))
                                 if new_home_hud and len(row_items) == 2 else None)
                    fixed_conflict = False
                    if line_candidates:
                        if new_home_hud and len(candidates) > 1:
                            # The established fixed ROI can verify any number of
                            # numeric fragments. Tight ROI is limited to two.
                            fragments = "".join(
                                re.sub(r"\D", "", item.text)
                                for _, _, item in sorted(candidates, key=lambda candidate: candidate[2].bbox[0])
                            )
                            fixed_conflict = any(str(candidate[1]) != fragments for candidate in line_candidates)
                            line_candidates = ([] if fixed_conflict else [
                                candidate for candidate in line_candidates if str(candidate[1]) == fragments
                            ])
                        elif new_home_hud and name == "gold" and candidates:
                            line_candidates = [candidate for candidate in line_candidates
                                               if len(str(candidate[1])) >= len(str(candidates[0][1]))]
                        if line_candidates:
                            candidates = line_candidates
                            source = "line_roi"
                    if segmented is not None and not line_candidates and not fixed_conflict:
                        fragments, tight_box = segmented
                        tight_roi = scale_box(tight_box, from_resolution=(1280, 720), to_resolution=source_resolution)
                        tight_reads = filter_ocr_results(
                            read_line(path, tight_roi), max(.9, self.ocr_config.confidence_threshold),
                        )
                        if len(tight_reads) == 1 and str(parse_resource_number(tight_reads[0].text)) == fragments:
                            segment_items = [asdict(item) for _, _, item in candidates]
                            candidates = [(tight_reads[0].confidence, int(fragments),
                                           self._baseline_result(tight_reads[0], source_resolution))]
                            source = "tight_line_roi"
                            tight_evidence = {"frame": str(path), "roi": list(tight_box),
                                              "full_fragments": segment_items,
                                              "fixed_line_readings": [asdict(item) for item in fixed_reads]}
            if (new_home_hud and self.client_version == "19.32.21"
                    and source_resolution == (2560, 1440) and name != "gems"):
                center = {"gold": 75, "elixir": 173, "dark_elixir": 272}[name]
                native = self._native_amount(path, center, 2440, hud=True)
                if native:
                    item, proof = native
                    candidates = [(item.confidence, int(item.text), item)]
                    source = "native_digits"
                    tight_evidence = proof
                elif len(candidates) == 1 and re.match(r"^0\d", candidates[0][2].text):
                    candidates = []
            if new_home_hud and source != "line_roi" and len(candidates) != 1:
                # The new wide balance can be split into overlapping OCR fragments.
                candidates = []
            if candidates:
                _, value, item = max(candidates, key=lambda candidate: candidate[0])
                values[name] = value
                evidence[name] = {**asdict(item), "source": source}
                if tight_evidence is not None:
                    evidence[name].update(tight_evidence)
        return values, evidence

    def _village_resource_capacities(
        self, texts: list[OCRText], *, new_home_hud: bool = False,
    ) -> dict[str, int | None]:
        """Only a current, unambiguous HUD numerator/denominator proves capacity."""
        width, height = self.baseline_resolution
        bands = ({"gold": (.025, .085), "elixir": (.095, .155), "dark_elixir": (.165, .22)}
                 if new_home_hud else
                 {"gold": (.025, .085), "elixir": (.12, .18), "dark_elixir": (.215, .28)})
        values: dict[str, int | None] = {name: None for name in bands}
        for name, (top, bottom) in bands.items():
            candidates = [parse_capacity(item.text) for item in texts
                          if item.bbox is not None and math.isfinite(item.confidence)
                          and .9 <= item.confidence <= 1 and item.bbox[0] >= width * .78
                          and top * height <= (item.bbox[1] + item.bbox[3]) / 2 <= bottom * height
                          and parse_capacity(item.text) is not None]
            if len(candidates) == 1:
                values[name] = candidates[0][1]
        return values

    @staticmethod
    def _resolution(path: Path) -> tuple[int, int]:
        try:
            import cv2
            import numpy as np

            image = read_frame(path, cv2.IMREAD_COLOR)
        except Exception as exc:
            raise SceneError(f"Unable to read screenshot {path}: {exc}") from exc
        if image is None:
            raise SceneError(f"Unable to decode screenshot: {path}")
        height, width = image.shape[:2]
        return width, height
