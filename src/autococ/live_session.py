"""Guarded desktop session for the pinned MuMu instance and account."""
import time

from .battle_timeline import require
from .errors import FlowError
from .device_reader import _Reader
from .session import BlackFrame
from .single_round import RoundSession, inventory
from .account_guard import account, reference_home


class LiveSession(RoundSession):
    def check_device(self):
        self.check_deadline()
        target = self.reader.binding[0]
        if (self.native is None or self.native.closed or self.capture.adb is not self.reader.adb
                or self.capture.serial != self.reader.serial
                or (self.client_version, self.client_version_code) != ("19.32.21", 190032022)
                or (self.capture.input_display_id, self.capture.screenshot_display_id)
                   != (target.logical_id, target.physical_id)
                or self.reader._binding() != self.reader.binding):
            self._deny("游戏进程或前台显示绑定变化")
        self.check_deadline()

    def check_deadline(self):
        super().check_deadline()
        require(not (self.config.runtime.report_dir/"STOP").exists(), "Manual stop")

    def _deny(self, reason):
        require(False, reason)

    def _reread_glint(self, previous, rejected, *, returning):
        """An additive particle can trigger a reread, never authorize an action."""
        import cv2
        import numpy as np
        from .device_reader import _home_mask

        initial = inventory(rejected if returning else previous)
        paths, identities = set(), set()
        last_at = 0

        def check(frame):
            nonlocal last_at
            obs = frame.observations
            stamp, uid = obs.get("observed_at_monotonic"), obs.get("frame_id")
            if (frame.scene != "village" or not uid or uid in identities or obs.get("repeated_pixels")
                    or tuple(obs.get("source_resolution", ())) != (2560, 1440)
                    or frame.screenshot_path in paths or inventory(frame) != initial
                    or type(stamp) not in (int, float) or not last_at < stamp
                    or not 0 <= time.monotonic() - stamp <= 20):
                raise FlowError("账号复核缺少连续、同库存的主村画面")
            paths.add(frame.screenshot_path)
            identities.add(uid)
            last_at = stamp

        after = _home_mask(rejected.screenshot_path.read_bytes())
        if returning:
            # The first home HUD can have a one-pixel bloom during the transition.
            # It cannot serve as either of the two required account matches.
            self.pending._check_owner("battle")
            check(rejected)
            before = _home_mask(self.reference.read_bytes())
            edge = cv2.dilate(before.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            if (np.any(before & ~after) or np.any(after & ~edge)
                    or not 0 < np.count_nonzero(after & ~before) <= before.sum() * .06):
                raise FlowError("回营账号区域与参考图不符，已停止")
            self.event("desktop_home_edge", discarded=str(rejected.screenshot_path))
        else:
            check(previous)
            check(rejected)
            account(previous, self.reference)
            before = _home_mask(previous.screenshot_path.read_bytes())
            count, _, stats, _ = cv2.connectedComponentsWithStats((after & ~before).astype(np.uint8))
            if (np.any(before & ~after) or count != 2 or not 8 <= stats[1, 4] <= 144
                    or not all(3 <= length <= 14 for length in stats[1, 2:4])):
                raise FlowError("账号区域差异超出单个亮点，已停止")
            self.event("desktop_home_glint", discarded=str(rejected.screenshot_path))
        for _ in range(2):
            self.check_device()
            fresh = super().observe("desktop-account-recheck")
            check(fresh)
            account(fresh, self.reference)
        self.check_device()
        if returning:
            self.pending._check_owner("battle")
        return fresh

    def recheck_battle_gems(self, settled, previous_hud, disputed, expected, evidence):
        return self._recheck_gems(settled, previous_hud, disputed, expected, evidence, battle=True)

    def recheck_storage_gems(self, settled, previous_hud, disputed, expected, evidence):
        return self._recheck_gems(settled, previous_hud, disputed, expected, evidence, battle=False)

    def _recheck_gems(self, settled, previous_hud, disputed, expected, evidence, *, battle):
        """A clipped leading digit may justify new observations, never a balance correction."""
        from .images import read_frame
        import cv2
        import numpy as np

        generation = self._input_attempt_generation
        read_line = getattr(self.recognizer.provider, "recognize_line_image", None)
        digits = str(expected["gems"])
        if (not callable(read_line) or settled is None or previous_hud != (settled.screenshot_path, generation)
                or self.last_snapshot is not disputed or self._uncertain_input
                or (self.client_version, self.client_version_code) != ("19.32.21", 190032022)
                or len(digits) != 4 or digits[0] != "1" or digits[1] == "0"
                or inventory(disputed) != {**expected, "gems": int(digits[1:])}):
            raise FlowError("Unexplained inventory change after " + ("battle" if battle else "collect"))

        def check_pending():
            if battle:
                self.pending._check_owner("battle")
            else:
                self.pending.check()

        check_pending()
        frames = []

        def verify(frame, clipped=False):
            obs = frame.observations
            at, uid = obs.get("observed_at_monotonic"), obs.get("frame_id")
            if (not uid or obs.get("repeated_pixels") or self._input_attempt_generation != generation
                    or self._uncertain_input or tuple(obs.get("source_resolution", ())) != (2560, 1440)
                    or tuple(obs.get("baseline_resolution", ())) != (1280, 720)
                    or type(at) not in (float, int) or not 0 <= time.monotonic() - at <= 20
                    or any(uid == f.observations["frame_id"] or frame.screenshot_path == f.screenshot_path
                           or at <= f.observations["observed_at_monotonic"] for f in frames)
                    or (not clipped and inventory(frame) != expected)):
                raise FlowError("宝石余额复核缺少连续且库存一致的主村画面")
            account(frame, self.reference)
            frames.append(frame)
            image = read_frame(frame.screenshot_path, cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (1440, 2560):
                raise FlowError("宝石余额原图无法核实")
            crop = image[344:400, 2292:2446]
            rows = read_line(crop)
            if len(rows) != 1 or not .999 <= rows[0].confidence <= 1 or rows[0].text.replace(" ", "") != digits:
                raise FlowError("宝石余额局部复读不符")
            return np.min(crop, axis=2) >= 220

        # Require the narrow leading 1 itself, plus every existing white stroke of
        # the previous reading. A real drop to three digits cannot satisfy this.
        original = verify(settled)
        current = verify(disputed, clipped=True)
        if (np.count_nonzero(original[:, 24:39]) < 180 or np.any(original & ~current)
                or np.count_nonzero(current & ~original) > 8):
            raise FlowError("宝石余额字形有变化，已停止")
        self.event("desktop_gem_recheck", settled=str(settled.screenshot_path),
                   disputed=str(disputed.screenshot_path))
        for _ in range(2):
            self.check_device()
            check_pending()
            fresh = super().observe("desktop-gem-confirm")
            evidence.append(fresh.screenshot_path)
            verify(fresh)
        self.check_device()
        check_pending()
        self._last_verified_hud = (fresh.screenshot_path, generation)
        return inventory(fresh)

    def observe(self, *args, **kwargs):
        previous = self.last_snapshot
        label = args[0] if args else kwargs.get("label")
        wait = getattr(self, "startup_wait", None)
        retries = 0
        while True:
            try:
                frame = super().observe(*args, **kwargs)
                break
            except BlackFrame:
                if (not wait or retries >= 3 or getattr(self, "verified_home", False)
                        or label not in ("desktop-ready", "recovery-after") or kwargs.get("purpose", "full") != "full"):
                    raise
                retries += 1
                self.event("startup_black_frame", label=label, attempt=retries)
                wait()
        if frame.scene == "village":
            try:
                account(frame, self.reference)
            except FlowError:
                self.last_snapshot = None
                if (not hasattr(self, "desktop_allowance") or previous is None
                        or self._uncertain_input or kwargs.get("purpose", "full") != "full"):
                    raise
                last = getattr(self, "_last_verified_hud", None)
                returning = (label == "battle-return-home" and previous.scene == "settlement"
                             and last is not None and last[1] < self._input_attempt_generation
                             and getattr(getattr(self, "pending", None), "action", None) == "battle")
                if not returning and last != (previous.screenshot_path, self._input_attempt_generation):
                    raise
                try:
                    frame = self._reread_glint(previous, frame, returning=returning)
                except Exception:
                    self.last_snapshot = None
                    raise
            self._last_verified_hud = (frame.screenshot_path, self._input_attempt_generation)
            self.verified_home = True
        return frame


def connect(config, adb, serial, directory, *, reference=None, **options):
    reader = _Reader(config)
    options["launch"] = False
    session = LiveSession.connect(config, reader.adb, reader.serial, directory, **options)
    try:
        session.live_timeline = True
        session.recognizer.live_timeline = session.live_timeline
        session.reader = reader
        session.reference = reference if reference is not None else reference_home()
        session.check_device()
        return session
    except BaseException:
        session.close()
        raise
