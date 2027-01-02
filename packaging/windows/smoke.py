"""Offline check of the actual frozen GUI, reports and spawned OCR process."""
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import traceback


def read_digits(folder):
    import cv2
    import numpy as np
    from autococ.ocr import RapidOCRProvider

    image = np.full((100, 340, 3), 255, np.uint8)
    cv2.putText(image, "123456", (15, 72), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 0), 4)
    frame = folder / "digits.png"
    frame.write_bytes(cv2.imencode(".png", image)[1].tobytes())
    results = RapidOCRProvider().recognize(frame)
    if not any(item.text == "123456" for item in results):
        raise RuntimeError("OCR mismatch")


def check(first_run):
    log = Path.cwd() / "AutoCOC-self-test.log"
    try:
        import tkinter as tk
        from autococ.task_window import TaskWindow

        with tempfile.TemporaryDirectory(prefix="AutoCOC-") as temp:
            folder = Path(temp)
            os.environ["USERPROFILE"] = temp
            os.environ["LOCALAPPDATA"] = temp
            from autococ.runtime_paths import initialize_release, pending_path, release_dir
            initialize_release()
            dev = folder / ".autococ" / "single-pending.json"
            dev.write_text("development", encoding="utf8")
            initialize_release()
            if pending_path().exists() or pending_path().parent != release_dir() / "state":
                raise RuntimeError("Development state leaked into installed desktop")
            os.environ.pop("DEEPSEEK_API_KEY", None)
            config = first_run(folder)
            with config.open("a") as stream:
                stream.write("\n# preserved\n")
            if "# preserved" not in first_run(folder).read_text(encoding="utf-8"):
                raise RuntimeError("Configuration overwritten")
            root = tk.Tk()
            root.withdraw()
            window = TaskWindow(root, config)
            root.update()
            job = window.snapshot()
            if not job.config.runtime.dry_run or not job.config.vision.template_dir.is_dir():
                raise RuntimeError("Invalid defaults")
            from autococ.preflight import offline
            window.select("日常方案")
            live = window.snapshot(live=True).prepare()
            if offline(live, "desktop")["blockers"] != ["模型凭据环境变量未配置"]:
                raise RuntimeError("Development marker blocked live preflight")
            pending_path().touch()
            if not any("未核清" in msg for msg in offline(live, "desktop")["blockers"]):
                raise RuntimeError("Release marker failed to block live preflight")
            pending_path().unlink()
            window.controller.start_job(job)
            window.controller.thread.join(45)
            if window.controller.running:
                window.controller.stop()
                raise RuntimeError("Preview timeout")
            root.destroy()
            reports = folder / "reports"
            pre = json.loads(next(reports.glob("preflight-*.json")).read_bytes())
            run = json.loads(next(reports.glob("run-*.json")).read_bytes())
            if not (pre["revision"] and pre["fingerprint"] and pre["ocr"] and all(pre["dependencies"].values())
                    and pre["blockers"] == ["模型凭据环境变量未配置"]):
                raise RuntimeError(f"Invalid preflight {pre['blockers']}")
            if run["mode"] != "dry-run" or run["failures"] or not run["simulated"]:
                raise RuntimeError(f"Preview failed {run['stop_reason']}")
            child = multiprocessing.get_context("spawn").Process(target=read_digits, args=(folder,))
            child.start()
            child.join(60)
            if child.is_alive():
                child.terminate()
                child.join()
            if child.exitcode != 0:
                raise RuntimeError("Spawned OCR failed")
            log.write_text(f"OK {pre['revision']} GUI dry-run isolated-preflight OCR 123456\n", encoding="utf-8")
        return 0
    except Exception:
        log.write_text(traceback.format_exc(), encoding="utf-8")
        return 1
