"""Build from committed files only, in a clean temporary directory."""
from importlib import metadata
from pathlib import Path
import os
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "dist"
NAME = "AutoCOC-1.0.1-windows-x64-setup.exe"


def licenses(target):
    base = Path(sys.base_prefix)
    target.mkdir()
    shutil.copyfile(base / "LICENSE.txt", target / "Python.txt")
    shutil.copyfile(base / "tcl/tk8.6/license.terms", target / "Tk.txt")
    for dist in metadata.distributions():
        for item in dist.files or ():
            if item.name.lower().startswith(("license", "licence", "copying", "notice", "thirdpartynotices")):
                dest = target / dist.name / str(item)
                if ".." in dest.parts or not item.locate().is_file():
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(item.locate(), dest)
    shutil.copyfile(metadata.distribution("packaging").locate_file(
        next(p for p in metadata.files("packaging") if p.name == "LICENSE.APACHE")),
        target / "RapidOCR-PaddleOCR-Apache-2.0.txt")


def build_app(stage, revision):
    os.chdir(stage)
    subprocess.run(["git", "-C", ROOT, "archive", "--format=zip", "-o", stage / "source.zip",
                    revision, "assets", "src/autococ", "config.example.toml", "packaging/windows",
                    "docs/examples", "routine.event-line.toml", "README.md", "docs/v1.md"], check=True)
    with ZipFile("source.zip") as archive:
        archive.extractall()
    icon = Image.open("src/autococ/ui/castle.png").convert("RGBA")
    ImageOps.pad(icon, (256, 256), method=Image.Resampling.LANCZOS).save("castle.ico")
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--windowed", "--onedir",
           "--name", "AutoCOC", "--contents-directory", "src", "--paths", "src",
           "--icon", "castle.ico", "--version-file", "packaging/windows/version.txt",
           "--collect-all", "rapidocr", "--collect-binaries", "onnxruntime",
           "--exclude-module", "pytest", "--exclude-module", "IPython"]
    for package in ("opencv-python", "numpy", "onnxruntime", "rapidocr"):
        cmd.extend(["--copy-metadata", package])
    subprocess.run([*cmd, "packaging/windows/launcher.py"], check=True)
    app = Path("dist/AutoCOC")
    for folder in ("assets", "src/autococ", "docs"):
        shutil.copytree(folder, app / folder, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    for file in ("config.example.toml", "routine.event-line.toml", "README.md"):
        shutil.copyfile(file, app / file)
    (app / "REVISION").write_text(revision + "\n", encoding="ascii")
    licenses(app / "licenses")
    return app


def build(stage, revision):
    app = build_app(stage, revision)
    # Delete only files owned by this version. Leave unrelated files and user data alone.
    with Path("remove.nsh").open("w", encoding="utf-8-sig") as remove:
        for entry in sorted(app.rglob("*"), reverse=True):
            command = "RMDir" if entry.is_dir() else "Delete"
            relative = str(entry.relative_to(app)).replace("$", "$$")
            print(f'{command} "$INSTDIR\\{relative}"', file=remove)
    shutil.copyfile("packaging/windows/installer.nsi", "installer.nsi")
    subprocess.run([os.environ.get("MAKENSIS", "makensis.exe"), "/V2", "installer.nsi"], check=True)
    OUTPUT.mkdir(exist_ok=True)
    shutil.copyfile(NAME, OUTPUT / NAME)


if __name__ == "__main__":
    if sys.platform != "win32" or sys.maxsize <= 2**32:
        raise SystemExit("Requires 64-bit Windows Python")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    with TemporaryDirectory(prefix="autococ-build-") as directory:
        try:
            build(Path(directory), commit)
        finally:
            os.chdir(ROOT)
