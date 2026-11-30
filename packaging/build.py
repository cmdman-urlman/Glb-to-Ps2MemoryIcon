"""Build a standalone Glb to Ps2MemoryIcon package for the current OS with PyInstaller.

    python -m pip install -r requirements.txt pyinstaller
    python packaging/build.py            # -> dist/Glb-to-Ps2MemoryIcon-<version>-<os>-<arch>.zip / .tar.gz

Windows: folder with Glb-to-Ps2MemoryIcon.exe (zip)
macOS:   Glb-to-Ps2MemoryIcon.app bundle (zip, made with ditto so the bundle stays valid)
Linux:   folder with the Glb-to-Ps2MemoryIcon executable (tar.gz, keeps the executable bit)
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = "Glb-to-Ps2MemoryIcon"


def version() -> str:
    ns: dict = {}
    with open(os.path.join(ROOT, "glb_to_ps2memoryicon", "__init__.py"), encoding="utf-8") as fh:
        exec(fh.read(), ns)
    return ns["__version__"]


def os_tag() -> str:
    return {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")


def arch_tag() -> str:
    m = platform.machine().lower()
    return {"amd64": "x64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(m, m)


def run_pyinstaller() -> None:
    sep = os.pathsep
    args = [
        sys.executable, "-m", "PyInstaller", os.path.join(ROOT, "packaging", "launcher.py"),
        "--name", NAME, "--windowed", "--noconfirm", "--clean",
        "--paths", ROOT,
        "--distpath", os.path.join(ROOT, "dist"), "--workpath", os.path.join(ROOT, "build"),
        "--specpath", os.path.join(ROOT, "build"),
        "--collect-submodules", "glb_to_ps2memoryicon",
        "--collect-data", "glb_to_ps2memoryicon",          # gui/resources/app_icon.png (window icon)
        # PyOpenGL picks its platform and array back-ends at run time
        "--collect-submodules", "OpenGL.platform",
        "--collect-submodules", "OpenGL.arrays",
        "--add-data", f"{os.path.join(ROOT, 'README.md')}{sep}.",
        # unused Qt modules that would only make the download bigger
        "--exclude-module", "PySide6.QtWebEngineCore", "--exclude-module", "PySide6.QtWebEngineWidgets",
        "--exclude-module", "PySide6.Qt3DCore", "--exclude-module", "PySide6.QtQuick",
        "--exclude-module", "PySide6.QtQml", "--exclude-module", "PySide6.QtMultimedia",
        "--exclude-module", "PySide6.QtPdf", "--exclude-module", "PySide6.QtCharts",
        "--exclude-module", "tkinter", "--exclude-module", "pytest",
    ]
    if sys.platform == "darwin":
        args += ["--osx-bundle-identifier", "io.github.glb-to-ps2memoryicon",
                 "--icon", os.path.join(ROOT, "packaging", "icon.icns")]
    elif sys.platform == "win32":
        args += ["--icon", os.path.join(ROOT, "packaging", "icon.ico")]
    subprocess.run(args, check=True, cwd=ROOT)


def executable() -> str:
    dist = os.path.join(ROOT, "dist")
    if sys.platform == "darwin":
        return os.path.join(dist, f"{NAME}.app", "Contents", "MacOS", NAME)
    return os.path.join(dist, NAME, NAME + (".exe" if sys.platform == "win32" else ""))


def selftest() -> None:
    exe = executable()
    print("running", exe, "--selftest")
    r = subprocess.run([exe, "--selftest"], timeout=300)
    if r.returncode != 0:
        raise SystemExit(f"packaged self-test failed (exit code {r.returncode})")
    print("packaged self-test passed")


def archive() -> str:
    dist = os.path.join(ROOT, "dist")
    base = f"{NAME}-{version()}-{os_tag()}-{arch_tag()}"
    if sys.platform == "darwin":
        out = os.path.join(dist, base + ".zip")
        subprocess.run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", f"{NAME}.app", out],
                       check=True, cwd=dist)
    elif sys.platform == "win32":
        out = shutil.make_archive(os.path.join(dist, base), "zip", dist, NAME)
    else:
        out = os.path.join(dist, base + ".tar.gz")
        with tarfile.open(out, "w:gz") as tf:
            tf.add(os.path.join(dist, NAME), arcname=NAME)
    print("archive:", out)
    return out


if __name__ == "__main__":
    for d in ("build", "dist"):
        shutil.rmtree(os.path.join(ROOT, d), ignore_errors=True)
    run_pyinstaller()
    if "--no-selftest" not in sys.argv:
        selftest()
    path = archive()
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as fh:
            fh.write(f"archive={path}\n")
