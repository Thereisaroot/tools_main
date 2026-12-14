"""Install a local Mac app, or update its signed payload without re-signing it."""

import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import sysconfig
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from shooklink.live_update.enrollment import local_signer
from shooklink.live_update.release import Release, atomic_json, stage_archive
from shooklink.local_control.client import application_data_dir

BUNDLE_ID = "com.thereisaroot.ShookLink"
APP = Path.home() / "Applications/ShookLink.app"
UPDATES = Path.home() / "Library/Application Support/ShookLink/mac-releases"


def run(*args):
    subprocess.run(args, check=True)


def build(app, publisher, release, archive):
    resources = app / "Contents/Resources"
    binary = app / "Contents/MacOS/ShookLink"
    resources.mkdir(parents=True)
    binary.parent.mkdir()
    shutil.copyfile(HERE / "ShookLink.icns", resources / "ShookLink.icns")
    shutil.copyfile(HERE / "bootstrap.py", resources / "bootstrap.py")
    shutil.copyfile(ROOT / "shooklink/live_update/release.py", resources / "release.py")
    shutil.copyfile(archive, resources / archive.name)
    (resources / "publisher.txt").write_text(publisher)
    atomic_json(resources / "release.json", release.as_dict())
    info = dict(
        CFBundleExecutable="ShookLink", CFBundleName="ShookLink", CFBundlePackageType="APPL",
        CFBundleIdentifier=BUNDLE_ID, CFBundleVersion="1", CFBundleShortVersionString="1.0",
        CFBundleIconFile="ShookLink.icns",
        NSHighResolutionCapable=True,
        NSInputMonitoringUsageDescription="Detect the local switch shortcut and share input with the trusted serial peer.",
        NSAccessibilityUsageDescription="Apply keyboard and pointer events from the trusted serial peer.",
    )
    (app / "Contents/Info.plist").write_bytes(plistlib.dumps(info))
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    python = Path(sys.base_prefix) / "bin" / f"python{version}"
    library = Path(sys.base_prefix) / "lib" / f"libpython{version}.dylib"
    run("xcrun", "clang", "-O2", "-fobjc-arc", "-framework", "Foundation",
        "-I", sysconfig.get_path("include"), f'-DPY_HOME="{sys.base_prefix}"',
        f'-DPY_EXE="{python}"', HERE / "main.m", library, "-o", binary)
    run("codesign", "--force", "--sign", "-", "--identifier", BUNDLE_ID, app)
    run("codesign", "--verify", "--strict", app)
    run(binary, "--check-bundle")


def install(manifest):
    release = Release.parse(json.loads(manifest.read_bytes()))
    archive = manifest.with_name(release.name + ".zip")
    publisher = local_signer(application_data_dir()).public_bytes.hex()
    APP.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=APP.parent) as scratch:
        work = Path(scratch)
        stage_archive(archive, release, publisher, work / "verify")
        if not APP.exists():
            bundle = work / APP.name
            build(bundle, publisher, release, archive)
            bundle.rename(APP)
        else:
            run("codesign", "--verify", "--strict", APP)
            resources = APP / "Contents/Resources"
            if (resources / "publisher.txt").read_text().strip() != publisher:
                raise ValueError("Installed app uses a different release publisher")
            current = Release.parse(json.loads((resources / "release.json").read_bytes()))
            active = UPDATES / "release.json"
            if active.exists():
                current = Release.parse(json.loads(active.read_bytes()))
            if current != release:
                if current.sequence >= release.sequence:
                    raise ValueError("New release sequence required")
                UPDATES.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=UPDATES) as tmp:
                    staged = Path(tmp) / archive.name
                    shutil.copyfile(archive, staged)
                    os.replace(staged, UPDATES / archive.name)
                atomic_json(active, release.as_dict())
    run(APP / "Contents/MacOS/ShookLink", "--check-bundle")
    print(APP)


if __name__ == "__main__":
    if sys.platform != "darwin" or len(sys.argv) != 2:
        raise SystemExit("Usage on macOS: python3 tools/macos/install.py dist/ShookLink-REV.release.json")
    install(Path(sys.argv[1]))
