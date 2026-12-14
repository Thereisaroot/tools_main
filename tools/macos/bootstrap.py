"""Load the signed ShookLink release inside the native app."""

import json
import os
from pathlib import Path
import sys
import sysconfig
import tempfile

resources = Path(__file__).resolve().parent
sys.path[:0] = [str(resources), sysconfig.get_path("purelib")]

from release import Release, stage_archive


def main():
    check = sys.argv[1:] == ["--check-bundle"]
    if not check:
        logs = Path.home() / "Library/Logs/ShookLink"
        logs.mkdir(parents=True, exist_ok=True)
        with (logs / "app.log").open("a") as log:
            os.dup2(log.fileno(), 2)
    publisher = (resources / "publisher.txt").read_text().strip()
    folder = resources
    release = Release.parse(json.loads((resources / "release.json").read_bytes()))
    updates = Path.home() / "Library/Application Support/ShookLink/mac-releases"
    if (updates / "release.json").is_file():
        candidate = Release.parse(json.loads((updates / "release.json").read_bytes()))
        if candidate.sequence > release.sequence:
            folder, release = updates, candidate

    with tempfile.TemporaryDirectory(prefix="ShookLink-") as directory:
        runtime = Path(directory) / "runtime"
        stage_archive(folder / (release.name + ".zip"), release, publisher, runtime)
        sys.path.insert(0, str(runtime))
        os.chdir(Path.home())
        from shooklink import BUILD_REVISION
        from shooklink.app import main as run
        if BUILD_REVISION != release.revision:
            raise RuntimeError("ShookLink package revision mismatch")
        if check:
            from Foundation import NSBundle
            from shooklink.local_control.client import application_data_dir
            from shooklink.ui.web_terminal import ASSETS
            import ApplicationServices
            import Quartz
            if not (ASSETS / "index.html").is_file():
                raise RuntimeError("Missing terminal assets")
            print(NSBundle.mainBundle().bundleIdentifier(), BUILD_REVISION, application_data_dir())
            return 0
        return run([arg for arg in sys.argv[1:] if arg == "--debug"])


if __name__ == "__main__":
    raise SystemExit(main())
