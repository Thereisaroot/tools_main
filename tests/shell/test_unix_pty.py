import os
import sys
import threading

import pytest

if os.name != "posix":
    pytest.skip("Unix PTY only", allow_module_level=True)

from shooklink.shell.unix_pty import UnixPtyProcess


@pytest.mark.filterwarnings("error:This process.*fork")
def test_real_unix_pty_runs_interactive_shell_and_reports_exit(monkeypatch, tmp_path):
    # A Finder-launched application is not started in the source checkout.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    def reject_fork():
        raise AssertionError("Unix PTY must not fork the multi-threaded GUI process")

    monkeypatch.setattr(os, "fork", reject_fork)
    output = bytearray()
    exited = threading.Event()
    exit_codes = []
    process = UnixPtyProcess(
        lambda data: output.extend(data),
        lambda code: (exit_codes.append(code), exited.set()),
        command=["/bin/sh"],
    )

    process.start(80, 24)
    process.resize(100, 30)
    process.write(b"printf 'PTY_OK\\n'\nexit\n")

    assert exited.wait(5), output.decode(errors="replace")
    assert b"PTY_OK" in output
    assert exit_codes == [0]
    assert not process.is_running()
    process.terminate()


def test_default_shell_command_is_available():
    process = UnixPtyProcess(lambda data: None, lambda code: None)

    assert process.command[0] == os.environ.get("SHELL", "/bin/sh")
    if sys.platform == "darwin":
        assert process.command[-1] == "-l"
