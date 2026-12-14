import pytest

from tools.macos import install


def test_mac_host_identity_is_pinned_and_never_silently_replaced(tmp_path, monkeypatch):
    app = tmp_path / "ShookLink.app"
    releases = tmp_path / "mac-releases"
    monkeypatch.setattr(install, "APP", app)
    monkeypatch.setattr(install, "UPDATES", releases)
    hashes = ["a" * 40]
    monkeypatch.setattr(install, "host_cdhash", lambda app: hashes[0])
    app.mkdir()
    install.pin_host()
    install.verify_host()
    hashes[0] = "b" * 40
    with pytest.raises(ValueError, match="signature"):
        install.verify_host()
    with pytest.raises(ValueError, match="signature"):
        install.pin_host()
    app.rmdir()
    with pytest.raises(ValueError, match="missing"):
        install.verify_host()
    with pytest.raises(ValueError, match="rebuild"):
        install.build(tmp_path / "new.app", None, None, None)


def test_icon_update_stays_out_of_signed_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(install, "UPDATES", tmp_path / "mac-releases")
    install.install_icon()
    assert (install.UPDATES / "ShookLink.icns").read_bytes() == (
        install.HERE / "ShookLink.icns"
    ).read_bytes()
