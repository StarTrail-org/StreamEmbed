"""Screen grabs on macOS 14+ go through ScreenCaptureKit (sckgrab.Grab); mss elsewhere, and for a grab ScreenCaptureKit cannot make."""
import sys
import types

from streamembed import capture, sckgrab


def test_grabber_choice(monkeypatch):
    import mss
    stock = getattr(mss, "MSS", None) or mss.mss
    monkeypatch.setattr(capture, "MACOS", True)
    monkeypatch.setattr(capture, "_SCK", [True])
    assert capture._grabber() is sckgrab.Grab
    monkeypatch.setattr(capture, "_SCK", [False])          # macOS 13 or no bindings
    assert capture._grabber() is stock
    monkeypatch.setattr(capture, "MACOS", False)
    monkeypatch.setattr(capture, "_SCK", [True])
    assert capture._grabber() is stock


def test_available_needs_macos_14_and_the_bindings(monkeypatch):
    import platform
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "ScreenCaptureKit", types.SimpleNamespace(SCScreenshotManager=object))
    monkeypatch.setattr(platform, "mac_ver", lambda: ("13.6.1", ("", "", ""), ""))
    assert not sckgrab.available()
    monkeypatch.setattr(platform, "mac_ver", lambda: ("26.6", ("", "", ""), ""))
    assert sckgrab.available()
    monkeypatch.setitem(sys.modules, "ScreenCaptureKit", None)    # not installed: import fails
    assert not sckgrab.available()
    monkeypatch.setattr(sys, "platform", "linux")
    assert not sckgrab.available()


def test_a_failed_grab_uses_mss_and_is_reported_once(monkeypatch, capsys):
    import mss
    grabbed = []

    class FakeMSS:
        def grab(self, m):
            grabbed.append(m)
            return types.SimpleNamespace(size=(m["width"], m["height"]), rgb=b"\0" * 3 * m["width"] * m["height"])

        def close(self):
            grabbed.append("closed")

    def fail(self, monitor):
        raise TimeoutError("ScreenCaptureKit did not answer in 45 s")

    monkeypatch.setattr(mss, "MSS", FakeMSS, raising=False)
    monkeypatch.setattr(sckgrab.Grab, "_grab", fail)
    monkeypatch.setattr(sckgrab.Grab, "_fallback_said", False)
    m = {"left": 0, "top": 0, "width": 4, "height": 2, "id": 1}
    with sckgrab.Grab() as g:
        assert g.grab(m).size == (4, 2)
        assert g.grab(m).size == (4, 2)
    assert grabbed == [{"left": 0, "top": 0, "width": 4, "height": 2}] * 2 + ["closed"]
    assert capsys.readouterr().err.count("ScreenCaptureKit could not grab the screen") == 1
