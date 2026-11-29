"""macOS 14 and later: screen grabs with ScreenCaptureKit, behind the part of the mss interface that capture.screen_frames uses.

mss grabs with CGWindowListCreateImage, which Apple deprecated in macOS 14 and obsoleted in the macOS 15 SDK; on macOS 26 a capture-only
process using it was seen to grow over a day (issue #1). This grabs each display with SCScreenshotManager instead:
    with Grab() as sct:
        sct.monitors                # as mss: [all displays, display 1 (main), display 2, ...], left/top/width/height in points
        shot = sct.grab(sct.monitors[1])
        shot.size, shot.rgb         # as mss.ScreenShot: (width, height) and packed RGB bytes, at point resolution like mss
Displays are listed as mss lists them (CGGetActiveDisplayList order, CGDisplayBounds), so display numbers and stream keys do not
change. A grab that ScreenCaptureKit cannot make is made with mss instead (reported once per process).
"""
from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass

TIMEOUT_S = 45.0        # below the capture's 60 s "has not returned" watchdog, so the mss fallback still has a chance


@dataclass
class Shot:
    size: tuple[int, int]
    rgb: bytes


def available() -> bool:
    """macOS 14 or later with the ScreenCaptureKit bindings (pyobjc-framework-ScreenCaptureKit) installed."""
    if sys.platform != "darwin":
        return False
    import platform
    try:
        if int(platform.mac_ver()[0].split(".")[0]) < 14:
            return False
        import ScreenCaptureKit
        return hasattr(ScreenCaptureKit, "SCScreenshotManager")
    except (ImportError, ValueError):
        return False


def _wait(start):
    """start(handler), then the arguments the completion handler was called with. On the main thread the run loop turns while
    waiting, since a handler may be delivered on the main queue."""
    done, out = threading.Event(), []

    def handler(*args):
        out.append(args)
        done.set()

    start(handler)
    if threading.current_thread() is threading.main_thread():
        import CoreFoundation as CF
        end = time.monotonic() + TIMEOUT_S
        while not done.is_set() and time.monotonic() < end:
            CF.CFRunLoopRunInMode(CF.kCFRunLoopDefaultMode, 0.01, False)
    else:
        done.wait(TIMEOUT_S)
    if not done.is_set():
        raise TimeoutError(f"ScreenCaptureKit did not answer in {TIMEOUT_S:.0f} s")
    return out[0]


def _active_displays() -> list[int]:
    import Quartz
    _, ids, n = Quartz.CGGetActiveDisplayList(32, None, None)
    return list(ids[:n])


class Grab:
    _content = None             # SCShareableContent, kept while the set of displays stays the same
    _content_ids: tuple = ()
    _fallback_said = False

    def __init__(self):
        self._monitors = None
        self._mss = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def close(self) -> None:
        if self._mss is not None:
            self._mss.close()
            self._mss = None

    @property
    def monitors(self) -> list[dict]:
        """Listed once per Grab (screen_frames makes a new one for every capture)."""
        if self._monitors is None:
            import Quartz
            out = []
            for did in _active_displays():
                r = Quartz.CGRectStandardize(Quartz.CGDisplayBounds(did))
                w, h = r.size.width, r.size.height
                if Quartz.CGDisplayRotation(did) in (90.0, -90.0):
                    w, h = h, w
                out.append({"left": int(r.origin.x), "top": int(r.origin.y), "width": int(w), "height": int(h), "id": int(did)})
            if out:
                left, top = min(m["left"] for m in out), min(m["top"] for m in out)
                right, bottom = max(m["left"] + m["width"] for m in out), max(m["top"] + m["height"] for m in out)
                whole = {"left": left, "top": top, "width": right - left, "height": bottom - top}
            else:
                whole = {"left": 0, "top": 0, "width": 0, "height": 0}
            self._monitors = [whole] + out
        return self._monitors

    def grab(self, monitor: dict):
        try:
            return self._grab(monitor)
        except Exception as e:
            if not Grab._fallback_said:
                Grab._fallback_said = True
                print(f"streamembed: ScreenCaptureKit could not grab the screen ({type(e).__name__}: {e}); using mss when it fails",
                      file=sys.stderr, flush=True)
            if self._mss is None:
                import mss
                self._mss = (getattr(mss, "MSS", None) or mss.mss)()
            return self._mss.grab({k: monitor[k] for k in ("left", "top", "width", "height")})

    @classmethod
    def _display(cls, did: int):
        import ScreenCaptureKit as SCK
        ids = tuple(_active_displays())
        if cls._content is None or ids != cls._content_ids:
            content, err = _wait(SCK.SCShareableContent.getShareableContentWithCompletionHandler_)
            if content is None:
                raise PermissionError(f"ScreenCaptureKit cannot list the displays: {err}")
            cls._content, cls._content_ids = content, ids
        for d in cls._content.displays():
            if d.displayID() == did:
                return d
        cls._content = None
        raise LookupError(f"display {did} is not available to ScreenCaptureKit")

    def _grab(self, monitor: dict) -> Shot:
        import objc
        import Quartz
        import ScreenCaptureKit as SCK
        from PIL import Image
        did = monitor.get("id") or next(m["id"] for m in self.monitors[1:]
                                        if all(m[k] == monitor[k] for k in ("left", "top", "width", "height")))
        with objc.autorelease_pool():
            display = self._display(did)
            filt = SCK.SCContentFilter.alloc().initWithDisplay_excludingWindows_(display, [])
            cfg = SCK.SCStreamConfiguration.alloc().init()
            cfg.setWidth_(monitor["width"])                 # points, as mss (kCGWindowImageNominalResolution)
            cfg.setHeight_(monitor["height"])
            cfg.setShowsCursor_(False)                      # mss has no cursor either
            image, err = _wait(lambda h: SCK.SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_(filt, cfg, h))
            if image is None:
                raise RuntimeError(f"ScreenCaptureKit capture failed: {err}")
            w, h = Quartz.CGImageGetWidth(image), Quartz.CGImageGetHeight(image)
            data = Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(image))
            img = Image.frombuffer("RGB", (w, h), bytes(data), "raw", "BGRX", Quartz.CGImageGetBytesPerRow(image), 1)
            return Shot((w, h), img.tobytes())
