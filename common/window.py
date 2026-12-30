"""Window lookup, platform-dispatched.

The only API bots use is get_bounds(title_substring) -> (left, top,
width, height) in screen coordinates. On Windows that's pygetwindow; on
macOS it's a Quartz window-list query (pygetwindow's macOS backend is
mostly NotImplementedError, so its import lives inside the Windows
branch — keeping module import safe everywhere).

macOS coordinate note: kCGWindowBounds is in points with a top-left
origin in global coords — the same space pyautogui and mss region
requests use on macOS, so the window-relative convention carries over
unchanged (capture normalization in common/capture.py handles Retina
pixel density).
"""
import sys


class WindowNotFoundError(RuntimeError):
    pass


def get_bounds(title_substring: str = "Idleon") -> tuple[int, int, int, int]:
    """Return (left, top, width, height) of the first visible window whose title contains the substring."""
    if sys.platform == "darwin":
        return _get_bounds_quartz(title_substring)
    return _get_bounds_pygetwindow(title_substring)


def window_covered_by(title_substring: str, bounds: tuple[int, int, int, int]) -> str | None:
    """Title of another window in front of the one with these bounds, None
    when it is in view. Looks at the middle and near the corners."""
    if sys.platform != "win32":
        return None
    left, top, width, height = bounds
    for fx, fy in ((0.5, 0.5), (0.1, 0.1), (0.9, 0.1), (0.1, 0.9), (0.9, 0.9)):
        title = _title_at(int(left + fx * width), int(top + fy * height))
        if title_substring.lower() not in title.lower():
            return title or "(untitled window)"
    return None


def _title_at(x: int, y: int) -> str:
    """Title of the top-level window at a screen point."""
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32")
    user32.WindowFromPoint.argtypes, user32.WindowFromPoint.restype = [wintypes.POINT], wintypes.HWND
    user32.GetAncestor.argtypes, user32.GetAncestor.restype = [wintypes.HWND, wintypes.UINT], wintypes.HWND
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    root = user32.GetAncestor(user32.WindowFromPoint(wintypes.POINT(x, y)), 2)  # GA_ROOT
    text = ctypes.create_unicode_buffer(256)
    user32.GetWindowTextW(root, text, 256)
    return text.value


def _get_bounds_pygetwindow(title_substring: str) -> tuple[int, int, int, int]:
    import pygetwindow as gw

    for w in gw.getAllWindows():
        if title_substring.lower() in w.title.lower() and w.visible and w.width > 0 and w.height > 0:
            return w.left, w.top, w.width, w.height
    raise WindowNotFoundError(f"No visible window found with title containing {title_substring!r}")


def _get_bounds_quartz(title_substring: str) -> tuple[int, int, int, int]:
    import Quartz

    needle = title_substring.lower()
    # Until Screen Recording permission is granted, kCGWindowName comes
    # back empty — so also match the owner (process) name, which is
    # always visible. The Idleon process name is likely "LegendsOfIdleon"
    # (no spaces), so compare space-stripped too.
    needle_tight = needle.replace(" ", "")
    window_list = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
        Quartz.kCGNullWindowID,
    )
    for info in window_list or []:
        if info.get(Quartz.kCGWindowLayer, 0) != 0:  # 0 = normal app windows
            continue
        name = (info.get(Quartz.kCGWindowName) or "").lower()
        owner = (info.get(Quartz.kCGWindowOwnerName) or "").lower()
        if needle not in name and needle_tight not in owner.replace(" ", ""):
            continue
        bounds = info.get(Quartz.kCGWindowBounds) or {}
        left, top = int(bounds.get("X", 0)), int(bounds.get("Y", 0))
        width, height = int(bounds.get("Width", 0)), int(bounds.get("Height", 0))
        if width > 0 and height > 0:
            return left, top, width, height
    raise WindowNotFoundError(f"No visible window found with title containing {title_substring!r}")
