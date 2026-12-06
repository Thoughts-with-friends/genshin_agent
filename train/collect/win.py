"""Windows access for the recorder through ctypes (no extra packages).

- DPI awareness, so window rectangles are in physical pixels (a 125 % display
  scale would otherwise crop the capture).
- Finding the game window, its client area, focus and cursor state.
- Raw Input listener: keyboard and mouse events from a hidden message-only
  window. Raw Input reports real mouse motion even while the game hides and
  re-centres the cursor, which hooks cannot.
"""

import ctypes
import struct
import threading
import time
from ctypes import wintypes

from train.collect.actions import Rect, key_name

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

WM_INPUT = 0x00FF
WM_CLOSE = 0x0010
WM_DESTROY = 0x0002
RIM_TYPEMOUSE, RIM_TYPEKEYBOARD = 0, 1
RIDEV_INPUTSINK = 0x00000100
RID_INPUT = 0x10000003
RI_KEY_BREAK = 0x01
MOUSE_MOVE_ABSOLUTE = 0x01
HWND_MESSAGE = wintypes.HWND(-3)
CURSOR_SHOWING = 0x1
HEADER_SIZE = 24 if ctypes.sizeof(ctypes.c_void_p) == 8 else 16

# (down flag, up flag, token)
_BUTTONS = ((0x0001, 0x0002, "LB"), (0x0004, 0x0008, "RB"), (0x0010, 0x0020, "MB"))
RI_MOUSE_WHEEL = 0x0400


class WNDCLASSW(ctypes.Structure):
    _fields_ = [("style", wintypes.UINT), ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int), ("hInstance", wintypes.HINSTANCE), ("hIcon", wintypes.HICON),
                ("hCursor", wintypes.HANDLE), ("hbrBackground", wintypes.HBRUSH),
                ("lpszMenuName", wintypes.LPCWSTR), ("lpszClassName", wintypes.LPCWSTR)]


class RAWINPUTDEVICE(ctypes.Structure):
    _fields_ = [("usUsagePage", wintypes.USHORT), ("usUsage", wintypes.USHORT),
                ("dwFlags", wintypes.DWORD), ("hwndTarget", wintypes.HWND)]


class CURSORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("flags", wintypes.DWORD), ("hCursor", wintypes.HANDLE),
                ("ptScreenPos", wintypes.POINT)]


def _sig(fn, res, *args):
    fn.restype = res
    fn.argtypes = list(args)
    return fn


_sig(user32.FindWindowW, wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR)
_sig(user32.GetForegroundWindow, wintypes.HWND)
_sig(user32.GetClientRect, wintypes.BOOL, wintypes.HWND, ctypes.POINTER(wintypes.RECT))
_sig(user32.ClientToScreen, wintypes.BOOL, wintypes.HWND, ctypes.POINTER(wintypes.POINT))
_sig(user32.IsWindow, wintypes.BOOL, wintypes.HWND)
_sig(user32.IsIconic, wintypes.BOOL, wintypes.HWND)
_sig(user32.GetCursorInfo, wintypes.BOOL, ctypes.POINTER(CURSORINFO))
_sig(user32.DefWindowProcW, LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
_sig(user32.RegisterClassW, wintypes.ATOM, ctypes.POINTER(WNDCLASSW))
_sig(user32.UnregisterClassW, wintypes.BOOL, wintypes.LPCWSTR, wintypes.HINSTANCE)
_sig(user32.CreateWindowExW, wintypes.HWND, wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
     ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE,
     wintypes.LPVOID)
_sig(user32.DestroyWindow, wintypes.BOOL, wintypes.HWND)
_sig(user32.RegisterRawInputDevices, wintypes.BOOL, ctypes.POINTER(RAWINPUTDEVICE), wintypes.UINT, wintypes.UINT)
_sig(user32.GetRawInputData, wintypes.UINT, wintypes.HANDLE, wintypes.UINT, wintypes.LPVOID,
     ctypes.POINTER(wintypes.UINT), wintypes.UINT)
_sig(user32.GetMessageW, wintypes.BOOL, ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT)
_sig(user32.TranslateMessage, wintypes.BOOL, ctypes.POINTER(wintypes.MSG))
_sig(user32.DispatchMessageW, LRESULT, ctypes.POINTER(wintypes.MSG))
_sig(user32.PostMessageW, wintypes.BOOL, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
_sig(user32.PostQuitMessage, None, ctypes.c_int)
_sig(kernel32.GetModuleHandleW, wintypes.HMODULE, wintypes.LPCWSTR)


def enable_dpi_awareness() -> None:
    """Per-monitor v2 DPI awareness; call before any rectangle or capture."""
    try:
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        pass


def find_window(title: str) -> int | None:
    h = user32.FindWindowW(None, title)
    return h or None


def client_rect(hwnd: int) -> Rect | None:
    """Client area in screen pixels, or None if the window is gone or minimized."""
    if not user32.IsWindow(hwnd) or user32.IsIconic(hwnd):
        return None
    r, p = wintypes.RECT(), wintypes.POINT()
    if not user32.GetClientRect(hwnd, ctypes.byref(r)) or not user32.ClientToScreen(hwnd, ctypes.byref(p)):
        return None
    return Rect(p.x, p.y, r.right - r.left, r.bottom - r.top)


def is_foreground(hwnd: int) -> bool:
    return user32.GetForegroundWindow() == hwnd


def visible_cursor() -> tuple[int, int] | None:
    """Cursor position in screen pixels if it is shown (menus), else None (camera mode)."""
    ci = CURSORINFO(cbSize=ctypes.sizeof(CURSORINFO))
    if not user32.GetCursorInfo(ctypes.byref(ci)) or not ci.flags & CURSOR_SHOWING:
        return None
    return ci.ptScreenPos.x, ci.ptScreenPos.y


def parse_raw(buf: bytes) -> list[tuple[str, object]]:
    """Events in one RAWINPUT packet: ("down"|"up", name), ("move", (dx, dy)), ("wheel", d)."""
    kind = struct.unpack_from("<I", buf, 0)[0]
    out: list[tuple[str, object]] = []
    if kind == RIM_TYPEKEYBOARD:
        _make, flags, _res, vk, _msg = struct.unpack_from("<HHHHI", buf, HEADER_SIZE)
        name = key_name(vk)
        if name:
            out.append(("up" if flags & RI_KEY_BREAK else "down", name))
    elif kind == RIM_TYPEMOUSE:
        us_flags, btn_flags, btn_data, _raw, dx, dy = struct.unpack_from("<HxxHhIii", buf, HEADER_SIZE)
        if not us_flags & MOUSE_MOVE_ABSOLUTE and (dx or dy):
            out.append(("move", (dx, dy)))  # absolute devices (tablets, remote desktop) are not supported
        for down, up, name in _BUTTONS:
            if btn_flags & down:
                out.append(("down", name))
            if btn_flags & up:
                out.append(("up", name))
        if btn_flags & RI_MOUSE_WHEEL:
            out.append(("wheel", btn_data))
    return out


class RawInputListener:
    """Collects keyboard/mouse events with `time.perf_counter()` timestamps on a thread."""

    def __init__(self):
        self._events: list[tuple[float, str, object]] = []
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._error: str | None = None
        self._hwnd = None
        self._thread = threading.Thread(target=self._run, name="raw-input", daemon=True)

    def start(self) -> "RawInputListener":
        self._thread.start()
        self._ready.wait(10)
        if self._error or not self._hwnd:
            raise OSError(self._error or "raw input listener did not start")
        return self

    def take(self) -> list[tuple[float, str, object]]:
        """Returns and clears the events collected so far (oldest first)."""
        with self._lock:
            ev, self._events = self._events, []
        return ev

    def stop(self) -> None:
        if self._hwnd:
            user32.PostMessageW(self._hwnd, WM_CLOSE, 0, 0)
        self._thread.join(5)

    def _proc(self, hwnd, msg, wparam, lparam):
        if msg == WM_INPUT:
            size = wintypes.UINT(0)
            user32.GetRawInputData(lparam, RID_INPUT, None, ctypes.byref(size), HEADER_SIZE)
            buf = ctypes.create_string_buffer(size.value)
            if user32.GetRawInputData(lparam, RID_INPUT, buf, ctypes.byref(size), HEADER_SIZE) == size.value:
                t = time.perf_counter()
                events = parse_raw(buf.raw)
                if events:
                    with self._lock:
                        self._events.extend((t, k, v) for k, v in events)
        elif msg == WM_CLOSE:
            user32.DestroyWindow(hwnd)
            return 0
        elif msg == WM_DESTROY:
            user32.PostQuitMessage(0)
            return 0
        return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    def _run(self) -> None:
        hinst = kernel32.GetModuleHandleW(None)
        cls_name = f"GenshinAgentRawInput{id(self)}"
        self._wndproc = WNDPROC(self._proc)  # keep a reference for the window's lifetime
        wc = WNDCLASSW(lpfnWndProc=self._wndproc, hInstance=hinst, lpszClassName=cls_name)
        if not user32.RegisterClassW(ctypes.byref(wc)):
            self._error = f"RegisterClassW failed ({ctypes.get_last_error()})"
            self._ready.set()
            return
        hwnd = user32.CreateWindowExW(0, cls_name, "", 0, 0, 0, 0, 0, HWND_MESSAGE, None, hinst, None)
        devices = (RAWINPUTDEVICE * 2)(RAWINPUTDEVICE(1, 2, RIDEV_INPUTSINK, hwnd),
                                       RAWINPUTDEVICE(1, 6, RIDEV_INPUTSINK, hwnd))
        if not hwnd or not user32.RegisterRawInputDevices(devices, 2, ctypes.sizeof(RAWINPUTDEVICE)):
            self._error = f"raw input registration failed ({ctypes.get_last_error()})"
            if hwnd:
                user32.DestroyWindow(hwnd)
            self._ready.set()
            return
        self._hwnd = hwnd
        self._ready.set()
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))
        user32.UnregisterClassW(cls_name, hinst)
