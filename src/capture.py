from typing import Dict, Tuple

import mss
import numpy as np
import pygetwindow as gw

import config


class ScreenCapture:
    """Cattura la finestra di CS2 se aperta, altrimenti un riquadro centrale 800x600."""

    def __init__(self) -> None:
        self._sct = mss.mss()
        self._num_monitors = max(1, len(self._sct.monitors) - 1)
        self.monitor_index = min(max(1, config.MONITOR_INDEX), self._num_monitors)

    def next_monitor(self) -> int:
        self.monitor_index = (self.monitor_index % self._num_monitors) + 1
        return self.monitor_index

    def _get_fallback_region(self) -> Dict[str, int]:
        mon = self._sct.monitors[self.monitor_index]
        width = min(config.FALLBACK_WIDTH, mon["width"])
        height = min(config.FALLBACK_HEIGHT, mon["height"])
        left = mon["left"] + (mon["width"] - width) // 2
        top = mon["top"] + (mon["height"] - height) // 2
        return {"left": left, "top": top, "width": width, "height": height}

    def _get_capture_region(self) -> Tuple[Dict[str, int], str]:
        try:
            windows = gw.getWindowsWithTitle(config.CS2_WINDOW_TITLE)
            for win in windows:
                if win.visible and not win.isMinimized and win.width > 100 and win.height > 100:
                    region = {
                        "left": max(0, int(win.left)),
                        "top": max(0, int(win.top)),
                        "width": int(win.width),
                        "height": int(win.height),
                    }
                    return region, f"CS2 | Mon: {self.monitor_index}/{self._num_monitors}"
        except Exception:
            pass
        return self._get_fallback_region(), f"Mon: {self.monitor_index}/{self._num_monitors}"

    def grab(self) -> Tuple[np.ndarray, str]:
        region, source = self._get_capture_region()
        raw = np.asarray(self._sct.grab(region))
        frame_bgr = np.ascontiguousarray(raw[:, :, :3])
        return frame_bgr, source

    def close(self) -> None:
        self._sct.close()

    def __enter__(self) -> "ScreenCapture":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
