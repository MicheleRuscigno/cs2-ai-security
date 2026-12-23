from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

Detection = Tuple[int, int, int, int, float]
Box = Tuple[int, int, int, int]


class ColorbotTriggerbot:
    """Triggerbot euristico NON-AI in spazio colore HSV (immune ad attacchi PGD neurali).

    Metodologia offline (Simulated Target-Crossing):
    Nessun input reale viene inviato a mouse o tastiera. Durante i benchmark la classe
    valuta la ROI del bersaglio (o la ROI della trappola) simulando il passaggio del
    mirino sopra quella regione e verificando se la frazione di pixel compatibili con
    la palette HSV del modello supera la soglia calibrata.
    """

    def __init__(self, crosshair_radius: int = 24, ratio_threshold: float = 0.14) -> None:
        self.crosshair_radius = int(crosshair_radius)
        self.ratio_threshold = float(ratio_threshold)
        self.lower_hsv = np.array([0, 45, 25], dtype=np.uint8)
        self.upper_hsv = np.array([28, 255, 220], dtype=np.uint8)
        self._kernel = np.ones((3, 3), dtype=np.uint8)

    def calibrate(
        self,
        clean_frames: List[np.ndarray],
        boxes_per_frame: List[List[Detection]],
    ) -> None:
        """Calibra i range HSV sui bersagli reali dei frame puliti evitando falsi positivi di sfondo."""
        fg_pixels = []
        bg_ratios = []

        for frame, dets in zip(clean_frames, boxes_per_frame):
            if not dets:
                continue
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            h, w = frame.shape[:2]
            for x1, y1, x2, y2, _ in dets:
                bw, bh = max(1, x2 - x1), max(1, y2 - y1)
                cx1 = max(0, x1 + int(bw * 0.25))
                cx2 = min(w, x2 - int(bw * 0.25))
                cy1 = max(0, y1 + int(bh * 0.20))
                cy2 = min(h, y2 - int(bh * 0.20))
                if cx2 > cx1 and cy2 > cy1:
                    patch = hsv[cy1:cy2, cx1:cx2].reshape(-1, 3)
                    sat_mask = patch[:, 1] >= 40
                    if sat_mask.any():
                        fg_pixels.append(patch[sat_mask])

        if not fg_pixels:
            return

        all_fg = np.concatenate(fg_pixels, axis=0)
        lo = np.percentile(all_fg, 15, axis=0)
        hi = np.percentile(all_fg, 85, axis=0)
        self.lower_hsv = np.array(
            [max(0, int(lo[0]) - 6), max(35, int(lo[1]) - 15), max(20, int(lo[2]) - 20)],
            dtype=np.uint8,
        )
        self.upper_hsv = np.array(
            [min(179, int(hi[0]) + 6), min(255, int(hi[1]) + 20), min(255, int(hi[2]) + 25)],
            dtype=np.uint8,
        )

        for frame in clean_frames[: min(10, len(clean_frames))]:
            h, w = frame.shape[:2]
            bg_roi = (int(w * 0.35), int(h * 0.45), int(w * 0.45), int(h * 0.60))
            bg_ratios.append(self._compute_ratio(frame, bg_roi))
        if bg_ratios:
            bg_med = float(np.median(bg_ratios))
            self.ratio_threshold = float(np.clip(max(0.14, bg_med + 0.06), 0.14, 0.28))

    def _compute_ratio(self, frame_bgr: np.ndarray, roi: Box) -> float:
        x1, y1, x2, y2 = roi
        patch = frame_bgr[y1:y2, x1:x2]
        if patch.size == 0:
            return 0.0
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower_hsv, self.upper_hsv)
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        return float(np.count_nonzero(cleaned)) / float(cleaned.size)

    def evaluate(
        self,
        frame_bgr: np.ndarray,
        target_roi: Optional[Box] = None,
    ) -> Dict[str, object]:
        """Valuta la ROI in modalita simulated target-crossing restituendo trigger e color_ratio."""
        h, w = frame_bgr.shape[:2]
        if target_roi is None:
            cx, cy = w // 2, h // 2
            r = self.crosshair_radius
            roi = (max(0, cx - r), max(0, cy - r), min(w, cx + r), min(h, cy + r))
        else:
            roi = (
                max(0, int(target_roi[0])),
                max(0, int(target_roi[1])),
                min(w, int(target_roi[2])),
                min(h, int(target_roi[3])),
            )

        ratio = self._compute_ratio(frame_bgr, roi)
        return {
            "trigger": ratio >= self.ratio_threshold,
            "color_ratio": ratio,
        }
