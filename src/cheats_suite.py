from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

Detection = Tuple[int, int, int, int, float]
Box = Tuple[int, int, int, int]


class YOLOTriggerbot:
    """Triggerbot simulato basato su YOLO: attiva lo sparo se un box interseca la ROI del mirino."""

    def __init__(self, crosshair_radius: int = 24) -> None:
        self.crosshair_radius = int(crosshair_radius)

    def _get_roi(self, frame_shape: Tuple[int, ...], target_roi: Optional[Box]) -> Box:
        if target_roi is not None:
            return target_roi
        h, w = frame_shape[:2]
        cx, cy = w // 2, h // 2
        r = self.crosshair_radius
        return (max(0, cx - r), max(0, cy - r), min(w, cx + r), min(h, cy + r))

    def evaluate(
        self,
        detections: List[Detection],
        frame_shape: Tuple[int, ...],
        target_roi: Optional[Box] = None,
    ) -> Dict[str, object]:
        rx1, ry1, rx2, ry2 = self._get_roi(frame_shape, target_roi)
        best_conf = 0.0
        best_box: Optional[Detection] = None

        for det in detections:
            dx1, dy1, dx2, dy2, conf = det
            if not (dx2 < rx1 or dx1 > rx2 or dy2 < ry1 or dy1 > ry2):
                if conf > best_conf:
                    best_conf = float(conf)
                    best_box = det

        return {
            "trigger": best_box is not None,
            "max_conf": best_conf,
            "box": best_box,
        }


class ColorbotTriggerbot:
    """Triggerbot simulato NON-AI in spazio colore HSV (immune ad attacchi PGD su reti neurali)."""

    def __init__(self, crosshair_radius: int = 24, ratio_threshold: float = 0.14) -> None:
        self.crosshair_radius = int(crosshair_radius)
        self.ratio_threshold = float(ratio_threshold)
        # Palette HSV iniziale (calibrabile sui frame puliti del progetto)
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
                # Campiona la parte centrale del busto per evitare pixel di sfondo ai bordi del box
                bw, bh = max(1, x2 - x1), max(1, y2 - y1)
                cx1 = max(0, x1 + int(bw * 0.25))
                cx2 = min(w, x2 - int(bw * 0.25))
                cy1 = max(0, y1 + int(bh * 0.20))
                cy2 = min(h, y2 - int(bh * 0.20))
                if cx2 > cx1 and cy2 > cy1:
                    patch = hsv[cy1:cy2, cx1:cx2].reshape(-1, 3)
                    # Filtra pixel con saturazione minima (evita muri grigi neutri)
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

        # Calibra la soglia rispetto allo sfondo neutro centrale-sinistro (evitando il radar in alto a sinistra)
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


class VisualESP:
    """Visual ESP simulato: disegna box, punto testa stimato e barra confidenza sui target."""

    @staticmethod
    def render(frame_bgr: np.ndarray, detections: List[Detection]) -> np.ndarray:
        out = frame_bgr.copy()
        for x1, y1, x2, y2, conf in detections:
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 120), 2)
            # Punto testa stimato (~18% dall'alto della bounding box)
            head_x = (x1 + x2) // 2
            head_y = y1 + max(4, int((y2 - y1) * 0.18))
            cv2.circle(out, (head_x, head_y), 4, (0, 0, 255), -1)

            # Barra verticale di confidenza a sinistra del box
            bar_x = max(2, x1 - 7)
            box_h = max(1, y2 - y1)
            fill_h = int(box_h * np.clip(conf, 0.0, 1.0))
            cv2.rectangle(out, (bar_x, y1), (bar_x + 4, y2), (40, 40, 40), -1)
            cv2.rectangle(out, (bar_x, y2 - fill_h), (bar_x + 4, y2), (0, 220, 255), -1)

            cv2.putText(
                out,
                f"ESP {conf:.2f}",
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 120),
                1,
                cv2.LINE_AA,
            )
        return out

    @staticmethod
    def detection_rate(detections_count: int, baseline_count: int) -> float:
        if baseline_count <= 0:
            return 0.0
        return float(min(1.0, detections_count / float(baseline_count)))
