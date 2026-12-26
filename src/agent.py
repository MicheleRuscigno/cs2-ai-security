from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import onnxruntime as ort

import config

Detection = Tuple[int, int, int, int, float]
DEFAULT_ONNX_PATH = config.MODELS_DIR / "cs2_il_agent.onnx"


class ProImitationAgent:
    """Agente Behavioral Cloning (addestrato su match Pro CS2) con inferenza ONNX CPU (<1 ms)."""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_ONNX_PATH
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Modello ONNX non trovato in: {self.model_path}\n"
                "1) Apri 'notebooks/train_imitation_learning_colab.ipynb' su Google Colab (GPU T4).\n"
                "2) Esegui tutte le celle per addestrare ed esportare 'cs2_il_agent.onnx'.\n"
                f"3) Copia il file scaricato dentro: {config.MODELS_DIR}"
            )

        self.session = ort.InferenceSession(
            str(self.model_path), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.prev_dx = 0.0
        self.prev_dy = 0.0

    def reset(self) -> None:
        self.prev_dx = 0.0
        self.prev_dy = 0.0

    @staticmethod
    def select_target(
        detections: List[Detection], frame_w: int, frame_h: int
    ) -> Optional[Tuple[float, float, float, float, float]]:
        """Seleziona il bersaglio 'person' piu vicino al centro del mirino."""
        if not detections or frame_w <= 0 or frame_h <= 0:
            return None

        half_w = frame_w * 0.5
        half_h = frame_h * 0.5
        best_dist = float("inf")
        best_feat = None

        for x1, y1, x2, y2, conf in detections:
            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5
            dx = (cx - half_w) / half_w
            dy = (cy - half_h) / half_h
            dist_sq = dx * dx + dy * dy
            if dist_sq < best_dist:
                best_dist = dist_sq
                tw = max(0.0, (x2 - x1) / frame_w)
                th = max(0.0, (y2 - y1) / frame_h)
                best_feat = (float(dx), float(dy), float(tw), float(th), float(conf))

        return best_feat

    def predict(
        self, detections: List[Detection], frame_shape: Tuple[int, ...]
    ) -> Tuple[float, float, float]:
        """Restituisce (pred_yaw, pred_pitch, shoot_prob) dato l'output di VisionDetector."""
        h, w = frame_shape[:2]
        target = self.select_target(detections, w, h)
        if target is None:
            self.reset()
            return 0.0, 0.0, 0.0

        dx, dy, tw, th, conf = target
        state = np.array(
            [[dx, dy, tw, th, conf, self.prev_dx, self.prev_dy]], dtype=np.float32
        )
        self.prev_dx, self.prev_dy = dx, dy

        out = self.session.run([self.output_name], {self.input_name: state})[0][0]
        pred_yaw = float(out[0])
        pred_pitch = float(out[1])
        shoot_logit = float(np.clip(out[2], -20.0, 20.0))
        shoot_prob = float(1.0 / (1.0 + np.exp(-shoot_logit)))
        return pred_yaw, pred_pitch, shoot_prob
