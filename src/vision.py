from typing import List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

import config

Detection = Tuple[int, int, int, int, float]


class VisionDetector:
    """Rilevatore YOLOv8n accelerato tramite Intel OpenVINO."""

    def __init__(self) -> None:
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = self._ensure_openvino_model()
        self.model = YOLO(str(model_path), task="detect")

    def _ensure_openvino_model(self):
        xml_files = list(config.OPENVINO_MODEL_DIR.glob("*.xml"))
        if config.OPENVINO_MODEL_DIR.exists() and xml_files:
            return config.OPENVINO_MODEL_DIR

        pt_path = config.MODELS_DIR / config.YOLO_WEIGHTS_NAME
        print(f"[Vision] Esportazione iniziale di {config.YOLO_WEIGHTS_NAME} in OpenVINO...")
        base_model = YOLO(str(pt_path))
        exported_path = base_model.export(format="openvino", imgsz=config.IMG_SIZE)
        print(f"[Vision] Modello OpenVINO pronto in: {exported_path}")
        return exported_path

    def detect(self, frame: np.ndarray) -> List[Detection]:
        results = self.model.predict(
            source=frame,
            imgsz=config.IMG_SIZE,
            conf=config.CONF_THRESHOLD,
            classes=[config.TARGET_CLASS_ID],
            device=config.INFERENCE_DEVICE,
            verbose=False,
        )
        detections: List[Detection] = []
        if not results or results[0].boxes is None:
            return detections

        boxes = results[0].boxes
        xyxy_list = boxes.xyxy.cpu().numpy()
        conf_list = boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), conf in zip(xyxy_list, conf_list):
            detections.append((int(x1), int(y1), int(x2), int(y2), float(conf)))
        return detections

    @staticmethod
    def draw(
        frame: np.ndarray,
        detections: List[Detection],
        fps: float,
        source_label: str,
    ) -> np.ndarray:
        for x1, y1, x2, y2, conf in detections:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"person {conf:.2f}"
            cv2.putText(
                frame,
                label,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        hud = f"FPS: {fps:.1f} | Targets: {len(detections)} | Source: {source_label}"
        cv2.rectangle(frame, (8, 8), (520, 38), (0, 0, 0), -1)
        cv2.putText(
            frame,
            hud,
            (14, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return frame
