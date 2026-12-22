import csv
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import config

Detection = Tuple[int, int, int, int, float]


class MetricsLogger:
    """Registra su CSV le metriche per frame durante le sessioni di test."""

    HEADER = [
        "timestamp",
        "mode",
        "epsilon",
        "targets_count",
        "avg_confidence",
        "honeypot_triggered",
        "fps",
        "psnr_db",
    ]

    def __init__(self) -> None:
        self._file = None
        self._writer = None
        self.csv_path: Optional[Path] = None

    @property
    def is_recording(self) -> bool:
        return self._file is not None

    def toggle(self) -> bool:
        if self.is_recording:
            self.stop()
            return False
        self.start()
        return True

    def start(self) -> Path:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path = config.DATA_DIR / f"session_{stamp}.csv"
        self._file = open(self.csv_path, mode="w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self.HEADER)
        print(f"[Metrics] Registrazione avviata -> {self.csv_path}")
        return self.csv_path

    def log(
        self,
        mode: str,
        epsilon: float,
        detections: List[Detection],
        honeypot_triggered: bool,
        fps: float,
        psnr_db: float = 99.9,
    ) -> None:
        if not self.is_recording or self._writer is None:
            return
        count = len(detections)
        avg_conf = sum(d[4] for d in detections) / count if count > 0 else 0.0
        self._writer.writerow([
            datetime.now().isoformat(timespec="milliseconds"),
            mode,
            f"{epsilon:.4f}",
            count,
            f"{avg_conf:.4f}",
            int(honeypot_triggered),
            f"{fps:.2f}",
            f"{psnr_db:.2f}",
        ])

    def stop(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
            self._writer = None
            print(f"[Metrics] Registrazione salvata in: {self.csv_path}")
