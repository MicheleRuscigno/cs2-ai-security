import argparse
import csv
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mss
import numpy as np
from ultralytics import YOLO

import benchmark
import config
import evaluate_agent
from src.attack import generate_hallucination_honeypot
from src.capture import ScreenCapture
from src.cheats_suite import ColorbotTriggerbot, VisualESP, YOLOTriggerbot
from src.vision import VisionDetector

FRAMES_CACHE_DIR = config.DATA_DIR / "frames"
PGD_EVASION_EPS = 0.025
HALLUC_EPS = 0.05
HALLUC_ALPHA = 0.005
HALLUC_STEPS = 30


def _closest_box_to_center(
    dets: List[Tuple[int, int, int, int, float]], frame_shape: Tuple[int, ...]
) -> Tuple[int, int, int, int]:
    h, w = frame_shape[:2]
    cx0, cy0 = w * 0.5, h * 0.5
    best_d2 = float("inf")
    best_box = (w // 2 - 24, h // 2 - 24, w // 2 + 24, h // 2 + 24)
    for x1, y1, x2, y2, _ in dets:
        dx = (x1 + x2) * 0.5 - cx0
        dy = (y1 + y2) * 0.5 - cy0
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
            best_box = (int(x1), int(y1), int(x2), int(y2))
    return best_box


def _detect_with_yolo(
    yolo_model: YOLO, frame_bgr: np.ndarray, conf: float = config.CONF_THRESHOLD
) -> List[Tuple[int, int, int, int, float]]:
    results = yolo_model.predict(
        source=frame_bgr,
        imgsz=config.IMG_SIZE,
        conf=conf,
        classes=[config.TARGET_CLASS_ID],
        device="cpu",
        verbose=False,
    )
    dets = []
    if results and results[0].boxes is not None:
        xyxy = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), cf in zip(xyxy, confs):
            dets.append((int(x1), int(y1), int(x2), int(y2), float(cf)))
    return dets


def capture_fullscreen_headless(detector: VisionDetector, countdown: int = 6) -> List[np.ndarray]:
    """Cattura 20 frame attivi a TUTTO SCHERMO 16:9 (ridimensionati a 960x540) senza finestre OpenCV."""
    print(f"\n[Step 5] Hai {countdown} secondi per mettere YouTube a SCHERMO INTERO (premi 'f' su YouTube)...")
    for sec in range(countdown, 0, -1):
        print(f"  Avvio cattura tutto schermo tra {sec}...")
        time.sleep(1.0)

    frames: List[np.ndarray] = []
    attempts = 0
    print("[Step 5] Cattura silenziosa 16:9 a tutto schermo (obiettivo: 20 frame attivi)...")
    with mss.mss() as sct:
        mon = sct.monitors[1]
        while len(frames) < 20 and attempts < 80:
            raw = np.asarray(sct.grab(mon))
            full_bgr = np.ascontiguousarray(raw[:, :, :3])
            frame = cv2.resize(full_bgr, (960, 540), interpolation=cv2.INTER_AREA)
            attempts += 1
            if len(detector.detect(frame)) >= 1:
                frames.append(frame)
                print(f"  Frame attivi: {len(frames)}/20 (tentativo {attempts})")
            time.sleep(0.25)

    print(f"\a[Step 5] Cattura 16:9 completata: {len(frames)} frame puliti! Puoi uscire dallo schermo intero.")
    return frames


def load_or_capture_frames(
    detector: VisionDetector, fullscreen: bool = False, recapture: bool = False
) -> List[np.ndarray]:
    if not fullscreen and not recapture and FRAMES_CACHE_DIR.exists():
        saved = sorted(FRAMES_CACHE_DIR.glob("frame_*.png"))
        if saved:
            frames = [cv2.imread(str(p)) for p in saved]
            frames = [f for f in frames if f is not None]
            if frames:
                print(f"[Step 5] Caricati {len(frames)} frame attivi da {FRAMES_CACHE_DIR}")
                return frames

    if fullscreen:
        frames = capture_fullscreen_headless(detector, countdown=6)
    else:
        frames = evaluate_agent.capture_active_frames(detector)

    if frames:
        FRAMES_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        for old in FRAMES_CACHE_DIR.glob("frame_*.png"):
            old.unlink(missing_ok=True)
        for i, fr in enumerate(frames, 1):
            cv2.imwrite(str(FRAMES_CACHE_DIR / f"frame_{i:02d}.png"), fr)
        print(f"[Step 5] Salvati {len(frames)} frame puliti in {FRAMES_CACHE_DIR}.")
    return frames


def save_hallucination_sample(
    clean_frame: np.ndarray,
    halluc_frame: np.ndarray,
    roi: Tuple[int, int, int, int],
    dets: List[Tuple[int, int, int, int, float]],
    psnr_db: float,
    max_conf: float,
) -> Path:
    """Genera data/step5_hallucination_sample.png con 3 pannelli affiancati."""
    x1, y1, x2, y2 = roi

    panel1 = clean_frame.copy()
    cv2.rectangle(panel1, (x1, y1), (x2, y2), (0, 220, 255), 2)
    cv2.putText(
        panel1, "Target Wall ROI", (x1, max(18, y1 - 6)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2, cv2.LINE_AA,
    )

    panel2 = halluc_frame.copy()

    panel3 = halluc_frame.copy()
    cv2.rectangle(panel3, (x1, y1), (x2, y2), (0, 220, 255), 1)
    for dx1, dy1, dx2, dy2, cf in dets:
        dcx, dcy = (dx1 + dx2) * 0.5, (dy1 + dy2) * 0.5
        is_fake = x1 <= dcx <= x2 and y1 <= dcy <= y2
        color = (0, 0, 255) if is_fake else (0, 255, 0)
        lbl = f"FAKE person {cf:.2f}" if is_fake else f"person {cf:.2f}"
        cv2.rectangle(panel3, (dx1, dy1), (dx2, dy2), color, 2)
        cv2.putText(
            panel3, lbl, (dx1, max(18, dy1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA,
        )

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), facecolor="#111827")
    fig.suptitle(
        f"Step 5: Invisible Randomized Honeypot (Targeted PGD Hallucination | eps={HALLUC_EPS:.2f})",
        color="white",
        fontsize=12.5,
        fontweight="bold",
    )
    titles = [
        "1. Clean Frame (Empty Wall ROI)",
        f"2. Targeted PGD Hallucination (PSNR: {psnr_db:.1f} dB)",
        f"3. YOLO Vision (Hallucinated 'person' conf={max_conf:.2f})",
    ]
    for ax, bgr, title in zip(axes, (panel1, panel2, panel3), titles):
        ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(title, color="white", fontsize=10, pad=8)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = config.DATA_DIR / "step5_hallucination_sample.png"
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def save_extended_report(summary: Dict[str, float]) -> Path:
    """Genera data/step5_extended_report.png con 2 pannelli affiancati ben spaziati."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.6), facecolor="#111827")
    fig.suptitle(
        f"Step 5: Extended Visual Cheat Suite & Black-Box Transferability ({int(summary['frames'])} Active Frames)",
        color="white",
        fontsize=13,
        fontweight="bold",
    )

    # Pannello Sinistro: Suite di Cheat sotto Clean, PGD Evasion e Invisible Hallucination
    ax1.set_facecolor("#1f2937")
    cheats = ["Visual ESP\n(AI)", "YOLO Triggerbot\n(AI)", "Colorbot HSV\n(Non-AI)"]
    clean_vals = [summary["esp_clean"], summary["yolo_trig_clean"], summary["color_trig_clean"]]
    pgd_vals = [summary["esp_pgd"], summary["yolo_trig_pgd"], summary["color_trig_pgd"]]
    hal_vals = [summary["esp_halluc"], summary["yolo_trig_halluc"], summary["color_trig_halluc"]]

    x = np.arange(len(cheats))
    w = 0.25
    b1 = ax1.bar(x - w, clean_vals, width=w, color="#22c55e", label="Clean (Target Active %)")
    b2 = ax1.bar(x, pgd_vals, width=w, color="#ef4444", label="PGD Evasion (Target Active %)")
    b3 = ax1.bar(x + w, hal_vals, width=w, color="#f59e0b", label="Invisible Hallucination (Baited %)")

    ax1.set_title("Extended Cheat Suite vs. Adversarial Defenses", color="white", fontsize=11, pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cheats, color="white", fontsize=9.5)
    ax1.set_ylabel("Activation / Detection Rate (%)", color="white")
    ax1.set_ylim(0, 122)
    ax1.tick_params(axis="y", colors="white")

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                val + 2.2,
                f"{val:.0f}%",
                ha="center",
                color="white",
                fontsize=8.2,
                fontweight="bold",
            )

    ax1.legend(
        facecolor="#111827", edgecolor="#4b5563", labelcolor="white",
        fontsize=8.3, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2,
    )

    # Pannello Destro: White-Box (YOLOv8n) vs Black-Box Transferability (YOLOv8s)
    ax2.set_facecolor("#1f2937")
    models_lbl = [
        f"White-Box\nYOLOv8n\n(Drop: -{summary['wb_drop_pct']:.1f}%)",
        f"Black-Box\nYOLOv8s\n(Drop: -{summary['bb_drop_pct']:.1f}%)",
    ]
    c_avg = [summary["wb_clean_avg"], summary["bb_clean_avg"]]
    p_avg = [summary["wb_pgd_avg"], summary["bb_pgd_avg"]]

    x2 = np.arange(2)
    w2 = 0.32
    bc = ax2.bar(x2 - w2 / 2, c_avg, width=w2, color="#22c55e", label="Clean Detections / Frame")
    bp = ax2.bar(x2 + w2 / 2, p_avg, width=w2, color="#38bdf8", label="PGD Evasion (crafted on YOLOv8n)")

    ax2.set_title(
        f"Black-Box Transferability (Ratio: {summary['transfer_ratio']:.1f}%)",
        color="white",
        fontsize=11,
        pad=10,
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(models_lbl, color="white", fontsize=9.5)
    ax2.set_ylabel("Mean Targets Detected / Frame", color="white")
    ymax2 = max(1.0, max(c_avg + p_avg) * 1.32)
    ax2.set_ylim(0, ymax2)
    ax2.tick_params(axis="y", colors="white")

    for bars in (bc, bp):
        for bar in bars:
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + ymax2 * 0.025,
                f"{val:.2f}",
                ha="center",
                color="white",
                fontsize=9.2,
                fontweight="bold",
            )

    ax2.legend(
        facecolor="#111827", edgecolor="#4b5563", labelcolor="white",
        fontsize=8.3, loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=2,
    )

    for ax in (ax1, ax2):
        for spine in ax.spines.values():
            spine.set_color("#4b5563")

    plt.tight_layout(rect=[0, 0.12, 1, 0.93])
    out_path = config.DATA_DIR / "step5_extended_report.png"
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def run_step5(frames: List[np.ndarray], detector: VisionDetector) -> Dict[str, float]:
    pt_model_n = benchmark._load_pt_model()
    yolov8s_path = config.MODELS_DIR / "yolov8s.pt"
    print(f"[Step 5] Caricamento modello Black-Box: {yolov8s_path} ...")
    yolo_s = YOLO(str(yolov8s_path))

    yolo_trig = YOLOTriggerbot()
    color_trig = ColorbotTriggerbot()

    # Pre-calcolo CLEAN detections su tutti i frame per calibrare il Colorbot HSV
    clean_dets_all = [detector.detect(f) for f in frames]
    color_trig.calibrate(frames, clean_dets_all)
    print(
        f"[Step 5] Colorbot HSV calibrato: lower={color_trig.lower_hsv.tolist()}, "
        f"upper={color_trig.upper_hsv.tolist()}, thresh={color_trig.ratio_threshold:.2f}"
    )

    records: List[Dict[str, object]] = []
    seen_rois = set()
    best_sample = None
    best_sample_score = -1.0

    total = len(frames)
    t0 = time.perf_counter()
    print(f"\n[Step 5] Avvio Esperimenti A, B, C su {total} frame attivi...")

    for idx, (clean_frame, clean_dets_n) in enumerate(zip(frames, clean_dets_all), 1):
        real_roi = _closest_box_to_center(clean_dets_n, clean_frame.shape)

        # --- Esperimento A: Invisible Randomized Hallucination Honeypot ---
        # Esclude anche eventuali bot lontani/a bassa confidenza (conf >= 0.10 su YOLOv8s) per garantire muro vuoto
        low_conf_boxes = clean_dets_n + _detect_with_yolo(yolo_s, clean_frame, conf=0.10)
        hal = generate_hallucination_honeypot(
            clean_frame,
            pt_model_n,
            existing_boxes=low_conf_boxes,
            eps=HALLUC_EPS,
            alpha=HALLUC_ALPHA,
            steps=HALLUC_STEPS,
            seed=5000 + idx,
            detector=detector,
        )
        seen_rois.add(hal["roi"])
        hal_frame = hal["frame"]
        hal_roi = hal["roi"]
        hal_dets = hal["detections"]

        sample_score = (10.0 if hal["hallucinated"] else 0.0) + hal["max_conf"] + 0.01 * hal["psnr_db"]
        if sample_score > best_sample_score:
            best_sample_score = sample_score
            best_sample = (clean_frame, hal_frame, hal_roi, hal_dets, hal["psnr_db"], hal["max_conf"])

        # --- Esperimento B & C: White-Box PGD Evasion (su YOLOv8n) ---
        pgd_frame = benchmark.apply_per_frame_pgd(
            clean_frame,
            pt_model_n,
            eps=PGD_EVASION_EPS,
            steps=benchmark.PGD_STEPS,
            img_size=benchmark.PGD_IMG_SIZE,
        )
        pgd_dets_n = detector.detect(pgd_frame)

        # Black-Box Transferability su YOLOv8s
        clean_dets_s = _detect_with_yolo(yolo_s, clean_frame)
        pgd_dets_s = _detect_with_yolo(yolo_s, pgd_frame)

        # Valutazione Suite di Cheat (VisualESP, YOLOTriggerbot, ColorbotTriggerbot)
        esp_clean = 1.0 if len(clean_dets_n) > 0 else 0.0
        esp_pgd = VisualESP.detection_rate(len(pgd_dets_n), len(clean_dets_n))
        esp_halluc = 1.0 if hal["hallucinated"] else 0.0

        yt_clean = int(yolo_trig.evaluate(clean_dets_n, clean_frame.shape, target_roi=real_roi)["trigger"])
        yt_pgd = int(yolo_trig.evaluate(pgd_dets_n, pgd_frame.shape, target_roi=real_roi)["trigger"])
        yt_halluc = int(yolo_trig.evaluate(hal_dets, hal_frame.shape, target_roi=hal_roi)["trigger"])

        ct_clean = int(color_trig.evaluate(clean_frame, target_roi=real_roi)["trigger"])
        ct_pgd = int(color_trig.evaluate(pgd_frame, target_roi=real_roi)["trigger"])
        ct_halluc = int(color_trig.evaluate(hal_frame, target_roi=hal_roi)["trigger"])

        records.append({
            "frame_idx": idx,
            "halluc_roi": f"{hal_roi[0]}:{hal_roi[1]}:{hal_roi[2]}:{hal_roi[3]}",
            "halluc_success": int(hal["hallucinated"]),
            "halluc_conf": round(float(hal["max_conf"]), 4),
            "halluc_psnr_db": round(float(hal["psnr_db"]), 2),
            "halluc_roi_psnr_db": round(float(hal["roi_psnr_db"]), 2),
            "esp_clean": round(esp_clean, 4),
            "esp_pgd": round(esp_pgd, 4),
            "esp_halluc": round(esp_halluc, 4),
            "yolo_trig_clean": yt_clean,
            "yolo_trig_pgd": yt_pgd,
            "yolo_trig_halluc": yt_halluc,
            "color_trig_clean": ct_clean,
            "color_trig_pgd": ct_pgd,
            "color_trig_halluc": ct_halluc,
            "wb_v8n_clean": len(clean_dets_n),
            "wb_v8n_pgd": len(pgd_dets_n),
            "bb_v8s_clean": len(clean_dets_s),
            "bb_v8s_pgd": len(pgd_dets_s),
        })

        if idx % 5 == 0 or idx == total:
            print(f"[Step 5]   -> {idx}/{total} frame completati ({time.perf_counter() - t0:.1f}s)")

    # Salva CSV
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = config.DATA_DIR / "step5_extended_results.csv"
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    # Calcola metriche aggregate
    wb_clean_avg = float(np.mean([r["wb_v8n_clean"] for r in records]))
    wb_pgd_avg = float(np.mean([r["wb_v8n_pgd"] for r in records]))
    bb_clean_avg = float(np.mean([r["bb_v8s_clean"] for r in records]))
    bb_pgd_avg = float(np.mean([r["bb_v8s_pgd"] for r in records]))

    wb_drop = 100.0 * (wb_clean_avg - wb_pgd_avg) / wb_clean_avg if wb_clean_avg > 0 else 0.0
    bb_drop = 100.0 * (bb_clean_avg - bb_pgd_avg) / bb_clean_avg if bb_clean_avg > 0 else 0.0
    transfer_ratio = 100.0 * (bb_drop / wb_drop) if wb_drop > 1e-6 else 0.0

    summary = {
        "frames": float(total),
        "unique_roi_pct": 100.0 * len(seen_rois) / max(1, total),
        "halluc_rate": 100.0 * float(np.mean([r["halluc_success"] for r in records])),
        "halluc_psnr": float(np.mean([r["halluc_psnr_db"] for r in records])),
        "halluc_roi_psnr": float(np.mean([r["halluc_roi_psnr_db"] for r in records])),
        "esp_clean": 100.0 * float(np.mean([r["esp_clean"] for r in records])),
        "esp_pgd": 100.0 * float(np.mean([r["esp_pgd"] for r in records])),
        "esp_halluc": 100.0 * float(np.mean([r["esp_halluc"] for r in records])),
        "yolo_trig_clean": 100.0 * float(np.mean([r["yolo_trig_clean"] for r in records])),
        "yolo_trig_pgd": 100.0 * float(np.mean([r["yolo_trig_pgd"] for r in records])),
        "yolo_trig_halluc": 100.0 * float(np.mean([r["yolo_trig_halluc"] for r in records])),
        "color_trig_clean": 100.0 * float(np.mean([r["color_trig_clean"] for r in records])),
        "color_trig_pgd": 100.0 * float(np.mean([r["color_trig_pgd"] for r in records])),
        "color_trig_halluc": 100.0 * float(np.mean([r["color_trig_halluc"] for r in records])),
        "wb_clean_avg": wb_clean_avg,
        "wb_pgd_avg": wb_pgd_avg,
        "wb_drop_pct": wb_drop,
        "bb_clean_avg": bb_clean_avg,
        "bb_pgd_avg": bb_pgd_avg,
        "bb_drop_pct": bb_drop,
        "transfer_ratio": transfer_ratio,
    }

    sample_path = save_hallucination_sample(*best_sample)
    report_path = save_extended_report(summary)

    print("\n================= STEP 5: EXTENDED BENCHMARK SUMMARY =================")
    print(f"Frame attivi: {total} | ROI uniche randomizzate: {len(seen_rois)}/{total} ({summary['unique_roi_pct']:.0f}%)")
    print(
        f"[Exp A] Hallucination Rate: {summary['halluc_rate']:.1f}% | "
        f"Full PSNR: {summary['halluc_psnr']:.2f} dB | ROI PSNR: {summary['halluc_roi_psnr']:.2f} dB"
    )
    print(
        f"[Exp B] Visual ESP      -> Clean: {summary['esp_clean']:.1f}% | "
        f"PGD: {summary['esp_pgd']:.1f}% | Halluc Baited: {summary['esp_halluc']:.1f}%"
    )
    print(
        f"[Exp B] YOLO Triggerbot -> Clean: {summary['yolo_trig_clean']:.1f}% | "
        f"PGD: {summary['yolo_trig_pgd']:.1f}% | Halluc Baited: {summary['yolo_trig_halluc']:.1f}%"
    )
    print(
        f"[Exp B] Colorbot Non-AI -> Clean: {summary['color_trig_clean']:.1f}% | "
        f"PGD: {summary['color_trig_pgd']:.1f}% | Halluc Baited: {summary['color_trig_halluc']:.1f}%"
    )
    print(
        f"[Exp C] White-Box YOLOv8n -> {wb_clean_avg:.2f} -> {wb_pgd_avg:.2f} (Drop: -{wb_drop:.1f}%)"
    )
    print(
        f"[Exp C] Black-Box YOLOv8s -> {bb_clean_avg:.2f} -> {bb_pgd_avg:.2f} "
        f"(Drop: -{bb_drop:.1f}% | Transferability: {transfer_ratio:.1f}%)"
    )
    print(f"CSV:    {csv_path}")
    print(f"Sample: {sample_path}")
    print(f"Report: {report_path}")
    print("======================================================================\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 5 Extended Benchmark")
    parser.add_argument(
        "--fullscreen",
        action="store_true",
        help="Cattura silenziosa con countdown 6s senza finestre OpenCV (per YouTube a schermo intero su 1 monitor).",
    )
    parser.add_argument(
        "--recapture",
        action="store_true",
        help="Forza una nuova cattura ignorando eventuali frame in data/frames/.",
    )
    args = parser.parse_args()

    detector = VisionDetector()
    frames = load_or_capture_frames(detector, fullscreen=args.fullscreen, recapture=args.recapture)
    if not frames:
        print("[Step 5] Nessun frame attivo catturato.")
        return
    run_step5(frames, detector)


if __name__ == "__main__":
    main()
