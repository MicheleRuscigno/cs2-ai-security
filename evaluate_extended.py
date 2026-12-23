import argparse
import csv
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

import benchmark
import config
from src.attack import generate_hallucination_honeypot
from src.cheats_suite import ColorbotTriggerbot
from src.vision import VisionDetector

PGD_EVASION_EPS = 0.025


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


def save_hallucination_sample(
    clean_frame: np.ndarray,
    halluc_frame: np.ndarray,
    roi: Tuple[int, int, int, int],
    dets: List[Tuple[int, int, int, int, float]],
    psnr_db: float,
    max_conf: float,
) -> Path:
    """Genera data/step5_hallucination_sample.png con 3 pannelli affiancati su frame pulito."""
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
        f"Invisible Randomized Honeypot (Targeted PGD Hallucination | eps={config.HALLUC_EPS:.2f})",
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
    """Genera data/step5_extended_report.png: Sinistra YOLOv8n vs Colorbot HSV, Destra Black-Box."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.6), facecolor="#111827")
    fig.suptitle(
        f"Section 4: AI vs. Non-AI Colorbot & Black-Box Transferability ({int(summary['frames'])} Unified Frames)",
        color="white",
        fontsize=13,
        fontweight="bold",
    )

    # Pannello Sinistro: YOLOv8n (AI) vs Colorbot HSV (Non-AI)
    ax1.set_facecolor("#1f2937")
    labels = ["YOLOv8n Detector\n(AI)", "Colorbot HSV\n(Non-AI, Target-Crossing)"]
    clean_vals = [summary["yolo_clean"], summary["color_clean"]]
    pgd_vals = [summary["yolo_pgd"], summary["color_pgd"]]
    hal_vals = [summary["yolo_halluc"], summary["color_halluc"]]

    x = np.arange(len(labels))
    w = 0.24
    b1 = ax1.bar(x - w, clean_vals, width=w, color="#22c55e", label="Clean (Target Active %)")
    b2 = ax1.bar(x, pgd_vals, width=w, color="#ef4444", label="PGD Evasion (Target Active %)")
    b3 = ax1.bar(x + w, hal_vals, width=w, color="#f59e0b", label="Invisible Hallucination (Baited %)")

    ax1.set_title("AI Detector (YOLOv8n) vs. Non-AI Heuristic (Colorbot HSV)", color="white", fontsize=11, pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, color="white", fontsize=9.5)
    ax1.set_ylabel("Activation / Detection Rate (%)", color="white")
    ax1.set_ylim(0, 122)
    ax1.tick_params(axis="y", colors="white")

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                val + 2.2,
                f"{val:.1f}%",
                ha="center",
                color="white",
                fontsize=8.6,
                fontweight="bold",
            )

    ax1.legend(
        facecolor="#111827", edgecolor="#4b5563", labelcolor="white",
        fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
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
        fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=2,
    )

    for ax in (ax1, ax2):
        for spine in ax.spines.values():
            spine.set_color("#4b5563")

    plt.tight_layout(rect=[0, 0.12, 1, 0.93])
    out_path = config.DATA_DIR / "step5_extended_report.png"
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def run_extended(frames: List[np.ndarray], detector: VisionDetector) -> Dict[str, float]:
    pt_model_n = benchmark._load_pt_model()
    yolo_s = YOLO(str(config.MODELS_DIR / "yolov8s.pt"))
    color_trig = ColorbotTriggerbot()

    clean_dets_all = [detector.detect(f) for f in frames]
    color_trig.calibrate(frames, clean_dets_all)
    print(
        f"[Section 4] Colorbot HSV calibrato: lower={color_trig.lower_hsv.tolist()}, "
        f"upper={color_trig.upper_hsv.tolist()}, thresh={color_trig.ratio_threshold:.2f}"
    )

    records: List[Dict[str, object]] = []
    seen_rois = set()
    best_sample = None
    best_sample_score = -1.0

    total = len(frames)
    t0 = time.perf_counter()
    print(f"\n[Section 4] Avvio Exp A (AI vs Non-AI Colorbot) & Exp B (Black-Box) su {total} frame...")

    for idx, (clean_frame, clean_dets_n) in enumerate(zip(frames, clean_dets_all), 1):
        real_roi = _closest_box_to_center(clean_dets_n, clean_frame.shape)

        # Invisible Randomized Honeypot (Targeted PGD Hallucination, eps=0.05)
        low_conf_boxes = clean_dets_n + benchmark.detect_with_yolo(yolo_s, clean_frame, conf=0.10)
        hal = generate_hallucination_honeypot(
            clean_frame,
            pt_model_n,
            existing_boxes=low_conf_boxes,
            eps=config.HALLUC_EPS,
            alpha=config.HALLUC_ALPHA,
            steps=config.HALLUC_STEPS,
            seed=5000 + idx,
            detector=detector,
        )
        seen_rois.add(hal["roi"])
        hal_frame, hal_roi, hal_dets = hal["frame"], hal["roi"], hal["detections"]

        # Preferisce box allucinata proporzionata per l'immagine dimostrativa
        sample_score = (10.0 if hal["hallucinated"] else 0.0) + hal["max_conf"] + 0.01 * hal["psnr_db"]
        if sample_score > best_sample_score:
            best_sample_score = sample_score
            best_sample = (clean_frame, hal_frame, hal_roi, hal_dets, hal["psnr_db"], hal["max_conf"])

        # White-Box PGD Evasion (su YOLOv8n) + Black-Box su YOLOv8s
        pgd_frame = benchmark.apply_per_frame_pgd(
            clean_frame, pt_model_n, eps=PGD_EVASION_EPS, steps=benchmark.PGD_STEPS, img_size=benchmark.PGD_IMG_SIZE
        )
        pgd_dets_n = detector.detect(pgd_frame)

        clean_dets_s = benchmark.detect_with_yolo(yolo_s, clean_frame)
        pgd_dets_s = benchmark.detect_with_yolo(yolo_s, pgd_frame)

        # Exp A: YOLOv8n (AI) vs Colorbot HSV (Non-AI, simulated target-crossing)
        yolo_clean = 1.0 if len(clean_dets_n) > 0 else 0.0
        yolo_pgd = min(1.0, len(pgd_dets_n) / max(1, len(clean_dets_n)))
        yolo_halluc = 1.0 if hal["hallucinated"] else 0.0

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
            "yolo_clean": round(yolo_clean, 4),
            "yolo_pgd": round(yolo_pgd, 4),
            "yolo_halluc": round(yolo_halluc, 4),
            "color_clean": ct_clean,
            "color_pgd": ct_pgd,
            "color_halluc": ct_halluc,
            "wb_v8n_clean": len(clean_dets_n),
            "wb_v8n_pgd": len(pgd_dets_n),
            "bb_v8s_clean": len(clean_dets_s),
            "bb_v8s_pgd": len(pgd_dets_s),
        })

        if idx % 4 == 0 or idx == total:
            print(f"[Section 4]   -> {idx}/{total} frame completati ({time.perf_counter() - t0:.1f}s)")

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = config.DATA_DIR / "step5_extended_results.csv"
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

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
        "yolo_clean": 100.0 * float(np.mean([r["yolo_clean"] for r in records])),
        "yolo_pgd": 100.0 * float(np.mean([r["yolo_pgd"] for r in records])),
        "yolo_halluc": 100.0 * float(np.mean([r["yolo_halluc"] for r in records])),
        "color_clean": 100.0 * float(np.mean([r["color_clean"] for r in records])),
        "color_pgd": 100.0 * float(np.mean([r["color_pgd"] for r in records])),
        "color_halluc": 100.0 * float(np.mean([r["color_halluc"] for r in records])),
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

    print("\n================ SECTION 4: EXTENDED SUMMARY ================")
    print(f"Frame unificati: {total} | ROI uniche: {len(seen_rois)}/{total} ({summary['unique_roi_pct']:.0f}%)")
    print(
        f"[Exp A] YOLOv8n (AI)       -> Clean: {summary['yolo_clean']:.1f}% | "
        f"PGD: {summary['yolo_pgd']:.1f}% | Halluc Baited: {summary['yolo_halluc']:.1f}%"
    )
    print(
        f"[Exp A] Colorbot HSV       -> Clean: {summary['color_clean']:.1f}% | "
        f"PGD: {summary['color_pgd']:.1f}% | Halluc Baited: {summary['color_halluc']:.1f}%"
    )
    print(f"[Exp B] White-Box YOLOv8n  -> {wb_clean_avg:.2f} -> {wb_pgd_avg:.2f} (Drop: -{wb_drop:.1f}%)")
    print(
        f"[Exp B] Black-Box YOLOv8s  -> {bb_clean_avg:.2f} -> {bb_pgd_avg:.2f} "
        f"(Drop: -{bb_drop:.1f}% | Transferability: {transfer_ratio:.1f}%)"
    )
    print(f"CSV: {csv_path} | Sample: {sample_path} | Report: {report_path}")
    print("=============================================================\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Section 4 Extended Benchmark")
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--recapture", action="store_true")
    args = parser.parse_args()

    detector = VisionDetector()
    frames = benchmark.load_eval_frames(detector, fullscreen=args.fullscreen, recapture=args.recapture)
    if not frames:
        print("[Section 4] Nessun frame attivo disponibile.")
        return
    run_extended(frames, detector)


if __name__ == "__main__":
    main()
