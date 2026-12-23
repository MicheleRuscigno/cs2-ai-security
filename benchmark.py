import argparse
import csv
import time
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mss
import numpy as np
import torch
from ultralytics import YOLO

import config
from src.attack import AdversarialAntiCheat, generate_hallucination_honeypot
from src.capture import ScreenCapture
from src.vision import VisionDetector

TARGET_ACTIVE_FRAMES = 20
MAX_CAPTURE_ATTEMPTS = 80
CAPTURE_INTERVAL = 0.25
EVAL_EPS = 0.025
PGD_STEPS = 8
PGD_IMG_SIZE = 416
WINDOW_NAME = "CS2 Paired Benchmark - [SPAZIO] Cattura frame attivi | [m] Monitor | [q] Esci"


def _avg_conf(detections: List[Tuple[int, int, int, int, float]]) -> float:
    return sum(d[4] for d in detections) / len(detections) if detections else 0.0


def _load_pt_model() -> torch.nn.Module:
    pt_path = config.MODELS_DIR / config.YOLO_WEIGHTS_NAME
    model = YOLO(str(pt_path)).model.to("cpu").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def detect_with_yolo(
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


def apply_per_frame_pgd(
    frame_bgr: np.ndarray,
    pt_model: torch.nn.Module,
    eps: float = EVAL_EPS,
    steps: int = PGD_STEPS,
    img_size: int = PGD_IMG_SIZE,
) -> np.ndarray:
    """Calcola perturbazione PGD su misura sul frame corrente per sopprimere tutti i 'person'."""
    h, w = frame_bgr.shape[:2]
    scale = img_size / max(h, w)
    tw = max(32, int(round(w * scale / 32.0)) * 32)
    th = max(32, int(round(h * scale / 32.0)) * 32)

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR)

    x_clean = torch.from_numpy(resized).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    delta = torch.zeros_like(x_clean)
    alpha_step = eps / 4.0

    for _ in range(steps):
        delta = delta.detach().requires_grad_(True)
        x_adv = (x_clean + delta).clamp(0.0, 1.0)
        raw = pt_model(x_adv)
        preds = raw[0] if isinstance(raw, (tuple, list)) else raw
        person_scores = preds[:, 4 + config.TARGET_CLASS_ID, :]

        loss = torch.relu(person_scores - 0.10).sum()
        if float(loss.item()) <= 1e-8:
            loss = person_scores.topk(k=min(32, person_scores.shape[1]), dim=1).values.sum()

        pt_model.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():
            delta = (delta - alpha_step * delta.grad.sign()).clamp(-eps, eps)
            delta = (x_clean + delta).clamp(0.0, 1.0) - x_clean

    delta_rgb = delta.detach().squeeze(0).permute(1, 2, 0).numpy()
    delta_bgr = delta_rgb[:, :, ::-1]
    delta_full = cv2.resize(delta_bgr, (w, h), interpolation=cv2.INTER_LINEAR) * 255.0
    return np.clip(frame_bgr.astype(np.float32) + delta_full, 0.0, 255.0).astype(np.uint8)


def capture_fullscreen_headless(detector: VisionDetector, countdown: int = 6) -> List[np.ndarray]:
    """Cattura silenziosa 16:9 a tutto schermo (960x540) senza finestre OpenCV."""
    print(f"\n[Capture] Hai {countdown}s per mettere il video a SCHERMO INTERO...")
    for sec in range(countdown, 0, -1):
        print(f"  Avvio tra {sec}...")
        time.sleep(1.0)

    frames: List[np.ndarray] = []
    attempts = 0
    with mss.mss() as sct:
        mon = sct.monitors[1]
        while len(frames) < TARGET_ACTIVE_FRAMES and attempts < MAX_CAPTURE_ATTEMPTS:
            raw = np.asarray(sct.grab(mon))
            full_bgr = np.ascontiguousarray(raw[:, :, :3])
            frame = cv2.resize(full_bgr, (960, 540), interpolation=cv2.INTER_AREA)
            attempts += 1
            if len(detector.detect(frame)) >= 1:
                frames.append(frame)
                print(f"  Frame attivi: {len(frames)}/{TARGET_ACTIVE_FRAMES} (tentativo {attempts})")
            time.sleep(CAPTURE_INTERVAL)
    return frames


def capture_active_frames(detector: VisionDetector) -> List[np.ndarray]:
    """Cattura interattiva di frame attivi (almeno 1 target in CLEAN)."""
    frames: List[np.ndarray] = []
    capturing = False
    attempts = 0
    last_t = 0.0

    with ScreenCapture() as capture:
        print("[Capture] [m] cambia monitor, [SPAZIO] avvia cattura, [q] esci.")
        while True:
            frame, source_label = capture.grab()
            now = time.perf_counter()

            if capturing and (now - last_t) >= CAPTURE_INTERVAL:
                last_t = now
                attempts += 1
                if len(detector.detect(frame)) >= 1:
                    frames.append(frame.copy())
                if len(frames) >= TARGET_ACTIVE_FRAMES or attempts >= MAX_CAPTURE_ATTEMPTS:
                    break

            preview = frame.copy()
            cv2.rectangle(preview, (8, 8), (680, 42), (0, 0, 0), -1)
            hud = (
                f"Frame attivi: {len(frames)}/{TARGET_ACTIVE_FRAMES} ({attempts}/{MAX_CAPTURE_ATTEMPTS}) | {source_label}"
                if capturing
                else f"Pronto ({source_label}) | [SPAZIO] Cattura | [m] Monitor"
            )
            cv2.putText(preview, hud, (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 220, 255), 2, cv2.LINE_AA)
            cv2.imshow(WINDOW_NAME, preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and not capturing:
                capturing = True
                attempts = 0
                last_t = 0.0
            elif key == ord("m") and not capturing:
                capture.next_monitor()
            elif key == ord(config.QUIT_KEY):
                frames.clear()
                break
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                frames.clear()
                break

    cv2.destroyAllWindows()
    return frames


def load_eval_frames(
    detector: VisionDetector, fullscreen: bool = False, recapture: bool = False
) -> List[np.ndarray]:
    """Carica il dataset unificato di frame 16:9 puliti da data/frames/ (con fallback cattura)."""
    if not fullscreen and not recapture and config.EVAL_FRAMES_DIR.exists():
        saved = sorted(config.EVAL_FRAMES_DIR.glob("frame_*.png"))
        if saved:
            frames = [cv2.imread(str(p)) for p in saved]
            frames = [f for f in frames if f is not None]
            if frames:
                print(f"[Dataset] Caricati {len(frames)} frame attivi unificati da {config.EVAL_FRAMES_DIR}")
                return frames

    frames = capture_fullscreen_headless(detector) if fullscreen else capture_active_frames(detector)
    if frames:
        config.EVAL_FRAMES_DIR.mkdir(parents=True, exist_ok=True)
        for old in config.EVAL_FRAMES_DIR.glob("frame_*.png"):
            old.unlink(missing_ok=True)
        for i, fr in enumerate(frames, 1):
            cv2.imwrite(str(config.EVAL_FRAMES_DIR / f"frame_{i:02d}.png"), fr)
        print(f"[Dataset] Salvati {len(frames)} frame in {config.EVAL_FRAMES_DIR}")
    return frames


def run_paired_evaluation(
    frames: List[np.ndarray], detector: VisionDetector
) -> List[Dict[str, object]]:
    """Sezione 1: CLEAN vs Cached MTD vs Per-Frame PGD vs Invisible Randomized Honeypot."""
    anti_cheat = AdversarialAntiCheat()
    pt_model = _load_pt_model()
    yolo_s = YOLO(str(config.MODELS_DIR / "yolov8s.pt"))

    if anti_cheat.mtd_pool is None:
        anti_cheat.compute_mtd_pool(frames[0], save=True)

    records: List[Dict[str, object]] = []
    seen_rois = set()
    total = len(frames)
    t_start = time.perf_counter()
    print(f"\n[Section 1] Valutazione Paired A/B su {total} frame unificati...")

    for idx, clean_frame in enumerate(frames, 1):
        clean_dets = detector.detect(clean_frame)

        # Cached MTD (eps=0.025)
        mtd_frame = anti_cheat.apply_blinding(clean_frame, EVAL_EPS)
        mtd_dets = detector.detect(mtd_frame)
        mtd_psnr = anti_cheat.compute_psnr(clean_frame, mtd_frame)

        # Per-Frame PGD Evasion (eps=0.025, 8 step @ 416)
        pgd_frame = apply_per_frame_pgd(clean_frame, pt_model, eps=EVAL_EPS, steps=PGD_STEPS, img_size=PGD_IMG_SIZE)
        pgd_dets = detector.detect(pgd_frame)
        pgd_psnr = anti_cheat.compute_psnr(clean_frame, pgd_frame)

        # Invisible Randomized Honeypot (Targeted PGD Hallucination, eps=0.05)
        low_conf_boxes = clean_dets + detect_with_yolo(yolo_s, clean_frame, conf=0.10)
        hal = generate_hallucination_honeypot(
            clean_frame,
            pt_model,
            existing_boxes=low_conf_boxes,
            eps=config.HALLUC_EPS,
            alpha=config.HALLUC_ALPHA,
            steps=config.HALLUC_STEPS,
            seed=5000 + idx,
            detector=detector,
        )
        seen_rois.add(hal["roi"])

        records.append({
            "frame_idx": idx,
            "clean_targets": len(clean_dets),
            "clean_conf": _avg_conf(clean_dets),
            "mtd_targets": len(mtd_dets),
            "mtd_conf": _avg_conf(mtd_dets),
            "mtd_psnr": mtd_psnr,
            "pgd_targets": len(pgd_dets),
            "pgd_conf": _avg_conf(pgd_dets),
            "pgd_psnr": pgd_psnr,
            "halluc_roi": f"{hal['roi'][0]}:{hal['roi'][1]}:{hal['roi'][2]}:{hal['roi'][3]}",
            "halluc_success": int(hal["hallucinated"]),
            "halluc_conf": float(hal["max_conf"]),
            "halluc_full_psnr": float(hal["psnr_db"]),
            "halluc_roi_psnr": float(hal["roi_psnr_db"]),
        })

        if idx % 4 == 0 or idx == total:
            print(f"[Section 1]   -> {idx}/{total} frame completati ({time.perf_counter() - t_start:.1f}s)")

    return records


def save_csv_and_plot(records: List[Dict[str, object]]) -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = config.DATA_DIR / "paired_benchmark_v2.csv"

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        for r in records:
            writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    n = len(records)
    unique_rois = len({r["halluc_roi"] for r in records})
    clean_tgt = float(np.mean([r["clean_targets"] for r in records]))
    clean_conf = float(np.mean([r["clean_conf"] for r in records]))

    mtd_tgt = float(np.mean([r["mtd_targets"] for r in records]))
    mtd_conf = float(np.mean([r["mtd_conf"] for r in records]))
    mtd_psnr = float(np.mean([r["mtd_psnr"] for r in records]))
    mtd_drop = 100.0 * (clean_tgt - mtd_tgt) / clean_tgt if clean_tgt > 0 else 0.0

    pgd_tgt = float(np.mean([r["pgd_targets"] for r in records]))
    pgd_conf = float(np.mean([r["pgd_conf"] for r in records]))
    pgd_psnr = float(np.mean([r["pgd_psnr"] for r in records]))
    pgd_drop = 100.0 * (clean_tgt - pgd_tgt) / clean_tgt if clean_tgt > 0 else 0.0

    hal_rate = 100.0 * float(np.mean([r["halluc_success"] for r in records]))
    hal_full_psnr = float(np.mean([r["halluc_full_psnr"] for r in records]))
    hal_roi_psnr = float(np.mean([r["halluc_roi_psnr"] for r in records]))

    # Grafico 3 pannelli (tema scuro pulito, zero sovrapposizioni)
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.4), facecolor="#111827")
    fig.suptitle(
        f"Section 1: PGD Blinding & Invisible Randomized Honeypot ({n} Unified Active Frames)",
        color="white",
        fontsize=12.8,
        fontweight="bold",
    )

    # Pannello 1: Blinding Effectiveness (Target / Frame)
    ax1 = axes[0]
    ax1.set_facecolor("#1f2937")
    p1_vals = [clean_tgt, mtd_tgt, pgd_tgt]
    p1_drops = [None, mtd_drop, pgd_drop]
    bars1 = ax1.bar(
        ["CLEAN", "Cached MTD\n(eps=0.025)", "Per-Frame PGD\n(eps=0.025)"],
        p1_vals,
        color=["#22c55e", "#f59e0b", "#ef4444"],
        width=0.52,
    )
    ax1.set_title("Blinding Effectiveness (Targets / Frame)", color="white")
    ax1.set_ylim(0, max(1.0, max(p1_vals) * 1.35))
    ax1.tick_params(colors="white", labelsize=9)
    for b, v, d in zip(bars1, p1_vals, p1_drops):
        txt = f"{v:.2f}" if d is None else f"{v:.2f}\n({-d:+.1f}%)"
        ax1.text(b.get_x() + b.get_width() / 2, v + max(0.06, max(p1_vals) * 0.03), txt, ha="center", color="white", fontsize=8.8, fontweight="bold")

    # Pannello 2: Stealth vs Efficacia (Cached MTD vs Per-Frame PGD)
    ax2 = axes[1]
    ax2.set_facecolor("#1f2937")
    x = np.arange(2)
    w_bar = 0.34
    drops = [mtd_drop, pgd_drop]
    psnrs = [mtd_psnr, pgd_psnr]

    b_drop = ax2.bar(x - w_bar / 2, drops, width=w_bar, color="#ef4444", label="Detection Drop (%)")
    ax2.set_title(f"Stealth vs. Effectiveness (eps={EVAL_EPS:.3f})", color="white")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Cached MTD", "Per-Frame PGD"], color="white")
    ax2.set_ylabel("Detection Drop (%)", color="#ef4444")
    ax2.set_ylim(min(0.0, min(drops) - 5), max(112.0, max(drops) + 20))
    ax2.tick_params(axis="y", colors="#ef4444")
    for b, v in zip(b_drop, drops):
        ax2.text(b.get_x() + b.get_width() / 2, max(2.0, v + 2.5), f"{v:.1f}%", ha="center", color="white", fontsize=8.6, fontweight="bold")

    ax2_r = ax2.twinx()
    b_psnr = ax2_r.bar(x + w_bar / 2, psnrs, width=w_bar, color="#38bdf8", label="Mean PSNR (dB)")
    ax2_r.axhline(32.0, color="#22c55e", linestyle="--", linewidth=1.6, label="Imperceptibility (32 dB)")
    ax2_r.set_ylabel("Mean PSNR (dB)", color="#38bdf8")
    ax2_r.set_ylim(0, max(54.0, max(psnrs) + 10.0))
    ax2_r.tick_params(axis="y", colors="#38bdf8")
    for spine in ax2_r.spines.values():
        spine.set_color("#4b5563")
    for b, v in zip(b_psnr, psnrs):
        ax2_r.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}dB", ha="center", color="white", fontsize=8.6, fontweight="bold")

    h1, lb1 = ax2.get_legend_handles_labels()
    h2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(
        h1 + h2, lb1 + lb2, facecolor="#111827", edgecolor="#4b5563", labelcolor="white",
        fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
    )

    # Pannello 3: Invisible Randomized Honeypot (Success Rate + Full/ROI PSNR)
    ax3 = axes[2]
    ax3.set_facecolor("#1f2937")
    b_hal = ax3.bar([0], [hal_rate], width=0.38, color="#f59e0b", label="Hallucination Rate (%)")
    ax3.set_title(f"Invisible Honeypot (eps={config.HALLUC_EPS:.2f}, {unique_rois}/{n} Unique)", color="white")
    ax3.set_xticks([0, 1, 2])
    ax3.set_xticklabels(["Success\nRate", "Full\nPSNR", "ROI\nPSNR"], color="white", fontsize=8.8)
    ax3.set_ylabel("Success Rate (%)", color="#f59e0b")
    ax3.set_ylim(0, 118)
    ax3.tick_params(axis="y", colors="#f59e0b")
    ax3.text(0, hal_rate + 3.0, f"{hal_rate:.1f}%", ha="center", color="white", fontsize=9.0, fontweight="bold")

    ax3_r = ax3.twinx()
    ax3_r.bar([1, 2], [hal_full_psnr, hal_roi_psnr], width=0.38, color=["#38bdf8", "#818cf8"], label="PSNR (dB)")
    ax3_r.axhline(32.0, color="#22c55e", linestyle="--", linewidth=1.6, label="Imperceptibility (32 dB)")
    ax3_r.set_ylabel("PSNR (dB)", color="#38bdf8")
    ax3_r.set_ylim(0, max(62.0, hal_full_psnr + 10.0))
    ax3_r.tick_params(axis="y", colors="#38bdf8")
    for spine in ax3_r.spines.values():
        spine.set_color("#4b5563")
    ax3_r.text(1, hal_full_psnr + 1.4, f"{hal_full_psnr:.1f}dB", ha="center", color="white", fontsize=8.6, fontweight="bold")
    ax3_r.text(2, hal_roi_psnr + 1.4, f"{hal_roi_psnr:.1f}dB", ha="center", color="white", fontsize=8.6, fontweight="bold")

    h3, lb3 = ax3.get_legend_handles_labels()
    h4, lb4 = ax3_r.get_legend_handles_labels()
    ax3.legend(
        h3 + h4, lb3 + lb4, facecolor="#111827", edgecolor="#4b5563", labelcolor="white",
        fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2,
    )

    for a in axes:
        for spine in a.spines.values():
            spine.set_color("#4b5563")

    plt.tight_layout(rect=[0, 0.10, 1, 0.93])
    report_path = config.DATA_DIR / "scientific_report_v2.png"
    plt.savefig(report_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    print("\n================ SECTION 1: PAIRED A/B SUMMARY ================")
    print(f"Frame attivi unificati: {n} | ROI uniche: {unique_rois}/{n} ({100.0 * unique_rois / n:.0f}%)")
    print(f"{'Modalita':<24} | {'Target/Frm':>10} | {'Conf Media':>10} | {'Drop/Succ':>10} | {'PSNR (dB)':>14}")
    print("-" * 80)
    print(f"{'CLEAN':<24} | {clean_tgt:>10.2f} | {clean_conf:>10.3f} | {'--':>10} | {'INF':>14}")
    print(f"{'CACHED MTD (0.025)':<24} | {mtd_tgt:>10.2f} | {mtd_conf:>10.3f} | {-mtd_drop:>9.1f}% | {mtd_psnr:>14.2f}")
    print(f"{'PER-FRAME PGD (0.025)':<24} | {pgd_tgt:>10.2f} | {pgd_conf:>10.3f} | {-pgd_drop:>9.1f}% | {pgd_psnr:>14.2f}")
    print(f"{'INVISIBLE HONEYPOT':<24} | {'--':>10} | {'--':>10} | {hal_rate:>9.1f}% | {f'{hal_full_psnr:.1f}/{hal_roi_psnr:.1f}':>14}")
    print("-" * 80)
    print(f"CSV: {csv_path} | Report: {report_path}")
    print("===============================================================\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Section 1 Paired A/B Benchmark")
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--recapture", action="store_true")
    args = parser.parse_args()

    detector = VisionDetector()
    frames = load_eval_frames(detector, fullscreen=args.fullscreen, recapture=args.recapture)
    if not frames:
        print("[Benchmark] Nessun frame attivo disponibile.")
        return
    records = run_paired_evaluation(frames, detector)
    save_csv_and_plot(records)


if __name__ == "__main__":
    main()
