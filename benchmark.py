import csv
import time
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

import config
from src.attack import AdversarialAntiCheat
from src.capture import ScreenCapture
from src.vision import VisionDetector

TARGET_ACTIVE_FRAMES = 25
MAX_CAPTURE_ATTEMPTS = 80
CAPTURE_INTERVAL = 0.25
EVAL_EPS = 0.025
PGD_STEPS = 8
PGD_IMG_SIZE = 416
HONEYPOT_ALPHAS = (0.30, 0.50)
WINDOW_NAME = "CS2 Paired Benchmark v2 - [SPAZIO] Cattura 25 frame attivi | [m] Monitor | [q] Esci"


def _avg_conf(detections: List[Tuple[int, int, int, int, float]]) -> float:
    return sum(d[4] for d in detections) / len(detections) if detections else 0.0


def _load_pt_model() -> torch.nn.Module:
    pt_path = config.MODELS_DIR / config.YOLO_WEIGHTS_NAME
    model = YOLO(str(pt_path)).model.to("cpu").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def apply_per_frame_pgd(
    frame_bgr: np.ndarray,
    pt_model: torch.nn.Module,
    eps: float = EVAL_EPS,
    steps: int = PGD_STEPS,
    img_size: int = PGD_IMG_SIZE,
) -> np.ndarray:
    """Calcola perturbazione PGD su misura sul frame corrente per sopprimere tutti i 'person'."""
    h, w = frame_bgr.shape[:2]
    # Preserva l'aspect ratio del frame arrotondando a multipli di 32 (allineato a YOLO letterbox)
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
    perturbed = np.clip(frame_bgr.astype(np.float32) + delta_full, 0.0, 255.0).astype(np.uint8)
    return perturbed


def capture_active_frames(detector: VisionDetector) -> List[np.ndarray]:
    """Fase 1: Cattura smart di 25 frame attivi (almeno 1 target in CLEAN, max 80 tentativi)."""
    frames: List[np.ndarray] = []
    capturing = False
    attempts = 0
    last_capture_t = 0.0

    with ScreenCapture() as capture:
        print(
            f"[Fase 1] Posiziona il video CS2, [m] cambia monitor, [SPAZIO] avvia cattura "
            f"di {TARGET_ACTIVE_FRAMES} frame attivi (max {MAX_CAPTURE_ATTEMPTS} tentativi)."
        )
        while True:
            frame, source_label = capture.grab()
            now = time.perf_counter()

            if capturing and (now - last_capture_t) >= CAPTURE_INTERVAL:
                last_capture_t = now
                attempts += 1
                dets = detector.detect(frame)
                if len(dets) >= 1:
                    frames.append(frame.copy())
                if len(frames) >= TARGET_ACTIVE_FRAMES or attempts >= MAX_CAPTURE_ATTEMPTS:
                    break

            preview = frame.copy()
            cv2.rectangle(preview, (8, 8), (680, 42), (0, 0, 0), -1)
            if capturing:
                hud = f"Frame attivi: {len(frames)}/{TARGET_ACTIVE_FRAMES} (tentativi: {attempts}/{MAX_CAPTURE_ATTEMPTS}) | {source_label}"
                color = (0, 220, 255)
            else:
                hud = f"Pronto ({source_label}) | [SPAZIO] Cattura {TARGET_ACTIVE_FRAMES} frame attivi | [m] Monitor"
                color = (0, 255, 120)
            cv2.putText(preview, hud, (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 2, cv2.LINE_AA)
            cv2.imshow(WINDOW_NAME, preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and not capturing:
                capturing = True
                attempts = 0
                last_capture_t = 0.0
                print(f"[Fase 1] Cattura smart avviata (obiettivo: {TARGET_ACTIVE_FRAMES} frame attivi)...")
            elif key == ord("m") and not capturing:
                capture.next_monitor()
            elif key == ord(config.QUIT_KEY):
                frames.clear()
                break
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                frames.clear()
                break

    cv2.destroyAllWindows()
    print(f"[Fase 1] Completata: {len(frames)} frame attivi raccolti su {attempts} tentativi.")
    return frames


def run_paired_evaluation(
    frames: List[np.ndarray], detector: VisionDetector
) -> List[Dict[str, float]]:
    """Fase 2: Valutazione Paired A/B: CLEAN vs Cached MTD vs True Per-Frame PGD vs Honeypot."""
    anti_cheat = AdversarialAntiCheat()
    pt_model = _load_pt_model()

    if anti_cheat.mtd_pool is None:
        anti_cheat.compute_mtd_pool(frames[0], save=True)
    if anti_cheat.honeypot_patch is None:
        anti_cheat.apply_honeypot(frames[0], alpha=HONEYPOT_ALPHAS[0])

    records: List[Dict[str, float]] = []
    total = len(frames)
    t_start = time.perf_counter()
    print(f"\n[Fase 2] Valutazione Paired A/B su {total} frame attivi (eps={EVAL_EPS:.3f}, PGD {PGD_STEPS} step)...")

    for idx, clean_frame in enumerate(frames, 1):
        # A) CLEAN
        clean_dets = detector.detect(clean_frame)

        # B) CACHED MTD (eps=0.025)
        mtd_frame = anti_cheat.apply_blinding(clean_frame, EVAL_EPS)
        mtd_dets = detector.detect(mtd_frame)
        mtd_psnr = anti_cheat.compute_psnr(clean_frame, mtd_frame)

        # C) TRUE PER-FRAME PGD (eps=0.025, 8 step @ 416)
        pgd_frame = apply_per_frame_pgd(clean_frame, pt_model, eps=EVAL_EPS, steps=PGD_STEPS, img_size=PGD_IMG_SIZE)
        pgd_dets = detector.detect(pgd_frame)
        pgd_psnr = anti_cheat.compute_psnr(clean_frame, pgd_frame)

        # D) HONEYPOT (alpha=0.30 vs alpha=0.50)
        hp30_frame, box30 = anti_cheat.apply_honeypot(clean_frame, alpha=HONEYPOT_ALPHAS[0])
        hp30_dets = detector.detect(hp30_frame)
        hp30_trig = int(anti_cheat.check_honeypot_triggered(hp30_dets, box30))
        hp30_psnr = anti_cheat.compute_psnr(clean_frame, hp30_frame)

        hp50_frame, box50 = anti_cheat.apply_honeypot(clean_frame, alpha=HONEYPOT_ALPHAS[1])
        hp50_dets = detector.detect(hp50_frame)
        hp50_trig = int(anti_cheat.check_honeypot_triggered(hp50_dets, box50))
        hp50_psnr = anti_cheat.compute_psnr(clean_frame, hp50_frame)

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
            "hp30_triggered": hp30_trig,
            "hp30_psnr": hp30_psnr,
            "hp50_triggered": hp50_trig,
            "hp50_psnr": hp50_psnr,
        })

        if idx % 5 == 0 or idx == total:
            elapsed = time.perf_counter() - t_start
            print(f"[Fase 2]   -> {idx}/{total} frame completati ({elapsed:.1f}s)")

    return records


def save_csv_and_plot(records: List[Dict[str, float]]) -> None:
    """Fase 3: Tabella console, CSV paired_benchmark_v2.csv e grafico scientific_report_v2.png."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = config.DATA_DIR / "paired_benchmark_v2.csv"

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        for r in records:
            writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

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

    hp30_rate = 100.0 * float(np.mean([r["hp30_triggered"] for r in records]))
    hp30_psnr = float(np.mean([r["hp30_psnr"] for r in records]))
    hp50_rate = 100.0 * float(np.mean([r["hp50_triggered"] for r in records]))
    hp50_psnr = float(np.mean([r["hp50_psnr"] for r in records]))

    # --- Grafico 3 pannelli (dark theme portfolio) ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), facecolor="#111827")
    fig.suptitle(
        f"CS2 Adversarial Anti-Cheat v2 — Cached MTD vs True Per-Frame PGD ({len(records)} frame attivi, eps={EVAL_EPS:.3f})",
        color="white",
        fontsize=12.5,
        fontweight="bold",
    )

    # Pannello 1: Blinding Effectiveness (Target / Frame)
    ax1 = axes[0]
    ax1.set_facecolor("#1f2937")
    p1_labels = ["CLEAN", "Cached MTD\n(0.025)", "Per-Frame PGD\n(0.025)"]
    p1_vals = [clean_tgt, mtd_tgt, pgd_tgt]
    p1_drops = [None, mtd_drop, pgd_drop]
    bars1 = ax1.bar(p1_labels, p1_vals, color=["#22c55e", "#f59e0b", "#ef4444"], width=0.52)
    ax1.set_title("Blinding Effectiveness (Target / Frame)", color="white")
    ax1.set_ylim(0, max(1.0, max(p1_vals) * 1.35))
    ax1.tick_params(colors="white", labelsize=9)
    for b, v, d in zip(bars1, p1_vals, p1_drops):
        txt = f"{v:.2f}" if d is None else f"{v:.2f}\n({-d:+.0f}%)"
        ax1.text(b.get_x() + b.get_width() / 2, v + max(0.04, max(p1_vals) * 0.03), txt, ha="center", color="white", fontsize=9, fontweight="bold")

    # Pannello 2: Stealth vs Efficacia (Cached MTD vs Per-Frame PGD a eps=0.025)
    ax2 = axes[1]
    ax2.set_facecolor("#1f2937")
    x = np.arange(2)
    w_bar = 0.34
    drops = [mtd_drop, pgd_drop]
    psnrs = [mtd_psnr, pgd_psnr]

    b_drop = ax2.bar(x - w_bar / 2, drops, width=w_bar, color="#ef4444", label="Blinding Drop Rate (%)")
    ax2.set_title(f"Stealth vs Efficacia (eps={EVAL_EPS:.3f})", color="white")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Cached MTD", "Per-Frame PGD"], color="white")
    ax2.set_ylabel("Blinding Drop Rate (%)", color="#ef4444")
    ax2.set_ylim(min(0.0, min(drops) - 5), max(110.0, max(drops) + 18))
    ax2.tick_params(axis="y", colors="#ef4444")
    for b, v in zip(b_drop, drops):
        ax2.text(b.get_x() + b.get_width() / 2, max(2.0, v + 2.5), f"{v:.1f}%", ha="center", color="white", fontsize=8.5, fontweight="bold")

    ax2_r = ax2.twinx()
    b_psnr = ax2_r.bar(x + w_bar / 2, psnrs, width=w_bar, color="#38bdf8", label="PSNR Medio (dB)")
    l_thr = ax2_r.axhline(32.0, color="#22c55e", linestyle="--", linewidth=1.7, label="Soglia Impercettibilita (32 dB)")
    ax2_r.set_ylabel("PSNR Medio (dB)", color="#38bdf8")
    ax2_r.set_ylim(0, max(52.0, max(psnrs) + 8.0))
    ax2_r.tick_params(axis="y", colors="#38bdf8")
    for spine in ax2_r.spines.values():
        spine.set_color("#4b5563")
    for b, v in zip(b_psnr, psnrs):
        ax2_r.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}dB", ha="center", color="white", fontsize=8.5, fontweight="bold")

    h1, lb1 = ax2.get_legend_handles_labels()
    h2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, lb1 + lb2, facecolor="#111827", edgecolor="#4b5563", labelcolor="white", fontsize=7.6, loc="upper right")

    # Pannello 3: Honeypot Trigger Rate (%) alpha=0.30 vs alpha=0.50
    ax3 = axes[2]
    ax3.set_facecolor("#1f2937")
    hp_labels = [f"alpha={HONEYPOT_ALPHAS[0]:.2f}", f"alpha={HONEYPOT_ALPHAS[1]:.2f}"]
    hp_vals = [hp30_rate, hp50_rate]
    bars3 = ax3.bar(hp_labels, hp_vals, color=["#f59e0b", "#fb923c"], width=0.48)
    ax3.set_title("Honeypot Trigger Rate (%)", color="white")
    ax3.set_ylim(0, 115)
    ax3.tick_params(colors="white")
    for b, v in zip(bars3, hp_vals):
        ax3.text(b.get_x() + b.get_width() / 2, v + 3, f"{v:.1f}%", ha="center", color="white", fontsize=10, fontweight="bold")

    for a in axes:
        for spine in a.spines.values():
            spine.set_color("#4b5563")

    plt.tight_layout()
    report_path = config.DATA_DIR / "scientific_report_v2.png"
    plt.savefig(report_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    # --- Tabella riassuntiva in console ---
    print("\n================ PAIRED A/B BENCHMARK v2 SUMMARY ================")
    print(f"Frame attivi valutati: {len(records)}")
    print(f"{'Modalita':<20} | {'Target/Frm':>10} | {'Conf Media':>10} | {'Drop/Trig':>10} | {'PSNR (dB)':>9}")
    print("-" * 72)
    print(f"{'CLEAN':<20} | {clean_tgt:>10.2f} | {clean_conf:>10.3f} | {'--':>10} | {'INF':>9}")
    print(f"{'CACHED MTD 0.025':<20} | {mtd_tgt:>10.2f} | {mtd_conf:>10.3f} | {mtd_drop:>9.1f}% | {mtd_psnr:>9.2f}")
    print(f"{'PER-FRAME PGD 0.025':<20} | {pgd_tgt:>10.2f} | {pgd_conf:>10.3f} | {pgd_drop:>9.1f}% | {pgd_psnr:>9.2f}")
    print(f"{'HONEYPOT 0.30':<20} | {'--':>10} | {'--':>10} | {hp30_rate:>9.1f}% | {hp30_psnr:>9.2f}")
    print(f"{'HONEYPOT 0.50':<20} | {'--':>10} | {'--':>10} | {hp50_rate:>9.1f}% | {hp50_psnr:>9.2f}")
    print("-" * 72)
    print(f"CSV salvato in:     {csv_path}")
    print(f"Grafico salvato in: {report_path}")
    print("=================================================================\n")


def main() -> None:
    detector = VisionDetector()
    frames = capture_active_frames(detector)
    if not frames:
        print("[Benchmark] Nessun frame attivo catturato.")
        return
    records = run_paired_evaluation(frames, detector)
    save_csv_and_plot(records)


if __name__ == "__main__":
    main()
