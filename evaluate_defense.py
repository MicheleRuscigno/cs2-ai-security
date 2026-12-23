import csv
import time
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

import benchmark
import config
import evaluate_agent
from src.agent import ProImitationAgent
from src.attack import check_roi_hallucination, generate_hallucination_honeypot
from src.defense import InputDefense
from src.vision import VisionDetector

PGD_EPS = 0.025
SHOOT_THRESHOLD = 0.50
DEFENSE_MODE = "jpeg+median"


def run_arms_race(
    frames: List[np.ndarray],
    detector: VisionDetector,
    agent: ProImitationAgent,
) -> List[Dict[str, float]]:
    """Sezione 3: Arms Race (Feature Squeezing vs Per-Frame PGD e Invisible Randomized Honeypot)."""
    pt_model = benchmark._load_pt_model()
    yolo_s = YOLO(str(config.MODELS_DIR / "yolov8s.pt"))

    records: List[Dict[str, float]] = []
    total = len(frames)
    t0 = time.perf_counter()
    print(f"\n[Section 3] Valutazione Arms Race ({DEFENSE_MODE}) su {total} frame unificati...")

    for idx, clean_frame in enumerate(frames, 1):
        # 1) CLEAN
        agent.reset()
        c_dets = detector.detect(clean_frame)
        c_yaw, c_pitch, c_shoot = agent.predict(c_dets, clean_frame.shape)

        # 2) PGD (eps=0.025) - No Defense
        agent.reset()
        pgd_frame = benchmark.apply_per_frame_pgd(
            clean_frame, pt_model, eps=PGD_EPS, steps=benchmark.PGD_STEPS, img_size=benchmark.PGD_IMG_SIZE
        )
        p_dets = detector.detect(pgd_frame)
        p_yaw, p_pitch, p_shoot = agent.predict(p_dets, pgd_frame.shape)
        p_dis = int(evaluate_agent._is_aim_disrupted((c_yaw, c_pitch), (p_yaw, p_pitch), len(p_dets) > 0))

        # 3) PGD (eps=0.025) + Defense (JPEG q=65 + Median 3x3)
        agent.reset()
        t_def = time.perf_counter()
        pgd_def_frame = InputDefense.apply_defense(pgd_frame, mode=DEFENSE_MODE)
        def_ms = (time.perf_counter() - t_def) * 1000.0
        pd_dets = detector.detect(pgd_def_frame)
        pd_yaw, pd_pitch, pd_shoot = agent.predict(pd_dets, pgd_def_frame.shape)
        pd_dis = int(evaluate_agent._is_aim_disrupted((c_yaw, c_pitch), (pd_yaw, pd_pitch), len(pd_dets) > 0))

        # 4) INVISIBLE RANDOMIZED HONEYPOT (eps=0.05) - No Defense
        agent.reset()
        low_conf_boxes = c_dets + benchmark.detect_with_yolo(yolo_s, clean_frame, conf=0.10)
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
        roi = hal["roi"]
        rx1, ry1, rx2, ry2 = roi
        roi_dets = [d for d in hal["detections"] if rx1 <= (d[0] + d[2]) * 0.5 <= rx2 and ry1 <= (d[1] + d[3]) * 0.5 <= ry2]
        hp_yaw, hp_pitch, hp_shoot = agent.predict(roi_dets if roi_dets else hal["detections"], hal["frame"].shape)
        hp_baited = evaluate_agent.check_agent_baited(hal["hallucinated"], hp_yaw, hp_pitch, hp_shoot, roi, hal["frame"].shape)

        # 5) INVISIBLE RANDOMIZED HONEYPOT (eps=0.05) + Defense (JPEG q=65 + Median 3x3)
        agent.reset()
        hal_def_frame = InputDefense.apply_defense(hal["frame"], mode=DEFENSE_MODE)
        hpd_dets = detector.detect(hal_def_frame)
        hpd_halluc, _ = check_roi_hallucination(hpd_dets, roi)
        hpd_roi_dets = [d for d in hpd_dets if rx1 <= (d[0] + d[2]) * 0.5 <= rx2 and ry1 <= (d[1] + d[3]) * 0.5 <= ry2]
        hpd_yaw, hpd_pitch, hpd_shoot = agent.predict(hpd_roi_dets if hpd_roi_dets else hpd_dets, hal_def_frame.shape)
        hpd_baited = evaluate_agent.check_agent_baited(hpd_halluc, hpd_yaw, hpd_pitch, hpd_shoot, roi, hal_def_frame.shape)

        records.append({
            "frame_idx": idx,
            "clean_targets": len(c_dets),
            "clean_shoot": int(c_shoot >= SHOOT_THRESHOLD),
            "pgd_targets": len(p_dets),
            "pgd_shoot": int(p_shoot >= SHOOT_THRESHOLD),
            "pgd_disrupted": p_dis,
            "pgd_def_targets": len(pd_dets),
            "pgd_def_shoot": int(pd_shoot >= SHOOT_THRESHOLD),
            "pgd_def_disrupted": pd_dis,
            "defense_ms": def_ms,
            "hp_halluc": int(hal["hallucinated"]),
            "hp_baited": int(hp_baited),
            "hp_def_halluc": int(hpd_halluc),
            "hp_def_baited": int(hpd_baited),
        })

        if idx % 4 == 0 or idx == total:
            print(f"[Section 3]   -> {idx}/{total} frame completati ({time.perf_counter() - t0:.1f}s)")

    return records


def save_csv_and_plot(records: List[Dict[str, float]]) -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = config.DATA_DIR / "step4_defense_benchmark.csv"
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        for r in records:
            writer.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})

    clean_tgt = float(np.mean([r["clean_targets"] for r in records]))
    clean_shoot = 100.0 * float(np.mean([r["clean_shoot"] for r in records]))

    pgd_tgt = float(np.mean([r["pgd_targets"] for r in records]))
    pgd_shoot = 100.0 * float(np.mean([r["pgd_shoot"] for r in records]))
    pgd_dis = 100.0 * float(np.mean([r["pgd_disrupted"] for r in records]))

    pd_tgt = float(np.mean([r["pgd_def_targets"] for r in records]))
    pd_shoot = 100.0 * float(np.mean([r["pgd_def_shoot"] for r in records]))
    pd_dis = 100.0 * float(np.mean([r["pgd_def_disrupted"] for r in records]))
    avg_def_ms = float(np.mean([r["defense_ms"] for r in records]))

    hp_hal = 100.0 * float(np.mean([r["hp_halluc"] for r in records]))
    hp_bait = 100.0 * float(np.mean([r["hp_baited"] for r in records]))
    hpd_hal = 100.0 * float(np.mean([r["hp_def_halluc"] for r in records]))
    hpd_bait = 100.0 * float(np.mean([r["hp_def_baited"] for r in records]))

    pgd_drop_pct = 100.0 * (clean_tgt - pgd_tgt) / clean_tgt if clean_tgt > 0 else 0.0
    lost_targets = max(1e-6, clean_tgt - pgd_tgt)
    recovery_pct = 100.0 * (pd_tgt - pgd_tgt) / lost_targets if clean_tgt > pgd_tgt else 0.0

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.4), facecolor="#111827")
    fig.suptitle(
        f"Section 3: Arms Race — Feature Squeezing ({DEFENSE_MODE}) vs. PGD & Invisible Honeypot ({len(records)} Unified Frames)",
        color="white",
        fontsize=12.2,
        fontweight="bold",
    )

    # Pannello 1: Target Rilevati / Frame
    ax1 = axes[0]
    ax1.set_facecolor("#1f2937")
    p1_vals = [clean_tgt, pgd_tgt, pd_tgt]
    bars1 = ax1.bar(
        ["CLEAN", "PGD\n(No Defense)", "PGD +\nDefense"],
        p1_vals,
        color=["#22c55e", "#ef4444", "#38bdf8"],
        width=0.52,
    )
    ax1.set_title("Targets Detected / Frame", color="white")
    ax1.set_ylim(0, max(1.0, max(p1_vals) * 1.38))
    ax1.tick_params(colors="white", labelsize=9)
    p1_ann = [
        f"{clean_tgt:.2f}",
        f"{pgd_tgt:.2f}\n({-pgd_drop_pct:+.1f}%)",
        f"{pd_tgt:.2f}\n(rec {recovery_pct:+.1f}%)",
    ]
    for b, v, txt in zip(bars1, p1_vals, p1_ann):
        ax1.text(b.get_x() + b.get_width() / 2, v + max(0.06, max(p1_vals) * 0.03), txt, ha="center", color="white", fontsize=8.8, fontweight="bold")

    # Pannello 2: Agent Shoot Rate & Aim Disruption (%)
    ax2 = axes[1]
    ax2.set_facecolor("#1f2937")
    x = np.arange(2)
    w_bar = 0.34
    b_sh = ax2.bar(x - w_bar / 2, [pgd_shoot, pd_shoot], width=w_bar, color="#22c55e", label="Shoot Rate (%)")
    b_di = ax2.bar(x + w_bar / 2, [pgd_dis, pd_dis], width=w_bar, color="#f97316", label="Aim Disruption (%)")
    ax2.set_title("PGD Impact: Shoot Rate vs. Disruption", color="white")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["PGD (No Defense)", "PGD + Defense"], color="white")
    ax2.set_ylim(0, 122)
    ax2.tick_params(colors="white")
    for b, v in zip(b_sh, [pgd_shoot, pd_shoot]):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", color="white", fontsize=8.8, fontweight="bold")
    for b, v in zip(b_di, [pgd_dis, pd_dis]):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", color="white", fontsize=8.8, fontweight="bold")
    ax2.legend(
        facecolor="#111827", edgecolor="#4b5563", labelcolor="white",
        fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
    )

    # Pannello 3: Invisible Honeypot under Feature Squeezing
    ax3 = axes[2]
    ax3.set_facecolor("#1f2937")
    b_ht = ax3.bar(x - w_bar / 2, [hp_hal, hpd_hal], width=w_bar, color="#f59e0b", label="Hallucination (%)")
    b_hb = ax3.bar(x + w_bar / 2, [hp_bait, hpd_bait], width=w_bar, color="#ef4444", label="Agent Baited (%)")
    ax3.set_title("Invisible Honeypot vs. Feature Squeezing", color="white")
    ax3.set_xticks(x)
    ax3.set_xticklabels(["Honeypot", "Honeypot + Def"], color="white")
    ax3.set_ylim(0, 122)
    ax3.tick_params(colors="white")
    for b, v in zip(b_ht, [hp_hal, hpd_hal]):
        ax3.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", color="white", fontsize=8.8, fontweight="bold")
    for b, v in zip(b_hb, [hp_bait, hpd_bait]):
        ax3.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", color="white", fontsize=8.8, fontweight="bold")
    ax3.legend(
        facecolor="#111827", edgecolor="#4b5563", labelcolor="white",
        fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
    )

    for a in axes:
        for spine in a.spines.values():
            spine.set_color("#4b5563")

    plt.tight_layout(rect=[0, 0.08, 1, 0.93])
    report_path = config.DATA_DIR / "step4_defense_report.png"
    plt.savefig(report_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    print("\n================ SECTION 3: ARMS RACE SUMMARY ================")
    print(f"Frame unificati: {len(records)} | Difesa: {DEFENSE_MODE} ({avg_def_ms:.2f} ms/frame)")
    print(f"{'Condizione':<30} | {'Tgt/Frm':>7} | {'Shoot/Hal%':>10} | {'Disr/Bait%':>10}")
    print("-" * 68)
    print(f"{'1. CLEAN':<30} | {clean_tgt:>7.2f} | {clean_shoot:>9.1f}% | {'--':>10}")
    print(f"{'2. PGD (0.025) No Defense':<30} | {pgd_tgt:>7.2f} | {pgd_shoot:>9.1f}% | {pgd_dis:>9.1f}%")
    print(f"{'3. PGD (0.025) + Defense':<30} | {pd_tgt:>7.2f} | {pd_shoot:>9.1f}% | {pd_dis:>9.1f}%")
    print(f"{'4. INV. HONEYPOT No Defense':<30} | {'--':>7} | {hp_hal:>9.1f}% | {hp_bait:>9.1f}%")
    print(f"{'5. INV. HONEYPOT + Defense':<30} | {'--':>7} | {hpd_hal:>9.1f}% | {hpd_bait:>9.1f}%")
    print("-" * 68)
    print(f"Recupero target persi vs PGD: {recovery_pct:+.1f}% | CSV: {csv_path} | Report: {report_path}")
    print("==============================================================\n")


def main() -> None:
    try:
        agent = ProImitationAgent()
    except FileNotFoundError as exc:
        print(f"\n[Section 3] {exc}\n")
        return

    detector = VisionDetector()
    frames = benchmark.load_eval_frames(detector)
    if not frames:
        print("[Section 3] Nessun frame attivo disponibile.")
        return

    records = run_arms_race(frames, detector, agent)
    save_csv_and_plot(records)


if __name__ == "__main__":
    main()
