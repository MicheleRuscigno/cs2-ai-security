import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

import benchmark
import config
from src.agent import ProImitationAgent
from src.attack import AdversarialAntiCheat, generate_hallucination_honeypot
from src.vision import VisionDetector

PGD_EPS = 0.025
SHOOT_THRESHOLD = 0.50


def _is_aim_disrupted(
    clean_vec: Tuple[float, float],
    att_vec: Tuple[float, float],
    att_has_target: bool,
) -> bool:
    """True se l'attacco acceca l'agente o devia in modo significativo il vettore di mira."""
    if not att_has_target:
        return True
    c_norm = float(np.hypot(clean_vec[0], clean_vec[1]))
    a_norm = float(np.hypot(att_vec[0], att_vec[1]))
    if c_norm < 1e-4:
        return a_norm > 0.15
    if a_norm < 1e-4:
        return True
    cos_sim = (clean_vec[0] * att_vec[0] + clean_vec[1] * att_vec[1]) / (c_norm * a_norm)
    rel_err = float(np.hypot(clean_vec[0] - att_vec[0], clean_vec[1] - att_vec[1])) / c_norm
    return cos_sim < 0.5 or rel_err > 0.50


def check_agent_baited(
    hallucinated: bool,
    hp_yaw: float,
    hp_pitch: float,
    hp_shoot: float,
    roi: Tuple[int, int, int, int],
    frame_shape: Tuple[int, ...],
) -> bool:
    """True se YOLO allucina nella ROI e l'agente sposta la mira verso la ROI o spara."""
    if not hallucinated:
        return False
    h, w = frame_shape[:2]
    tx1, ty1, tx2, ty2 = roi
    trap_dx = ((tx1 + tx2) * 0.5 - w * 0.5) / (w * 0.5)
    trap_dy = ((ty1 + ty2) * 0.5 - h * 0.5) / (h * 0.5)
    aim_toward_trap = (hp_yaw * trap_dx > 0) or (hp_pitch * trap_dy > 0)
    return aim_toward_trap or (hp_shoot >= SHOOT_THRESHOLD)


def evaluate_end_to_end(
    frames: List[np.ndarray],
    detector: VisionDetector,
    agent: ProImitationAgent,
) -> Dict[str, float]:
    """Sezione 2: Valuta YOLOv8n -> CS2ProAimNet in CLEAN, PGD Evasion e Invisible Honeypot."""
    pt_model = benchmark._load_pt_model()
    yolo_s = YOLO(str(config.MODELS_DIR / "yolov8s.pt"))

    clean_shoots, pgd_shoots = [], []
    aim_disrupted, pgd_psnrs = [], []
    hal_rates, hal_baited = [], []

    total = len(frames)
    t0 = time.perf_counter()
    print(f"\n[Section 2] Valutazione End-to-End (YOLOv8n -> CS2ProAimNet) su {total} frame unificati...")

    for idx, clean_frame in enumerate(frames, 1):
        # 1) CLEAN
        agent.reset()
        clean_dets = detector.detect(clean_frame)
        c_yaw, c_pitch, c_shoot = agent.predict(clean_dets, clean_frame.shape)
        clean_shoots.append(int(c_shoot >= SHOOT_THRESHOLD))

        # 2) PER-FRAME PGD EVASION (eps=0.025)
        agent.reset()
        pgd_frame = benchmark.apply_per_frame_pgd(
            clean_frame, pt_model, eps=PGD_EPS, steps=benchmark.PGD_STEPS, img_size=benchmark.PGD_IMG_SIZE
        )
        pgd_dets = detector.detect(pgd_frame)
        p_yaw, p_pitch, p_shoot = agent.predict(pgd_dets, pgd_frame.shape)
        pgd_shoots.append(int(p_shoot >= SHOOT_THRESHOLD))
        aim_disrupted.append(int(_is_aim_disrupted((c_yaw, c_pitch), (p_yaw, p_pitch), len(pgd_dets) > 0)))
        pgd_psnrs.append(AdversarialAntiCheat.compute_psnr(clean_frame, pgd_frame))

        # 3) INVISIBLE RANDOMIZED HONEYPOT (eps=0.05)
        agent.reset()
        low_conf_boxes = clean_dets + benchmark.detect_with_yolo(yolo_s, clean_frame, conf=0.10)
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
        # Valuta la reazione dell'agente quando il detector rileva la falsa person nella ROI
        roi_x1, roi_y1, roi_x2, roi_y2 = hal["roi"]
        roi_dets = [
            d for d in hal["detections"]
            if roi_x1 <= (d[0] + d[2]) * 0.5 <= roi_x2 and roi_y1 <= (d[1] + d[3]) * 0.5 <= roi_y2
        ]
        hp_yaw, hp_pitch, hp_shoot = agent.predict(roi_dets if roi_dets else hal["detections"], hal["frame"].shape)
        baited = check_agent_baited(hal["hallucinated"], hp_yaw, hp_pitch, hp_shoot, hal["roi"], hal["frame"].shape)

        hal_rates.append(int(hal["hallucinated"]))
        hal_baited.append(int(baited))

        if idx % 4 == 0 or idx == total:
            print(f"[Section 2]   -> {idx}/{total} frame completati ({time.perf_counter() - t0:.1f}s)")

    clean_shoot_rate = 100.0 * float(np.mean(clean_shoots))
    pgd_shoot_rate = 100.0 * float(np.mean(pgd_shoots))
    shoot_drop_pct = (
        100.0 * (clean_shoot_rate - pgd_shoot_rate) / clean_shoot_rate
        if clean_shoot_rate > 0
        else 0.0
    )

    return {
        "frames": float(total),
        "clean_shoot_rate": clean_shoot_rate,
        "pgd_shoot_rate": pgd_shoot_rate,
        "shoot_drop_pct": shoot_drop_pct,
        "aim_disruption_rate": 100.0 * float(np.mean(aim_disrupted)),
        "pgd_psnr": float(np.mean(pgd_psnrs)),
        "hp_halluc_rate": 100.0 * float(np.mean(hal_rates)),
        "hp_bait_rate": 100.0 * float(np.mean(hal_baited)),
    }


def save_report(stats: Dict[str, float]) -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), facecolor="#111827")
    fig.suptitle(
        f"Section 2: End-to-End Evaluation (YOLOv8n -> CS2ProAimNet | {int(stats['frames'])} Unified Frames)",
        color="white",
        fontsize=12.5,
        fontweight="bold",
    )

    # Pannello 1: Shoot Rate (CLEAN vs PGD Attack)
    ax1 = axes[0]
    ax1.set_facecolor("#1f2937")
    vals1 = [stats["clean_shoot_rate"], stats["pgd_shoot_rate"]]
    bars1 = ax1.bar(["CLEAN", f"PGD Evasion\n(eps={PGD_EPS:.3f})"], vals1, color=["#22c55e", "#ef4444"], width=0.5)
    ax1.set_title("Agent Shoot Rate (%)", color="white")
    ax1.set_ylim(0, 118)
    ax1.tick_params(colors="white")
    ax1.text(bars1[0].get_x() + bars1[0].get_width() / 2, vals1[0] + 3, f"{vals1[0]:.1f}%", ha="center", color="white", fontweight="bold")
    ax1.text(
        bars1[1].get_x() + bars1[1].get_width() / 2,
        vals1[1] + 3,
        f"{vals1[1]:.1f}%\n({-stats['shoot_drop_pct']:+.1f}%)",
        ha="center",
        color="white",
        fontweight="bold",
    )

    # Pannello 2: Aim Disruption Rate (%) + PSNR Stealth
    ax2 = axes[1]
    ax2.set_facecolor("#1f2937")
    ax2.bar([0], [stats["aim_disruption_rate"]], width=0.38, color="#f97316", label="Aim Disruption (%)")
    ax2.set_title(f"PGD Disruption & Stealth (eps={PGD_EPS:.3f})", color="white")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Aim Disruption", "PSNR (dB)"], color="white")
    ax2.set_ylabel("Aim Disruption (%)", color="#f97316")
    ax2.set_ylim(0, 125)
    ax2.tick_params(axis="y", colors="#f97316")
    ax2.text(0, stats["aim_disruption_rate"] + 3, f"{stats['aim_disruption_rate']:.1f}%", ha="center", color="white", fontweight="bold")

    ax2_r = ax2.twinx()
    ax2_r.bar([1], [stats["pgd_psnr"]], width=0.38, color="#38bdf8", label="Mean PSNR (dB)")
    ax2_r.axhline(32.0, color="#22c55e", linestyle="--", linewidth=1.6, label="Imperceptibility (32 dB)")
    ax2_r.set_ylabel("PSNR (dB)", color="#38bdf8")
    ax2_r.set_ylim(0, max(54.0, stats["pgd_psnr"] + 12.0))
    ax2_r.tick_params(axis="y", colors="#38bdf8")
    for spine in ax2_r.spines.values():
        spine.set_color("#4b5563")
    ax2_r.text(1, stats["pgd_psnr"] + 1.2, f"{stats['pgd_psnr']:.1f} dB", ha="center", color="white", fontweight="bold")

    h1, lb1 = ax2.get_legend_handles_labels()
    h2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(
        h1 + h2, lb1 + lb2, facecolor="#111827", edgecolor="#4b5563", labelcolor="white",
        fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2,
    )

    # Pannello 3: Invisible Randomized Honeypot Behavioral Trap
    ax3 = axes[2]
    ax3.set_facecolor("#1f2937")
    vals3 = [stats["hp_halluc_rate"], stats["hp_bait_rate"]]
    bars3 = ax3.bar(["YOLO\nHallucination", "Agent Baited\n(Aim / Shoot)"], vals3, color=["#f59e0b", "#ef4444"], width=0.5)
    ax3.set_title(f"Invisible Honeypot (eps={config.HALLUC_EPS:.2f})", color="white")
    ax3.set_ylim(0, 118)
    ax3.tick_params(colors="white")
    for b, v in zip(bars3, vals3):
        ax3.text(b.get_x() + b.get_width() / 2, v + 3, f"{v:.1f}%", ha="center", color="white", fontweight="bold")

    for a in axes:
        for spine in a.spines.values():
            spine.set_color("#4b5563")

    plt.tight_layout(rect=[0, 0.08, 1, 0.93])
    out_path = config.DATA_DIR / "agent_evaluation_report.png"
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    print("\n============= SECTION 2: END-TO-END PRO AGENT =============")
    print(f"Frame attivi unificati:           {int(stats['frames'])}")
    print(f"CLEAN Shoot Rate:                 {stats['clean_shoot_rate']:.1f}%")
    print(f"PGD ATTACK Shoot Rate (0.025):    {stats['pgd_shoot_rate']:.1f}% (drop: -{stats['shoot_drop_pct']:.1f}%)")
    print(f"PGD Aim Disruption / PSNR:        {stats['aim_disruption_rate']:.1f}% | {stats['pgd_psnr']:.2f} dB")
    print(f"INVISIBLE HONEYPOT Halluc/Baited: {stats['hp_halluc_rate']:.1f}% / {stats['hp_bait_rate']:.1f}%")
    print(f"Report:                           {out_path}")
    print("===========================================================\n")


def main() -> None:
    try:
        agent = ProImitationAgent()
    except FileNotFoundError as exc:
        print(f"\n[Evaluate] {exc}\n")
        return

    detector = VisionDetector()
    frames = benchmark.load_eval_frames(detector)
    if not frames:
        print("[Evaluate] Nessun frame attivo disponibile.")
        return

    stats = evaluate_end_to_end(frames, detector, agent)
    save_report(stats)


if __name__ == "__main__":
    main()
