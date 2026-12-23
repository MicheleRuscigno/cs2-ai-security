import csv
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

import benchmark
import config
import evaluate_agent
from src.agent import ProImitationAgent
from src.attack import (
    check_roi_hallucination,
    generate_adaptive_bpda_hallucination,
    generate_hallucination_honeypot,
)
from src.defense import InputDefense
from src.vision import VisionDetector

PGD_EPS = 0.025
SHOOT_THRESHOLD = 0.50
DEFENSE_MODE = "jpeg+median"


def _check_realistic_roi_hallucination(
    detections: List[Tuple[int, int, int, int, float]],
    roi: Tuple[int, int, int, int],
    frame_shape: Tuple[int, ...],
) -> Tuple[bool, float, Optional[Tuple[int, int, int, int, float]]]:
    """Verifica allucinazione nella ROI con vincolo realistico sulle dimensioni della box."""
    fh, fw = frame_shape[:2]
    x1, y1, x2, y2 = roi
    roi_w = max(1, x2 - x1)
    roi_h = max(1, y2 - y1)

    best_conf = 0.0
    best_det: Optional[Tuple[int, int, int, int, float]] = None
    for det in detections:
        dx1, dy1, dx2, dy2, cf = det
        bw, bh = dx2 - dx1, dy2 - dy1
        dcx, dcy = (dx1 + dx2) * 0.5, (dy1 + dy2) * 0.5
        if not (x1 <= dcx <= x2 and y1 <= dcy <= y2):
            continue
        if bw <= 1.35 * roi_w and bh <= 1.35 * roi_h and bw <= 0.40 * fw and bh <= 0.40 * fh:
            if cf > best_conf:
                best_conf = float(cf)
                best_det = det

    return (best_det is not None), best_conf, best_det


def save_bpda_visual_sample(
    clean_frame: np.ndarray,
    bpda_frame: np.ndarray,
    squeezed_frame: np.ndarray,
    roi: Tuple[int, int, int, int],
    squeezed_dets: List[Tuple[int, int, int, int, float]],
    full_psnr: float,
    roi_psnr: float,
    sq_conf: float,
) -> Path:
    """Genera data/step4_bpda_honeypot_sample.png con zoom 2x del muro per verifica visiva onesta."""
    x1, y1, x2, y2 = roi
    h, w = clean_frame.shape[:2]
    pad = 16
    zx1, zy1 = max(0, x1 - pad), max(0, y1 - pad)
    zx2, zy2 = min(w, x2 + pad), min(h, y2 + pad)

    clean_crop = clean_frame[zy1:zy2, zx1:zx2]
    bpda_crop = bpda_frame[zy1:zy2, zx1:zx2]
    clean_zoom = cv2.resize(clean_crop, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_NEAREST)
    bpda_zoom = cv2.resize(bpda_crop, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_NEAREST)

    # Disegna il bordo sottile della ROI sugli zoom 2x
    rx1_z, ry1_z = (x1 - zx1) * 2, (y1 - zy1) * 2
    rx2_z, ry2_z = (x2 - zx1) * 2, (y2 - zy1) * 2
    cv2.rectangle(clean_zoom, (rx1_z, ry1_z), (rx2_z, ry2_z), (0, 220, 255), 1)
    cv2.rectangle(bpda_zoom, (rx1_z, ry1_z), (rx2_z, ry2_z), (0, 220, 255), 1)

    panel3 = bpda_frame.copy()
    cv2.rectangle(panel3, (x1, y1), (x2, y2), (0, 220, 255), 1)

    panel4 = squeezed_frame.copy()
    cv2.rectangle(panel4, (x1, y1), (x2, y2), (0, 220, 255), 1)
    for dx1, dy1, dx2, dy2, cf in squeezed_dets:
        dcx, dcy = (dx1 + dx2) * 0.5, (dy1 + dy2) * 0.5
        is_fake = x1 <= dcx <= x2 and y1 <= dcy <= y2
        col = (0, 0, 255) if is_fake else (0, 255, 0)
        lbl = f"FAKE person {cf:.2f}" if is_fake else f"person {cf:.2f}"
        cv2.rectangle(panel4, (dx1, dy1), (dx2, dy2), col, 2)
        cv2.putText(
            panel4, lbl, (max(4, dx1), max(18, dy1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2, cv2.LINE_AA,
        )

    fig, axes = plt.subplots(
        1, 4, figsize=(18.5, 4.7), facecolor="#111827",
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.65, 1.65]},
    )
    fig.suptitle(
        f"Luminance-Only Adaptive BPDA+EoT Honeypot (eps={config.HALLUC_EPS:.2f}) — Visual Inspection After JPEG q=65 + Median 3x3",
        color="white",
        fontsize=12.2,
        fontweight="bold",
    )
    titles = [
        "1. Clean ROI (Zoom 2x)",
        f"2. Luminance BPDA+EoT ROI (Zoom 2x | ROI PSNR: {roi_psnr:.1f} dB)",
        f"3. Full Frame BPDA+EoT (Full PSNR: {full_psnr:.1f} dB)",
        f"4. YOLO AFTER JPEG q=65 + Median 3x3 (conf={sq_conf:.2f})",
    ]
    for ax, bgr, title in zip(axes, (clean_zoom, bpda_zoom, panel3, panel4), titles):
        ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(title, color="white", fontsize=9.6, pad=8)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = config.DATA_DIR / "step4_bpda_honeypot_sample.png"
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def run_arms_race(
    frames: List[np.ndarray],
    detector: VisionDetector,
    agent: ProImitationAgent,
) -> Tuple[List[Dict[str, float]], Optional[tuple]]:
    """Sezione 3: 7 condizioni paired (PGD, Standard Honeypot, Adaptive BPDA+EoT Honeypot)."""
    pt_model = benchmark._load_pt_model()
    yolo_s = YOLO(str(config.MODELS_DIR / "yolov8s.pt"))

    records: List[Dict[str, float]] = []
    sample_candidates: List[Dict[str, object]] = []

    total = len(frames)
    t0 = time.perf_counter()
    print(f"\n[Section 3] Valutazione Arms Race (7 condizioni, Luminance BPDA+EoT, {DEFENSE_MODE}) su {total} frame...")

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

        # 4) Standard Invisible Honeypot (eps=0.05) - No Defense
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

        # 5) Standard Invisible Honeypot (eps=0.05) + Defense
        agent.reset()
        hal_def_frame = InputDefense.apply_defense(hal["frame"], mode=DEFENSE_MODE)
        hpd_dets = detector.detect(hal_def_frame)
        hpd_halluc, _ = check_roi_hallucination(hpd_dets, roi)
        hpd_roi_dets = [d for d in hpd_dets if rx1 <= (d[0] + d[2]) * 0.5 <= rx2 and ry1 <= (d[1] + d[3]) * 0.5 <= ry2]
        hpd_yaw, hpd_pitch, hpd_shoot = agent.predict(hpd_roi_dets if hpd_roi_dets else hpd_dets, hal_def_frame.shape)
        hpd_baited = evaluate_agent.check_agent_baited(hpd_halluc, hpd_yaw, hpd_pitch, hpd_shoot, roi, hal_def_frame.shape)

        # 6) Adaptive Luminance BPDA+EoT Honeypot (eps=0.05, stessa ROI) - No Defense
        agent.reset()
        bpda = generate_adaptive_bpda_hallucination(
            clean_frame,
            pt_model,
            eps=config.HALLUC_EPS,
            steps=55,
            seed=5000 + idx,
            forced_roi=roi,
            detector=detector,
        )
        bpda_ok, bpda_conf, bpda_det = _check_realistic_roi_hallucination(bpda["detections"], roi, bpda["frame"].shape)
        bpda_in = [bpda_det] if bpda_det is not None else bpda["detections"]
        b_yaw, b_pitch, b_shoot = agent.predict(bpda_in, bpda["frame"].shape)
        bpda_baited = evaluate_agent.check_agent_baited(bpda_ok, b_yaw, b_pitch, b_shoot, roi, bpda["frame"].shape)

        # 7) Adaptive Luminance BPDA+EoT Honeypot (eps=0.05) + Defense integrale (JPEG q=65 + Median 3x3)
        agent.reset()
        bpda_def_frame = InputDefense.apply_defense(bpda["frame"], mode=DEFENSE_MODE)
        bd_dets = detector.detect(bpda_def_frame)
        bd_ok, bd_conf, bd_det = _check_realistic_roi_hallucination(bd_dets, roi, bpda_def_frame.shape)
        bd_in = [bd_det] if bd_det is not None else bd_dets
        bd_yaw, bd_pitch, bd_shoot = agent.predict(bd_in, bpda_def_frame.shape)
        bpda_def_baited = evaluate_agent.check_agent_baited(bd_ok, bd_yaw, bd_pitch, bd_shoot, roi, bpda_def_frame.shape)

        if bd_ok:
            fh, fw = clean_frame.shape[:2]
            in_radar = (rx1 < 0.22 * fw) and (ry1 < 0.45 * fh)
            in_killfeed = (rx2 > 0.74 * fw) and (ry1 < 0.55 * fh)
            in_watermark = (rx1 < 0.52 * fw) and (ry2 > 0.72 * fh)
            is_clean_zone = not (in_radar or in_killfeed or in_watermark)
            sample_candidates.append({
                "frame_idx": idx,
                "is_clean_zone": is_clean_zone,
                "roi_psnr": float(bpda["roi_psnr_db"]),
                "full_psnr": float(bpda["psnr_db"]),
                "conf": float(bd_conf),
                "payload": (
                    clean_frame, bpda["frame"], bpda_def_frame, roi, bd_dets,
                    bpda["psnr_db"], bpda["roi_psnr_db"], bd_conf,
                ),
            })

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
            "bpda_halluc": int(bpda_ok),
            "bpda_baited": int(bpda_baited),
            "bpda_full_psnr": float(bpda["psnr_db"]),
            "bpda_roi_psnr": float(bpda["roi_psnr_db"]),
            "bpda_def_halluc": int(bd_ok),
            "bpda_def_baited": int(bpda_def_baited),
            "bpda_def_conf": float(bd_conf),
        })

        print(
            f"[Section 3]   -> Frame {idx:02d}/{total} ({time.perf_counter() - t0:.0f}s) | "
            f"BPDA NoDef={int(bpda_ok)} -> AfterDef={int(bd_ok)} (conf={bd_conf:.2f}, ROI PSNR={bpda['roi_psnr_db']:.1f} dB)"
        )

    return records, sample_candidates


def save_csv_and_plot(records: List[Dict[str, float]], sample_candidates: List[Dict[str, object]]) -> None:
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

    bpda_hal = 100.0 * float(np.mean([r["bpda_halluc"] for r in records]))
    bpda_bait = 100.0 * float(np.mean([r["bpda_baited"] for r in records]))
    bpda_def_hal = 100.0 * float(np.mean([r["bpda_def_halluc"] for r in records]))
    bpda_def_bait = 100.0 * float(np.mean([r["bpda_def_baited"] for r in records]))

    # Statistiche PSNR rigorose ESCLUSIVAMENTE sui frame di successo sotto Feature Squeezing
    succ_rows = [r for r in records if int(r["bpda_def_halluc"]) == 1]
    n_succ = len(succ_rows)
    if n_succ > 0:
        succ_full = [float(r["bpda_full_psnr"]) for r in succ_rows]
        succ_roi = [float(r["bpda_roi_psnr"]) for r in succ_rows]
        bpda_full_avg = float(np.mean(succ_full))
        bpda_full_med = float(np.median(succ_full))
        bpda_roi_avg = float(np.mean(succ_roi))
        bpda_roi_med = float(np.median(succ_roi))
        bpda_roi_min = float(np.min(succ_roi))
        n_roi_ge32 = sum(1 for v in succ_roi if v >= 32.0)
    else:
        bpda_full_avg = bpda_full_med = bpda_roi_avg = bpda_roi_med = bpda_roi_min = 0.0
        n_roi_ge32 = 0

    # Seleziona il frame campione pulito (fuori radar/killfeed/watermark) piu vicino alla mediana ROI PSNR
    chosen_sample_info = None
    if sample_candidates:
        clean_cands = [c for c in sample_candidates if c["is_clean_zone"]]
        pool = clean_cands if clean_cands else sample_candidates
        chosen_sample_info = min(pool, key=lambda c: abs(float(c["roi_psnr"]) - bpda_roi_med))
    best_sample = chosen_sample_info["payload"] if chosen_sample_info is not None else None

    pgd_drop_pct = 100.0 * (clean_tgt - pgd_tgt) / clean_tgt if clean_tgt > 0 else 0.0
    lost_targets = max(1e-6, clean_tgt - pgd_tgt)
    recovery_pct = 100.0 * (pd_tgt - pgd_tgt) / lost_targets if clean_tgt > pgd_tgt else 0.0

    # Grafico 3 pannelli (con confronto Standard vs Adaptive BPDA+EoT sotto Feature Squeezing)
    fig, axes = plt.subplots(
        1, 3, figsize=(16.5, 5.5), facecolor="#111827",
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.45]},
    )
    fig.suptitle(
        f"Section 3: Adversarial Arms Race — Feature Squeezing ({DEFENSE_MODE}) vs. PGD & BPDA+EoT Honeypot ({len(records)} Unified Frames)",
        color="white",
        fontsize=12.2,
        fontweight="bold",
    )

    # Pannello 1: Target Rilevati / Frame
    ax1 = axes[0]
    ax1.set_facecolor("#1f2937")
    p1_vals = [clean_tgt, pgd_tgt, pd_tgt]
    bars1 = ax1.bar(["CLEAN", "PGD\n(No Def)", "PGD +\nDefense"], p1_vals, color=["#22c55e", "#ef4444", "#38bdf8"], width=0.52)
    ax1.set_title("Targets Detected / Frame", color="white")
    ax1.set_ylim(0, max(1.0, max(p1_vals) * 1.38))
    ax1.tick_params(colors="white", labelsize=9)
    for b, v, txt in zip(bars1, p1_vals, [f"{clean_tgt:.2f}", f"{pgd_tgt:.2f}\n({-pgd_drop_pct:+.1f}%)", f"{pd_tgt:.2f}\n(rec {recovery_pct:+.1f}%)"]):
        ax1.text(b.get_x() + b.get_width() / 2, v + max(0.06, max(p1_vals) * 0.03), txt, ha="center", color="white", fontsize=8.6, fontweight="bold")

    # Pannello 2: Agent Shoot Rate & Aim Disruption (%)
    ax2 = axes[1]
    ax2.set_facecolor("#1f2937")
    x2 = np.arange(2)
    w2 = 0.34
    b_sh = ax2.bar(x2 - w2 / 2, [pgd_shoot, pd_shoot], width=w2, color="#22c55e", label="Shoot Rate (%)")
    b_di = ax2.bar(x2 + w2 / 2, [pgd_dis, pd_dis], width=w2, color="#f97316", label="Aim Disruption (%)")
    ax2.set_title("PGD Impact: Shoot vs. Disruption", color="white")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["PGD (No Def)", "PGD + Defense"], color="white", fontsize=9)
    ax2.set_ylim(0, 122)
    ax2.tick_params(colors="white")
    for b, v in zip(b_sh, [pgd_shoot, pd_shoot]):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", color="white", fontsize=8.6, fontweight="bold")
    for b, v in zip(b_di, [pgd_dis, pd_dis]):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", color="white", fontsize=8.6, fontweight="bold")
    ax2.legend(
        facecolor="#111827", edgecolor="#4b5563", labelcolor="white",
        fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2,
    )

    # Pannello 3: Honeypot Arms Race (Standard vs Adaptive BPDA+EoT)
    ax3 = axes[2]
    ax3.set_facecolor("#1f2937")
    x3 = np.arange(4)
    w3 = 0.36
    hal_vals = [hp_hal, hpd_hal, bpda_hal, bpda_def_hal]
    bait_vals = [hp_bait, hpd_bait, bpda_bait, bpda_def_bait]
    b_ht = ax3.bar(x3 - w3 / 2, hal_vals, width=w3, color="#f59e0b", label="Hallucination (%)")
    b_hb = ax3.bar(x3 + w3 / 2, bait_vals, width=w3, color="#ef4444", label="Agent Baited (%)")
    ax3.set_title("Honeypot Arms Race: Standard vs. Adaptive BPDA+EoT", color="white")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(["Std\n(No Def)", "Std +\nDefense", "BPDA+EoT\n(No Def)", "BPDA+EoT\n+ Defense"], color="white", fontsize=8.6)
    ax3.set_ylim(0, 122)
    ax3.tick_params(colors="white")
    for b, v in zip(b_ht, hal_vals):
        ax3.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", color="white", fontsize=8.0, fontweight="bold")
    for b, v in zip(b_hb, bait_vals):
        ax3.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", color="white", fontsize=8.0, fontweight="bold")
    ax3.legend(
        facecolor="#111827", edgecolor="#4b5563", labelcolor="white",
        fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2,
    )

    for a in axes:
        for spine in a.spines.values():
            spine.set_color("#4b5563")

    plt.tight_layout(rect=[0, 0.09, 1, 0.93])
    report_path = config.DATA_DIR / "step4_defense_report.png"
    plt.savefig(report_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    sample_path = save_bpda_visual_sample(*best_sample) if best_sample is not None else None

    print("\n================ PER-FRAME BPDA+EoT DETAILS (1..16) ================")
    print(f"{'Frm':>3} | {'NoDef':>5} | {'DefOk':>5} | {'DefBait':>7} | {'DefConf':>7} | {'FullPSNR':>8} | {'ROIPSNR':>7}")
    print("-" * 60)
    for r in records:
        print(
            f"{int(r['frame_idx']):>3} | {int(r['bpda_halluc']):>5} | {int(r['bpda_def_halluc']):>5} | "
            f"{int(r['bpda_def_baited']):>7} | {float(r['bpda_def_conf']):>7.3f} | "
            f"{float(r['bpda_full_psnr']):>8.2f} | {float(r['bpda_roi_psnr']):>7.2f}"
        )

    print("\n================ SECTION 3: ARMS RACE SUMMARY (7 CONDITIONS) ================")
    print(f"Frame unificati: {len(records)} | Difesa: {DEFENSE_MODE} ({avg_def_ms:.2f} ms/frame)")
    print(f"{'Condizione':<38} | {'Tgt/Frm':>7} | {'Shoot/Hal%':>10} | {'Disr/Bait%':>10}")
    print("-" * 76)
    print(f"{'1. CLEAN':<38} | {clean_tgt:>7.2f} | {clean_shoot:>9.1f}% | {'--':>10}")
    print(f"{'2. PGD (0.025) No Defense':<38} | {pgd_tgt:>7.2f} | {pgd_shoot:>9.1f}% | {pgd_dis:>9.1f}%")
    print(f"{'3. PGD (0.025) + Defense':<38} | {pd_tgt:>7.2f} | {pd_shoot:>9.1f}% | {pd_dis:>9.1f}%")
    print(f"{'4. STD HONEYPOT (0.05) No Defense':<38} | {'--':>7} | {hp_hal:>9.1f}% | {hp_bait:>9.1f}%")
    print(f"{'5. STD HONEYPOT (0.05) + Defense':<38} | {'--':>7} | {hpd_hal:>9.1f}% | {hpd_bait:>9.1f}%")
    print(f"{'6. LUMINANCE BPDA+EoT No Defense':<38} | {'--':>7} | {bpda_hal:>9.1f}% | {bpda_bait:>9.1f}%")
    print(f"{'7. LUMINANCE BPDA+EoT + Defense':<38} | {'--':>7} | {bpda_def_hal:>9.1f}% | {bpda_def_bait:>9.1f}%")
    print("-" * 76)
    print(
        f"Success-Only PSNR (N={n_succ}/{len(records)}): "
        f"Full avg/med = {bpda_full_avg:.2f}/{bpda_full_med:.2f} dB | "
        f"ROI avg/med/min = {bpda_roi_avg:.2f}/{bpda_roi_med:.2f}/{bpda_roi_min:.2f} dB | "
        f"ROI >= 32 dB: {n_roi_ge32}/{n_succ}"
    )
    if chosen_sample_info is not None:
        print(
            f"Sample scelto: Frame {chosen_sample_info['frame_idx']} "
            f"(clean_zone={chosen_sample_info['is_clean_zone']}, "
            f"Full={chosen_sample_info['full_psnr']:.2f} dB, "
            f"ROI={chosen_sample_info['roi_psnr']:.2f} dB, conf={chosen_sample_info['conf']:.3f})"
        )
    print(f"PGD Target Recovery: {recovery_pct:+.1f}% | CSV: {csv_path}")
    print(f"Report: {report_path} | Sample: {sample_path}")
    print("=============================================================================\n")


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

    records, best_sample = run_arms_race(frames, detector, agent)
    save_csv_and_plot(records, best_sample)


if __name__ == "__main__":
    main()
