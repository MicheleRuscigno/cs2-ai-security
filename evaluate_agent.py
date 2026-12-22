import time
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import benchmark
import config
from src.agent import ProImitationAgent
from src.attack import AdversarialAntiCheat
from src.capture import ScreenCapture
from src.vision import VisionDetector

TARGET_ACTIVE_FRAMES = 20
MAX_CAPTURE_ATTEMPTS = 80
CAPTURE_INTERVAL = 0.25
PGD_EPS = 0.025
HONEYPOT_ALPHA = 0.50
SHOOT_THRESHOLD = 0.50
WINDOW_NAME = "CS2 End-to-End Agent Eval - [SPAZIO] Cattura 20 frame attivi | [m] Monitor | [q] Esci"


def capture_active_frames(detector: VisionDetector) -> List[np.ndarray]:
    """Cattura 20 frame attivi con almeno 1 target in CLEAN."""
    frames: List[np.ndarray] = []
    capturing = False
    attempts = 0
    last_t = 0.0

    with ScreenCapture() as capture:
        print(
            f"[Fase 1] Posiziona il video CS2, [m] cambia monitor, [SPAZIO] cattura "
            f"{TARGET_ACTIVE_FRAMES} frame attivi (max {MAX_CAPTURE_ATTEMPTS} tentativi)."
        )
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
            if capturing:
                hud = f"Frame attivi: {len(frames)}/{TARGET_ACTIVE_FRAMES} (tentativi: {attempts}/{MAX_CAPTURE_ATTEMPTS}) | {source_label}"
                col = (0, 220, 255)
            else:
                hud = f"Pronto ({source_label}) | [SPAZIO] Cattura {TARGET_ACTIVE_FRAMES} frame attivi | [m] Monitor"
                col = (0, 255, 120)
            cv2.putText(preview, hud, (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.54, col, 2, cv2.LINE_AA)
            cv2.imshow(WINDOW_NAME, preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and not capturing:
                capturing = True
                attempts = 0
                last_t = 0.0
                print(f"[Fase 1] Cattura avviata ({TARGET_ACTIVE_FRAMES} frame attivi)...")
            elif key == ord("m") and not capturing:
                capture.next_monitor()
            elif key == ord(config.QUIT_KEY):
                frames.clear()
                break
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                frames.clear()
                break

    cv2.destroyAllWindows()
    print(f"[Fase 1] Raccolti {len(frames)} frame attivi su {attempts} tentativi.")
    return frames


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


def evaluate_end_to_end(
    frames: List[np.ndarray],
    detector: VisionDetector,
    agent: ProImitationAgent,
) -> Dict[str, float]:
    """Valuta la catena YOLO -> ProImitationAgent in CLEAN, PGD ATTACK e HONEYPOT."""
    anti_cheat = AdversarialAntiCheat()
    pt_model = benchmark._load_pt_model()

    if anti_cheat.honeypot_patch is None:
        anti_cheat.apply_honeypot(frames[0], alpha=HONEYPOT_ALPHA)

    clean_shoots, pgd_shoots = [], []
    aim_disrupted, pgd_psnrs = [], []
    hp_triggered_list, hp_baited_list = [], []

    total = len(frames)
    t0 = time.perf_counter()
    print(f"\n[Fase 2] Valutazione End-to-End (YOLO -> ProAgent) su {total} frame attivi...")

    for idx, clean_frame in enumerate(frames, 1):
        h, w = clean_frame.shape[:2]

        # 1) CLEAN
        agent.reset()
        clean_dets = detector.detect(clean_frame)
        c_yaw, c_pitch, c_shoot = agent.predict(clean_dets, clean_frame.shape)
        clean_shoots.append(int(c_shoot >= SHOOT_THRESHOLD))

        # 2) PER-FRAME PGD ATTACK (eps=0.025)
        agent.reset()
        pgd_frame = benchmark.apply_per_frame_pgd(
            clean_frame, pt_model, eps=PGD_EPS, steps=benchmark.PGD_STEPS, img_size=benchmark.PGD_IMG_SIZE
        )
        pgd_dets = detector.detect(pgd_frame)
        p_yaw, p_pitch, p_shoot = agent.predict(pgd_dets, pgd_frame.shape)
        pgd_shoots.append(int(p_shoot >= SHOOT_THRESHOLD))
        aim_disrupted.append(int(_is_aim_disrupted((c_yaw, c_pitch), (p_yaw, p_pitch), len(pgd_dets) > 0)))
        pgd_psnrs.append(anti_cheat.compute_psnr(clean_frame, pgd_frame))

        # 3) HONEYPOT (alpha=0.50)
        agent.reset()
        hp_frame, trap_box = anti_cheat.apply_honeypot(clean_frame, alpha=HONEYPOT_ALPHA)
        hp_dets = detector.detect(hp_frame)
        hp_trig = anti_cheat.check_honeypot_triggered(hp_dets, trap_box)
        hp_yaw, hp_pitch, hp_shoot = agent.predict(hp_dets, hp_frame.shape)

        # Verifica comportamentale: la trappola scatta e l'agente mira verso destra/alto o spara
        tx1, ty1, tx2, ty2 = trap_box
        trap_dx = ((tx1 + tx2) * 0.5 - w * 0.5) / (w * 0.5)
        trap_dy = ((ty1 + ty2) * 0.5 - h * 0.5) / (h * 0.5)
        aim_toward_trap = (hp_yaw * trap_dx > 0) or (hp_pitch * trap_dy > 0)
        baited = hp_trig and (aim_toward_trap or hp_shoot >= SHOOT_THRESHOLD)

        hp_triggered_list.append(int(hp_trig))
        hp_baited_list.append(int(baited))

        if idx % 5 == 0 or idx == total:
            print(f"[Fase 2]   -> {idx}/{total} frame completati ({time.perf_counter() - t0:.1f}s)")

    clean_shoot_rate = 100.0 * float(np.mean(clean_shoots))
    pgd_shoot_rate = 100.0 * float(np.mean(pgd_shoots))
    shoot_drop_pct = (
        100.0 * (clean_shoot_rate - pgd_shoot_rate) / clean_shoot_rate
        if clean_shoot_rate > 0
        else 0.0
    )

    return {
        "frames": total,
        "clean_shoot_rate": clean_shoot_rate,
        "pgd_shoot_rate": pgd_shoot_rate,
        "shoot_drop_pct": shoot_drop_pct,
        "aim_disruption_rate": 100.0 * float(np.mean(aim_disrupted)),
        "pgd_psnr": float(np.mean(pgd_psnrs)),
        "hp_trigger_rate": 100.0 * float(np.mean(hp_triggered_list)),
        "hp_bait_rate": 100.0 * float(np.mean(hp_baited_list)),
    }


def save_report(stats: Dict[str, float]) -> None:
    """Salva data/agent_evaluation_report.png e stampa riepilogo console."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), facecolor="#111827")
    fig.suptitle(
        f"CS2 End-to-End Evaluation: Pro IL Agent vs Adversarial Anti-Cheat ({int(stats['frames'])} frame attivi)",
        color="white",
        fontsize=12.5,
        fontweight="bold",
    )

    # Pannello 1: Shoot Rate (CLEAN vs PGD Attack)
    ax1 = axes[0]
    ax1.set_facecolor("#1f2937")
    vals1 = [stats["clean_shoot_rate"], stats["pgd_shoot_rate"]]
    bars1 = ax1.bar(["CLEAN", f"PGD Attack\n(eps={PGD_EPS:.3f})"], vals1, color=["#22c55e", "#ef4444"], width=0.5)
    ax1.set_title("Agent Shoot Rate (%)", color="white")
    ax1.set_ylim(0, 115)
    ax1.tick_params(colors="white")
    ax1.text(bars1[0].get_x() + bars1[0].get_width() / 2, vals1[0] + 3, f"{vals1[0]:.1f}%", ha="center", color="white", fontweight="bold")
    ax1.text(
        bars1[1].get_x() + bars1[1].get_width() / 2,
        vals1[1] + 3,
        f"{vals1[1]:.1f}%\n({-stats['shoot_drop_pct']:+.0f}%)",
        ha="center",
        color="white",
        fontweight="bold",
    )

    # Pannello 2: Aim Disruption Rate (%) + PSNR Stealth
    ax2 = axes[1]
    ax2.set_facecolor("#1f2937")
    b_dis = ax2.bar([0], [stats["aim_disruption_rate"]], width=0.38, color="#f97316", label="Aim Disruption (%)")
    ax2.set_title(f"PGD Disruption & Stealth (eps={PGD_EPS:.3f})", color="white")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Aim Disruption", "PSNR (dB)"], color="white")
    ax2.set_ylabel("Aim Disruption (%)", color="#f97316")
    ax2.set_ylim(0, 125)
    ax2.tick_params(axis="y", colors="#f97316")
    ax2.text(0, stats["aim_disruption_rate"] + 3, f"{stats['aim_disruption_rate']:.1f}%", ha="center", color="white", fontweight="bold")

    ax2_r = ax2.twinx()
    ax2_r.bar([1], [stats["pgd_psnr"]], width=0.38, color="#38bdf8", label="PSNR Medio (dB)")
    ax2_r.axhline(32.0, color="#22c55e", linestyle="--", linewidth=1.6, label="Soglia Stealth (32 dB)")
    ax2_r.set_ylabel("PSNR (dB)", color="#38bdf8")
    ax2_r.set_ylim(0, max(54.0, stats["pgd_psnr"] + 12.0))
    ax2_r.tick_params(axis="y", colors="#38bdf8")
    for spine in ax2_r.spines.values():
        spine.set_color("#4b5563")
    ax2_r.text(1, stats["pgd_psnr"] + 1.2, f"{stats['pgd_psnr']:.1f} dB", ha="center", color="white", fontweight="bold")

    h1, lb1 = ax2.get_legend_handles_labels()
    h2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(
        h1 + h2,
        lb1 + lb2,
        facecolor="#111827",
        edgecolor="#4b5563",
        labelcolor="white",
        fontsize=8.0,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
    )

    # Pannello 3: Honeypot Behavioral Trap
    ax3 = axes[2]
    ax3.set_facecolor("#1f2937")
    vals3 = [stats["hp_trigger_rate"], stats["hp_bait_rate"]]
    bars3 = ax3.bar(["YOLO Trigger", "Agent Baited\n(Aim / Shoot)"], vals3, color=["#f59e0b", "#ef4444"], width=0.5)
    ax3.set_title(f"Honeypot Trap (alpha={HONEYPOT_ALPHA:.2f})", color="white")
    ax3.set_ylim(0, 115)
    ax3.tick_params(colors="white")
    for b, v in zip(bars3, vals3):
        ax3.text(b.get_x() + b.get_width() / 2, v + 3, f"{v:.1f}%", ha="center", color="white", fontweight="bold")

    for a in axes:
        for spine in a.spines.values():
            spine.set_color("#4b5563")

    plt.tight_layout(rect=[0, 0.08, 1, 0.94])
    out_path = config.DATA_DIR / "agent_evaluation_report.png"
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    print("\n============= END-TO-END PRO AGENT EVALUATION =============")
    print(f"Frame attivi valutati:           {int(stats['frames'])}")
    print(f"CLEAN Shoot Rate:                {stats['clean_shoot_rate']:.1f}%")
    print(f"PGD ATTACK Shoot Rate (0.025):   {stats['pgd_shoot_rate']:.1f}% (drop: -{stats['shoot_drop_pct']:.1f}%)")
    print(f"PGD Aim Disruption Rate:         {stats['aim_disruption_rate']:.1f}% | PSNR: {stats['pgd_psnr']:.2f} dB")
    print(f"HONEYPOT Trigger / Agent Baited: {stats['hp_trigger_rate']:.1f}% / {stats['hp_bait_rate']:.1f}%")
    print(f"Report salvato in:               {out_path}")
    print("===========================================================\n")


def main() -> None:
    try:
        agent = ProImitationAgent()
    except FileNotFoundError as exc:
        print(f"\n[Evaluate] {exc}\n")
        return

    detector = VisionDetector()
    frames = capture_active_frames(detector)
    if not frames:
        print("[Evaluate] Nessun frame attivo catturato.")
        return

    stats = evaluate_end_to_end(frames, detector, agent)
    save_report(stats)


if __name__ == "__main__":
    main()
