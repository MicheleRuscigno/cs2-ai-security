import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config


def find_latest_csv() -> Path:
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        if path.exists():
            return path
        raise FileNotFoundError(f"CSV non trovato: {path}")

    csv_files = sorted(config.DATA_DIR.glob("session_*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"Nessun file session_*.csv trovato in {config.DATA_DIR}. "
            "Avvia main.py e premi 'r' per registrare una sessione."
        )
    return csv_files[-1]


def main() -> None:
    csv_path = find_latest_csv()
    rows_by_mode = defaultdict(list)

    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows_by_mode[row["mode"]].append(row)

    if not rows_by_mode:
        raise ValueError(f"Il CSV {csv_path} non contiene dati.")

    def mean_field(mode: str, field: str, default: float = 0.0) -> float:
        items = [r for r in rows_by_mode.get(mode, []) if field in r and r[field] != ""]
        return sum(float(r[field]) for r in items) / len(items) if items else default

    compare_modes = [m for m in ("CLEAN", "ATTACK") if m in rows_by_mode] or list(rows_by_mode.keys())
    avg_confs = [mean_field(m, "avg_confidence") for m in compare_modes]
    avg_targets = [mean_field(m, "targets_count") for m in compare_modes]

    hp_rows = rows_by_mode.get("HONEYPOT", []) + rows_by_mode.get("ATTACK+HONEYPOT", [])
    hp_rate = (
        100.0 * sum(int(r["honeypot_triggered"]) for r in hp_rows) / len(hp_rows)
        if hp_rows
        else 0.0
    )

    attack_psnr = mean_field("ATTACK", "psnr_db", default=0.0)
    if attack_psnr == 0.0 and "ATTACK+HONEYPOT" in rows_by_mode:
        attack_psnr = mean_field("ATTACK+HONEYPOT", "psnr_db", default=0.0)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), facecolor="#111827")
    fig.suptitle(
        f"CS2 Adversarial Anti-Cheat Report ({csv_path.name})",
        color="white",
        fontsize=14,
        fontweight="bold",
    )
    ax_conf, ax_tgt, ax_hp, ax_psnr = axes.flat
    colors = ["#22c55e" if m == "CLEAN" else "#ef4444" for m in compare_modes]

    # 1. Confidenza media
    ax_conf.set_facecolor("#1f2937")
    bars = ax_conf.bar(compare_modes, avg_confs, color=colors, width=0.5)
    ax_conf.set_title("Confidenza Media (person)", color="white")
    ax_conf.set_ylim(0, 1.0)
    ax_conf.tick_params(colors="white")
    for b, v in zip(bars, avg_confs):
        ax_conf.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", color="white", fontweight="bold")

    # 2. Target rilevati medi
    ax_tgt.set_facecolor("#1f2937")
    bars = ax_tgt.bar(compare_modes, avg_targets, color=colors, width=0.5)
    ax_tgt.set_title("Target Rilevati / Frame", color="white")
    ax_tgt.set_ylim(0, max(1.0, max(avg_targets, default=1.0) * 1.3))
    ax_tgt.tick_params(colors="white")
    for b, v in zip(bars, avg_targets):
        ax_tgt.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", color="white", fontweight="bold")

    # 3. Honeypot Trigger Rate
    ax_hp.set_facecolor("#1f2937")
    bars = ax_hp.bar(["HONEYPOT"], [hp_rate], color=["#f59e0b"], width=0.4)
    ax_hp.set_title("Honeypot Trigger Rate (%)", color="white")
    ax_hp.set_ylim(0, 112)
    ax_hp.tick_params(colors="white")
    ax_hp.text(bars[0].get_x() + bars[0].get_width() / 2, hp_rate + 3, f"{hp_rate:.1f}%", ha="center", color="white", fontweight="bold")

    # 4. PSNR Medio in ATTACK (Impercettibilita visiva)
    ax_psnr.set_facecolor("#1f2937")
    psnr_color = "#38bdf8" if attack_psnr >= 32.0 else "#f97316"
    bars = ax_psnr.bar(["ATTACK (PGD+MTD)"], [attack_psnr], color=[psnr_color], width=0.4)
    ax_psnr.axhline(32.0, color="#22c55e", linestyle="--", linewidth=1.8, label="Soglia Impercettibilita (32 dB)")
    ax_psnr.set_title("Qualita Visiva / Stealth (PSNR dB)", color="white")
    ax_psnr.set_ylim(0, max(45.0, attack_psnr + 8.0))
    ax_psnr.tick_params(colors="white")
    ax_psnr.legend(facecolor="#111827", edgecolor="#4b5563", labelcolor="white", fontsize=8.5, loc="lower right")
    ax_psnr.text(bars[0].get_x() + bars[0].get_width() / 2, attack_psnr + 1.2, f"{attack_psnr:.1f} dB", ha="center", color="white", fontweight="bold")

    for a in axes.flat:
        for spine in a.spines.values():
            spine.set_color("#4b5563")

    plt.tight_layout()
    out_path = config.DATA_DIR / "anti_cheat_report.png"
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"[Report] Sorgente: {csv_path}")
    for m in compare_modes:
        print(f"  - {m}: frames={len(rows_by_mode[m])}, avg_conf={mean_field(m, 'avg_confidence'):.3f}, avg_targets={mean_field(m, 'targets_count'):.2f}")
    print(f"  - HONEYPOT: frames={len(hp_rows)}, trigger_rate={hp_rate:.1f}%")
    print(f"  - ATTACK PSNR medio: {attack_psnr:.2f} dB (soglia stealth >= 32 dB)")
    print(f"[Report] Grafico salvato in: {out_path}")


if __name__ == "__main__":
    main()
