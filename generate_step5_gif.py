import csv
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

import benchmark
import config
import evaluate_extended
from src.attack import AdversarialAntiCheat
from src.cheats_suite import ColorbotTriggerbot, VisualESP, YOLOTriggerbot
from src.vision import VisionDetector

OUTPUT_GIF = config.DATA_DIR / "step5_cheat_suite_demo.gif"
MAX_GIF_BYTES = int(4.5 * 1024 * 1024)
TARGET_FRAMES = 8
FRAME_DURATION_MS = 800
HEADER_H = 34
FOOTER_H = 32
BG_BAR_BGR = (35, 23, 15)


def _rank_candidates(total_frames: int) -> List[int]:
    """Ordina i frame (escluso frame 1) privilegiando YOLO FIRE->HOLD, HSV FIRE e transfer su v8s."""
    csv_path = config.DATA_DIR / "step5_extended_results.csv"
    if not csv_path.exists():
        return list(range(2, total_frames + 1))

    scored: List[Tuple[float, int]] = []
    with open(csv_path, mode="r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            idx = int(row["frame_idx"])
            if idx == 1 or idx > total_frames:
                continue
            yt_c = int(row["yolo_trig_clean"])
            yt_p = int(row["yolo_trig_pgd"])
            ct_p = int(row["color_trig_pgd"])
            wb_c = int(row["wb_v8n_clean"])
            wb_p = int(row["wb_v8n_pgd"])
            bb_c = int(row["bb_v8s_clean"])
            bb_p = int(row["bb_v8s_pgd"])

            contrast_bonus = 12.0 if (yt_c == 1 and yt_p == 0 and ct_p == 1) else 0.0
            wb_drop = max(0, wb_c - wb_p)
            bb_drop = max(0, bb_c - bb_p)
            partial_bb_bonus = 4.0 if (bb_drop > 0 and bb_p > 0) else (2.0 if bb_drop > 0 else 0.0)
            score = contrast_bonus + (2.5 * wb_drop) + (1.5 * bb_drop) + partial_bb_bonus + (0.2 * wb_c)
            scored.append((score, idx))

    scored.sort(key=lambda t: t[0], reverse=True)
    return [idx for _, idx in scored]


def _draw_roi(img: np.ndarray, roi: Tuple[int, int, int, int]) -> None:
    x1, y1, x2, y2 = roi
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 255), 2)


def _render_composite(item: Dict[str, object], panel_w: int, panel_h: int) -> np.ndarray:
    # Pannello 1: CLEAN (VisualESP su YOLOv8n + ROI triggerbot)
    p1_full = VisualESP.render(item["clean_frame"], item["clean_dets_n"])
    _draw_roi(p1_full, item["real_roi"])
    p1 = cv2.resize(p1_full, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    # Pannello 2: PGD EVASION (VisualESP su YOLOv8n ridotto + ROI triggerbot)
    p2_full = VisualESP.render(item["pgd_frame"], item["pgd_dets_n"])
    _draw_roi(p2_full, item["real_roi"])
    p2 = cv2.resize(p2_full, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    # Pannello 3: BLACK-BOX (stesso frame PGD valutato su YOLOv8s con VisualESP)
    p3_full = VisualESP.render(item["pgd_frame"], item["pgd_dets_s"])
    p3 = cv2.resize(p3_full, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    total_w = panel_w * 3
    total_h = HEADER_H + panel_h + FOOTER_H
    canvas = np.full((total_h, total_w, 3), BG_BAR_BGR, dtype=np.uint8)

    canvas[HEADER_H : HEADER_H + panel_h, 0:panel_w] = p1
    canvas[HEADER_H : HEADER_H + panel_h, panel_w : panel_w * 2] = p2
    canvas[HEADER_H : HEADER_H + panel_h, panel_w * 2 : total_w] = p3

    cv2.line(canvas, (panel_w, 0), (panel_w, total_h), (80, 90, 105), 2)
    cv2.line(canvas, (panel_w * 2, 0), (panel_w * 2, total_h), (80, 90, 105), 2)

    fscale = 0.45 if panel_w >= 360 else 0.40
    headers = [
        ("1. CLEAN (ESP + Triggerbots)", (80, 235, 110)),
        ("2. PGD EVASION (AI vs. HSV)", (80, 120, 255)),
        ("3. BLACK-BOX (YOLOv8s)", (255, 200, 70)),
    ]
    for i, (txt, col) in enumerate(headers):
        cv2.putText(
            canvas, txt, (i * panel_w + 8, 23),
            cv2.FONT_HERSHEY_SIMPLEX, fscale, col, 1, cv2.LINE_AA,
        )

    yt_c = "FIRE" if item["yt_clean"] else "HOLD"
    yt_p = "FIRE" if item["yt_pgd"] else "HOLD"
    ct_c = "FIRE" if item["ct_clean"] else "HOLD"
    ct_p = "FIRE" if item["ct_pgd"] else "HOLD"
    v8n_c = len(item["clean_dets_n"])
    v8s_c = len(item["clean_dets_s"])
    v8s_p = len(item["pgd_dets_s"])
    bb_drop = int(round(100.0 * (v8s_c - v8s_p) / v8s_c)) if v8s_c > 0 else 0

    footers = [
        (f"YOLO: {yt_c} | HSV: {ct_c} | Tgt: {v8n_c}", (220, 235, 220)),
        (f"YOLO: {yt_p} | HSV: {ct_p} | PSNR: {item['pgd_psnr']:.1f} dB", (170, 210, 255)),
        (f"v8s Targets: {v8s_c} -> {v8s_p} (-{bb_drop}%)", (255, 220, 150)),
    ]
    fy = HEADER_H + panel_h + 21
    fscale_bot = 0.41 if panel_w >= 360 else 0.36
    for i, (txt, col) in enumerate(footers):
        cv2.putText(
            canvas, txt, (i * panel_w + 8, fy),
            cv2.FONT_HERSHEY_SIMPLEX, fscale_bot, col, 1, cv2.LINE_AA,
        )

    return canvas


def _save_gif(items: List[Dict[str, object]], panel_w: int, out_path: Path) -> Tuple[int, int, int]:
    panel_h = int(round(panel_w * 9.0 / 16.0))
    pil_frames: List[Image.Image] = []
    for item in items:
        comp_bgr = _render_composite(item, panel_w, panel_h)
        comp_rgb = cv2.cvtColor(comp_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(comp_rgb).convert("P", palette=Image.Palette.ADAPTIVE, colors=256)
        pil_frames.append(pil_img)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=FRAME_DURATION_MS,
        loop=0,
        optimize=True,
    )
    w, h = pil_frames[0].size
    return w, h, out_path.stat().st_size


def main() -> None:
    detector = VisionDetector()
    frames = evaluate_extended.load_or_capture_frames(detector)
    if not frames:
        print("[Step5-GIF] Nessun frame disponibile.")
        return

    pt_model_n = benchmark._load_pt_model()
    yolo_s = YOLO(str(config.MODELS_DIR / "yolov8s.pt"))
    yolo_trig = YOLOTriggerbot()
    color_trig = ColorbotTriggerbot()

    clean_dets_all = [detector.detect(f) for f in frames]
    color_trig.calibrate(frames, clean_dets_all)

    candidates = _rank_candidates(len(frames))
    chosen = sorted(candidates[:TARGET_FRAMES])
    print(f"[Step5-GIF] Elaborazione di {len(chosen)} frame selezionati: {chosen}")

    items: List[Dict[str, object]] = []
    for idx in chosen:
        clean_frame = frames[idx - 1]
        clean_dets_n = clean_dets_all[idx - 1]
        real_roi = evaluate_extended._closest_box_to_center(clean_dets_n, clean_frame.shape)

        pgd_frame = benchmark.apply_per_frame_pgd(
            clean_frame,
            pt_model_n,
            eps=evaluate_extended.PGD_EVASION_EPS,
            steps=benchmark.PGD_STEPS,
            img_size=benchmark.PGD_IMG_SIZE,
        )
        pgd_dets_n = detector.detect(pgd_frame)
        pgd_psnr = AdversarialAntiCheat.compute_psnr(clean_frame, pgd_frame)

        clean_dets_s = evaluate_extended._detect_with_yolo(yolo_s, clean_frame)
        pgd_dets_s = evaluate_extended._detect_with_yolo(yolo_s, pgd_frame)

        yt_clean = bool(yolo_trig.evaluate(clean_dets_n, clean_frame.shape, target_roi=real_roi)["trigger"])
        yt_pgd = bool(yolo_trig.evaluate(pgd_dets_n, pgd_frame.shape, target_roi=real_roi)["trigger"])
        ct_clean = bool(color_trig.evaluate(clean_frame, target_roi=real_roi)["trigger"])
        ct_pgd = bool(color_trig.evaluate(pgd_frame, target_roi=real_roi)["trigger"])

        items.append({
            "frame_idx": idx,
            "clean_frame": clean_frame,
            "pgd_frame": pgd_frame,
            "clean_dets_n": clean_dets_n,
            "pgd_dets_n": pgd_dets_n,
            "clean_dets_s": clean_dets_s,
            "pgd_dets_s": pgd_dets_s,
            "real_roi": real_roi,
            "pgd_psnr": pgd_psnr,
            "yt_clean": yt_clean,
            "yt_pgd": yt_pgd,
            "ct_clean": ct_clean,
            "ct_pgd": ct_pgd,
        })

    attempts = [
        (380, len(items)),
        (340, len(items)),
        (340, min(7, len(items))),
        (300, min(6, len(items))),
    ]
    final_w, final_h, final_bytes, final_n = 0, 0, 0, len(items)
    for pw, n_use in attempts:
        w, h, sz = _save_gif(items[:n_use], pw, OUTPUT_GIF)
        final_w, final_h, final_bytes, final_n = w, h, sz, n_use
        if sz <= MAX_GIF_BYTES:
            break

    print("\n==================== STEP 5 CHEAT SUITE GIF SUMMARY ====================")
    print(f"{'Frame':>5} | {'YOLO (C->P)':<13} | {'HSV (C->P)':<13} | {'v8n (C->P)':<10} | {'v8s (C->P)':<10} | {'PSNR (dB)':>9}")
    print("-" * 74)
    for it in items[:final_n]:
        yc = "FIRE" if it["yt_clean"] else "HOLD"
        yp = "FIRE" if it["yt_pgd"] else "HOLD"
        hc = "FIRE" if it["ct_clean"] else "HOLD"
        hp = "FIRE" if it["ct_pgd"] else "HOLD"
        v8n_s = f"{len(it['clean_dets_n'])} -> {len(it['pgd_dets_n'])}"
        v8s_s = f"{len(it['clean_dets_s'])} -> {len(it['pgd_dets_s'])}"
        print(f"{it['frame_idx']:>5} | {f'{yc} -> {yp}':<13} | {f'{hc} -> {hp}':<13} | {v8n_s:<10} | {v8s_s:<10} | {it['pgd_psnr']:>9.2f}")
    print("-" * 74)
    print(
        f"File: {OUTPUT_GIF} | Frames: {final_n} | "
        f"Risoluzione: {final_w}x{final_h} | Peso: {final_bytes / (1024 * 1024):.2f} MB"
    )
    print("========================================================================\n")


if __name__ == "__main__":
    main()
