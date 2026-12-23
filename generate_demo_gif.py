import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

import benchmark
import config
import evaluate_extended
from src.agent import ProImitationAgent
from src.attack import AdversarialAntiCheat, generate_hallucination_honeypot
from src.vision import VisionDetector

OUTPUT_GIF = config.DATA_DIR / "demo_showcase.gif"
MAX_GIF_BYTES = int(4.5 * 1024 * 1024)
TARGET_FRAMES = 9
FRAME_DURATION_MS = 700
HEADER_H = 34
FOOTER_H = 28
BG_BAR_BGR = (35, 23, 15)


def _select_best_indices(total_frames: int, target_n: int = TARGET_FRAMES) -> List[int]:
    """Seleziona i frame migliori dove PGD riduce i target e l'allucinazione riesce sul muro vuoto."""
    csv_path = config.DATA_DIR / "step5_extended_results.csv"
    if not csv_path.exists():
        return list(range(1, min(total_frames, target_n) + 1))

    scored: List[Tuple[float, int]] = []
    with open(csv_path, mode="r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            idx = int(row["frame_idx"])
            if idx > total_frames:
                continue
            hal_ok = int(row["halluc_success"])
            hal_conf = float(row["halluc_conf"])
            wb_c = int(row["wb_v8n_clean"])
            wb_p = int(row["wb_v8n_pgd"])
            drop = max(0, wb_c - wb_p)
            score = (10.0 * hal_ok) + (3.0 * drop) + (2.0 * hal_conf) + (0.2 * wb_c)
            scored.append((score, idx))

    scored.sort(key=lambda t: t[0], reverse=True)
    chosen = sorted(idx for _, idx in scored[:target_n])
    return chosen if chosen else list(range(1, min(total_frames, target_n) + 1))


def _draw_aim_arrow(
    img: np.ndarray,
    yaw: float,
    pitch: float,
    shooting: bool,
    color_override: Optional[Tuple[int, int, int]] = None,
) -> None:
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.drawMarker(img, (cx, cy), (220, 220, 220), cv2.MARKER_CROSS, 10, 1)
    if abs(yaw) < 1e-4 and abs(pitch) < 1e-4:
        return
    # Scala il vettore (yaw, pitch) in pixel leggibili sul pannello
    dx = int(np.clip(yaw * 18.0, -w * 0.28, w * 0.28))
    dy = int(np.clip(pitch * 18.0, -h * 0.28, h * 0.28))
    if abs(dx) < 6 and abs(dy) < 6:
        dx = int(np.sign(yaw) * 10) if abs(yaw) > 1e-4 else 0
        dy = int(np.sign(pitch) * 10) if abs(pitch) > 1e-4 else 0
    col = color_override if color_override is not None else ((0, 80, 255) if shooting else (0, 220, 255))
    cv2.arrowedLine(img, (cx, cy), (cx + dx, cy + dy), col, 2, cv2.LINE_AA, tipLength=0.3)


def _scale_box(box: Tuple[int, int, int, int], sx: float, sy: float) -> Tuple[int, int, int, int]:
    return (int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy))


def _render_composite_frame(
    item: Dict[str, object], panel_w: int, panel_h: int
) -> np.ndarray:
    orig_h, orig_w = item["clean_frame"].shape[:2]
    sx = panel_w / float(orig_w)
    sy = panel_h / float(orig_h)

    # Pannello 1: CLEAN
    p1 = cv2.resize(item["clean_frame"], (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    for x1, y1, x2, y2, cf in item["clean_dets"]:
        bx1, by1, bx2, by2 = _scale_box((x1, y1, x2, y2), sx, sy)
        cv2.rectangle(p1, (bx1, by1), (bx2, by2), (0, 230, 90), 2)
    if item["has_agent"]:
        _draw_aim_arrow(p1, item["c_yaw"], item["c_pitch"], item["c_shoot"])

    # Pannello 2: PGD EVASION
    p2 = cv2.resize(item["pgd_frame"], (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    for x1, y1, x2, y2, cf in item["pgd_dets"]:
        bx1, by1, bx2, by2 = _scale_box((x1, y1, x2, y2), sx, sy)
        cv2.rectangle(p2, (bx1, by1), (bx2, by2), (0, 230, 90), 2)
    if item["has_agent"]:
        _draw_aim_arrow(p2, item["p_yaw"], item["p_pitch"], item["p_shoot"], color_override=(0, 140, 255))

    # Pannello 3: INVISIBLE HONEYPOT
    p3 = cv2.resize(item["hal_frame"], (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    rx1, ry1, rx2, ry2 = _scale_box(item["hal_roi"], sx, sy)
    cv2.rectangle(p3, (rx1, ry1), (rx2, ry2), (0, 210, 255), 1)
    for x1, y1, x2, y2, cf in item["hal_dets"]:
        bx1, by1, bx2, by2 = _scale_box((x1, y1, x2, y2), sx, sy)
        ox1, oy1, ox2, oy2 = item["hal_roi"]
        dcx, dcy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        is_fake = ox1 <= dcx <= ox2 and oy1 <= dcy <= oy2
        if is_fake:
            cv2.rectangle(p3, (bx1, by1), (bx2, by2), (0, 0, 255), 2)
            cv2.putText(
                p3, "HALLUCINATION", (max(2, bx1 - 12), max(14, by1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1, cv2.LINE_AA,
            )
        else:
            cv2.rectangle(p3, (bx1, by1), (bx2, by2), (0, 230, 90), 1)

    total_w = panel_w * 3
    total_h = HEADER_H + panel_h + FOOTER_H
    canvas = np.full((total_h, total_w, 3), BG_BAR_BGR, dtype=np.uint8)

    # Inserisce i 3 pannelli
    canvas[HEADER_H : HEADER_H + panel_h, 0:panel_w] = p1
    canvas[HEADER_H : HEADER_H + panel_h, panel_w : panel_w * 2] = p2
    canvas[HEADER_H : HEADER_H + panel_h, panel_w * 2 : total_w] = p3

    # Separatori verticali puliti
    cv2.line(canvas, (panel_w, 0), (panel_w, total_h), (80, 90, 105), 2)
    cv2.line(canvas, (panel_w * 2, 0), (panel_w * 2, total_h), (80, 90, 105), 2)

    # Intestazioni superiori
    fscale = 0.48 if panel_w >= 360 else 0.43
    headers = [
        ("1. CLEAN (Cheat Active)", (80, 235, 110)),
        ("2. PGD EVASION (Blinding)", (80, 110, 255)),
        ("3. INVISIBLE HONEYPOT", (60, 200, 255)),
    ]
    for i, (txt, col) in enumerate(headers):
        cv2.putText(
            canvas, txt, (i * panel_w + 10, 23),
            cv2.FONT_HERSHEY_SIMPLEX, fscale, col, 1, cv2.LINE_AA,
        )

    # Barre stato inferiori
    c_n = len(item["clean_dets"])
    p_n = len(item["pgd_dets"])
    drop_pct = int(round(100.0 * (c_n - p_n) / c_n)) if c_n > 0 else 0
    fire_str = "FIRE" if item["c_shoot"] else "HOLD"
    s1 = f"Targets: {c_n} | Agent: {fire_str}" if item["has_agent"] else f"Targets: {c_n} | YOLO Active"
    s2 = f"Targets: {p_n} (-{drop_pct}%) | PSNR: {item['pgd_psnr']:.1f} dB"
    s3 = f"Conf: {item['hal_conf']:.2f} | ROI PSNR: {item['hal_roi_psnr']:.1f} dB"

    footers = [
        (s1, (220, 235, 220)),
        (s2, (170, 200, 255)),
        (s3, (170, 230, 255)),
    ]
    fy = HEADER_H + panel_h + 19
    for i, (txt, col) in enumerate(footers):
        cv2.putText(
            canvas, txt, (i * panel_w + 10, fy),
            cv2.FONT_HERSHEY_SIMPLEX, fscale - 0.03, col, 1, cv2.LINE_AA,
        )

    return canvas


def _save_gif(items: List[Dict[str, object]], panel_w: int, out_path: Path) -> Tuple[int, int, int]:
    panel_h = int(round(panel_w * 9.0 / 16.0))
    pil_frames: List[Image.Image] = []
    for item in items:
        comp_bgr = _render_composite_frame(item, panel_w, panel_h)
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
        print("[GIF] Nessun frame disponibile.")
        return

    pt_model_n = benchmark._load_pt_model()
    yolo_s = YOLO(str(config.MODELS_DIR / "yolov8s.pt"))

    agent: Optional[ProImitationAgent] = None
    try:
        agent = ProImitationAgent()
        print("[GIF] Agente CS2ProAimNet ONNX caricato.")
    except FileNotFoundError:
        print("[GIF] Modello ONNX non trovato: procedo senza vettore di mira dell'agente.")

    chosen_indices = _select_best_indices(len(frames), target_n=TARGET_FRAMES)
    print(f"[GIF] Elaborazione di {len(chosen_indices)} frame selezionati: {chosen_indices}")

    items: List[Dict[str, object]] = []
    for idx in chosen_indices:
        clean_frame = frames[idx - 1]
        clean_dets = detector.detect(clean_frame)

        c_yaw, c_pitch, c_shoot = 0.0, 0.0, False
        if agent is not None:
            agent.reset()
            c_yaw, c_pitch, c_prob = agent.predict(clean_dets, clean_frame.shape)
            c_shoot = c_prob >= 0.50

        # PGD Evasion (eps=0.025)
        pgd_frame = benchmark.apply_per_frame_pgd(
            clean_frame,
            pt_model_n,
            eps=evaluate_extended.PGD_EVASION_EPS,
            steps=benchmark.PGD_STEPS,
            img_size=benchmark.PGD_IMG_SIZE,
        )
        pgd_dets = detector.detect(pgd_frame)
        pgd_psnr = AdversarialAntiCheat.compute_psnr(clean_frame, pgd_frame)

        p_yaw, p_pitch, p_shoot = 0.0, 0.0, False
        if agent is not None:
            agent.reset()
            p_yaw, p_pitch, p_prob = agent.predict(pgd_dets, pgd_frame.shape)
            p_shoot = p_prob >= 0.50

        # Invisible Randomized Hallucination Honeypot (eps=0.05)
        low_conf_boxes = clean_dets + evaluate_extended._detect_with_yolo(yolo_s, clean_frame, conf=0.10)
        hal = generate_hallucination_honeypot(
            clean_frame,
            pt_model_n,
            existing_boxes=low_conf_boxes,
            eps=evaluate_extended.HALLUC_EPS,
            alpha=evaluate_extended.HALLUC_ALPHA,
            steps=evaluate_extended.HALLUC_STEPS,
            seed=5000 + idx,
            detector=detector,
        )

        items.append({
            "clean_frame": clean_frame,
            "clean_dets": clean_dets,
            "has_agent": agent is not None,
            "c_yaw": c_yaw,
            "c_pitch": c_pitch,
            "c_shoot": c_shoot,
            "pgd_frame": pgd_frame,
            "pgd_dets": pgd_dets,
            "pgd_psnr": pgd_psnr,
            "p_yaw": p_yaw,
            "p_pitch": p_pitch,
            "p_shoot": p_shoot,
            "hal_frame": hal["frame"],
            "hal_roi": hal["roi"],
            "hal_dets": hal["detections"],
            "hal_conf": hal["max_conf"],
            "hal_roi_psnr": hal["roi_psnr_db"],
        })
        print(f"[GIF]   -> Frame {idx}: Clean={len(clean_dets)}, PGD={len(pgd_dets)}, HallucConf={hal['max_conf']:.2f}")

    # Salvataggio adattivo con garanzia peso < 4.5 MB
    attempts = [
        (380, len(items)),
        (340, len(items)),
        (340, min(8, len(items))),
        (300, min(7, len(items))),
    ]
    final_w, final_h, final_bytes, final_n = 0, 0, 0, len(items)
    for pw, n_use in attempts:
        w, h, sz = _save_gif(items[:n_use], pw, OUTPUT_GIF)
        final_w, final_h, final_bytes, final_n = w, h, sz, n_use
        print(f"[GIF] Tentativo {w}x{h} ({n_use} frame) -> {sz / (1024 * 1024):.2f} MB")
        if sz <= MAX_GIF_BYTES:
            break

    print(
        f"\n[GIF] Salvata: {OUTPUT_GIF} | Frames: {final_n} | "
        f"Risoluzione: {final_w}x{final_h} | Peso: {final_bytes / (1024 * 1024):.2f} MB"
    )


if __name__ == "__main__":
    main()
