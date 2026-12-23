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
TARGET_FRAMES = 8
FRAME_DURATION_MS = 700
HEADER_H = 34
FOOTER_H = 28
BG_BAR_BGR = (35, 23, 15)


def _rank_candidate_indices(total_frames: int) -> List[int]:
    """Ordina i frame candidati (escludendo frame_idx == 1 per il banner YouTube)."""
    csv_path = config.DATA_DIR / "step5_extended_results.csv"
    if not csv_path.exists():
        return list(range(2, total_frames + 1))

    scored: List[Tuple[float, int]] = []
    with open(csv_path, mode="r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            idx = int(row["frame_idx"])
            if idx == 1 or idx > total_frames:
                continue
            hal_ok = int(row["halluc_success"])
            hal_conf = float(row["halluc_conf"])
            wb_c = int(row["wb_v8n_clean"])
            wb_p = int(row["wb_v8n_pgd"])
            drop = max(0, wb_c - wb_p)
            score = (10.0 * hal_ok) + (3.0 * drop) + (2.0 * hal_conf) + (0.2 * wb_c)
            scored.append((score, idx))

    scored.sort(key=lambda t: t[0], reverse=True)
    return [idx for _, idx in scored]


def _select_valid_hallucination_box(
    dets: List[Tuple[int, int, int, int, float]],
    roi: Tuple[int, int, int, int],
    frame_shape: Tuple[int, ...],
) -> Optional[Tuple[int, int, int, int, float]]:
    """Restituisce la box allucinata migliore se realistica (<= 1.35x ROI e <= 40% frame)."""
    fh, fw = frame_shape[:2]
    ox1, oy1, ox2, oy2 = roi
    roi_w = max(1, ox2 - ox1)
    roi_h = max(1, oy2 - oy1)

    # Scarta il frame se YOLO produce qualsiasi box gigante fuori scala (>40% larghezza/altezza)
    for dx1, dy1, dx2, dy2, _ in dets:
        if (dx2 - dx1) > 0.40 * fw or (dy2 - dy1) > 0.40 * fh:
            return None

    best_box: Optional[Tuple[int, int, int, int, float]] = None
    best_conf = -1.0
    for det in dets:
        dx1, dy1, dx2, dy2, cf = det
        bw = dx2 - dx1
        bh = dy2 - dy1
        dcx = (dx1 + dx2) * 0.5
        dcy = (dy1 + dy2) * 0.5
        if not (ox1 <= dcx <= ox2 and oy1 <= dcy <= oy2):
            continue
        if bw <= 1.35 * roi_w and bh <= 1.35 * roi_h and bw <= 0.40 * fw and bh <= 0.40 * fh:
            if cf > best_conf:
                best_conf = cf
                best_box = det
    return best_box


def _scale_box(box: Tuple[int, int, int, int], sx: float, sy: float) -> Tuple[int, int, int, int]:
    return (int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy))


def _draw_clamped_fake_label(
    img: np.ndarray, bx1: int, by1: int, bx2: int, by2: int
) -> None:
    """Disegna l'etichetta compatta FAKE TARGET con sfondo rosso scuro senza mai uscire/sovrapporsi al killfeed."""
    ph, pw = img.shape[:2]
    label = "FAKE TARGET"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.36
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)
    pad_x, pad_y = 4, 3
    pill_w = tw + pad_x * 2
    pill_h = th + baseline + pad_y * 2

    # Evita la zona killfeed in alto a destra (oltre ~66% larghezza nella meta superiore)
    max_x = int(pw * 0.66) - pill_w if by1 < int(ph * 0.58) else (pw - pill_w - 2)
    max_x = max(2, min(pw - pill_w - 2, max_x))

    if bx1 > max_x:
        lx1 = max(2, min(max_x, bx1 - pill_w - 3))
    else:
        lx1 = max(2, min(max_x, bx1))

    # Posiziona sopra la box se c'e spazio, altrimenti sotto
    if by1 - pill_h - 2 >= 2:
        ly1 = by1 - pill_h - 2
    else:
        ly1 = min(ph - pill_h - 2, by2 + 2)
    ly1 = max(2, ly1)

    cv2.rectangle(img, (lx1, ly1), (lx1 + pill_w, ly1 + pill_h), (0, 0, 175), -1)
    cv2.putText(
        img,
        label,
        (lx1 + pad_x, ly1 + pad_y + th),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def _render_composite_frame(
    item: Dict[str, object], panel_w: int, panel_h: int
) -> np.ndarray:
    orig_h, orig_w = item["clean_frame"].shape[:2]
    sx = panel_w / float(orig_w)
    sy = panel_h / float(orig_h)

    # Pannello 1: CLEAN (solo bounding box verdi pulite, nessuna freccia di mira)
    p1 = cv2.resize(item["clean_frame"], (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    for x1, y1, x2, y2, _ in item["clean_dets"]:
        bx1, by1, bx2, by2 = _scale_box((x1, y1, x2, y2), sx, sy)
        cv2.rectangle(p1, (bx1, by1), (bx2, by2), (0, 230, 90), 2)

    # Pannello 2: PGD EVASION (solo bounding box sopravvissute, nessuna freccia)
    p2 = cv2.resize(item["pgd_frame"], (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    for x1, y1, x2, y2, _ in item["pgd_dets"]:
        bx1, by1, bx2, by2 = _scale_box((x1, y1, x2, y2), sx, sy)
        cv2.rectangle(p2, (bx1, by1), (bx2, by2), (0, 230, 90), 2)

    # Pannello 3: INVISIBLE HONEYPOT (bordo ROI arancione sottile 1px + box rossa filtrata + FAKE TARGET)
    p3 = cv2.resize(item["hal_frame"], (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    rx1, ry1, rx2, ry2 = _scale_box(item["hal_roi"], sx, sy)
    cv2.rectangle(p3, (rx1, ry1), (rx2, ry2), (0, 165, 255), 1)

    fx1, fy1, fx2, fy2, _ = item["fake_box"]
    for x1, y1, x2, y2, _ in item["hal_dets"]:
        if (x1, y1, x2, y2) == (fx1, fy1, fx2, fy2):
            continue
        bx1, by1, bx2, by2 = _scale_box((x1, y1, x2, y2), sx, sy)
        cv2.rectangle(p3, (bx1, by1), (bx2, by2), (0, 230, 90), 1)

    fbx1, fby1, fbx2, fby2 = _scale_box((fx1, fy1, fx2, fy2), sx, sy)
    cv2.rectangle(p3, (fbx1, fby1), (fbx2, fby2), (0, 0, 255), 2)
    _draw_clamped_fake_label(p3, fbx1, fby1, fbx2, fby2)

    total_w = panel_w * 3
    total_h = HEADER_H + panel_h + FOOTER_H
    canvas = np.full((total_h, total_w, 3), BG_BAR_BGR, dtype=np.uint8)

    canvas[HEADER_H : HEADER_H + panel_h, 0:panel_w] = p1
    canvas[HEADER_H : HEADER_H + panel_h, panel_w : panel_w * 2] = p2
    canvas[HEADER_H : HEADER_H + panel_h, panel_w * 2 : total_w] = p3

    cv2.line(canvas, (panel_w, 0), (panel_w, total_h), (80, 90, 105), 2)
    cv2.line(canvas, (panel_w * 2, 0), (panel_w * 2, total_h), (80, 90, 105), 2)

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
        print("[GIF] Modello ONNX non trovato: procedo senza stato FIRE/HOLD.")

    candidates = _rank_candidate_indices(len(frames))
    print(f"[GIF] Scansione candidati (frame 1 escluso): {candidates}")

    items: List[Dict[str, object]] = []
    for idx in candidates:
        if len(items) >= TARGET_FRAMES:
            break

        clean_frame = frames[idx - 1]
        clean_dets = detector.detect(clean_frame)
        if not clean_dets:
            continue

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
        fake_box = _select_valid_hallucination_box(hal["detections"], hal["roi"], clean_frame.shape)
        if fake_box is None:
            print(f"[GIF]   -> Frame {idx} scartato (nessuna allucinazione valida/proporzionata).")
            continue

        # PGD Evasion (eps=0.025)
        pgd_frame = benchmark.apply_per_frame_pgd(
            clean_frame,
            pt_model_n,
            eps=evaluate_extended.PGD_EVASION_EPS,
            steps=benchmark.PGD_STEPS,
            img_size=benchmark.PGD_IMG_SIZE,
        )
        pgd_dets = detector.detect(pgd_frame)
        if len(pgd_dets) >= len(clean_dets):
            print(f"[GIF]   -> Frame {idx} scartato (PGD non ha ridotto i target: {len(clean_dets)}->{len(pgd_dets)}).")
            continue

        pgd_psnr = AdversarialAntiCheat.compute_psnr(clean_frame, pgd_frame)

        c_shoot = False
        if agent is not None:
            agent.reset()
            _, _, c_prob = agent.predict(clean_dets, clean_frame.shape)
            c_shoot = c_prob >= 0.50

        bw = fake_box[2] - fake_box[0]
        bh = fake_box[3] - fake_box[1]
        roi_w = hal["roi"][2] - hal["roi"][0]
        roi_h = hal["roi"][3] - hal["roi"][1]

        items.append({
            "frame_idx": idx,
            "clean_frame": clean_frame,
            "clean_dets": clean_dets,
            "has_agent": agent is not None,
            "c_shoot": c_shoot,
            "pgd_frame": pgd_frame,
            "pgd_dets": pgd_dets,
            "pgd_psnr": pgd_psnr,
            "hal_frame": hal["frame"],
            "hal_roi": hal["roi"],
            "hal_dets": hal["detections"],
            "fake_box": fake_box,
            "hal_conf": float(fake_box[4]),
            "hal_roi_psnr": hal["roi_psnr_db"],
        })
        print(
            f"[GIF]   + Frame {idx:02d} INCLUSO | Clean={len(clean_dets)} -> PGD={len(pgd_dets)} | "
            f"FakeBox=({bw}x{bh} px, ROI={roi_w}x{roi_h}) | Conf={fake_box[4]:.2f}"
        )

    # Ordina cronologicamente i frame selezionati per fluidita visiva
    items.sort(key=lambda d: int(d["frame_idx"]))

    if len(items) < 6:
        print(f"[GIF] Attenzione: trovati solo {len(items)} frame validi.")
        if not items:
            return

    attempts = [
        (380, len(items)),
        (340, len(items)),
        (340, min(7, len(items))),
        (300, min(7, len(items))),
    ]
    final_w, final_h, final_bytes, final_n = 0, 0, 0, len(items)
    for pw, n_use in attempts:
        w, h, sz = _save_gif(items[:n_use], pw, OUTPUT_GIF)
        final_w, final_h, final_bytes, final_n = w, h, sz, n_use
        if sz <= MAX_GIF_BYTES:
            break

    print("\n================ DEMO GIF SUMMARY ================")
    for it in items[:final_n]:
        fb = it["fake_box"]
        print(
            f"  Frame {it['frame_idx']:02d}: fake_box=({fb[2]-fb[0]}x{fb[3]-fb[1]} px) | "
            f"Clean={len(it['clean_dets'])} -> PGD={len(it['pgd_dets'])} | Conf={it['hal_conf']:.2f}"
        )
    print(
        f"File: {OUTPUT_GIF} | Frames: {final_n} | "
        f"Risoluzione: {final_w}x{final_h} | Peso: {final_bytes / (1024 * 1024):.2f} MB"
    )
    print("==================================================\n")


if __name__ == "__main__":
    main()
