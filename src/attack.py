from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import config

Detection = Tuple[int, int, int, int, float]
Box = Tuple[int, int, int, int]


class AdversarialAntiCheat:
    """Modulo Anti-Cheat Avversario: PGD Stealth + MTD + Perceptual Masking + PSNR."""

    def __init__(self) -> None:
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self._cleanup_legacy_cache()
        self._pt_model: Optional[torch.nn.Module] = None

        self.mtd_pool: Optional[np.ndarray] = None
        if config.MTD_POOL_PATH.exists():
            arr = np.load(config.MTD_POOL_PATH).astype(np.float32)
            if arr.ndim == 4 and arr.shape[0] == config.MTD_POOL_SIZE and arr.shape[-1] == 3:
                self.mtd_pool = arr
            else:
                config.MTD_POOL_PATH.unlink(missing_ok=True)

        self._cached_pool_key: Optional[Tuple[int, int, float]] = None
        self._cached_pos_pool: Optional[List[np.ndarray]] = None
        self._cached_neg_pool: Optional[List[np.ndarray]] = None

    @staticmethod
    def _cleanup_legacy_cache() -> None:
        for legacy_name in ("uap_noise.npy", "honeypot_patch.npy", "honeypot_stealth.npy"):
            legacy_path = config.MODELS_DIR / legacy_name
            if legacy_path.exists():
                legacy_path.unlink(missing_ok=True)

    def _load_pt_model(self) -> torch.nn.Module:
        if self._pt_model is None:
            pt_path = config.MODELS_DIR / config.YOLO_WEIGHTS_NAME
            yolo = YOLO(str(pt_path))
            model = yolo.model.to("cpu").eval()
            for p in model.parameters():
                p.requires_grad_(False)
            self._pt_model = model
        return self._pt_model

    @staticmethod
    def _extract_preds(raw_output) -> torch.Tensor:
        if isinstance(raw_output, (tuple, list)):
            return raw_output[0]
        return raw_output

    @staticmethod
    def _suppress_chroma(delta: torch.Tensor, chroma_keep: float = 0.35) -> torch.Tensor:
        """Attenua le componenti cromatiche del 65% mantenendo il disturbo sulla luminanza."""
        luma = delta.mean(dim=1, keepdim=True)
        return luma + chroma_keep * (delta - luma)

    @staticmethod
    def compute_psnr(clean_bgr: np.ndarray, modified_bgr: np.ndarray) -> float:
        """Calcola il PSNR (dB) tra frame pulito e modificato (>32 dB = impercettibile)."""
        diff = cv2.absdiff(clean_bgr, modified_bgr).astype(np.float32)
        mse = float(np.mean(diff * diff))
        if mse <= 1e-10:
            return 99.9
        return float(10.0 * np.log10((255.0 * 255.0) / mse))

    # --- Modalita 1: Blinding PGD Stealth + Moving Target Defense (MTD) ---

    def compute_mtd_pool(self, frame_bgr: np.ndarray, save: bool = True) -> np.ndarray:
        """Genera una tantum un pool di 4 perturbazioni PGD stealth."""
        model = self._load_pt_model()
        sz = config.PGD_IMG_SIZE
        steps = config.PGD_STEPS
        pool_n = config.MTD_POOL_SIZE
        eps_ref = config.DEFAULT_EPSILON
        step_alpha = eps_ref / 4.0

        rgb_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        fh, fw = rgb_full.shape[:2]
        pool: List[np.ndarray] = []

        print(f"[AntiCheat] Generazione pool MTD ({pool_n} pattern PGD x {steps} step @ {sz}px)...")
        for idx in range(pool_n):
            print(f"[AntiCheat]   -> Calcolo PGD {idx + 1}/{pool_n}...")
            torch.manual_seed(100 + idx)
            rng = np.random.default_rng(100 + idx)

            crop_frac = float(rng.uniform(0.92, 1.0))
            ch, cw = int(fh * crop_frac), int(fw * crop_frac)
            y0 = int(rng.integers(0, max(1, fh - ch + 1)))
            x0 = int(rng.integers(0, max(1, fw - cw + 1)))
            cropped = rgb_full[y0 : y0 + ch, x0 : x0 + cw]
            resized = cv2.resize(cropped, (sz, sz), interpolation=cv2.INTER_LINEAR)

            x_clean = torch.from_numpy(resized).float().permute(2, 0, 1).unsqueeze(0) / 255.0
            delta = torch.empty_like(x_clean).uniform_(-eps_ref * 0.25, eps_ref * 0.25)
            delta = self._suppress_chroma(delta).clamp(-eps_ref, eps_ref)

            for _ in range(steps):
                delta = delta.detach().requires_grad_(True)
                x_adv = (x_clean + delta).clamp(0.0, 1.0)
                preds = self._extract_preds(model(x_adv))
                person_scores = preds[:, 4 + config.TARGET_CLASS_ID, :]
                top_k = min(64, person_scores.shape[1])
                loss = person_scores.topk(k=top_k, dim=1).values.mean()

                model.zero_grad(set_to_none=True)
                loss.backward()

                with torch.no_grad():
                    grad_sign = delta.grad.sign()
                    delta = delta - step_alpha * grad_sign
                    delta = self._suppress_chroma(delta, chroma_keep=0.35)
                    delta = delta.clamp(-eps_ref, eps_ref)

            norm_rgb = (delta.detach().squeeze(0).permute(1, 2, 0).numpy() / eps_ref).clip(-1.0, 1.0)
            norm_bgr = np.ascontiguousarray(norm_rgb[:, :, ::-1].astype(np.float32))
            pool.append(norm_bgr)

        self.mtd_pool = np.stack(pool, axis=0)
        self._cached_pool_key = None
        if save:
            np.save(config.MTD_POOL_PATH, self.mtd_pool)
            print(f"[AntiCheat] Pool MTD salvato in: {config.MTD_POOL_PATH}")
        return self.mtd_pool

    @staticmethod
    def _compute_perceptual_mask_u8(frame_bgr: np.ndarray) -> np.ndarray:
        """Maschera percettiva veloce (Texture Sobel + Luminanza >45) in uint8 [0..255]."""
        h, w = frame_bgr.shape[:2]
        sw, sh = max(1, w // 2), max(1, h // 2)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_LINEAR)

        gx = cv2.Sobel(small, cv2.CV_16S, 1, 0, ksize=3)
        gy = cv2.Sobel(small, cv2.CV_16S, 0, 1, ksize=3)
        mag = cv2.add(cv2.convertScaleAbs(gx), cv2.convertScaleAbs(gy))
        tex = cv2.GaussianBlur(mag, (9, 9), 0).astype(np.float32)
        tex_mask = np.clip((tex - 10.0) / 50.0, 0.0, 1.0)

        lum_mask = np.clip((small.astype(np.float32) - 10.0) / 35.0, 0.0, 1.0)

        mask_u8 = np.rint(tex_mask * lum_mask * 255.0).astype(np.uint8)
        mask_full = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.merge((mask_full, mask_full, mask_full))

    def apply_blinding(self, frame_bgr: np.ndarray, epsilon: float) -> np.ndarray:
        """Applica MTD live mascherato percettivamente su texture/bordi e zone illuminate."""
        if self.mtd_pool is None:
            self.compute_mtd_pool(frame_bgr, save=True)

        h, w = frame_bgr.shape[:2]
        eps_key = round(float(epsilon), 4)
        key = (h, w, eps_key)
        if self._cached_pool_key != key or self._cached_pos_pool is None:
            pos_list: List[np.ndarray] = []
            neg_list: List[np.ndarray] = []
            scale = eps_key * 255.0
            for pattern in self.mtd_pool:
                resized = cv2.resize(pattern, (w, h), interpolation=cv2.INTER_LINEAR)
                delta = np.rint(resized * scale)
                pos_list.append(np.clip(delta, 0, 255).astype(np.uint8))
                neg_list.append(np.clip(-delta, 0, 255).astype(np.uint8))
            self._cached_pos_pool = pos_list
            self._cached_neg_pool = neg_list
            self._cached_pool_key = key

        idx = int(np.random.randint(0, len(self._cached_pos_pool)))
        sy = int(np.random.randint(-8, 9))
        sx = int(np.random.randint(-8, 9))
        pos = np.roll(self._cached_pos_pool[idx], (sy, sx), axis=(0, 1))
        neg = np.roll(self._cached_neg_pool[idx], (sy, sx), axis=(0, 1))

        mask3 = self._compute_perceptual_mask_u8(frame_bgr)
        pos_masked = cv2.multiply(pos, mask3, scale=1.0 / 255.0)
        neg_masked = cv2.multiply(neg, mask3, scale=1.0 / 255.0)
        return cv2.subtract(cv2.add(frame_bgr, pos_masked), neg_masked)


def _boxes_overlap(a: Box, b: Box, pad: int = 12) -> bool:
    ax1, ay1, ax2, ay2 = a[0] - pad, a[1] - pad, a[2] + pad, a[3] + pad
    bx1, by1, bx2, by2 = b
    return not (ax2 <= bx1 or ax1 >= bx2 or ay2 <= by1 or ay1 >= by2)


def generate_hallucination_honeypot(
    frame: np.ndarray,
    model: torch.nn.Module,
    existing_boxes: Optional[List[Detection]] = None,
    eps: float = config.HALLUC_EPS,
    alpha: float = config.HALLUC_ALPHA,
    steps: int = config.HALLUC_STEPS,
    seed: Optional[int] = None,
    conf_threshold: float = config.CONF_THRESHOLD,
    detector: Any = None,
) -> Dict[str, Any]:
    """Targeted PGD Hallucination invisibile e randomizzato (posizione + scala uniche per frame).

    Ottimizza una micro-perturbazione L_inf <= eps solo dentro una ROI di sfondo libera
    per indurre YOLOv8 ad allucinare una persona su un muro vuoto.
    """
    h, w = frame.shape[:2]
    rng = np.random.default_rng(seed)

    # Margini HUD da evitare (radar in alto a sx, killfeed in alto a dx, arma/HP in basso)
    margin_x = max(30, int(w * 0.12))
    margin_top = max(85, int(h * 0.28))
    margin_bottom = max(75, int(h * 0.20))

    rw = int(rng.integers(76, min(118, max(77, w // 5))))
    rh = int(rng.integers(104, min(156, max(105, h // 3))))

    max_x1 = max(margin_x + 1, w - margin_x - rw)
    max_y1 = max(margin_top + 1, h - margin_bottom - rh)

    occ_boxes: List[Box] = [(int(b[0]), int(b[1]), int(b[2]), int(b[3])) for b in (existing_boxes or [])]
    chosen_roi: Optional[Box] = None
    best_fallback: Box = (margin_x, margin_top, margin_x + rw, margin_top + rh)
    best_overlap_area = float("inf")

    for _ in range(60):
        x1 = int(rng.integers(margin_x, max_x1))
        y1 = int(rng.integers(margin_top, max_y1))
        cand: Box = (x1, y1, x1 + rw, y1 + rh)
        if not any(_boxes_overlap(cand, ob, pad=14) for ob in occ_boxes):
            chosen_roi = cand
            break
        ov_area = 0.0
        for ob in occ_boxes:
            ix1, iy1 = max(cand[0], ob[0]), max(cand[1], ob[1])
            ix2, iy2 = min(cand[2], ob[2]), min(cand[3], ob[3])
            if ix2 > ix1 and iy2 > iy1:
                ov_area += (ix2 - ix1) * (iy2 - iy1)
        if ov_area < best_overlap_area:
            best_overlap_area = ov_area
            best_fallback = cand

    x1, y1, x2, y2 = chosen_roi if chosen_roi is not None else best_fallback

    # Letterbox esatto 640x640 (identico a Ultralytics OpenVINO predict) per trasferimento 1-to-1
    img_sz = config.IMG_SIZE
    scale = min(img_sz / float(w), img_sz / float(h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_x = (img_sz - nw) // 2
    pad_y = (img_sz - nh) // 2

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas_rgb = np.full((img_sz, img_sz, 3), 114, dtype=np.uint8)
    canvas_rgb[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    x_clean = torch.from_numpy(canvas_rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0

    rx1 = max(pad_x, min(pad_x + nw - 16, pad_x + int(round(x1 * scale))))
    ry1 = max(pad_y, min(pad_y + nh - 16, pad_y + int(round(y1 * scale))))
    rx2 = max(rx1 + 16, min(pad_x + nw, pad_x + int(round(x2 * scale))))
    ry2 = max(ry1 + 16, min(pad_y + nh, pad_y + int(round(y2 * scale))))

    # Targeted PGD con Random Start limitato alla sola ROI
    torch_seed = int(rng.integers(0, 2**31 - 1))
    gen = torch.Generator().manual_seed(torch_seed)
    roi_clean = x_clean[:, :, ry1:ry2, rx1:rx2]
    delta_roi = (torch.rand(roi_clean.shape, generator=gen) * 2.0 - 1.0) * (eps * 0.5)

    best_score = -1.0
    best_delta = delta_roi.clone()

    for _ in range(steps):
        delta_roi = delta_roi.detach().requires_grad_(True)
        x_adv = x_clean.clone()
        x_adv[:, :, ry1:ry2, rx1:rx2] = (roi_clean + delta_roi).clamp(0.0, 1.0)

        raw = model(x_adv)
        preds = raw[0] if isinstance(raw, (tuple, list)) else raw
        cx = preds[0, 0, :]
        cy = preds[0, 1, :]
        person_scores = preds[0, 4 + config.TARGET_CLASS_ID, :]

        in_roi = (cx >= rx1) & (cx <= rx2) & (cy >= ry1) & (cy <= ry2)
        if in_roi.any():
            roi_scores = person_scores[in_roi]
            max_sc = roi_scores.max()
            topk_sc = roi_scores.topk(min(5, roi_scores.numel())).values.mean()
            loss = -max_sc - 0.30 * topk_sc
        else:
            max_sc = person_scores.max()
            loss = -max_sc

        model.zero_grad(set_to_none=True)
        loss.backward()

        score_val = float(max_sc.item())
        if score_val > best_score:
            best_score = score_val
            best_delta = delta_roi.detach().clone()

        if score_val >= 0.72:
            break

        with torch.no_grad():
            delta_roi = (delta_roi - alpha * delta_roi.grad.sign()).clamp(-eps, eps)
            delta_roi = (roi_clean + delta_roi).clamp(0.0, 1.0) - roi_clean

    delta_rgb = best_delta.squeeze(0).permute(1, 2, 0).numpy()
    delta_bgr = delta_rgb[:, :, ::-1]
    delta_roi_full = cv2.resize(delta_bgr, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR) * 255.0

    out = frame.copy()
    roi_orig = out[y1:y2, x1:x2].astype(np.float32)
    out[y1:y2, x1:x2] = np.clip(roi_orig + delta_roi_full, 0.0, 255.0).astype(np.uint8)

    psnr_db = AdversarialAntiCheat.compute_psnr(frame, out)
    roi_psnr_db = AdversarialAntiCheat.compute_psnr(frame[y1:y2, x1:x2], out[y1:y2, x1:x2])

    dets: List[Detection] = []
    hallucinated = False
    verified_conf = best_score
    if detector is not None:
        dets = detector.detect(out)
        roi_confs = []
        for dx1, dy1, dx2, dy2, cf in dets:
            dcx, dcy = (dx1 + dx2) * 0.5, (dy1 + dy2) * 0.5
            if x1 <= dcx <= x2 and y1 <= dcy <= y2:
                roi_confs.append(cf)
            else:
                ix1, iy1 = max(x1, dx1), max(y1, dy1)
                ix2, iy2 = min(x2, dx2), min(y2, dy2)
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    if inter / max(1, (x2 - x1) * (y2 - y1)) >= 0.20:
                        roi_confs.append(cf)
        if roi_confs:
            hallucinated = True
            verified_conf = float(max(roi_confs))
        else:
            hallucinated = False
            verified_conf = 0.0
    else:
        hallucinated = best_score >= conf_threshold

    return {
        "frame": out,
        "roi": (x1, y1, x2, y2),
        "psnr_db": psnr_db,
        "roi_psnr_db": roi_psnr_db,
        "hallucinated": hallucinated,
        "max_conf": verified_conf,
        "detections": dets,
    }


def check_roi_hallucination(
    detections: List[Detection], roi: Optional[Box]
) -> Tuple[bool, float]:
    """Verifica se YOLO ha rilevato almeno una 'person' nella ROI dell'Honeypot."""
    if roi is None:
        return False, 0.0
    x1, y1, x2, y2 = roi
    confs = []
    for dx1, dy1, dx2, dy2, cf in detections:
        dcx, dcy = (dx1 + dx2) * 0.5, (dy1 + dy2) * 0.5
        if x1 <= dcx <= x2 and y1 <= dcy <= y2:
            confs.append(float(cf))
        else:
            ix1, iy1 = max(x1, dx1), max(y1, dy1)
            ix2, iy2 = min(x2, dx2), min(y2, dy2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                if inter / max(1, (x2 - x1) * (y2 - y1)) >= 0.20:
                    confs.append(float(cf))
    if confs:
        return True, max(confs)
    return False, 0.0
