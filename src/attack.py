from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO

import config

Detection = Tuple[int, int, int, int, float]
Box = Tuple[int, int, int, int]


class AdversarialAntiCheat:
    """Modulo Anti-Cheat Avversario: PGD Stealth + MTD + Honeypot Stealth."""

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

        self.honeypot_patch: Optional[np.ndarray] = None
        if config.HONEYPOT_STEALTH_PATH.exists():
            arr = np.load(config.HONEYPOT_STEALTH_PATH).astype(np.uint8)
            if arr.ndim == 3 and arr.shape[:2] == (config.HONEYPOT_SIZE, config.HONEYPOT_SIZE):
                self.honeypot_patch = arr
            else:
                config.HONEYPOT_STEALTH_PATH.unlink(missing_ok=True)

    @staticmethod
    def _cleanup_legacy_cache() -> None:
        for legacy_name in ("uap_noise.npy", "honeypot_patch.npy"):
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
        """Genera una tantum un pool di 4 perturbazioni PGD stealth (L_inf <= 0.02)."""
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

            # Leggera variazione di crop per diversificare i pattern nel pool MTD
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

            # Normalizza in [-1, 1] per riscalare live con qualsiasi epsilon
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

        # 1. Texture/Edge Mask: Sobel L1 + blur, azzera muri piatti
        gx = cv2.Sobel(small, cv2.CV_16S, 1, 0, ksize=3)
        gy = cv2.Sobel(small, cv2.CV_16S, 0, 1, ksize=3)
        mag = cv2.add(cv2.convertScaleAbs(gx), cv2.convertScaleAbs(gy))
        tex = cv2.GaussianBlur(mag, (9, 9), 0).astype(np.float32)
        tex_mask = np.clip((tex - 10.0) / 50.0, 0.0, 1.0)

        # 2. Luminance Mask: attenua linearmente a 0 sotto 45/255 (zone in ombra pulite)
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

    # --- Modalita 2: Adversarial Honeypot Stealth (Alpha-blended + TV Loss + EOT) ---

    @staticmethod
    def get_honeypot_box(frame_shape: Tuple[int, ...]) -> Box:
        h, w = frame_shape[:2]
        size = min(config.HONEYPOT_SIZE, w // 3, h // 3)
        x2 = w - 20
        x1 = max(0, x2 - size)
        y1 = 80
        y2 = min(h, y1 + size)
        return (x1, y1, x2, y2)

    def _generate_honeypot_patch(self, steps: int = 45, lr: float = 0.08) -> np.ndarray:
        """Ottimizza una patch Honeypot fusa con alpha=0.30 + Total Variation Loss."""
        print(
            f"[AntiCheat] Ottimizzazione una tantum Honeypot Stealth "
            f"({steps} step, alpha={config.HONEYPOT_ALPHA:.2f}, TV-loss)..."
        )
        model = self._load_pt_model()
        size = config.HONEYPOT_SIZE
        img_sz = config.IMG_SIZE
        alpha_opt = config.HONEYPOT_ALPHA

        torch.manual_seed(42)
        patch = torch.full((1, 3, size, size), 0.45, dtype=torch.float32, requires_grad=True)
        optimizer = torch.optim.Adam([patch], lr=lr)

        best_score = -1.0
        best_patch = patch.detach().clone()

        for step in range(steps):
            optimizer.zero_grad()
            scale = 0.8 if step % 3 != 0 else float(np.random.uniform(0.74, 0.88))
            eff = max(32, int(round(size * scale)))
            px1 = img_sz - eff - int(round(20 * scale))
            py1 = 80 + int(round(80 * scale))

            bg_val = float(np.random.uniform(0.15, 0.40))
            bg = torch.full((1, 3, img_sz, img_sz), bg_val, dtype=torch.float32)
            bg += 0.04 * torch.randn_like(bg)
            canvas = bg.clamp(0.0, 1.0)

            clamped = patch.clamp(0.0, 1.0)
            scaled_patch = F.interpolate(clamped, size=(eff, eff), mode="bilinear", align_corners=False)

            roi_bg = canvas[:, :, py1 : py1 + eff, px1 : px1 + eff]
            composite = (1.0 - alpha_opt) * roi_bg + alpha_opt * scaled_patch
            canvas[:, :, py1 : py1 + eff, px1 : px1 + eff] = composite

            preds = self._extract_preds(model(canvas))
            cx = preds[0, 0, :]
            cy = preds[0, 1, :]
            person_scores = preds[0, 4 + config.TARGET_CLASS_ID, :]

            in_trap = (cx >= px1) & (cx <= px1 + eff) & (cy >= py1) & (cy <= py1 + eff)
            if in_trap.any():
                trap_scores = person_scores[in_trap]
                max_score = trap_scores.max()
                det_loss = -max_score - 0.25 * trap_scores.topk(min(5, trap_scores.numel())).values.mean()
            else:
                max_score = person_scores.max()
                det_loss = -max_score

            # Total Variation Loss per eliminare rumore psichedelico ad alta frequenza
            tv_loss = (
                (clamped[:, :, :, 1:] - clamped[:, :, :, :-1]).abs().mean()
                + (clamped[:, :, 1:, :] - clamped[:, :, :-1, :]).abs().mean()
            )
            loss = det_loss + 0.12 * tv_loss

            loss.backward()
            optimizer.step()
            with torch.no_grad():
                patch.clamp_(0.0, 1.0)
                score_val = float(max_score.item())
                if score_val > best_score:
                    best_score = score_val
                    best_patch = patch.detach().clone()

            if (step + 1) % 15 == 0:
                print(f"[AntiCheat]   -> Honeypot step {step + 1}/{steps} (score={score_val:.2f})")

        patch_rgb = (best_patch.squeeze(0).permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
        patch_bgr = np.ascontiguousarray(patch_rgb[:, :, ::-1])
        self.honeypot_patch = patch_bgr
        np.save(config.HONEYPOT_STEALTH_PATH, patch_bgr)
        print(
            f"[AntiCheat] Patch Honeypot Stealth salvata in: {config.HONEYPOT_STEALTH_PATH} "
            f"(peak score={best_score:.2f})"
        )
        return patch_bgr

    def apply_honeypot(
        self, frame_bgr: np.ndarray, alpha: float = config.HONEYPOT_ALPHA
    ) -> Tuple[np.ndarray, Box]:
        """Fonde la micro-patch stealth nella zona trappola con trasparenza alpha."""
        if self.honeypot_patch is None:
            self._generate_honeypot_patch()

        x1, y1, x2, y2 = self.get_honeypot_box(frame_bgr.shape)
        out = frame_bgr.copy()
        patch = self.honeypot_patch
        target_w, target_h = x2 - x1, y2 - y1
        if patch.shape[1] != target_w or patch.shape[0] != target_h:
            patch = cv2.resize(patch, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        roi = out[y1:y2, x1:x2]
        out[y1:y2, x1:x2] = cv2.addWeighted(roi, 1.0 - alpha, patch, alpha, 0)
        return out, (x1, y1, x2, y2)

    @staticmethod
    def check_honeypot_triggered(detections: List[Detection], trap_box: Optional[Box]) -> bool:
        """Restituisce True se YOLO rileva almeno una 'person' dentro la zona trappola."""
        if trap_box is None:
            return False
        tx1, ty1, tx2, ty2 = trap_box
        for dx1, dy1, dx2, dy2, _ in detections:
            cx = (dx1 + dx2) * 0.5
            cy = (dy1 + dy2) * 0.5
            if tx1 <= cx <= tx2 and ty1 <= cy <= ty2:
                return True
            ix1 = max(tx1, dx1)
            iy1 = max(ty1, dy1)
            ix2 = min(tx2, dx2)
            iy2 = min(ty2, dy2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                trap_area = max(1, (tx2 - tx1) * (ty2 - ty1))
                if inter / trap_area >= 0.25:
                    return True
        return False
