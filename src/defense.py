import cv2
import numpy as np


class InputDefense:
    """Contromisure Feature Squeezing (OpenCV/NumPy, <2 ms/frame) contro perturbazioni L_inf."""

    @staticmethod
    def jpeg_compression(frame_bgr: np.ndarray, quality: int = 65) -> np.ndarray:
        """Ricodifica JPEG in memoria per distruggere il rumore PGD ad alta frequenza."""
        ok, enc = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            return frame_bgr
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        return dec if dec is not None else frame_bgr

    @staticmethod
    def bit_depth_reduction(frame_bgr: np.ndarray, bits: int = 5) -> np.ndarray:
        """Quantizzazione dei livelli di colore per rimuovere micro-perturbazioni avversarie."""
        bits = max(1, min(8, int(bits)))
        shift = 8 - bits
        if shift == 0:
            return frame_bgr
        return ((frame_bgr >> shift) << shift).astype(np.uint8)

    @staticmethod
    def median_smoothing(frame_bgr: np.ndarray, ksize: int = 3) -> np.ndarray:
        """Filtro mediano leggero per attenuare pattern avversari locali."""
        ksize = int(ksize)
        if ksize % 2 == 0:
            ksize += 1
        return cv2.medianBlur(frame_bgr, max(3, ksize))

    @classmethod
    def apply_defense(
        cls,
        frame_bgr: np.ndarray,
        mode: str = "jpeg+median",
        jpeg_quality: int = 65,
        bits: int = 5,
        median_ksize: int = 3,
    ) -> np.ndarray:
        """Applica la pipeline Feature Squeezing selezionata."""
        if mode == "jpeg":
            return cls.jpeg_compression(frame_bgr, quality=jpeg_quality)
        if mode == "median":
            return cls.median_smoothing(frame_bgr, ksize=median_ksize)
        if mode == "bit_depth":
            return cls.bit_depth_reduction(frame_bgr, bits=bits)
        if mode == "jpeg+median":
            out = cls.jpeg_compression(frame_bgr, quality=jpeg_quality)
            return cls.median_smoothing(out, ksize=median_ksize)
        if mode == "all":
            out = cls.jpeg_compression(frame_bgr, quality=jpeg_quality)
            out = cls.bit_depth_reduction(out, bits=bits)
            return cls.median_smoothing(out, ksize=median_ksize)
        raise ValueError(f"Modalita difesa non supportata: {mode}")
