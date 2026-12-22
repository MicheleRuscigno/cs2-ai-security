import time

import cv2

import config
from src.attack import AdversarialAntiCheat
from src.capture import ScreenCapture
from src.metrics import MetricsLogger
from src.vision import VisionDetector


def _mode_label(attack_on: bool, honeypot_on: bool) -> str:
    if attack_on and honeypot_on:
        return "ATTACK+HONEYPOT"
    if attack_on:
        return "ATTACK"
    if honeypot_on:
        return "HONEYPOT"
    return "CLEAN"


def main() -> None:
    detector = VisionDetector()
    anti_cheat = AdversarialAntiCheat()
    logger = MetricsLogger()

    attack_on = False
    honeypot_on = False
    epsilon = config.DEFAULT_EPSILON
    hp_alpha = config.HONEYPOT_ALPHA
    prev_time = time.perf_counter()
    fps = 0.0

    with ScreenCapture() as capture:
        print(
            "[Main] Controlli: [a] Attack PGD+MTD | [h] Honeypot | [u/i o -/+] Epsilon | "
            "[j/k] Alpha Honeypot | [r] REC CSV | [m] Monitor | [q] Esci"
        )
        while True:
            clean_frame, source_label = capture.grab()
            frame = clean_frame
            trap_box = None

            if attack_on:
                frame = anti_cheat.apply_blinding(frame, epsilon)
            if honeypot_on:
                frame, trap_box = anti_cheat.apply_honeypot(frame, alpha=hp_alpha)

            psnr_db = anti_cheat.compute_psnr(clean_frame, frame) if (attack_on or honeypot_on) else 99.9
            detections = detector.detect(frame)
            honeypot_triggered = (
                anti_cheat.check_honeypot_triggered(detections, trap_box) if honeypot_on else False
            )

            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                inst_fps = 1.0 / dt
                fps = inst_fps if fps == 0.0 else (0.85 * fps + 0.15 * inst_fps)

            mode = _mode_label(attack_on, honeypot_on)
            logger.log(mode, epsilon, detections, honeypot_triggered, fps, psnr_db)

            annotated = detector.draw(frame, detections, fps, source_label)

            # HUD Anti-Cheat (seconda barra sotto quella base)
            rec_txt = "ON" if logger.is_recording else "OFF"
            psnr_txt = f"{psnr_db:.1f} dB" if (attack_on or honeypot_on) else "INF"
            hud2 = f"Mode: {mode} | Eps: {epsilon:.3f} | A: {hp_alpha:.2f} | PSNR: {psnr_txt} | REC: {rec_txt}"
            cv2.rectangle(annotated, (8, 42), (760, 70), (0, 0, 0), -1)
            hud2_color = (0, 165, 255) if attack_on or honeypot_on else (200, 200, 200)
            cv2.putText(
                annotated,
                hud2,
                (14, 62),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                hud2_color,
                2,
                cv2.LINE_AA,
            )

            if trap_box is not None:
                tx1, ty1, tx2, ty2 = trap_box
                box_col = (0, 0, 255) if honeypot_triggered else (255, 200, 0)
                cv2.rectangle(annotated, (tx1, ty1), (tx2, ty2), box_col, 1)
                if honeypot_triggered:
                    cv2.rectangle(annotated, (8, 74), (360, 106), (0, 0, 200), -1)
                    cv2.putText(
                        annotated,
                        "CHEAT DETECTED (HONEYPOT)!",
                        (14, 96),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

            cv2.imshow(config.DISPLAY_WINDOW_NAME, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("a"):
                attack_on = not attack_on
            elif key == ord("h"):
                honeypot_on = not honeypot_on
            elif key in (ord("+"), ord("="), ord("i")):
                epsilon = min(config.EPSILON_MAX, round(epsilon + config.EPSILON_STEP, 4))
            elif key in (ord("-"), ord("_"), ord("u")):
                epsilon = max(config.EPSILON_MIN, round(epsilon - config.EPSILON_STEP, 4))
            elif key == ord("k"):
                hp_alpha = min(config.HONEYPOT_ALPHA_MAX, round(hp_alpha + config.HONEYPOT_ALPHA_STEP, 2))
            elif key == ord("j"):
                hp_alpha = max(config.HONEYPOT_ALPHA_MIN, round(hp_alpha - config.HONEYPOT_ALPHA_STEP, 2))
            elif key == ord("r"):
                logger.toggle()
            elif key == ord("m"):
                capture.next_monitor()
            elif key == ord(config.QUIT_KEY):
                break
            if cv2.getWindowProperty(config.DISPLAY_WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

    logger.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
