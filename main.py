import time

import cv2

import config
from src.attack import AdversarialAntiCheat, generate_hallucination_honeypot
from src.capture import ScreenCapture
from src.metrics import MetricsLogger
from src.vision import VisionDetector


def main() -> None:
    detector = VisionDetector()
    anti_cheat = AdversarialAntiCheat()
    logger = MetricsLogger()

    attack_on = False
    epsilon = config.DEFAULT_EPSILON
    prev_time = time.perf_counter()
    fps = 0.0

    with ScreenCapture() as capture:
        print(
            "[Main] Controlli: [a] Attack MTD | [h] Snapshot Honeypot PGD (on-demand, ~1-2s CPU) | "
            "[u/i o -/+] Epsilon | [r] REC CSV | [m] Monitor | [q] Esci"
        )
        while True:
            clean_frame, source_label = capture.grab()
            frame = clean_frame

            if attack_on:
                frame = anti_cheat.apply_blinding(frame, epsilon)

            psnr_db = anti_cheat.compute_psnr(clean_frame, frame) if attack_on else 99.9
            detections = detector.detect(frame)

            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                inst_fps = 1.0 / dt
                fps = inst_fps if fps == 0.0 else (0.85 * fps + 0.15 * inst_fps)

            mode = "ATTACK" if attack_on else "CLEAN"
            logger.log(mode, epsilon, detections, False, fps, psnr_db)

            annotated = detector.draw(frame, detections, fps, source_label)

            rec_txt = "ON" if logger.is_recording else "OFF"
            psnr_txt = f"{psnr_db:.1f} dB" if attack_on else "INF"
            hud2 = f"Mode: {mode} | Eps: {epsilon:.3f} | PSNR: {psnr_txt} | REC: {rec_txt} | [h] Honeypot"
            cv2.rectangle(annotated, (8, 42), (760, 70), (0, 0, 0), -1)
            hud2_color = (0, 165, 255) if attack_on else (200, 200, 200)
            cv2.putText(
                annotated,
                hud2,
                (14, 62),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                hud2_color,
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(config.DISPLAY_WINDOW_NAME, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("a"):
                attack_on = not attack_on
            elif key == ord("h"):
                print("[Main] Calcolo snapshot Targeted PGD Hallucination Honeypot su CPU (~1-2s)...")
                pt_model = anti_cheat._load_pt_model()
                res = generate_hallucination_honeypot(
                    clean_frame,
                    pt_model,
                    existing_boxes=detections,
                    eps=config.HALLUC_EPS,
                    alpha=config.HALLUC_ALPHA,
                    steps=config.HALLUC_STEPS,
                    detector=detector,
                )
                snap = detector.draw(res["frame"].copy(), res["detections"], fps, "Honeypot Snapshot")
                x1, y1, x2, y2 = res["roi"]
                box_col = (0, 0, 255) if res["hallucinated"] else (0, 180, 255)
                cv2.rectangle(snap, (x1, y1), (x2, y2), box_col, 2)
                status = (
                    f"HALLUCINATED (conf={res['max_conf']:.2f})"
                    if res["hallucinated"]
                    else "NO HALLUCINATION"
                )
                banner = f"{status} | Full PSNR: {res['psnr_db']:.1f} dB | ROI PSNR: {res['roi_psnr_db']:.1f} dB"
                cv2.rectangle(snap, (8, 42), (760, 72), (0, 0, 180), -1)
                cv2.putText(snap, banner, (14, 63), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
                print(f"[Main] Honeypot Snapshot -> {banner}. Premi un tasto per tornare al live.")
                cv2.imshow(config.DISPLAY_WINDOW_NAME, snap)
                cv2.waitKey(0)
            elif key in (ord("+"), ord("="), ord("i")):
                epsilon = min(config.EPSILON_MAX, round(epsilon + config.EPSILON_STEP, 4))
            elif key in (ord("-"), ord("_"), ord("u")):
                epsilon = max(config.EPSILON_MIN, round(epsilon - config.EPSILON_STEP, 4))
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
