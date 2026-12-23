**Language:** English | [Italiano](README.it.md)

# CS2 AI & Adversarial Anti-Cheat Portfolio

Modular end-to-end **Computer Vision**, **Adversarial Machine Learning**, and **Pro-Player Imitation Learning** research suite designed to evaluate offensive and defensive countermeasures against pixel-only, vision-based aimbots in Counter-Strike 2. All experiments operate strictly via screen capture on offline videos and local bot sessions, with zero game-memory access.

![CS2 Adversarial Anti-Cheat Showcase](data/demo_showcase.gif)
*Split-screen comparison on CS2 Aim Botz: Clean Vision Cheat (left) vs. Per-Frame PGD Blinding (center) vs. Invisible Randomized Hallucination Honeypot (right).*

## Executive Summary

- **Problem:** Modern external cheats increasingly bypass memory-level anti-cheats by relying solely on Computer Vision to observe the video feed, locate visible players, and automate aim or trigger decisions.
- **Approach:** Rather than scanning system memory, this project evaluates an **AI-vs-AI video-layer defense** combining imperceptible adversarial perturbations (**PGD**, *Projected Gradient Descent*) to blind neural detectors with behavioral visual traps (**Adversarial Honeypots**) that humans ignore but vision bots instinctively target.
- **Experimentation:** To validate both sides realistically, a full simulated vision cheat was constructed — pairing a local `YOLOv8n` detector with a Behavioral Cloning aim/trigger agent trained on competitive HLTV pro-player replays — and tested in an adversarial arms race against **Feature Squeezing** input filters, non-AI colorbots, and an unseen Black-Box detector (`YOLOv8s`).
- **Key Findings:** Per-frame PGD suppresses up to **67.3%** of detections and **85.7%** of agent firing decisions while remaining visually imperceptible (`38.3 dB` **PSNR**, *Peak Signal-to-Noise Ratio*, above the `32 dB` human threshold). Even when an adaptive cheat filters inputs or uses non-AI color heuristics, combining visual disruption with randomized invisible hallucinations (**84.2%** success rate, `51.71 dB` full-frame PSNR) demonstrates why layered **Defense-in-Depth** outperforms any single countermeasure.

> **Benchmark Consistency Note:** The four evaluations below were conducted across distinct capture sessions (`25`, `20`, `20`, and `19` active frames on `CS2 Aim Botz`). Consequently, baseline `CLEAN` averages (such as Shoot Rate `35.0%` vs. `50.0%` or mean targets `1.80` vs. `3.84`) vary naturally between experiments, while every comparison *within* each section is strictly **paired** on the exact same frames.

---

## 1. PGD Blinding & Baseline Honeypot (v1)

The first benchmark evaluates two video-layer countermeasures on **25 active frames** of **CS2 Aim Botz** using `YOLOv8n` (`L_inf = 0.025`): a fast cached **MTD** (*Moving Target Defense*) perturbation pool with perceptual masking versus adaptive **Per-Frame PGD**, alongside a **static visual Honeypot baseline (v1)** optimized via **EOT+TV** (*Expectation Over Transformation + Total Variation* loss) and alpha-blended into the corner of the frame.

![Scientific Benchmark](data/scientific_report_v2.png)

| Mode | Effectiveness | Visual Quality (PSNR) | Notes |
| :--- | :---: | :---: | :--- |
| **Cached MTD (`eps=0.025`)** | `-9.6%` targets detected | **42.5 dB** | Fast on CPU (~4 ms/frame), limited against sharp static targets |
| **True Per-Frame PGD (`eps=0.025`)** | **`-67.3%` targets detected** | **38.3 dB** | Well above the `32 dB` human imperceptibility threshold |
| **Baseline Honeypot v1 (`alpha=0.30`)** | `12.0%` trigger rate | Stealth | Static EOT+TV patch; sensitive to dark HUD killfeed background |
| **Baseline Honeypot v1 (`alpha=0.50`)** | **`92.0%` trigger rate** | Balanced | Induces `person` false positives to expose vision-based cheats |

- **Experimental Context (`aim_botz`):** This map acts as a *worst-case stress test* for blinding because bots stand still against clean, high-contrast backgrounds (ideal conditions for YOLO).
- **Evolution from v1 to v2:** The static alpha-blended patch (`v1`) proved the behavioral trap concept, while also revealing sensitivity to HUD overlays (`12.0%` at `alpha=0.30` due to the top-right killfeed) and retraining risk if left static — limitations directly resolved by the **invisible randomized Honeypot (v2)** in Section 4.

---

## 2. Pro-Player Imitation Learning Agent (`CS2ProAimNet`)

To measure how adversarial countermeasures degrade autonomous decision-making rather than raw bounding boxes alone, a Behavioral Cloning agent (`CS2ProAimNet`) was trained on **Google Colab (T4 GPU)** using competitive HLTV matches from **`ArnieRamesh/CounterStrike-Dataset`**:

- **Data Engineering & Class Imbalance:** Uniform shard-friendly sampling across the dataset avoided round-start spawn bias, yielding **`1,928` target-visible samples** with a realistic firing frequency of **`4.25%`**. Severe class imbalance was handled via `BCEWithLogitsLoss(pos_weight=10.0)`.
- **Validation & Deployment:** The MLP achieved **`93.5%` Val Shoot Accuracy** and **`51.0%` Val Shoot F1-Score**, and was exported to a single self-contained `ONNX` model (`opset 17`) for `< 1 ms` CPU inference via `onnxruntime` (`src/agent.py`).

![Pro Imitation Learning Training Curves](data/step3_training_curves.png)

### End-to-End Evaluation (`YOLOv8n -> CS2ProAimNet`) on 20 Active Frames

| Condition | Shoot Rate | Aim Disruption / Bait | Visual Quality (PSNR) |
| :--- | :---: | :---: | :---: |
| **CLEAN (Baseline)** | `35.0%` | `--` | `INF` |
| **Per-Frame PGD (`eps=0.025`)** | **`5.0%` (`-85.7%` drop)** | **`80.0%` Aim Disruption** | **`38.30 dB`** |
| **Baseline Honeypot v1 (`alpha=0.50`)** | `--` | **`100.0%` YOLO Trigger / `95.0%` Agent Baited** | Static EOT+TV patch |

![End-to-End Pro Agent Evaluation](data/agent_evaluation_report.png)

---

## 3. Adversarial Arms Race: Feature Squeezing

To simulate an adaptive cheat attempting to strip out adversarial noise before inference, **Feature Squeezing** (inspired by *Xu et al., NDSS*) was implemented in `src/defense.py` using pure OpenCV/NumPy (`JPEG quality=65 + Median 3x3`, latency **`7.07 ms/frame`** on CPU) and evaluated across **20 active frames**.

| Condition | Targets / Frame | Agent Shoot Rate | Aim Disruption / Agent Baited |
| :--- | :---: | :---: | :---: |
| **1. CLEAN** | `1.80` | `50.0%` | `--` |
| **2. PGD (`0.025`) — No Defense** | `0.75` (`-58%`) | `20.0%` | `65.0%` Disruption |
| **3. PGD (`0.025`) + Defense (`JPEG+Median`)** | **`0.95` (`+19.0%` recovery*)** | `15.0%` | `60.0%` Disruption |
| **4. HONEYPOT v1 (`0.50`) — No Defense** | `--` | `100.0%` Trigger | `100.0%` Baited |
| **5. HONEYPOT v1 (`0.50`) + Defense (`JPEG+Median`)** | `--` | `20.0%` Trigger | `20.0%` Baited |

*\*Note on `+19.0%` recovery: computed as the fraction of lost targets recovered relative to the PGD drop, `(0.95 - 0.75) / (1.80 - 0.75) = 19.0%`.*

![Arms Race Defense Evaluation](data/step4_defense_report.png)

**Technical Conclusions (Defense-in-Depth):**
Feature Squeezing partially recovers detections lost to PGD (`+19.0%` of lost targets) and reduces single-frame Honeypot hits from `100.0%` to `20.0%`. However, the spatial smoothing and compression artifacts still depress agent firing (`15.0%` Shoot Rate vs. `50.0%` CLEAN) and leave a residual **`20.0%` Honeypot Bait Rate** — more than sufficient for high-confidence statistical detection over a full match.

---

## 4. Invisible Randomized Honeypot (v2), Visual Cheat Suite & Black-Box Transferability

To address static-trap retraining, non-AI vision cheats, and unseen detector architectures, three extended experiments were run on **19 clean 16:9 active frames** (`CS2 Aim Botz`):

- **Invisible Randomized Honeypot (v2):** Applies Targeted PGD with Random Start (`eps=0.05`) inside a randomized empty-wall **ROI** (*Region of Interest*) whose position and scale change on every frame, causing YOLO to hallucinate a non-existent `person` while remaining visually imperceptible.
- **Extended Visual Cheat Suite (`src/cheats_suite.py`):** Evaluates three distinct simulated cheats — **Visual ESP** (*Extra-Sensory Perception* rendered strictly from visible detections, not a memory wallhack), **YOLO Triggerbot**, and a non-AI **HSV** (*Hue, Saturation, Value*) **Colorbot** — against Clean, PGD Evasion, and Invisible Hallucination.
- **Black-Box Transferability:** Evaluates PGD perturbations crafted strictly on `YOLOv8n` (White-Box) against an unseen, larger `YOLOv8s` model (Black-Box).

![Step 5 Cheat Suite and Black-Box Transferability Demo](data/step5_cheat_suite_demo.gif)
*Live split-screen of Step 5: Clean Visual ESP (visible-only, non-wallhack) and Triggerbots (left) vs. PGD Evasion showing YOLO suppression while the non-AI HSV Colorbot stays active (center) vs. Black-Box partial transferability on unseen `YOLOv8s` (right).*

![Invisible Randomized Honeypot Sample](data/step5_hallucination_sample.png)

![Step 5 Extended Cheat Suite and Black-Box Transferability](data/step5_extended_report.png)

### Summary of Extended Experimental Results (19 Active 16:9 Frames)

| Experiment | Metric / Condition | Clean | PGD Evasion (`eps=0.025`) | Invisible Hallucination (`eps=0.05`) | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Exp A — Hallucination (v2)** | Targeted PGD on Empty Wall | `--` | `--` | **`84.2%` Success** | **Full PSNR `51.71 dB`**, **ROI PSNR `35.29 dB`**, `19/19 (100%)` unique ROIs |
| **Exp B — Visual ESP (AI)** | Detection / Baited Rate | `100.0%` | **`42.6%`** (`-57.4%`) | **`84.2%` Baited** | Strong suppression under PGD and high fake-ESP injection |
| **Exp B — YOLO Triggerbot (AI)** | Trigger / Baited Rate | `100.0%` | **`42.1%`** (`-57.9%`) | **`84.2%` Baited** | Directly neutralized and baited on empty walls |
| **Exp B — Colorbot HSV (Non-AI)** | Trigger / Baited Rate | `100.0%` | **`100.0%`** (Immune) | `52.6%` (Warm wall hues) | Immune to neural PGD; sensitive to warm background tones |
| **Exp C — White-Box (`YOLOv8n`)** | Mean Targets / Frame | `3.84` | **`1.53` (`-60.3%`)** | `--` | Perturbation crafted directly on `YOLOv8n` |
| **Exp C — Black-Box (`YOLOv8s`)** | Mean Targets / Frame | `4.95` | **`3.63` (`-26.6%`)** | `--` | **Transferability Ratio: `44.1%`** on unseen model |

**Critical Analysis:**
1. **Anti-Retraining & Dual PSNR Verification:** Randomizing ROI coordinates, scale, and PGD initialization on every frame (`19/19` unique ROIs) prevents cheat authors from harvesting a static template for adversarial retraining. Because perturbations touch only a small wall ROI, full-frame PSNR reaches **`51.71 dB`** while local **ROI PSNR** remains **`35.29 dB`** — still above the `32 dB` human imperceptibility threshold even when inspecting the perturbed region directly.
2. **Non-AI Colorbot Immunity vs. Brittleness:** Operating purely in HSV color space with zero neural networks makes `ColorbotTriggerbot` completely immune to neural PGD (`100.0% -> 100.0%`). However, relying on raw color thresholds produces a **`52.6%` false-trigger rate** on warm wall textures, confirming that effective anti-cheat systems must combine adversarial ML with behavioral and server-side checks.
3. **Black-Box Transferability (`YOLOv8n -> YOLOv8s`):** Single-model PGD perturbations (`-60.3%` White-Box drop) retain **`44.1%` transferability** (`-26.6%` drop) against the larger unseen `YOLOv8s` detector, establishing a concrete baseline for future multi-architecture ensemble optimization.

---

## Production Architecture Insights

1. **GPU-Side Blinding via Dynamic Shaders:** The gap between cached generic MTD (`-9.6%`) and adaptive per-frame PGD (`-67.3%` at `38.3 dB`) shows that perturbations must align with target geometry. In a real game engine, this belongs on the GPU via **dynamic pixel shaders applied directly to enemy player skins/textures**, running at 144+ FPS with negligible latency.
2. **Server-Side Seed Rotation for Invisible Hallucinations (v2):** Dynamic invisible wall hallucinations (`v2`) should be injected with **server-rotated per-match seeds and randomized ROIs**, eliminating static training signatures. Where environmental realism is desired, static contextual traps (`v1`) can still be blended onto **dropped weapons or map props** as a secondary layer.

---

## Current Limitations & Future Work

- **Dataset Scope:** Evaluations rely on `19–25` active frames per session captured on a single high-contrast training map (`CS2 Aim Botz`); broader multi-map testing (smokes, flashes, dark corners) is needed for production calibration.
- **Offline CPU PGD Latency:** Per-frame PGD is executed offline on CPU for scientific benchmarking; real-time deployment requires GPU shader or fast universal-generator integration.
- **Single-Model Surrogate:** Black-Box transferability (`44.1%`) was measured from a single surrogate (`YOLOv8n`); **multi-architecture ensemble PGD** (e.g., YOLO + RT-DETR + Faster R-CNN) is the logical next step to raise Black-Box drop rates.
- **Threat Model Boundary:** Defenses target strictly pixel-only vision cheats and do not replace kernel/server-side protections against memory-reading cheats.

---

## Project Structure, Test Environment & Quickstart

- **Local Test Hardware:** Intel Core i7-1255U, 16 GB RAM, Intel Iris Xe (CPU-only, zero NVIDIA/CUDA).
- **Local Inference Stack:** `YOLOv8n` exported to **Intel OpenVINO** (`models/yolov8n_openvino_model/`), `CS2ProAimNet` on **ONNX Runtime CPU** (`< 1 ms`), multi-monitor `mss` capture (plus `--fullscreen` single-monitor 16:9 countdown mode).

```text
cs2-ai-security/
├── config.py                                  # Centralized configuration (capture, OpenVINO, PGD, Honeypot)
├── main.py                                    # Interactive live demo (YOLO OpenVINO + MTD + Honeypot + PSNR)
├── benchmark.py                               # Paired A/B benchmark (Section 1: Cached MTD vs. Per-Frame PGD)
├── evaluate_agent.py                          # End-to-End evaluation (Section 2: YOLOv8n -> Pro IL Agent)
├── evaluate_defense.py                        # Arms Race benchmark (Section 3: Feature Squeezing vs. PGD & Honeypot)
├── evaluate_extended.py                       # Extended benchmark (Section 4: Hallucination v2, Cheat Suite, Black-Box)
├── generate_demo_gif.py                       # Split-screen showcase GIF generator (data/demo_showcase.gif)
├── generate_step5_gif.py                      # Step 5 Cheat Suite & Black-Box GIF generator (data/step5_cheat_suite_demo.gif)
├── generate_report.py                         # Plot generator for live CSV recording sessions
├── notebooks/
│   └── step3_imitation_learning_colab.ipynb   # Behavioral Cloning training on Colab T4 GPU -> ONNX
├── src/
│   ├── capture.py                             # Multi-monitor screen capture (mss + pygetwindow)
│   ├── vision.py                              # YOLOv8n detector accelerated with Intel OpenVINO
│   ├── attack.py                              # Stealth PGD, MTD Pool, Perceptual Masking, Hallucination Honeypot v2
│   ├── agent.py                               # ONNX Runtime CPU inference (<1 ms) for CS2ProAimNet
│   ├── cheats_suite.py                        # Simulated visual cheats (Visual ESP, YOLO Triggerbot, HSV Colorbot)
│   ├── defense.py                             # Feature Squeezing countermeasures (JPEG, Median, Bit-Depth)
│   └── metrics.py                             # Per-frame CSV logger (including live PSNR)
└── data/                                      # Reproducible benchmark charts, GIFs, and CSVs
```

### Quickstart (Windows — CPU-Only)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Main Commands
- **Interactive live demo:** `.\.venv\Scripts\python.exe main.py` (`a` Attack, `h` Honeypot, `u/i` Epsilon, `j/k` Alpha, `r` REC CSV, `m` Monitor, `q` Quit)
- **Paired A/B Benchmark:** `.\.venv\Scripts\python.exe benchmark.py`
- **End-to-End Pro Agent Evaluation:** `.\.venv\Scripts\python.exe evaluate_agent.py` *(requires `models/cs2_il_agent.onnx` exported from the Colab notebook)*
- **Arms Race & Feature Squeezing Benchmark:** `.\.venv\Scripts\python.exe evaluate_defense.py`
- **Extended Suite & Black-Box Transferability:** `.\.venv\Scripts\python.exe evaluate_extended.py` *(add `--fullscreen` for single-monitor 16:9 countdown capture)*
- **Regenerate Showcase GIFs:** `.\.venv\Scripts\python.exe generate_demo_gif.py` and `.\.venv\Scripts\python.exe generate_step5_gif.py`

---

## Ethical & Research Disclaimer

This project is intended strictly for **academic, defensive, and research purposes** in Adversarial Machine Learning and Computer Vision security. All experiments were conducted on pre-recorded gameplay videos and local offline sessions using screen capture only, with zero game-memory reading/injection, zero real mouse/keyboard input automation, and zero usage in online or competitive matches.
