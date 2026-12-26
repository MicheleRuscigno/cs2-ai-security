**Language:** English | [Italiano](README.it.md)

# CS2 AI & Adversarial Anti-Cheat Portfolio

[![Live Interactive Demo](https://img.shields.io/badge/Live_Demo-Launch_in_Browser-2563eb?style=for-the-badge)](https://micheleruscigno.github.io/cs2-ai-security/)
**Live Interactive Web Demo:** [https://micheleruscigno.github.io/cs2-ai-security/](https://micheleruscigno.github.io/cs2-ai-security/) — runs 100% client-side in your browser via `ONNX Runtime Web` (`YOLOv8n`/`YOLOv8s`, `CS2ProAimNet`, live Feature Squeezing, and Non-AI Colorbot HSV) with zero installation.

Modular end-to-end **Computer Vision**, **Adversarial Machine Learning**, and **Pro-Player Imitation Learning** research suite designed to evaluate offensive and defensive countermeasures against pixel-only, vision-based aimbots in Counter-Strike 2. All experiments operate strictly via offline screen capture on pre-recorded gameplay videos and local bot sessions, with zero game-memory access and zero real mouse or keyboard input automation.

![CS2 Adversarial Anti-Cheat Showcase](data/demo_showcase.gif)
*Split-screen comparison on CS2 Aim Botz: Clean Vision Cheat (left) vs. Per-Frame PGD Blinding (center) vs. Invisible Randomized Hallucination Honeypot (right).*

## Executive Summary

- **Problem:** Modern external cheats increasingly bypass memory-level anti-cheats by relying solely on Computer Vision to observe the video feed, locate visible players, and automate aim or trigger decisions.
- **Approach:** Rather than scanning system memory, this project evaluates a unified **AI-vs-AI video-layer defense** combining imperceptible adversarial perturbations (**PGD**, *Projected Gradient Descent*) to blind neural detectors with an **Invisible Randomized Honeypot** (Targeted PGD Hallucination) that forces detectors to hallucinate non-existent players on empty walls while remaining visually imperceptible to humans.
- **Experimentation:** To validate both sides realistically, a full simulated vision cheat was constructed — pairing a local `YOLOv8n` detector with a Behavioral Cloning aim/trigger agent trained on competitive HLTV pro-player replays — and tested in an adversarial arms race against **Feature Squeezing** input filters, a non-AI **HSV** (*Hue, Saturation, Value*) colorbot, and an unseen Black-Box detector (`YOLOv8s`).
- **Key Findings:** Across a unified set of 16 clean 16:9 frames, Per-Frame PGD suppresses **59.7%** of detections and disrupts **75.0%** of agent aim vectors while staying imperceptible (`38.24 dB` **PSNR**, *Peak Signal-to-Noise Ratio*, above the `32 dB` human threshold). The Invisible Randomized Honeypot achieves **100.0%** hallucination success (`51.4 dB` full-frame / `35.1 dB` local **ROI**, *Region of Interest*, PSNR) and baits the agent on **81.2%** of frames. While **Feature Squeezing** wipes out unfiltered hallucinations (`100.0% -> 0.0%`), upgrading the trap with **Luminance-Only BPDA+EoT** (*Backward Pass Differentiable Approximation + Expectation Over Transformation* with L2 early stopping) restores **`56.2%` hallucination survival and `56.2%` agent bait rate** after `JPEG q=65 + Median 3x3`, with zero chromatic halos (`49.63 dB` Full / `33.50 dB` avg, `33.42 dB` median ROI PSNR on successful frames; `8/9` above `32 dB`).

> **Unified Benchmark Methodology:** All four evaluations below execute on the **exact same deterministic set of 16 clean, banner-free 16:9 active frames** (`CS2 Aim Botz`, cached locally in `data/frames/`). As a result, every `CLEAN` baseline (`3.88` targets/frame, `6.2%` agent Shoot Rate) and every PGD/Honeypot comparison is 100% consistent and strictly paired across the entire repository.

---

## 1. PGD Blinding & Invisible Randomized Honeypot

The first benchmark compares three video-layer countermeasures on the **16 unified active frames** (`YOLOv8n`): a fast cached **MTD** (*Moving Target Defense*) perturbation pool with perceptual masking (`eps=0.025`), adaptive **Per-Frame PGD Evasion** (`eps=0.025`), and the **Invisible Randomized Honeypot** (Targeted PGD Hallucination with Random Start, `eps=0.05`, randomized position and scale on every frame).

![Section 1 Paired A/B Benchmark](data/scientific_report_v2.png)

| Mode | Targets / Frame | Effectiveness | Visual Quality (PSNR) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **CLEAN (Baseline)** | `3.88` | `--` | `INF` | Mean `YOLOv8n` confidence: `0.598` |
| **Cached MTD (`eps=0.025`)** | `4.00` | `+3.2%` (Ineffective) | **42.14 dB** | Fast on CPU (~4 ms/frame), fails against sharp static targets |
| **Per-Frame PGD (`eps=0.025`)** | **`1.56`** | **`-59.7%` target drop** | **38.24 dB** | Well above the `32 dB` human imperceptibility threshold |
| **Invisible Honeypot (`eps=0.05`)** | `--` | **`100.0%` hallucination** | **51.4 dB** Full / **35.1 dB** ROI | `16/16 (100%)` unique randomized empty-wall ROIs |

![Invisible Randomized Honeypot Sample](data/step5_hallucination_sample.png)
*Visual sample of the Invisible Randomized Honeypot introduced above (`eps=0.05`, `51.4 dB` Full / `35.1 dB` ROI PSNR): the empty-wall ROI remains visually indistinguishable to a human player while forcing `YOLOv8n` to hallucinate a phantom `person` target.*

- **Experimental Context (`aim_botz`):** Bots stand stationary against clean, high-contrast backgrounds, representing a *worst-case stress test* for blinding and explaining why generic cached MTD noise (`+3.2%`) cannot suppress detections without per-frame gradient alignment (`-59.7%`).
- **Anti-Retraining Design:** Because every frame uses a unique wall ROI position, scale, and PGD random start (`16/16` unique ROIs) constrained to `L_inf <= 0.05` (`35.1 dB` local ROI PSNR), cheat developers cannot harvest a static patch template to retrain YOLO against the trap.

---

## 2. Pro-Player Imitation Learning Agent (`CS2ProAimNet`)

To measure how adversarial countermeasures affect autonomous decision-making beyond raw bounding boxes, a Behavioral Cloning agent (`CS2ProAimNet`) was trained on **Google Colab (T4 GPU)** using competitive HLTV matches from **`ArnieRamesh/CounterStrike-Dataset`**:

- **Data Engineering & Class Imbalance:** Uniform shard-friendly sampling across the dataset avoided round-start spawn bias, yielding **`1,928` target-visible samples** with a realistic firing frequency of **`4.25%`**. Class imbalance was handled via `BCEWithLogitsLoss(pos_weight=10.0)`.
- **Validation & Deployment:** The MLP achieved **`93.5%` Val Shoot Accuracy** and **`51.0%` Val Shoot F1-Score**, and was exported to a single self-contained `ONNX` model (`opset 17`) for `< 1 ms` CPU inference via `onnxruntime` (`src/agent.py`). The executed Google Colab training notebook is available in [`notebooks/train_imitation_learning_colab.ipynb`](notebooks/train_imitation_learning_colab.ipynb).

![Pro Imitation Learning Training Curves](data/step3_training_curves.png)

### End-to-End Evaluation (`YOLOv8n -> CS2ProAimNet`) on the 16 Unified Frames

| Condition | Shoot Rate | Aim Disruption / Bait | Visual Quality (PSNR) |
| :--- | :---: | :---: | :---: |
| **CLEAN (Baseline)** | `6.2%` | `--` | `INF` |
| **Per-Frame PGD (`eps=0.025`)** | `37.5%` *(erratic misfires)* | **`75.0%` Aim Disruption** | **`38.24 dB`** |
| **Invisible Honeypot (`eps=0.05`)** | `--` | **`100.0%` Hallucination / `81.2%` Agent Baited** | **51.4 dB** Full / **35.1 dB** ROI |

![End-to-End Pro Agent Evaluation](data/agent_evaluation_report.png)

- **Behavioral Analysis:** On wide 16:9 scenes where enemies are off-center, the clean agent fires conservatively (`6.2%`). Under Per-Frame PGD, distorted bounding-box geometry causes **`75.0%` Aim Disruption** and erratic misfiring (`37.5%` off-target triggers). Under the Invisible Randomized Honeypot, `YOLOv8n` hallucinates a target on **`100.0%`** of empty walls and `CS2ProAimNet` shifts aim or triggers toward the trap on **`81.2%`** of frames.

---

## 3. Adversarial Arms Race: Feature Squeezing

To simulate an adaptive cheat attempting to strip out adversarial noise before inference, **Feature Squeezing** (inspired by *Xu et al., NDSS*) was implemented in `src/defense.py` using pure OpenCV/NumPy (`JPEG quality=65 + Median 3x3`, latency **`10.55 ms/frame`** on CPU) and evaluated on the **16 unified frames**. To complete the Red Team vs. Blue Team arms race (*Athalye et al., ICML 2018*), a **Luminance-Only Adaptive BPDA+EoT Honeypot** (`eps=0.05`, single-channel `R=G=B` medium-frequency grid, L2 energy penalty, Best-PSNR early stopping, and straight-through gradient approximation over random JPEG `[55, 80]` + Median `3x3`) was evaluated on the exact same randomized ROIs.

| Condition | Targets / Frame | Shoot / Hallucination Rate | Aim Disruption / Agent Baited | Visual Quality (PSNR) |
| :--- | :---: | :---: | :---: | :---: |
| **1. CLEAN** | `3.88` | `6.2%` Shoot | `--` | `INF` |
| **2. PGD (`0.025`) — No Defense** | `1.56` (`-59.7%`) | `37.5%` Shoot | `75.0%` Disruption | `38.24 dB` |
| **3. PGD (`0.025`) + Defense (`JPEG+Median`)** | **`1.75` (`+8.1%` recovery*)** | `31.2%` Shoot | `68.8%` Disruption | `--` |
| **4. Standard Honeypot (`0.05`) — No Defense** | `--` | `100.0%` Hallucination | `81.2%` Baited | `51.4 dB` Full / `35.1 dB` ROI |
| **5. Standard Honeypot (`0.05`) + Defense (`JPEG+Median`)** | `--` | **`0.0%` Hallucination** | **`0.0%` Baited** | `--` |
| **6. Luminance BPDA+EoT (`0.05`) — No Defense** | `--` | **`50.0%` Hallucination** | **`43.8%` Baited** | Success-only (`N=9/16`): **`49.63 dB`** avg / `49.54 dB` med Full |
| **7. Luminance BPDA+EoT (`0.05`) + Defense (`JPEG+Median`)** | `--` | **`56.2%` Hallucination** | **`56.2%` Baited** | ROI: **`33.50 dB`** avg / **`33.42 dB`** med / `31.93 dB` min (`8/9 >= 32 dB`) |

*\*Note on `+8.1%` recovery: computed as the fraction of lost targets recovered relative to the PGD drop, `(1.75 - 1.56) / (3.88 - 1.56) = 8.1%`. PSNR statistics for Luminance BPDA+EoT are computed strictly on the `9/16` frames that survived Feature Squeezing (excluding failed frames so near-zero perturbations never inflate averages). Regarding the `50.0%` (No Defense) vs. `56.2%` (`JPEG+Median`) hallucination rate: because the Dual-Loss is weighted heavily toward the squeezed branch (`0.7` vs. `0.3`), one borderline frame (`Frame 5`) crosses the detection threshold specifically after smoothing.*

![Arms Race Defense Evaluation](data/step4_defense_report.png)

![Adaptive BPDA+EoT Honeypot Visual Verification](data/step4_bpda_honeypot_sample.png)
*Honest visual verification on a clean-zone frame (`Frame 7`, `eps=0.05`, away from radar, killfeed, and watermark): 2x zoom on Clean ROI (1) vs. Luminance BPDA+EoT ROI at `35.0 dB` with zero chromatic halos (2), full frame at `50.5 dB` (3), and `YOLOv8n` hallucinating `FAKE person 0.77` AFTER full-frame `JPEG q=65 + Median 3x3` (4).*

**Critical Analysis — Complete Arms Race, Luminance-Only Stealth & Deadlock Principle:**
- **Resilience of PGD Blinding:** Against Per-Frame PGD evasion, `JPEG q=65 + Median 3x3` recovers only **`+8.1%`** of lost detections (`1.56 -> 1.75` vs. `3.88` clean) and leaves Aim Disruption high at **`68.8%`**.
- **Luminance-Only (`R=G=B`) + L2 Early Stopping (*Athalye et al., ICML 2018*):** Restricting BPDA+EoT perturbations to pure luminance eliminates green/magenta chromatic artifacts on neutral walls and naturally survives JPEG's **4:2:0 chroma subsampling** (which downsamples Cb/Cr by 4x while preserving Y resolution). Combined with an L2 energy penalty and Best-PSNR early stopping, survival recovers from **`0.0%` (Standard) to `56.2%` Hallucination / `56.2%` Agent Baited** after `JPEG q=65 + Median 3x3`, while keeping **`8/9` successful frames above `32 dB` ROI PSNR** (`33.50 dB` avg, `33.42 dB` median, `31.93 dB` min — strictly measured on successful frames).
- **Perceptual Trade-Off Under 2x Inspection:** At full-screen gameplay scale the perturbation stays visually imperceptible (`49.63 dB` mean Full PSNR). Under direct 2x zoom on flat surfaces, surviving `JPEG + Median` still nudges optimization toward subtle **medium-frequency luminance features** (consistent with *Ilyas et al., NeurIPS 2019*), trading off some raw survival rate against strict visual stealth.
- **The Defender's Deadlock:** Even a `56.2%` bait rate under active Feature Squeezing guarantees high-confidence statistical detection over a full match, forcing the cheat developer to crank up compression/smoothing until real enemy silhouettes degrade.

---

## 4. Threat Model Boundaries: Non-AI Colorbot & Black-Box Transferability

Having closed the full white-box Arms Race loop against a neural detector (`YOLOv8n`) in Section 3, this section stress-tests the **two structural boundaries of the threat model** using the baseline countermeasures (`PGD` and `Standard Honeypot`) to isolate each effect cleanly: (1) what happens when the cheat abandons Deep Learning altogether in favor of a pure color heuristic (`Colorbot HSV`), and (2) how much of a PGD perturbation crafted on `YOLOv8n` survives against a larger, unseen architecture (`YOLOv8s`, *Black-Box*).

![Section 4 AI vs Non-AI Colorbot and Black-Box Transferability](data/step5_extended_report.png)

| Experiment | Metric / Condition | Clean | PGD Evasion (`eps=0.025`) | Invisible Hallucination (`eps=0.05`) | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Exp A — `YOLOv8n` (AI)** | Detection / Baited Rate | `100.0%` | **`41.8%`** (`-58.2%`) | **`100.0%` Baited** | Strongly suppressed by PGD and baited on empty walls |
| **Exp A — `Colorbot HSV` (Non-AI)** | Trigger / Baited Rate | `100.0%` | **`100.0%`** (Immune) | `37.5%` (Warm wall hues) | Simulated target-crossing on ROI; immune to neural PGD |
| **Exp B — White-Box (`YOLOv8n`)** | Mean Targets / Frame | `3.88` | **`1.56` (`-59.7%`)** | `--` | Perturbation crafted directly on `YOLOv8n` |
| **Exp B — Black-Box (`YOLOv8s`)** | Mean Targets / Frame | `5.19` | **`3.75` (`-27.7%`)** | `--` | **Transferability Ratio: `46.4%`** on unseen model |

*\*Methodological note on `-58.2%` vs. `-59.7%`: Exp A reports the per-frame macro average (`41.8%` mean detection rate across the 16 frames -> `-58.2%`), whereas Exp B reports the micro average over total targets across all frames (`25/62 = 40.3%` -> `-59.7%`).*

**Critical Analysis:**
1. **Non-AI Colorbot (`Simulated Target-Crossing`):** `ColorbotTriggerbot` is evaluated offline in *simulated target-crossing* mode on the target or wall ROI (sending zero real game input). Because it uses pure HSV color-space thresholds with no neural network, neural PGD leaves its trigger rate untouched (`100.0% -> 100.0%`). However, relying solely on color triggers **`37.5%` false activations** on warm background walls, confirming why layered **Defense-in-Depth** (visual + behavioral + server-side checks) is required.
2. **Black-Box Transferability (`YOLOv8n -> YOLOv8s`):** Single-surrogate PGD perturbations crafted only on `YOLOv8n` (`-59.7%` White-Box drop) still transfer to the larger unseen `YOLOv8s` architecture with a **`-27.7%` Black-Box drop** (**`46.4%` transferability ratio**), establishing a concrete baseline for future multi-architecture ensemble PGD.

---

## Production Architecture Insights

1. **GPU-Side Blinding via Dynamic Shaders:** The contrast between cached generic MTD (`+3.2%`, ineffective) and adaptive per-frame PGD (`-59.7%` at `38.24 dB`) confirms that perturbations must align with target geometry. In a real game engine, this belongs on the GPU via **dynamic pixel shaders applied directly to enemy player skins/textures**, running at 144+ FPS with negligible latency.
2. **BPDA+EoT Server-Rotated Hallucinations:** As validated in Section 3 (`56.2%` survival and `56.2%` Agent Baited after `JPEG q=65 + Median 3x3`, with `8/9` successes `>= 32 dB` ROI PSNR), invisible randomized wall hallucinations should combine **server-side per-match seed rotation** (preventing static-template retraining) with **Luminance-Only BPDA+EoT optimization** (resisting client-side input filtering). To eliminate even the faint mid-frequency trace on flat surfaces in production, combine **texture masking** (placing ROIs on textured geometry rather than flat walls) with **brief temporal exposure** (1-2 frames at 144 Hz).

---

## Current Limitations & Future Work

- **Dataset Scope:** All four benchmarks run on `16` clean 16:9 frames from a single high-contrast training map (`CS2 Aim Botz`); multi-map evaluation (smokes, flashes, dark corners) is required for production calibration.
- **Offline CPU PGD Latency:** Per-frame PGD and Targeted PGD Hallucination run offline on CPU for scientific benchmarking; real-time deployment requires GPU shader or fast generator-network integration.
- **Multi-Architecture Ensembles:** Optimizing PGD and BPDA+EoT hallucinations across an ensemble of detectors (e.g., YOLO + RT-DETR + Faster R-CNN) to push Black-Box transferability beyond `46.4%` is the primary next research step.
- **Threat Model Boundary:** Defenses target strictly pixel-only vision cheats and complement — rather than replace — kernel and server-side anti-cheat layers.

---

## Project Structure, Test Environment & Quickstart

- **Local Test Hardware:** Intel Core i7-1255U, 16 GB RAM, Intel Iris Xe (CPU-only, zero NVIDIA/CUDA).
- **Local Inference Stack:** `YOLOv8n` exported to **Intel OpenVINO** (`models/yolov8n_openvino_model/`), `CS2ProAimNet` on **ONNX Runtime CPU** (`< 1 ms`), multi-monitor `mss` capture (plus `--fullscreen` single-monitor 16:9 countdown mode).

```text
cs2-ai-security/
├── config.py                                  # Centralized configuration (capture, OpenVINO, PGD, Hallucination)
├── main.py                                    # Interactive live demo (YOLO OpenVINO + MTD + on-demand Honeypot)
├── benchmark.py                               # Section 1: Unified loader + Cached MTD vs. Per-Frame PGD & Honeypot
├── evaluate_agent.py                          # Section 2: End-to-End evaluation (YOLOv8n -> CS2ProAimNet)
├── evaluate_defense.py                        # Section 3: Arms Race (Feature Squeezing vs. PGD & Invisible Honeypot)
├── evaluate_extended.py                       # Section 4: AI vs. Non-AI Colorbot & Black-Box Transferability
├── generate_demo_gif.py                       # Split-screen showcase GIF generator (data/demo_showcase.gif)
├── docs/                                      # Standalone client-side web demo (ONNX Runtime Web / GitHub Pages)
│   ├── index.html                             # Static web interface (zero build dependencies)
│   ├── style.css                              # Dark slate/navy technical theme
│   ├── app.js                                 # Live browser inference (YOLOv8n/s, CS2ProAimNet, Feature Squeezing, Colorbot HSV)
│   ├── models/                                # Browser ONNX models (yolov8n.onnx, yolov8s.onnx, cs2_il_agent.onnx)
│   └── assets/                                # Precomputed lossless PNG frames and manifest.json
├── notebooks/
│   ├── train_imitation_learning_colab.ipynb   # Executed Colab T4 notebook used to train and export CS2ProAimNet (ONNX)
│   └── step3_imitation_learning_colab.ipynb   # Clean training notebook template for Behavioral Cloning on Colab T4 GPU
├── src/
│   ├── capture.py                             # Multi-monitor screen capture (mss + pygetwindow)
│   ├── vision.py                              # YOLOv8n detector accelerated with Intel OpenVINO
│   ├── attack.py                              # Stealth PGD, MTD Pool, Perceptual Masking, Hallucination Honeypot
│   ├── agent.py                               # ONNX Runtime CPU inference (<1 ms) for CS2ProAimNet
│   ├── cheats_suite.py                        # Non-AI ColorbotTriggerbot (HSV, simulated target-crossing)
│   ├── defense.py                             # Feature Squeezing countermeasures (JPEG, Median, Bit-Depth)
│   └── metrics.py                             # Per-frame CSV logger (including live PSNR)
└── data/                                      # Reproducible benchmark charts, GIF, and CSVs
```

### Quickstart (Windows — CPU-Only)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Main Commands
- **Interactive live demo:** `.\.venv\Scripts\python.exe main.py` (`a` Attack MTD, `h` On-demand Honeypot snapshot, `u/i` Epsilon, `r` REC CSV, `m` Monitor, `q` Quit)
- **Section 1 — Paired A/B Benchmark:** `.\.venv\Scripts\python.exe benchmark.py` *(add `--fullscreen` to recapture 16:9 frames)*
- **Section 2 — End-to-End Pro Agent Evaluation:** `.\.venv\Scripts\python.exe evaluate_agent.py` *(requires `models/cs2_il_agent.onnx` from Colab)*
- **Section 3 — Arms Race & Feature Squeezing:** `.\.venv\Scripts\python.exe evaluate_defense.py`
- **Section 4 — AI vs. Non-AI Colorbot & Black-Box:** `.\.venv\Scripts\python.exe evaluate_extended.py`
- **Regenerate Showcase GIF:** `.\.venv\Scripts\python.exe generate_demo_gif.py`
- **Launch Local Web Demo (GitHub Pages preview):** `.\.venv\Scripts\python.exe -m http.server 8000 --directory docs` *(open `http://localhost:8000`)*

---

## References & Data Provenance

### Scientific Literature
- **PGD:** A. Madry, A. Makelov, L. Schmidt, D. Tsipras, A. Vladu, *Towards Deep Learning Models Resistant to Adversarial Attacks*, ICLR 2018 (`arXiv:1706.06083`).
- **Feature Squeezing:** W. Xu, D. Evans, Y. Qi, *Feature Squeezing: Detecting Adversarial Examples in Deep Neural Networks*, NDSS 2018 (`arXiv:1704.01155`).
- **BPDA / Obfuscated Gradients:** A. Athalye, N. Carlini, D. Wagner, *Obfuscated Gradients Give a False Sense of Security: Circumventing Defenses to Adversarial Examples*, ICML 2018 (`PMLR 80:274-283`).
- **EoT:** A. Athalye, L. Engstrom, A. Ilyas, K. Kwok, *Synthesizing Robust Adversarial Examples*, ICML 2018 (`PMLR 80:284-293`).
- **Black-Box Transferability:** Y. Liu, X. Chen, C. Liu, D. Song, *Delving into Transferable Adversarial Examples and Black-box Attacks*, ICLR 2017 (`arXiv:1611.02770`).
- **Robust Features & Perceptual Trade-Off:** A. Ilyas, S. Santurkar, D. Tsipras, L. Engstrom, B. Tran, A. Madry, *Adversarial Examples Are Not Bugs, They Are Features*, NeurIPS 2019 (`arXiv:1905.02175`).

### Data, Models & Intellectual Property
- **Training Dataset (`CS2ProAimNet`):** `ArnieRamesh/CounterStrike-Dataset` on Hugging Face (Anirudhh Ramesh, **CC BY-NC 4.0** license, competitive HLTV replays for non-commercial research).
- **Evaluation Frames (`data/frames/`):** 16 clean 16:9 frames extracted offline from public YouTube POV gameplay on *CS2 Aim Botz* (credits to creator `ConvolkJT`), used strictly for non-commercial research.
- **Pre-Trained Models & Inference Stack:** `YOLOv8n` and `YOLOv8s` (Ultralytics, MS COCO pre-trained weights), Intel OpenVINO, ONNX Runtime CPU.
- **PSNR Threshold (`32 dB`):** Standard image-processing convention for visually near-indistinguishable quality on 8-bit images (`30-35 dB`), paired in this repository with direct 2x zoom visual inspection.
- **Trademarks & Assets:** *Counter-Strike 2* and its visual assets belong to Valve Corporation.

---

## Ethical & Research Disclaimer

This project is intended strictly for **academic, defensive, and research purposes** in Adversarial Machine Learning and Computer Vision security. All experiments were conducted on pre-recorded gameplay videos and local offline sessions using screen capture only, with zero game-memory reading/injection, zero real mouse/keyboard input automation, and zero usage in online or competitive matches.
