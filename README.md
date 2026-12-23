**Language:** English | [Italiano](README.it.md)

# CS2 AI & Adversarial Anti-Cheat Portfolio

Modular end-to-end **Computer Vision**, **Adversarial Machine Learning**, and **Pro-Player Imitation Learning** system designed to evaluate offensive and defensive countermeasures against vision-based aimbots in Counter-Strike 2 (screen-capture only on YouTube POV videos and local offline bot sessions; zero game-memory access).

![CS2 Adversarial Anti-Cheat Showcase](data/demo_showcase.gif)
*Split-screen comparison on CS2 Aim Botz: Clean Vision Cheat (left) vs. Per-Frame PGD Blinding (center) vs. Invisible Randomized Hallucination Honeypot (right).*

## The Big Picture (Non-Technical Overview)

- **The Problem:** Modern video game cheats no longer hack the game's memory; they use AI to simply "watch" the screen like a human and aim automatically, making them very hard for traditional anti-cheats to detect.
- **The Idea:** Instead of scanning the player's PC, this project tests an **AI-vs-AI defense** directly on the video feed using two techniques: adding microscopic visual noise (invisible to human eyes, but blinding to the AI cheat) and placing subtle visual "traps" (honeypots) that humans ignore but AI bots instinctively aim at.
- **The Experiment:** To test these defenses realistically, we built a complete simulated cheat ("eyes" to spot players plus a "brain" trained on real pro-player CS2 replays) and then simulated an arms race where the cheat tries to filter out our defenses.
- **The Takeaway:** Even when the cheat adds image filters to fight back, combining visual disruption with behavioral traps still exposes robotic behavior, demonstrating why layered defense works better than any single trick.

---

## Step 1 & Step 2.8 — Vision Pipeline & Adversarial Anti-Cheat (Paired A/B Benchmark)

Lightweight CPU-only local inference (**Intel Core i7-1255U / Iris Xe**, zero CUDA) using `YOLOv8n` exported to **Intel OpenVINO** (`models/yolov8n_openvino_model/`).

![Scientific Benchmark](data/scientific_report_v2.png)

Paired A/B evaluation on **25 active frames** of **CS2 Aim Botz** gameplay (identical frames across all conditions, `YOLOv8n` OpenVINO, perturbation budget `L_inf = 0.025`):

| Mode | Effectiveness | Visual Quality (PSNR) | Notes |
| :--- | :---: | :---: | :--- |
| **Cached MTD (`eps=0.025`)** | `-9.6%` targets detected | **42.5 dB** | Ultra-fast on CPU (~4 ms/frame), limited against sharp static targets |
| **True Per-Frame PGD (`eps=0.025`)** | **`-67.3%` targets detected** | **38.3 dB** | Above the human imperceptibility threshold (`32 dB`) |
| **Adversarial Honeypot (`alpha=0.30`)** | `12.0%` trigger rate | Stealth | Subtle trap, sensitive to dark HUD background |
| **Adversarial Honeypot (`alpha=0.50`)** | **`92.0%` trigger rate** | Balanced | Induces `person` false positives to expose vision-based cheats |

- **Experimental context (`aim_botz`):** This map acts as a *worst-case stress test* for blinding, as bots stand still against clean, high-contrast backgrounds (ideal conditions for YOLO).
- **HUD/Killfeed impact on Honeypot:** The lower trigger rate at `alpha=0.30` (12.0%) is caused by the dark, dense killfeed overlay in the top-right corner, overcome by raising opacity to `alpha=0.50` (92.0%).

---

## Step 3 — Pro-Player Imitation Learning Agent (`CS2ProAimNet`)

To evaluate anti-cheat effectiveness on autonomous agent behavior (beyond raw bounding-box metrics), a Behavioral Cloning agent (`CS2ProAimNet`) was trained on **Google Colab (T4 GPU)** using real competitive HLTV matches from **`ArnieRamesh/CounterStrike-Dataset`**:

- **Data Engineering & Class Balancing:** Uniform sampling across the full dataset (avoiding spawn-running bias at round start), extraction of the true `fire` bit (index `7`, real firing frequency `4.25%` across `1,928` target-visible samples), and class-imbalance handling via `BCEWithLogitsLoss(pos_weight=10.0)`.
- **Validation Performance & Deployment:** Reached **`93.5%` Val Shoot Accuracy** and **`51.0%` Val Shoot F1-Score**, then exported to a single self-contained `ONNX` file (`opset 17`) for `< 1 ms` local CPU inference via `onnxruntime` (`src/agent.py`).

![Pro Imitation Learning Training Curves](data/step3_training_curves.png)

### End-to-End Evaluation (`YOLO -> CS2ProAimNet`) on 20 Active Frames (`CS2 Aim Botz`)

| Condition | Shoot Rate | Aim Disruption / Bait | Visual Quality (PSNR) |
| :--- | :---: | :---: | :---: |
| **CLEAN (Baseline)** | `35.0%` | `--` | `INF` |
| **Per-Frame PGD (`eps=0.025`)** | **`5.0%` (`-85.7%` drop)** | **`80.0%` Aim Disruption** | **`38.30 dB`** |
| **Honeypot (`alpha=0.50`)** | `--` | **`100.0%` YOLO Trigger / `95.0%` Agent Baited** | Stealth EOT+TV patch |

![End-to-End Pro Agent Evaluation](data/agent_evaluation_report.png)

---

## Step 4 — Adversarial Arms Race & Defense-in-Depth (`Feature Squeezing`)

To simulate an adaptive cheat attempting to bypass adversarial anti-cheat defenses, **Feature Squeezing** (inspired by *Xu et al., NDSS*) was implemented in `src/defense.py` using pure OpenCV/NumPy (`JPEG quality=65 + Median 3x3`, latency **`7.07 ms/frame`** on CPU).

### Arms Race Results on 20 Active Frames (`CS2 Aim Botz`)

| Condition | Targets / Frame | Agent Shoot Rate | Aim Disruption / Agent Baited |
| :--- | :---: | :---: | :---: |
| **1. CLEAN** | `1.80` | `50.0%` | `--` |
| **2. PGD (`0.025`) — No Defense** | `0.75` (`-58%`) | `20.0%` | `65.0%` Disruption |
| **3. PGD (`0.025`) + Defense (`JPEG+Median`)** | **`0.95` (`+19.0%` recovery)** | `15.0%` | `60.0%` Disruption |
| **4. HONEYPOT (`0.50`) — No Defense** | `--` | `100.0%` Trigger | `100.0%` Baited |
| **5. HONEYPOT (`0.50`) + Defense (`JPEG+Median`)** | `--` | `20.0%` Trigger | `20.0%` Baited |

![Arms Race Defense Evaluation](data/step4_defense_report.png)

**Technical Takeaway (Defense-in-Depth):**
Feature Squeezing allows the cheat to partially recover targets lost to PGD (`+19.0%` target recovery) and significantly reduces single-frame Honeypot hits; however, the visual degradation introduced by input filtering still suppresses firing decisions (`15.0%` Shoot Rate vs `50.0%` CLEAN) and leaves a residual **`20%` Honeypot Bait Rate** — more than sufficient for high-confidence statistical detection over the course of a full match. No single countermeasure suffices alone: effective protection requires **Defense-in-Depth**.

---

## Step 5 — Invisible Randomized Honeypot, Extended Cheat Suite & Black-Box Transferability

To address static-trap retraining, non-AI cheats, and unknown-model threats, Step 5 evaluates three advanced extensions across **19 clean 16:9 active frames** (`CS2 Aim Botz`):

![Invisible Randomized Honeypot Sample](data/step5_hallucination_sample.png)

![Step 5 Extended Cheat Suite and Black-Box Transferability](data/step5_extended_report.png)

### Summary of Step 5 Experimental Results (19 Active Frames)

| Experiment | Metric / Condition | Clean | PGD Evasion (`eps=0.025`) | Invisible Hallucination (`eps=0.05`) | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Exp A — Hallucination** | Targeted PGD on Empty Wall | `--` | `--` | **`84.2%` Success** | **Full PSNR `51.71 dB`**, **ROI PSNR `35.29 dB`**, `19/19 (100%)` unique ROIs |
| **Exp B — Visual ESP (AI)** | Detection / Baited Rate | `100.0%` | **`42.6%`** (`-57.4%`) | **`84.2%` Baited** | Strong disruption under PGD and high fake-ESP injection |
| **Exp B — YOLO Triggerbot (AI)** | Trigger / Baited Rate | `100.0%` | **`42.1%`** (`-57.9%`) | **`84.2%` Baited** | Directly neutralized and baited on empty walls |
| **Exp B — Colorbot HSV (Non-AI)** | Trigger / Baited Rate | `100.0%` | **`100.0%`** (Immune) | `52.6%` (Warm wall hues) | Immune to neural PGD; requires complementary defenses |
| **Exp C — White-Box (`YOLOv8n`)** | Mean Targets / Frame | `3.84` | **`1.53` (`-60.3%`)** | `--` | Perturbation crafted directly on `YOLOv8n` |
| **Exp C — Black-Box (`YOLOv8s`)** | Mean Targets / Frame | `4.95` | **`3.63` (`-26.6%`)** | `--` | **Transferability Ratio: `44.1%`** on unseen model |

**Honest Scientific Analysis:**
1. **Why Randomized Invisible Hallucination Blocks Retraining:** By randomizing position `(x, y)`, scale `(w, h)`, and PGD random start on every frame (`100%` unique ROIs) while constraining perturbations to `L_inf <= 0.05` (`Full PSNR 51.71 dB`, `ROI PSNR 35.29 dB` — above the `32 dB` human imperceptibility threshold), the cheat developer cannot collect a static patch template to retrain YOLO against the trap.
2. **Why Non-AI Colorbots Resist PGD:** The HSV `ColorbotTriggerbot` uses zero neural networks, so neural PGD perturbations (`eps=0.025`) leave its trigger rate untouched (`100% -> 100%`). Conversely, its reliance on raw color thresholds makes it brittle against warm background wall textures (`52.6%` false triggers on empty walls), reinforcing the need for layered **Defense-in-Depth** (visual + behavioral + server-side checks).
3. **Black-Box Transferability (`YOLOv8n -> YOLOv8s`):** Perturbations crafted exclusively on `YOLOv8n` (`-60.3%` White-Box drop) still transfer to the larger, unseen `YOLOv8s` architecture with a **`-26.6%` Black-Box drop** (**`44.1%` transferability ratio**). Closing the remaining gap in production requires ensemble PGD optimization across multiple detector backbones.

---

## Production Architecture Insights

1. **GPU-Side Blinding via Dynamic Shaders:** The jump from `-9.6%` (cached generic perturbation) to `-67.3%` (adaptive per-frame PGD) at `38.3 dB` demonstrates that perturbations must align with real target geometry. In a production game engine, this can be deployed at negligible runtime cost on the GPU via **dynamic shaders applied directly to enemy player textures/skins**, remaining imperceptible to human players.
2. **Contextual Honeypots & Server-Side Seed Rotation:** The adversarial patch can be blended naturally into **dropped weapons or map props** to catch CV-based aimbots/triggerbots. Rotating the **perturbation seed server-side per match** (Moving Target Defense) prevents cheat developers from collecting a static dataset for adversarial training or targeted input filters.

---

## Project Structure & Quickstart

```text
cs2-ai-security/
├── config.py                                  # Centralized configuration (capture, OpenVINO, PGD, Honeypot)
├── main.py                                    # Interactive live demo (YOLO OpenVINO + MTD + Honeypot + PSNR)
├── benchmark.py                               # Paired A/B benchmark (Step 2.8: Cached MTD vs Per-Frame PGD)
├── evaluate_agent.py                          # End-to-End evaluation (Step 3: YOLO -> Pro IL Agent)
├── evaluate_defense.py                        # Arms Race benchmark (Step 4: Feature Squeezing vs PGD & Honeypot)
├── evaluate_extended.py                       # Extended benchmark (Step 5: Hallucination, Cheat Suite, Black-Box)
├── generate_demo_gif.py                       # Reproducible split-screen showcase GIF generator (data/demo_showcase.gif)
├── generate_report.py                         # Plot generator for live CSV recording sessions
├── notebooks/
│   └── step3_imitation_learning_colab.ipynb   # Behavioral Cloning training on Colab T4 GPU -> ONNX
├── src/
│   ├── capture.py                             # Multi-monitor screen capture (mss + pygetwindow)
│   ├── vision.py                              # YOLOv8n detector accelerated with Intel OpenVINO
│   ├── attack.py                              # Stealth PGD, MTD Pool, Perceptual Masking, Hallucination Honeypot
│   ├── agent.py                               # ONNX Runtime CPU inference (<1 ms) for CS2ProAimNet
│   ├── cheats_suite.py                        # Simulated visual cheats (YOLO Triggerbot, HSV Colorbot, Visual ESP)
│   ├── defense.py                             # Feature Squeezing countermeasures (JPEG, Median, Bit-Depth)
│   └── metrics.py                             # Per-frame CSV logger (including live PSNR)
└── data/                                      # Reproducible benchmark charts and CSVs
```

### Quickstart (Windows — CPU-Only)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Main Commands
- **Interactive live demo:** `.\.venv\Scripts\python.exe main.py` (`a` Attack, `h` Honeypot, `u/i` Epsilon, `j/k` Alpha, `r` REC CSV, `m` Monitor, `q` Quit)
- **Paired A/B Benchmark (Step 2.8):** `.\.venv\Scripts\python.exe benchmark.py`
- **End-to-End Pro Agent Evaluation (Step 3):** `.\.venv\Scripts\python.exe evaluate_agent.py` *(requires `models/cs2_il_agent.onnx` exported from the Colab notebook)*
- **Arms Race & Feature Squeezing Benchmark (Step 4):** `.\.venv\Scripts\python.exe evaluate_defense.py`
- **Extended Suite & Black-Box Transferability (Step 5):** `.\.venv\Scripts\python.exe evaluate_extended.py` *(add `--fullscreen` for single-monitor 16:9 countdown capture)*

---

## Ethical & Research Disclaimer

This project is intended strictly for **academic, defensive, and research purposes** in Adversarial Machine Learning and Computer Vision security. All experiments were conducted on pre-recorded gameplay videos and local offline sessions using screen capture only, with zero game-memory reading/injection and zero usage in online or competitive matches.
