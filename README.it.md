**Lingua:** [English](README.md) | Italiano

# CS2 AI & Adversarial Anti-Cheat Portfolio

Sistema modulare end-to-end di **Computer Vision**, **Adversarial Machine Learning** e **Pro-Player Imitation Learning** progettato per studiare attacchi e difese contro vision-based aimbot su Counter-Strike 2 (solo cattura schermo su video POV YouTube e sessioni offline locali contro bot, nessuna lettura/modifica della memoria di gioco).

![CS2 Adversarial Anti-Cheat Showcase](data/demo_showcase.gif)
*Confronto split-screen su CS2 Aim Botz: Vision Cheat pulito (sinistra) vs. accecamento PGD per-frame (centro) vs. Honeypot a allucinazione invisibile randomizzata (destra).*

## In Breve (Spiegazione Non Tecnica)

- **Il Problema:** I trucchi moderni nei videogiochi competitivi non modificano più la memoria del gioco; usano l'intelligenza artificiale per limitarsi a "guardare" lo schermo come farebbe un essere umano e mirare in automatico, risultando quasi invisibili agli anti-cheat tradizionali.
- **L'Idea:** Invece di scansionare il computer del giocatore, questo progetto testa una **difesa intelligenza artificiale contro intelligenza artificiale** applicata direttamente alle immagini del gioco con due tecniche: un rumore visivo microscopico (invisibile all'occhio umano, ma capace di "accecare" il programma automatico) e piccole "trappole" visive che un umano ignora ma che un bot prende di mira per riflesso.
- **L'Esperimento:** Per mettere alla prova queste difese in modo realistico, abbiamo costruito un intero giocatore automatico simulato ("occhi" per riconoscere i personaggi più un "cervello" allenato guardando vere partite di giocatori professionisti) e abbiamo poi simulato una corsa agli armamenti in cui il bot applica filtri all'immagine per provare ad aggirare le difese.
- **Il Risultato:** Anche quando il bot aggiunge filtri per ripulire l'immagine e reagire, combinare il disturbo visivo con le trappole comportamentali continua a smascherare il comportamento robotico, dimostrando perché una difesa a più strati funziona sempre meglio di una singola contromisura.

---

## Step 1 & Step 2.8 — Vision Pipeline & Adversarial Anti-Cheat (Paired A/B Benchmark)

Inferenza locale leggera su CPU-only (**Intel Core i7-1255U / Iris Xe**, zero CUDA) con `YOLOv8n` esportato in **Intel OpenVINO** (`models/yolov8n_openvino_model/`).

![Scientific Benchmark](data/scientific_report_v2.png)

Valutazione Paired A/B su **25 frame attivi** di gameplay **CS2 Aim Botz** (stessi identici frame, `YOLOv8n` OpenVINO, budget di perturbazione `L_inf = 0.025`):

| Modalità | Efficacia | Qualità Visiva (PSNR) | Note |
| :--- | :---: | :---: | :--- |
| **Cached MTD (`eps=0.025`)** | `-9.6%` target rilevati | **42.5 dB** | Ultra-veloce su CPU (~4 ms/frame), ma limitato contro bersagli nitidi |
| **True Per-Frame PGD (`eps=0.025`)** | **`-67.3%` target rilevati** | **38.3 dB** | Sopra la soglia di impercettibilità umana (`32 dB`) |
| **Adversarial Honeypot (`alpha=0.30`)** | `12.0%` trigger rate | Stealth | Trappola discreta, sensibile allo sfondo scuro dell'HUD |
| **Adversarial Honeypot (`alpha=0.50`)** | **`92.0%` trigger rate** | Bilanciata | Induce falsi positivi `person` per smascherare vision-cheat |

- **Contesto sperimentale (`aim_botz`):** la mappa rappresenta un *worst-case stress test* per il blinding, poiché i bot sono fermi su sfondi puliti e ad alto contrasto (condizione ideale per YOLO).
- **Impatto HUD/Killfeed sull'Honeypot:** il calo del trigger rate a `alpha=0.30` (12.0%) è dovuto alla presenza del killfeed scuro/denso nell'angolo in alto a destra, superato portando l'opacità a `alpha=0.50` (92.0%).

---

## Step 3 — Pro-Player Imitation Learning Agent (`CS2ProAimNet`)

Per valutare l'impatto reale dell'anti-cheat sul comportamento di un agente autonomo (oltre le sole bounding box), è stato addestrato su **Google Colab (GPU T4)** un agente di Behavioral Cloning (`CS2ProAimNet`) su veri match competitivi HLTV dal dataset **`ArnieRamesh/CounterStrike-Dataset`**:

- **Data Engineering & Bilanciamento:** campionamento distribuito uniformemente su tutto il dataset (evitando il bias dei primi secondi di spawn), estrazione del vero bit `fire` (indice `7`, frequenza reale `4.25%` su `1.928` campioni con target visibili) e gestione dello sbilanciamento con `BCEWithLogitsLoss(pos_weight=10.0)`.
- **Performance di Validazione & Deploy:** raggiunti **`93.5%` Val Shoot Accuracy** e **`51.0%` Val Shoot F1-Score**, poi esportato in un singolo file `ONNX` (`opset 17`) per inferenza CPU locale `< 1 ms` tramite `onnxruntime` (`src/agent.py`).

![Pro Imitation Learning Training Curves](data/step3_training_curves.png)

### Valutazione End-to-End (`YOLO -> CS2ProAimNet`) su 20 frame attivi (`CS2 Aim Botz`)

| Condizione | Shoot Rate | Aim Disruption / Bait | Qualità Visiva (PSNR) |
| :--- | :---: | :---: | :---: |
| **CLEAN (Baseline)** | `35.0%` | `--` | `INF` |
| **Per-Frame PGD (`eps=0.025`)** | **`5.0%` (`-85.7%` drop)** | **`80.0%` Aim Disruption** | **`38.30 dB`** |
| **Honeypot (`alpha=0.50`)** | `--` | **`100.0%` YOLO Trigger / `95.0%` Agent Baited** | Patch stealth EOT+TV |

![End-to-End Pro Agent Evaluation](data/agent_evaluation_report.png)

---

## Step 4 — Adversarial Arms Race & Defense-in-Depth (`Feature Squeezing`)

Per simulare un attaccante avanzato che tenta di neutralizzare l'anti-cheat avversario, è stata implementata in `src/defense.py` la contromisura **Feature Squeezing** (ispirata a *Xu et al., NDSS*) in puro OpenCV/NumPy (`JPEG quality=65 + Median 3x3`, latenza **`7.07 ms/frame`** su CPU).

### Risultati Arms Race su 20 frame attivi (`CS2 Aim Botz`)

| Condizione | Target / Frame | Agent Shoot Rate | Aim Disruption / Agent Baited |
| :--- | :---: | :---: | :---: |
| **1. CLEAN** | `1.80` | `50.0%` | `--` |
| **2. PGD (`0.025`) — No Defense** | `0.75` (`-58%`) | `20.0%` | `65.0%` Disruption |
| **3. PGD (`0.025`) + Defense (`JPEG+Median`)** | **`0.95` (`+19.0%` recovery)** | `15.0%` | `60.0%` Disruption |
| **4. HONEYPOT (`0.50`) — No Defense** | `--` | `100.0%` Trigger | `100.0%` Baited |
| **5. HONEYPOT (`0.50`) + Defense (`JPEG+Median`)** | `--` | `20.0%` Trigger | `20.0%` Baited |

![Arms Race Defense Evaluation](data/step4_defense_report.png)

**Takeaway Tecnico (Defense-in-Depth):**
Feature Squeezing consente al cheat di recuperare parzialmente i bersagli persi sotto PGD (`+19.0%` target recovery) e riduce drasticamente l'efficacia immediata dell'Honeypot; tuttavia, la perdita di dettaglio introdotta dal filtro limita comunque la confidenza di sparo dell'agente (`Shoot Rate 15.0%` vs `50.0%` CLEAN) e lascia un **`20%` di Honeypot Bait Rate** residuo — più che sufficiente per un rilevamento statistico ad alta confidenza nell'arco di una singola partita. Nessuna singola difesa basta da sola: serve un'architettura **Defense-in-Depth**.

---

## Step 5 — Honeypot Invisibile Randomizzato, Suite di Cheat Visivi & Black-Box Transferability

Per superare i limiti delle trappole statiche (vulnerabili a retraining), testare cheat non-AI e valutare modelli sconosciuti, lo Step 5 introduce tre esperimenti avanzati su **19 frame attivi 16:9 puliti** (`CS2 Aim Botz`):

![Invisible Randomized Honeypot Sample](data/step5_hallucination_sample.png)

![Step 5 Extended Cheat Suite and Black-Box Transferability](data/step5_extended_report.png)

### Riepilogo Risultati Sperimentali Step 5 (19 Frame Attivi)

| Esperimento | Metrica / Condizione | Clean | PGD Evasion (`eps=0.025`) | Invisible Hallucination (`eps=0.05`) | Note |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Exp A — Hallucination** | Targeted PGD su Muro Vuoto | `--` | `--` | **`84.2%` Successo** | **Full PSNR `51.71 dB`**, **ROI PSNR `35.29 dB`**, `19/19 (100%)` ROI uniche |
| **Exp B — Visual ESP (AI)** | Detection / Baited Rate | `100.0%` | **`42.6%`** (`-57.4%`) | **`84.2%` Baited** | Forte soppressione sotto PGD e alta iniezione di falsi ESP |
| **Exp B — YOLO Triggerbot (AI)** | Trigger / Baited Rate | `100.0%` | **`42.1%`** (`-57.9%`) | **`84.2%` Baited** | Neutralizzato dal PGD e ingannato sui muri vuoti |
| **Exp B — Colorbot HSV (Non-AI)** | Trigger / Baited Rate | `100.0%` | **`100.0%`** (Immune) | `52.6%` (Toni caldi muro) | Immune al PGD neurale; richiede difese complementari |
| **Exp C — White-Box (`YOLOv8n`)** | Target Medi / Frame | `3.84` | **`1.53` (`-60.3%`)** | `--` | Perturbazione calcolata direttamente su `YOLOv8n` |
| **Exp C — Black-Box (`YOLOv8s`)** | Target Medi / Frame | `4.95` | **`3.63` (`-26.6%`)** | `--` | **Transferability Ratio: `44.1%`** su modello sconosciuto |

**Analisi Scientifica Onesta:**
1. **Perché Randomizzazione + Invisibilità (PSNR) impediscono il Retraining:** variando posizione `(x, y)`, scala `(w, h)` e Random Start del PGD a ogni singolo frame (`100%` di ROI uniche) dentro il vincolo `L_inf <= 0.05` (`Full PSNR 51.71 dB`, `ROI PSNR 35.29 dB`, sopra la soglia di impercettibilità umana di `32 dB`), lo sviluppatore del cheat non può raccogliere un template fisso per riaddestrare YOLO a ignorare l'esca.
2. **Perché il Colorbot Non-AI resiste al PGD:** il `ColorbotTriggerbot` opera puramente in spazio colore HSV senza alcuna rete neurale, quindi il rumore avversario PGD (`eps=0.025`) non ne altera il trigger rate (`100% -> 100%`). Allo stesso tempo, dipendere dal solo colore lo rende soggetto a falsi positivi sui toni caldi dei muri (`52.6%`), confermando la necessità di un approccio **Defense-in-Depth** (difese visive + comportamentali + server-side).
3. **Black-Box Transferability (`YOLOv8n -> YOLOv8s`):** le perturbazioni generate esclusivamente su `YOLOv8n` (`-60.3%` White-Box) trasferiscono comunque su un'architettura più grande e sconosciuta (`YOLOv8s`) producendo un calo del **`-26.6%`** (**`44.1%` di trasferibilità**). In produzione questo divario si riduce ulteriormente tramite ottimizzazione PGD *ensemble* su più architetture contemporaneamente.

---

## Architettura in Produzione

1. **Blinding lato GPU tramite Shader Dinamici:** Il salto da `-9.6%` (perturbazione generica in cache) a `-67.3%` (PGD adattivo per-frame) a `38.3 dB` dimostra che la perturbazione deve aderire alla geometria reale dei bersagli. In produzione questo si implementa lato GPU tramite **shader dinamici applicati alle texture/skin dei giocatori nemici**, a costo trascurabile e impercettibile per il giocatore umano.
2. **Honeypot Contestuali & Rotazione Lato Server:** La patch avversaria può essere integrata in modo naturale su **armi cadute a terra o prop ambientali** per smascherare aimbot/triggerbot basati su CV. Ruotando il **seed lato server a ogni partita** (Moving Target Defense), si impedisce agli sviluppatori di cheat di raccogliere un dataset fisso per adversarial training o filtri mirati.

---

## Struttura del Progetto e Avvio Rapido

```text
cs2-ai-security/
├── config.py                                  # Configurazione centralizzata (cattura, OpenVINO, PGD, Honeypot)
├── main.py                                    # Demo live interattiva (YOLO OpenVINO + MTD + Honeypot + PSNR)
├── benchmark.py                               # Benchmark Paired A/B (Step 2.8: Cached MTD vs Per-Frame PGD)
├── evaluate_agent.py                          # Valutazione End-to-End (Step 3: YOLO -> Pro IL Agent)
├── evaluate_defense.py                        # Benchmark Arms Race (Step 4: Feature Squeezing vs PGD & Honeypot)
├── evaluate_extended.py                       # Benchmark Esteso (Step 5: Hallucination, Cheat Suite, Black-Box)
├── generate_demo_gif.py                       # Generatore riproducibile della GIF split-screen (data/demo_showcase.gif)
├── generate_report.py                         # Generatore grafici da sessioni CSV live
├── notebooks/
│   └── step3_imitation_learning_colab.ipynb   # Training Behavioral Cloning su Colab GPU T4 -> ONNX
├── src/
│   ├── capture.py                             # Cattura schermo multi-monitor (mss + pygetwindow)
│   ├── vision.py                              # Detector YOLOv8n accelerato con Intel OpenVINO
│   ├── attack.py                              # PGD Stealth, MTD Pool, Perceptual Masking, Hallucination Honeypot
│   ├── agent.py                               # Inferenza ONNX Runtime CPU (<1 ms) per CS2ProAimNet
│   ├── cheats_suite.py                        # Suite cheat visivi simulati (YOLO Triggerbot, HSV Colorbot, Visual ESP)
│   ├── defense.py                             # Contromisure Feature Squeezing (JPEG, Median, Bit-Depth)
│   └── metrics.py                             # Logger CSV per frame (incluso PSNR live)
└── data/                                      # Grafici e CSV dei benchmark riproducibili
```

### Setup rapido (Windows — CPU-only)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Comandi principali
- **Demo live interattiva:** `.\.venv\Scripts\python.exe main.py` (`a` Attack, `h` Honeypot, `u/i` Epsilon, `j/k` Alpha, `r` REC CSV, `m` Monitor, `q` Esci)
- **Benchmark Paired A/B (Step 2.8):** `.\.venv\Scripts\python.exe benchmark.py`
- **Valutazione End-to-End Agente Pro (Step 3):** `.\.venv\Scripts\python.exe evaluate_agent.py` *(richiede `models/cs2_il_agent.onnx` generato dal notebook Colab)*
- **Benchmark Arms Race & Feature Squeezing (Step 4):** `.\.venv\Scripts\python.exe evaluate_defense.py`
- **Benchmark Esteso & Black-Box Transferability (Step 5):** `.\.venv\Scripts\python.exe evaluate_extended.py` *(aggiungi `--fullscreen` per cattura 16:9 su singolo monitor)*

---

## Disclaimer Etico e di Ricerca

Questo progetto ha scopo esclusivamente **accademico, difensivo e di ricerca** nel campo dell'Adversarial Machine Learning e della sicurezza dei sistemi di Computer Vision. Tutti gli esperimenti sono stati condotti su video pre-registrati e sessioni offline locali tramite sola cattura schermo, senza alcuna lettura/iniezione nella memoria di gioco e senza alcun utilizzo in partite online o server competitivi.
