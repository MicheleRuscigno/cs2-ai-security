**Lingua:** [English](README.md) | Italiano

# CS2 AI & Adversarial Anti-Cheat Portfolio

[![Live Interactive Demo](https://img.shields.io/badge/Live_Demo-Apri_nel_Browser-2563eb?style=for-the-badge)](https://micheleruscigno.github.io/cs2-ai-security/)
**Demo Web Interattiva Live:** [https://micheleruscigno.github.io/cs2-ai-security/](https://micheleruscigno.github.io/cs2-ai-security/) — gira al 100% nel browser tramite `ONNX Runtime Web` (`YOLOv8n`/`YOLOv8s`, `CS2ProAimNet`, Feature Squeezing dal vivo e Colorbot HSV non-AI), zero installazione.

Suite di ricerca modulare end-to-end di **Computer Vision**, **Adversarial Machine Learning** e **Pro-Player Imitation Learning** progettata per valutare contromisure offensive e difensive contro vision-based aimbot pixel-only su Counter-Strike 2. Tutti gli esperimenti operano esclusivamente tramite cattura schermo offline su video pre-registrati e sessioni locali contro bot, senza alcun accesso alla memoria di gioco e senza inviare input reali a mouse o tastiera.

![CS2 Adversarial Anti-Cheat Showcase](data/demo_showcase.gif)
*Confronto split-screen su CS2 Aim Botz: Vision Cheat pulito (sinistra) vs. accecamento PGD per-frame (centro) vs. Honeypot ad allucinazione invisibile randomizzata (destra).*

## Sintesi del Progetto

- **Problema:** I cheat esterni moderni aggirano sempre più spesso gli anti-cheat basati sulla memoria affidandosi unicamente alla Computer Vision per osservare il flusso video, individuare i giocatori visibili e automatizzare mira o sparo.
- **Approccio:** Invece di scansionare la memoria di sistema, il progetto valuta un'architettura unificata di **difesa AI-vs-AI sul livello video** che combina perturbazioni avversarie impercettibili (**PGD**, *Projected Gradient Descent*) per accecare i detector neurali con un **Honeypot Invisibile Randomizzato** (Targeted PGD Hallucination) che induce il detector ad allucinare nemici inesistenti su muri vuoti restando impercettibile all'occhio umano.
- **Sperimentazione:** Per validare realisticamente entrambi i fronti è stato costruito un intero cheat visivo simulato — accoppiando un detector locale `YOLOv8n` a un agente di Behavioral Cloning addestrato su veri replay competitivi HLTV — sottoposto poi a una corsa agli armamenti contro filtri **Feature Squeezing**, un colorbot non-AI in spazio **HSV** (*Hue, Saturation, Value*) e un detector Black-Box sconosciuto (`YOLOv8s`).
- **Risultati chiave:** Su un set unificato di 16 frame 16:9 puliti, il PGD per-frame sopprime il **59.7%** delle rilevazioni e disturba il **75.0%** dei vettori di mira dell'agente restando impercettibile (`38.24 dB` di **PSNR**, *Peak Signal-to-Noise Ratio*, oltre la soglia umana di `32 dB`). L'Honeypot Invisibile Randomizzato raggiunge il **100.0%** di successo (`51.4 dB` PSNR globale / `35.1 dB` sulla **ROI**, *Region of Interest*) e inganna l'agente nell'**81.2%** dei frame. Sebbene **Feature Squeezing** azzeri le allucinazioni non filtrate (`100.0% -> 0.0%`), potenziare la trappola con **BPDA+EoT solo Luminanza** (*Backward Pass Differentiable Approximation + Expectation Over Transformation* con early stopping L2) ripristina il **`56.2%` di sopravvivenza e `56.2%` di Agent Baited** dopo `JPEG q=65 + Median 3x3`, senza aloni cromatici (`49.63 dB` Full / `33.50 dB` medio, `33.42 dB` mediano ROI PSNR sui soli frame di successo; `8/9 >= 32 dB`).

> **Metodologia Unificata dei Benchmark:** Tutte e quattro le valutazioni seguenti sono eseguite sullo **stesso identico set deterministico di 16 frame attivi 16:9 puliti** (privi di banner YouTube, `CS2 Aim Botz`, salvati localmente in `data/frames/`). Di conseguenza ogni baseline `CLEAN` (`3.88` target/frame, `6.2%` Shoot Rate dell'agente) e ogni confronto PGD/Honeypot risultano al 100% coerenti e rigorosamente *paired* in tutto il repository.

---

## 1. Blinding PGD e Honeypot Invisibile Randomizzato

Il primo benchmark confronta tre contromisure video-layer sui **16 frame attivi unificati** (`YOLOv8n`): un pool veloce in cache **MTD** (*Moving Target Defense*) con mascheramento percettivo (`eps=0.025`), il **PGD per-frame** adattivo (`eps=0.025`) e l'**Honeypot Invisibile Randomizzato** (Targeted PGD Hallucination con Random Start, `eps=0.05`, posizione e scala randomizzate a ogni frame).

![Section 1 Paired A/B Benchmark](data/scientific_report_v2.png)

| Modalità | Target / Frame | Efficacia | Qualità Visiva (PSNR) | Note |
| :--- | :---: | :---: | :---: | :--- |
| **CLEAN (Baseline)** | `3.88` | `--` | `INF` | Confidenza media `YOLOv8n`: `0.598` |
| **Cached MTD (`eps=0.025`)** | `4.00` | `+3.2%` (Inefficace) | **42.14 dB** | Veloce su CPU (~4 ms/frame), fallisce su bersagli nitidi |
| **Per-Frame PGD (`eps=0.025`)** | **`1.56`** | **`-59.7%` calo target** | **38.24 dB** | Ben oltre la soglia di impercettibilità umana (`32 dB`) |
| **Invisible Honeypot (`eps=0.05`)** | `--` | **`100.0%` allucinazioni** | **51.4 dB** Full / **35.1 dB** ROI | `16/16 (100%)` ROI uniche su muro vuoto |

![Invisible Randomized Honeypot Sample](data/step5_hallucination_sample.png)
*Esempio visivo dell'Honeypot Invisibile Randomizzato presentato in questa sezione (`eps=0.05`, `51.4 dB` Full / `35.1 dB` ROI PSNR): la ROI sul muro vuoto resta visivamente indistinguibile all'occhio umano ma forza `YOLOv8n` ad allucinare un bersaglio `person` inesistente.*

- **Contesto sperimentale (`aim_botz`):** i bot sono fermi su sfondi puliti e ad alto contrasto (*worst-case stress test* per il blinding), motivo per cui un rumore generico MTD in cache (`+3.2%`) non riesce a sopprimere le rilevazioni senza l'allineamento del gradiente per-frame (`-59.7%`).
- **Design Anti-Retraining:** variando posizione, scala e Random Start della ROI a ogni frame (`16/16` ROI uniche) entro il vincolo `L_inf <= 0.05` (`35.1 dB` di ROI PSNR locale), lo sviluppatore del cheat non può raccogliere un template fisso per riaddestrare YOLO contro la trappola.

---

## 2. Agente di Imitation Learning (`CS2ProAimNet`)

Per misurare l'impatto delle contromisure avversarie sul comportamento decisionale di un agente autonomo oltre le sole bounding box, è stato addestrato su **Google Colab (GPU T4)** un agente di Behavioral Cloning (`CS2ProAimNet`) su veri match competitivi HLTV dal dataset **`ArnieRamesh/CounterStrike-Dataset`**:

- **Data Engineering e Bilanciamento:** il campionamento uniforme shard-friendly su tutto il dataset ha eliminato il bias dei primi secondi di spawn, producendo **`1.928` campioni con target visibili** e una frequenza reale di sparo del **`4.25%`**. Il forte sbilanciamento di classe è stato gestito con `BCEWithLogitsLoss(pos_weight=10.0)`.
- **Validazione e Deploy:** l'MLP ha raggiunto **`93.5%` Val Shoot Accuracy** e **`51.0%` Val Shoot F1-Score**, ed è stato esportato in un singolo file `ONNX` (`opset 17`) per inferenza CPU locale `< 1 ms` tramite `onnxruntime` (`src/agent.py`). Il notebook Google Colab eseguito per addestrare ed esportare `CS2ProAimNet` è disponibile in [`notebooks/train_imitation_learning_colab.ipynb`](notebooks/train_imitation_learning_colab.ipynb).

![Pro Imitation Learning Training Curves](data/step3_training_curves.png)

### Valutazione End-to-End (`YOLOv8n -> CS2ProAimNet`) sui 16 Frame Unificati

| Condizione | Shoot Rate | Aim Disruption / Bait | Qualità Visiva (PSNR) |
| :--- | :---: | :---: | :---: |
| **CLEAN (Baseline)** | `6.2%` | `--` | `INF` |
| **Per-Frame PGD (`eps=0.025`)** | `37.5%` *(spari erratici)* | **`75.0%` Aim Disruption** | **`38.24 dB`** |
| **Invisible Honeypot (`eps=0.05`)** | `--` | **`100.0%` Hallucination / `81.2%` Agent Baited** | **51.4 dB** Full / **35.1 dB** ROI |

![End-to-End Pro Agent Evaluation](data/agent_evaluation_report.png)

- **Analisi Comportamentale:** su inquadrature ampie 16:9 con nemici decentrati l'agente pulito spara in modo conservativo (`6.2%`). Sotto Per-Frame PGD la distorsione delle bounding box induce **`75.0%` di Aim Disruption** e spari erratici fuori bersaglio (`37.5%`). Con l'Honeypot Invisibile Randomizzato, `YOLOv8n` allucina un bersaglio nel **`100.0%`** dei muri vuoti e `CS2ProAimNet` sposta la mira o spara verso la trappola nell'**`81.2%`** dei frame.

---

## 3. Adversarial Arms Race: Feature Squeezing

Per simulare un cheat adattivo che tenta di ripulire il rumore avversario prima dell'inferenza, è stata implementata in `src/defense.py` la contromisura **Feature Squeezing** (ispirata a *Xu et al., NDSS*) in puro OpenCV/NumPy (`JPEG quality=65 + Median 3x3`, latenza **`10.55 ms/frame`** su CPU), valutata sui **16 frame unificati**. Per chiudere il ciclo dell'Arms Race (*Athalye et al., ICML 2018*), sulle stesse identiche ROI randomizzate è stato testato un **Honeypot Adattivo BPDA+EoT solo Luminanza** (`eps=0.05`, griglia a media frequenza a singolo canale `R=G=B`, penalità L2, Best-PSNR early stopping e approssimazione Straight-Through del gradiente attraverso JPEG casuale `[55, 80]` + Median `3x3`).

| Condizione | Target / Frame | Shoot / Hallucination Rate | Aim Disruption / Agent Baited | Qualità Visiva (PSNR) |
| :--- | :---: | :---: | :---: | :---: |
| **1. CLEAN** | `3.88` | `6.2%` Shoot | `--` | `INF` |
| **2. PGD (`0.025`) — No Defense** | `1.56` (`-59.7%`) | `37.5%` Shoot | `75.0%` Disruption | `38.24 dB` |
| **3. PGD (`0.025`) + Defense (`JPEG+Median`)** | **`1.75` (`+8.1%` recovery*)** | `31.2%` Shoot | `68.8%` Disruption | `--` |
| **4. Standard Honeypot (`0.05`) — No Defense** | `--` | `100.0%` Hallucination | `81.2%` Baited | `51.4 dB` Full / `35.1 dB` ROI |
| **5. Standard Honeypot (`0.05`) + Defense (`JPEG+Median`)** | `--` | **`0.0%` Hallucination** | **`0.0%` Baited** | `--` |
| **6. Luminance BPDA+EoT (`0.05`) — No Defense** | `--` | **`50.0%` Hallucination** | **`43.8%` Baited** | Solo successi (`N=9/16`): **`49.63 dB`** med. / `49.54 dB` medn Full |
| **7. Luminance BPDA+EoT (`0.05`) + Defense (`JPEG+Median`)** | `--` | **`56.2%` Hallucination** | **`56.2%` Baited** | ROI: **`33.50 dB`** med. / **`33.42 dB`** medn / `31.93 dB` min (`8/9 >= 32 dB`) |

*\*Nota su `+8.1%` recovery: quota di target persi recuperati rispetto al calo introdotto dal PGD, ovvero `(1.75 - 1.56) / (3.88 - 1.56) = 8.1%`. Le statistiche PSNR di Luminance BPDA+EoT sono calcolate rigorosamente sui soli `9/16` frame sopravvissuti a Feature Squeezing (escludendo i frame falliti così da non gonfiare mai le medie). Quanto al divario tra `50.0%` (senza difesa) e `56.2%` (dopo `JPEG+Median`), dipende dalla Dual-Loss pesata sul ramo filtrato (`0.7` vs. `0.3`), per cui un frame al limite (`Frame 5`) supera la soglia di rilevamento proprio dopo lo smoothing.*

![Arms Race Defense Evaluation](data/step4_defense_report.png)

![Adaptive BPDA+EoT Honeypot Visual Verification](data/step4_bpda_honeypot_sample.png)
*Verifica visiva onesta su un frame in zona pulita (`Frame 7`, `eps=0.05`, lontano da radar, killfeed e watermark): zoom 2x sulla ROI pulita (1) vs. ROI Luminance BPDA+EoT a `35.0 dB` senza aloni cromatici (2), frame intero a `50.5 dB` (3) e `YOLOv8n` che allucina `FAKE person 0.77` DOPO l'intero filtro `JPEG q=65 + Median 3x3` (4).*

**Analisi Critica — Ciclo Completo dell'Arms Race, Stealth solo Luminanza e Principio del Deadlock:**
- **Tenuta del Blinding PGD:** contro il PGD per-frame, `JPEG q=65 + Median 3x3` recupera solo il **`+8.1%`** dei target persi (`1.56 -> 1.75` contro `3.88` puliti) e mantiene l'Aim Disruption al **`68.8%`**.
- **Solo Luminanza (`R=G=B`) + Early Stopping L2 (*Athalye et al., ICML 2018*):** vincolare la perturbazione BPDA+EoT alla sola luminanza elimina gli aloni verdi/magenta sui muri neutri e resiste nativamente al *chroma subsampling 4:2:0* di JPEG (che sottocampiona 4x i canali cromatici Cb/Cr preservando la risoluzione di Y). Abbinata a penalità L2 e Best-PSNR early stopping, la sopravvivenza risale dallo **`0.0%` (Standard) al `56.2%` di Hallucination / `56.2%` di Agent Baited** dopo `JPEG q=65 + Median 3x3`, mantenendo **`8/9` frame di successo oltre `32 dB` di ROI PSNR** (`33.50 dB` medio, `33.42 dB` mediano, `31.93 dB` minimo sui soli successi).
- **Compromesso Percettivo allo Zoom 2x:** a schermo intero durante il gameplay la perturbazione rimane impercettibile (`49.63 dB` Full PSNR medio). Allo zoom 2x su superfici piatte, sopravvivere a `JPEG + Median` sposta comunque l'ottimizzazione verso sottili **feature di luminanza a media frequenza** (coerente con *Ilyas et al., NeurIPS 2019*), bilanciando tasso di sopravvivenza e invisibilità rigorosa.
- **Il Deadlock per l'Attaccante:** anche un `56.2%` di bait rate sotto Feature Squeezing attivo garantisce il rilevamento statistico ad alta confidenza nell'arco di una partita, costringendo l'attaccante ad aumentare il filtraggio fino a degradare i nemici reali.

---

## 4. Confini del Threat Model: Colorbot Non-AI e Black-Box Transferability

Chiuso nella Sezione 3 il ciclo completo dell'Arms Race white-box contro un detector neurale (`YOLOv8n`), questa sezione stress-testa i **due limiti strutturali del threat model** usando le contromisure di base (`PGD` e `Standard Honeypot`) per isolare ciascun effetto in modo pulito: (1) cosa accade se il cheat abbandona del tutto il Deep Learning affidandosi a una pura euristica cromatica (`Colorbot HSV`), e (2) quanta parte della perturbazione PGD generata su `YOLOv8n` sopravvive contro un detector più grande e sconosciuto (`YOLOv8s`, *Black-Box*).

![Section 4 AI vs Non-AI Colorbot and Black-Box Transferability](data/step5_extended_report.png)

| Esperimento | Metrica / Condizione | Clean | PGD Evasion (`eps=0.025`) | Invisible Hallucination (`eps=0.05`) | Note |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Exp A — `YOLOv8n` (AI)** | Detection / Baited Rate | `100.0%` | **`41.8%`** (`-58.2%`) | **`100.0%` Baited** | Forte soppressione PGD e inganno sui muri vuoti |
| **Exp A — `Colorbot HSV` (Non-AI)** | Trigger / Baited Rate | `100.0%` | **`100.0%`** (Immune) | `37.5%` (Toni caldi muro) | Target-crossing simulato sulla ROI; immune al PGD neurale |
| **Exp B — White-Box (`YOLOv8n`)** | Target Medi / Frame | `3.88` | **`1.56` (`-59.7%`)** | `--` | Perturbazione generata direttamente su `YOLOv8n` |
| **Exp B — Black-Box (`YOLOv8s`)** | Target Medi / Frame | `5.19` | **`3.75` (`-27.7%`)** | `--` | **Transferability Ratio: `46.4%`** su modello sconosciuto |

*\*Nota metodologica su `-58.2%` vs. `-59.7%`: l'Exp A riporta la media macro per frame (`41.8%` di rilevazione media sui 16 frame -> `-58.2%`), mentre l'Exp B riporta la media micro sui target totali aggregati (`25/62 = 40.3%` -> `-59.7%`).*

**Analisi Critica:**
1. **Colorbot Non-AI (`Target-Crossing Simulato`):** `ColorbotTriggerbot` è valutato offline in modalità *target-crossing simulato* sulla ROI del bersaglio o del muro (senza inviare alcun input reale al gioco). Operando puramente in spazio colore HSV senza reti neurali, è completamente immune al PGD (`100.0% -> 100.0%`); tuttavia, dipendere dal solo colore genera **`37.5%` di false attivazioni** sui toni caldi dei muri vuoti, confermando la necessità di una **Defense-in-Depth** (controlli visivi, comportamentali e lato server).
2. **Black-Box Transferability (`YOLOv8n -> YOLOv8s`):** le perturbazioni generate sul singolo surrogato `YOLOv8n` (`-59.7%` White-Box) mantengono una **trasferibilità del `46.4%`** (`-27.7%` di calo) contro il modello più grande e sconosciuto `YOLOv8s`, fornendo una baseline solida per future ottimizzazioni PGD *ensemble* multi-architettura.

---

## Architettura in Produzione

1. **Blinding lato GPU tramite Shader Dinamici:** il divario tra MTD generico in cache (`+3.2%`, inefficace) e PGD adattivo per-frame (`-59.7%` a `38.24 dB`) conferma che la perturbazione deve aderire alla geometria reale dei bersagli. In un engine reale questo va integrato lato GPU tramite **shader dinamici applicati alle texture/skin dei giocatori nemici**, a 144+ FPS e latenza trascurabile.
2. **Allucinazioni Invisibili BPDA+EoT con Rotazione Seed:** come dimostrato nella Sezione 3 (`56.2%` di sopravvivenza e `56.2%` di Agent Baited dopo `JPEG q=65 + Median 3x3`, con `8/9` successi `>= 32 dB` di ROI PSNR), le allucinazioni dinamiche su muro vanno abbinate a **rotazione lato server di seed e ROI a ogni partita** (impedendo il retraining statico) e **ottimizzazione BPDA+EoT solo luminanza** (per resistere a filtri client-side). Per annullare anche la leggera traccia a media frequenza sulle superfici piatte in produzione, è sufficiente combinare **texture masking** (posizionamento delle ROI su superfici texturizzate invece di muri piatti) ed **esposizione temporale breve** (1-2 frame a 144 Hz).

---

## Limiti Attuali e Sviluppi Futuri

- **Ampiezza del Campione:** tutti e quattro i benchmark operano su `16` frame 16:9 puliti di una singola mappa ad alto contrasto (`CS2 Aim Botz`); la calibrazione in produzione richiede test multi-mappa (fumo, flash, zone in ombra).
- **Latenza PGD su CPU:** PGD per-frame e Targeted PGD Hallucination girano offline su CPU per scopi di valutazione scientifica; il deployment in tempo reale richiede shader GPU o generatori neurali veloci.
- **Ensemble Multi-Architettura:** ottimizzare PGD e allucinazioni BPDA+EoT su un *ensemble* di detector (es. YOLO + RT-DETR + Faster R-CNN) per portare la trasferibilità Black-Box oltre il `46.4%` è il principale sviluppo futuro.
- **Perimetro del Threat Model:** le difese coprono esclusivamente cheat visivi pixel-only e affiancano — senza sostituire — le protezioni kernel e server-side contro cheat di lettura memoria.

---

## Struttura del Progetto, Ambiente di Test e Avvio Rapido

- **Hardware di Test Locale:** Intel Core i7-1255U, 16 GB RAM, Intel Iris Xe (CPU-only, zero NVIDIA/CUDA).
- **Stack di Inferenza Locale:** `YOLOv8n` esportato in **Intel OpenVINO** (`models/yolov8n_openvino_model/`), `CS2ProAimNet` su **ONNX Runtime CPU** (`< 1 ms`), cattura multi-monitor `mss` (con modalità `--fullscreen` 16:9 a countdown per singolo monitor).

```text
cs2-ai-security/
├── config.py                                  # Configurazione centralizzata (cattura, OpenVINO, PGD, Hallucination)
├── main.py                                    # Demo live interattiva (YOLO OpenVINO + MTD + Honeypot on-demand)
├── benchmark.py                               # Sezione 1: Loader unificato + Cached MTD vs. Per-Frame PGD & Honeypot
├── evaluate_agent.py                          # Sezione 2: Valutazione End-to-End (YOLOv8n -> CS2ProAimNet)
├── evaluate_defense.py                        # Sezione 3: Arms Race (Feature Squeezing vs. PGD & Invisible Honeypot)
├── evaluate_extended.py                       # Sezione 4: AI vs. Colorbot Non-AI e Black-Box Transferability
├── generate_demo_gif.py                       # Generatore GIF split-screen principale (data/demo_showcase.gif)
├── docs/                                      # Demo web statica client-side (ONNX Runtime Web / GitHub Pages)
│   ├── index.html                             # Interfaccia web statica (zero dipendenze di build)
│   ├── style.css                              # Tema scuro tecnico slate/navy
│   ├── app.js                                 # Inferenza live nel browser (YOLOv8n/s, CS2ProAimNet, Feature Squeezing, Colorbot HSV)
│   ├── models/                                # Modelli ONNX per browser (yolov8n.onnx, yolov8s.onnx, cs2_il_agent.onnx)
│   └── assets/                                # Frame PNG lossless pre-calcolati e manifest.json
├── notebooks/
│   ├── train_imitation_learning_colab.ipynb   # Notebook Colab T4 eseguito per addestrare ed esportare CS2ProAimNet (ONNX)
│   └── step3_imitation_learning_colab.ipynb   # Template pulito del notebook di training Behavioral Cloning su Colab GPU T4
├── src/
│   ├── capture.py                             # Cattura schermo multi-monitor (mss + pygetwindow)
│   ├── vision.py                              # Detector YOLOv8n accelerato con Intel OpenVINO
│   ├── attack.py                              # PGD Stealth, MTD Pool, Perceptual Masking, Hallucination Honeypot
│   ├── agent.py                               # Inferenza ONNX Runtime CPU (<1 ms) per CS2ProAimNet
│   ├── cheats_suite.py                        # ColorbotTriggerbot non-AI (HSV, target-crossing simulato)
│   ├── defense.py                             # Contromisure Feature Squeezing (JPEG, Median, Bit-Depth)
│   └── metrics.py                             # Logger CSV per frame (incluso PSNR live)
└── data/                                      # Grafici, GIF e CSV dei benchmark riproducibili
```

### Setup rapido (Windows — CPU-Only)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Comandi principali
- **Demo live interattiva:** `.\.venv\Scripts\python.exe main.py` (`a` Attack MTD, `h` Snapshot Honeypot on-demand, `u/i` Epsilon, `r` REC CSV, `m` Monitor, `q` Esci)
- **Sezione 1 — Benchmark Paired A/B:** `.\.venv\Scripts\python.exe benchmark.py` *(aggiungi `--fullscreen` per ricatturare frame 16:9)*
- **Sezione 2 — Valutazione End-to-End Agente Pro:** `.\.venv\Scripts\python.exe evaluate_agent.py` *(richiede `models/cs2_il_agent.onnx` da Colab)*
- **Sezione 3 — Arms Race e Feature Squeezing:** `.\.venv\Scripts\python.exe evaluate_defense.py`
- **Sezione 4 — AI vs. Colorbot Non-AI e Black-Box:** `.\.venv\Scripts\python.exe evaluate_extended.py`
- **Rigenerazione GIF principale:** `.\.venv\Scripts\python.exe generate_demo_gif.py`
- **Anteprima locale Demo Web (GitHub Pages):** `.\.venv\Scripts\python.exe -m http.server 8000 --directory docs` *(apri `http://localhost:8000`)*

---

## Riferimenti Bibliografici e Provenienza dei Dati

### Letteratura Scientifica
- **PGD:** A. Madry, A. Makelov, L. Schmidt, D. Tsipras, A. Vladu, *Towards Deep Learning Models Resistant to Adversarial Attacks*, ICLR 2018 (`arXiv:1706.06083`).
- **Feature Squeezing:** W. Xu, D. Evans, Y. Qi, *Feature Squeezing: Detecting Adversarial Examples in Deep Neural Networks*, NDSS 2018 (`arXiv:1704.01155`).
- **BPDA / Obfuscated Gradients:** A. Athalye, N. Carlini, D. Wagner, *Obfuscated Gradients Give a False Sense of Security: Circumventing Defenses to Adversarial Examples*, ICML 2018 (`PMLR 80:274-283`).
- **EoT:** A. Athalye, L. Engstrom, A. Ilyas, K. Kwok, *Synthesizing Robust Adversarial Examples*, ICML 2018 (`PMLR 80:284-293`).
- **Black-Box Transferability:** Y. Liu, X. Chen, C. Liu, D. Song, *Delving into Transferable Adversarial Examples and Black-box Attacks*, ICLR 2017 (`arXiv:1611.02770`).
- **Robust Features e Compromesso Percettivo:** A. Ilyas, S. Santurkar, D. Tsipras, L. Engstrom, B. Tran, A. Madry, *Adversarial Examples Are Not Bugs, They Are Features*, NeurIPS 2019 (`arXiv:1905.02175`).

### Dati, Modelli e Proprietà Intellettuale
- **Training Dataset (`CS2ProAimNet`):** `ArnieRamesh/CounterStrike-Dataset` su Hugging Face (Anirudhh Ramesh, licenza **CC BY-NC 4.0**, replay competitivi HLTV per ricerca non commerciale).
- **Evaluation Frames (`data/frames/`):** 16 fotogrammi 16:9 estratti offline da gameplay POV pubblico YouTube su mappa *CS2 Aim Botz* (crediti al creator `ConvolkJT`), usati esclusivamente a scopo di ricerca non commerciale.
- **Modelli Pre-Addestrati e Stack di Inferenza:** `YOLOv8n` e `YOLOv8s` (Ultralytics, pesi pre-addestrati su MS COCO), Intel OpenVINO, ONNX Runtime CPU.
- **Soglia PSNR (`32 dB`):** convenzione standard di elaborazione immagini per qualità visivamente quasi indistinguibile su immagini 8-bit (`30-35 dB`), affiancata nel progetto da ispezione visiva diretta (zoom 2x).
- **Marchi e Asset:** *Counter-Strike 2* e i relativi asset grafici appartengono a Valve Corporation.

---

## Disclaimer Etico e di Ricerca

Questo progetto ha scopo esclusivamente **accademico, difensivo e di ricerca** nel campo dell'Adversarial Machine Learning e della sicurezza dei sistemi di Computer Vision. Tutti gli esperimenti sono stati condotti su video pre-registrati e sessioni offline locali tramite sola cattura schermo, senza alcuna lettura/iniezione nella memoria di gioco, senza automazione reale di mouse o tastiera e senza alcun utilizzo in partite online o server competitivi.
