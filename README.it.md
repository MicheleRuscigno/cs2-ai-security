**Lingua:** [English](README.md) | Italiano

# CS2 AI & Adversarial Anti-Cheat Portfolio

Suite di ricerca modulare end-to-end di **Computer Vision**, **Adversarial Machine Learning** e **Pro-Player Imitation Learning** progettata per valutare contromisure offensive e difensive contro vision-based aimbot pixel-only su Counter-Strike 2. Tutti gli esperimenti operano esclusivamente tramite cattura schermo su video offline e sessioni locali contro bot, senza alcun accesso alla memoria di gioco.

![CS2 Adversarial Anti-Cheat Showcase](data/demo_showcase.gif)
*Confronto split-screen su CS2 Aim Botz: Vision Cheat pulito (sinistra) vs. accecamento PGD per-frame (centro) vs. Honeypot ad allucinazione invisibile randomizzata (destra).*

## Sintesi del Progetto

- **Problema:** I cheat esterni moderni aggirano sempre più spesso gli anti-cheat basati sulla memoria affidandosi unicamente alla Computer Vision per osservare il flusso video, individuare i giocatori visibili e automatizzare mira o sparo.
- **Approccio:** Invece di scansionare la memoria di sistema, il progetto valuta una **difesa AI-vs-AI sul livello video** che combina perturbazioni avversarie impercettibili (**PGD**, *Projected Gradient Descent*) per accecare i detector neurali con trappole visive comportamentali (**Adversarial Honeypot**) ignorate dagli esseri umani ma agganciate per riflesso dai bot visivi.
- **Sperimentazione:** Per validare realisticamente entrambi i fronti è stato costruito un intero cheat visivo simulato — accoppiando un detector locale `YOLOv8n` a un agente di Behavioral Cloning addestrato su veri replay competitivi HLTV — sottoposto poi a una corsa agli armamenti contro filtri **Feature Squeezing**, colorbot non-AI e un detector Black-Box sconosciuto (`YOLOv8s`).
- **Risultati chiave:** Il PGD per-frame sopprime fino al **67.3%** delle rilevazioni e l'**85.7%** degli spari dell'agente mantenendosi visivamente impercettibile (`38.3 dB` di **PSNR**, *Peak Signal-to-Noise Ratio*, oltre la soglia umana di `32 dB`). Anche quando un cheat adattivo filtra gli input o usa euristiche colore non-AI, combinare disturbo visivo e allucinazioni invisibili randomizzate (**84.2%** di successo, `51.71 dB` di PSNR globale) dimostra perché la **Defense-in-Depth** supera qualsiasi singola contromisura.

> **Nota sulla coerenza tra benchmark:** Le quattro valutazioni seguenti sono state eseguite su sessioni di cattura distinte (`25`, `20`, `20` e `19` frame attivi su `CS2 Aim Botz`). Di conseguenza le baseline `CLEAN` (es. Shoot Rate `35.0%` vs. `50.0%` o target medi `1.80` vs. `3.84`) variano naturalmente da un esperimento all'altro, mentre ogni confronto *interno* alla singola sezione è rigorosamente **paired** sugli stessi identici frame.

---

## 1. Blinding PGD e Baseline Honeypot (v1)

Il primo benchmark confronta due contromisure video-layer su **25 frame attivi** di **CS2 Aim Botz** con `YOLOv8n` (`L_inf = 0.025`): un pool veloce in cache **MTD** (*Moving Target Defense*) con mascheramento percettivo rispetto al **PGD per-frame** adattivo, affiancati da una **baseline Honeypot visiva statica (v1)** ottimizzata con **EOT+TV** (*Expectation Over Transformation + Total Variation* loss) e fusa in alpha-blending nell'angolo del frame.

![Scientific Benchmark](data/scientific_report_v2.png)

| Modalità | Efficacia | Qualità Visiva (PSNR) | Note |
| :--- | :---: | :---: | :--- |
| **Cached MTD (`eps=0.025`)** | `-9.6%` target rilevati | **42.5 dB** | Veloce su CPU (~4 ms/frame), limitato contro bersagli nitidi |
| **True Per-Frame PGD (`eps=0.025`)** | **`-67.3%` target rilevati** | **38.3 dB** | Ben oltre la soglia di impercettibilità umana (`32 dB`) |
| **Baseline Honeypot v1 (`alpha=0.30`)** | `12.0%` trigger rate | Stealth | Patch statica EOT+TV; sensibile allo sfondo scuro del killfeed |
| **Baseline Honeypot v1 (`alpha=0.50`)** | **`92.0%` trigger rate** | Bilanciata | Induce falsi positivi `person` per smascherare vision-cheat |

- **Contesto sperimentale (`aim_botz`):** la mappa costituisce un *worst-case stress test* per il blinding, poiché i bot sono fermi su sfondi puliti e ad alto contrasto (condizione ideale per YOLO).
- **Evoluzione da v1 a v2:** la patch statica in alpha-blending (`v1`) ha validato il principio della trappola comportamentale, evidenziando però la sensibilità agli overlay HUD (`12.0%` a `alpha=0.30` per via del killfeed in alto a destra) e il rischio di retraining se lasciata fissa — limiti superati dall'**Honeypot invisibile randomizzato (v2)** della Sezione 4.

---

## 2. Agente di Imitation Learning (`CS2ProAimNet`)

Per misurare l'impatto delle contromisure avversarie sul comportamento decisionale di un agente autonomo (oltre le sole bounding box), è stato addestrato su **Google Colab (GPU T4)** un agente di Behavioral Cloning (`CS2ProAimNet`) su veri match competitivi HLTV dal dataset **`ArnieRamesh/CounterStrike-Dataset`**:

- **Data Engineering e Bilanciamento:** il campionamento uniforme shard-friendly su tutto il dataset ha eliminato il bias dei primi secondi di spawn, producendo **`1.928` campioni con target visibili** e una frequenza reale di sparo del **`4.25%`**. Il forte sbilanciamento di classe è stato gestito con `BCEWithLogitsLoss(pos_weight=10.0)`.
- **Validazione e Deploy:** l'MLP ha raggiunto **`93.5%` Val Shoot Accuracy** e **`51.0%` Val Shoot F1-Score**, ed è stato esportato in un singolo file `ONNX` (`opset 17`) per inferenza CPU locale `< 1 ms` tramite `onnxruntime` (`src/agent.py`).

![Pro Imitation Learning Training Curves](data/step3_training_curves.png)

### Valutazione End-to-End (`YOLOv8n -> CS2ProAimNet`) su 20 Frame Attivi

| Condizione | Shoot Rate | Aim Disruption / Bait | Qualità Visiva (PSNR) |
| :--- | :---: | :---: | :---: |
| **CLEAN (Baseline)** | `35.0%` | `--` | `INF` |
| **Per-Frame PGD (`eps=0.025`)** | **`5.0%` (`-85.7%` drop)** | **`80.0%` Aim Disruption** | **`38.30 dB`** |
| **Baseline Honeypot v1 (`alpha=0.50`)** | `--` | **`100.0%` YOLO Trigger / `95.0%` Agent Baited** | Patch statica EOT+TV |

![End-to-End Pro Agent Evaluation](data/agent_evaluation_report.png)

---

## 3. Adversarial Arms Race: Feature Squeezing

Per simulare un cheat adattivo che tenta di ripulire il rumore avversario prima dell'inferenza, è stata implementata in `src/defense.py` la contromisura **Feature Squeezing** (ispirata a *Xu et al., NDSS*) in puro OpenCV/NumPy (`JPEG quality=65 + Median 3x3`, latenza **`7.07 ms/frame`** su CPU), valutata su **20 frame attivi**.

| Condizione | Target / Frame | Agent Shoot Rate | Aim Disruption / Agent Baited |
| :--- | :---: | :---: | :---: |
| **1. CLEAN** | `1.80` | `50.0%` | `--` |
| **2. PGD (`0.025`) — No Defense** | `0.75` (`-58%`) | `20.0%` | `65.0%` Disruption |
| **3. PGD (`0.025`) + Defense (`JPEG+Median`)** | **`0.95` (`+19.0%` recovery*)** | `15.0%` | `60.0%` Disruption |
| **4. HONEYPOT v1 (`0.50`) — No Defense** | `--` | `100.0%` Trigger | `100.0%` Baited |
| **5. HONEYPOT v1 (`0.50`) + Defense (`JPEG+Median`)** | `--` | `20.0%` Trigger | `20.0%` Baited |

*\*Nota su `+19.0%` recovery: indica la quota di target persi recuperati rispetto al calo introdotto dal PGD, ovvero `(0.95 - 0.75) / (1.80 - 0.75) = 19.0%`.*

![Arms Race Defense Evaluation](data/step4_defense_report.png)

**Conclusioni Tecniche (Defense-in-Depth):**
Feature Squeezing recupera parzialmente i bersagli persi sotto PGD (`+19.0%` dei target persi) e riduce le attivazioni dell'Honeypot sul singolo frame dal `100.0%` al `20.0%`. Tuttavia, lo smoothing spaziale e gli artefatti di compressione continuano a deprimere lo sparo dell'agente (`15.0%` Shoot Rate vs. `50.0%` CLEAN) e lasciano un **`20.0%` di Honeypot Bait Rate** residuo — più che sufficiente per un rilevamento statistico ad alta confidenza nell'arco di una partita.

---

## 4. Honeypot Invisibile (v2), Suite di Cheat Visivi e Black-Box Transferability

Per affrontare il retraining sulle trappole statiche, i cheat visivi non-AI e i modelli sconosciuti, sono stati condotti tre esperimenti estesi su **19 frame attivi 16:9 puliti** (`CS2 Aim Botz`):

- **Honeypot Invisibile Randomizzato (v2):** applica un attacco Targeted PGD con Random Start (`eps=0.05`) dentro una **ROI** (*Region of Interest*) di muro vuoto la cui posizione e scala variano casualmente a ogni frame, inducendo YOLO ad allucinare una `person` inesistente pur rimanendo impercettibile all'occhio umano.
- **Suite di Cheat Visivi Simulati (`src/cheats_suite.py`):** valuta tre cheat distinti — **Visual ESP** (*Extra-Sensory Perception* disegnato solo sui nemici visibili, non un wallhack da memoria), **YOLO Triggerbot** e **Colorbot HSV** (*Hue, Saturation, Value*, puramente non-AI) — sotto Clean, PGD Evasion e Invisible Hallucination.
- **Black-Box Transferability:** valuta le perturbazioni PGD generate esclusivamente su `YOLOv8n` (White-Box) contro un modello più grande e sconosciuto, `YOLOv8s` (Black-Box).

![Step 5 Cheat Suite and Black-Box Transferability Demo](data/step5_cheat_suite_demo.gif)
*Confronto split-screen live dello Step 5: Visual ESP pulito (solo nemici visibili, non wallhack) e Triggerbot (sinistra) vs. PGD Evasion che sopprime YOLO mentre il Colorbot HSV non-AI resta attivo (centro) vs. trasferibilità parziale Black-Box su `YOLOv8s` sconosciuto (destra).*

![Invisible Randomized Honeypot Sample](data/step5_hallucination_sample.png)

![Step 5 Extended Cheat Suite and Black-Box Transferability](data/step5_extended_report.png)

### Riepilogo Risultati Sperimentali Estesi (19 Frame Attivi 16:9)

| Esperimento | Metrica / Condizione | Clean | PGD Evasion (`eps=0.025`) | Invisible Hallucination (`eps=0.05`) | Note |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Exp A — Hallucination (v2)** | Targeted PGD su Muro Vuoto | `--` | `--` | **`84.2%` Successo** | **Full PSNR `51.71 dB`**, **ROI PSNR `35.29 dB`**, `19/19 (100%)` ROI uniche |
| **Exp B — Visual ESP (AI)** | Detection / Baited Rate | `100.0%` | **`42.6%`** (`-57.4%`) | **`84.2%` Baited** | Forte soppressione sotto PGD e alta iniezione di falsi ESP |
| **Exp B — YOLO Triggerbot (AI)** | Trigger / Baited Rate | `100.0%` | **`42.1%`** (`-57.9%`) | **`84.2%` Baited** | Neutralizzato dal PGD e ingannato sui muri vuoti |
| **Exp B — Colorbot HSV (Non-AI)** | Trigger / Baited Rate | `100.0%` | **`100.0%`** (Immune) | `52.6%` (Toni caldi muro) | Immune al PGD neurale; sensibile ai toni caldi dello sfondo |
| **Exp C — White-Box (`YOLOv8n`)** | Target Medi / Frame | `3.84` | **`1.53` (`-60.3%`)** | `--` | Perturbazione generata direttamente su `YOLOv8n` |
| **Exp C — Black-Box (`YOLOv8s`)** | Target Medi / Frame | `4.95` | **`3.63` (`-26.6%`)** | `--` | **Transferability Ratio: `44.1%`** su modello sconosciuto |

**Analisi Critica:**
1. **Anti-Retraining e Doppia Verifica PSNR:** variare posizione, scala e Random Start della ROI a ogni frame (`19/19` ROI uniche) impedisce agli sviluppatori di cheat di raccogliere un template fisso per riaddestrare YOLO. Poiché la perturbazione modifica solo una piccola porzione di muro, il PSNR globale raggiunge **`51.71 dB`**, mentre il **ROI PSNR** locale resta **`35.29 dB`** — comunque sopra la soglia di impercettibilità umana di `32 dB` anche ispezionando direttamente la zona perturbata.
2. **Immunità vs. Fragilità del Colorbot Non-AI:** operando puramente in spazio colore HSV senza reti neurali, `ColorbotTriggerbot` risulta immune al PGD (`100.0% -> 100.0%`). D'altra parte, basarsi su soglie colore grezze genera un **`52.6%` di falsi trigger** sui toni caldi dei muri vuoti, confermando la necessità di combinare ML avversario, analisi comportamentale e controlli lato server.
3. **Black-Box Transferability (`YOLOv8n -> YOLOv8s`):** le perturbazioni generate su singolo modello (`-60.3%` White-Box) mantengono una **trasferibilità del `44.1%`** (`-26.6%` di calo) contro il detector più grande e sconosciuto `YOLOv8s`, fornendo una baseline concreta per future ottimizzazioni *ensemble* multi-architettura.

---

## Architettura in Produzione

1. **Blinding lato GPU tramite Shader Dinamici:** il divario tra MTD statico in cache (`-9.6%`) e PGD adattivo per-frame (`-67.3%` a `38.3 dB`) dimostra che la perturbazione deve aderire alla geometria reale dei bersagli. In un engine reale questo si integra lato GPU tramite **shader dinamici applicati alle texture/skin dei giocatori nemici**, a 144+ FPS e latenza trascurabile.
2. **Rotazione del Seed Lato Server per Allucinazioni Invisibili (v2):** le allucinazioni dinamiche su muro (`v2`) vanno iniettate ruotando **seed e ROI lato server a ogni partita**, eliminando firme statiche riaddestrabili. Come livello secondario, trappole contestuali (`v1`) possono comunque essere integrate su **armi cadute a terra o prop ambientali**.

---

## Limiti Attuali e Sviluppi Futuri

- **Ampiezza del Campione:** i benchmark usano `19–25` frame attivi per sessione su una singola mappa ad alto contrasto (`CS2 Aim Botz`); la calibrazione in produzione richiede test multi-mappa (fumo, flash, zone in ombra).
- **Latenza PGD su CPU:** il PGD per-frame è eseguito offline su CPU per scopi di valutazione scientifica; l'impiego in tempo reale richiede shader GPU o generatori universali veloci.
- **Surrogato a Singolo Modello:** la trasferibilità Black-Box (`44.1%`) deriva da un solo modello surrogato (`YOLOv8n`); il passo successivo è l'ottimizzazione **PGD ensemble multi-architettura** (es. YOLO + RT-DETR + Faster R-CNN).
- **Perimetro del Threat Model:** le difese coprono esclusivamente cheat visivi pixel-only e affiancano — senza sostituire — le protezioni kernel e server-side contro cheat di lettura memoria.

---

## Struttura del Progetto, Ambiente di Test e Avvio Rapido

- **Hardware di Test Locale:** Intel Core i7-1255U, 16 GB RAM, Intel Iris Xe (CPU-only, zero NVIDIA/CUDA).
- **Stack di Inferenza Locale:** `YOLOv8n` esportato in **Intel OpenVINO** (`models/yolov8n_openvino_model/`), `CS2ProAimNet` su **ONNX Runtime CPU** (`< 1 ms`), cattura multi-monitor `mss` (con modalità `--fullscreen` 16:9 a countdown per singolo monitor).

```text
cs2-ai-security/
├── config.py                                  # Configurazione centralizzata (cattura, OpenVINO, PGD, Honeypot)
├── main.py                                    # Demo live interattiva (YOLO OpenVINO + MTD + Honeypot + PSNR)
├── benchmark.py                               # Benchmark Paired A/B (Sezione 1: Cached MTD vs. Per-Frame PGD)
├── evaluate_agent.py                          # Valutazione End-to-End (Sezione 2: YOLOv8n -> Pro IL Agent)
├── evaluate_defense.py                        # Benchmark Arms Race (Sezione 3: Feature Squeezing vs. PGD & Honeypot)
├── evaluate_extended.py                       # Benchmark Esteso (Sezione 4: Hallucination v2, Cheat Suite, Black-Box)
├── generate_demo_gif.py                       # Generatore GIF split-screen principale (data/demo_showcase.gif)
├── generate_step5_gif.py                      # Generatore GIF Step 5 Cheat Suite & Black-Box (data/step5_cheat_suite_demo.gif)
├── generate_report.py                         # Generatore grafici da sessioni CSV live
├── notebooks/
│   └── step3_imitation_learning_colab.ipynb   # Training Behavioral Cloning su Colab GPU T4 -> ONNX
├── src/
│   ├── capture.py                             # Cattura schermo multi-monitor (mss + pygetwindow)
│   ├── vision.py                              # Detector YOLOv8n accelerato con Intel OpenVINO
│   ├── attack.py                              # PGD Stealth, MTD Pool, Perceptual Masking, Hallucination Honeypot v2
│   ├── agent.py                               # Inferenza ONNX Runtime CPU (<1 ms) per CS2ProAimNet
│   ├── cheats_suite.py                        # Suite cheat visivi simulati (Visual ESP, YOLO Triggerbot, HSV Colorbot)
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
- **Demo live interattiva:** `.\.venv\Scripts\python.exe main.py` (`a` Attack, `h` Honeypot, `u/i` Epsilon, `j/k` Alpha, `r` REC CSV, `m` Monitor, `q` Esci)
- **Benchmark Paired A/B:** `.\.venv\Scripts\python.exe benchmark.py`
- **Valutazione End-to-End Agente Pro:** `.\.venv\Scripts\python.exe evaluate_agent.py` *(richiede `models/cs2_il_agent.onnx` generato dal notebook Colab)*
- **Benchmark Arms Race e Feature Squeezing:** `.\.venv\Scripts\python.exe evaluate_defense.py`
- **Benchmark Esteso e Black-Box Transferability:** `.\.venv\Scripts\python.exe evaluate_extended.py` *(aggiungi `--fullscreen` per cattura 16:9 su singolo monitor)*
- **Rigenerazione GIF dimostrative:** `.\.venv\Scripts\python.exe generate_demo_gif.py` e `.\.venv\Scripts\python.exe generate_step5_gif.py`

---

## Disclaimer Etico e di Ricerca

Questo progetto ha scopo esclusivamente **accademico, difensivo e di ricerca** nel campo dell'Adversarial Machine Learning e della sicurezza dei sistemi di Computer Vision. Tutti gli esperimenti sono stati condotti su video pre-registrati e sessioni offline locali tramite sola cattura schermo, senza alcuna lettura/iniezione nella memoria di gioco, senza automazione reale di mouse o tastiera e senza alcun utilizzo in partite online o server competitivi.
