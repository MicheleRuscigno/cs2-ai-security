/* CS2 Adversarial Anti-Cheat — 100% Client-Side ONNX Runtime Web Demo */

"use strict";

ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/";

const IMG_SIZE = 640;
const CONF_THRESHOLD = 0.35;
const NMS_IOU_THRESHOLD = 0.45;
const TARGET_CLASS_ID = 0; // COCO class 0 = person
const SHOOT_THRESHOLD = 0.50;

const MODE_LABELS = {
  clean: "Clean (Baseline)",
  pgd: "Per-Frame PGD (eps=0.025)",
  hp_standard: "Standard Honeypot (eps=0.05)",
  hp_bpda: "Luminance BPDA+EoT (eps=0.05)",
};

const state = {
  manifest: null,
  imageCache: new Map(),
  sessions: {
    yolov8n: null,
    yolov8s: null,
    agent: null,
  },
  isRunning: false,
  pendingRun: false,
};

// Offscreen canvases for pixel processing and letterbox
const procCanvas = document.createElement("canvas");
const procCtx = procCanvas.getContext("2d", { willReadFrequently: true });
const cleanCanvas = document.createElement("canvas");
const cleanCtx = cleanCanvas.getContext("2d", { willReadFrequently: true });
const lbCanvas = document.createElement("canvas");
lbCanvas.width = IMG_SIZE;
lbCanvas.height = IMG_SIZE;
const lbCtx = lbCanvas.getContext("2d", { willReadFrequently: true });

// DOM refs
const elStatus = document.getElementById("global-status");
const elFrameSelect = document.getElementById("frame-select");
const elDefenseEnable = document.getElementById("defense-enable");
const elJpegQuality = document.getElementById("jpeg-quality");
const elJpegVal = document.getElementById("jpeg-quality-val");
const elJpegRow = document.getElementById("jpeg-row");
const elDefenseMedian = document.getElementById("defense-median");
const elMedianRow = document.getElementById("median-row");
const elModelNote = document.getElementById("model-load-note");
const elShowRoi = document.getElementById("show-roi");
const elShowZoom = document.getElementById("show-zoom");

const elMainCanvas = document.getElementById("main-canvas");
const mainCtx = elMainCanvas.getContext("2d");
const elBadgeMode = document.getElementById("badge-mode");
const elBadgeLatency = document.getElementById("badge-latency");

const elZoomSection = document.getElementById("zoom-section");
const elZoomPsnr = document.getElementById("zoom-psnr-label");
const elZoomClean = document.getElementById("zoom-clean");
const elZoomPerturbed = document.getElementById("zoom-perturbed");

const elMTargets = document.getElementById("m-targets");
const elMTargetsSub = document.getElementById("m-targets-sub");
const elMPsnr = document.getElementById("m-psnr");
const elMPsnrSub = document.getElementById("m-psnr-sub");
const elMAgent = document.getElementById("m-agent");
const elMAgentSub = document.getElementById("m-agent-sub");
const elMColorbot = document.getElementById("m-colorbot");
const elMColorbotSub = document.getElementById("m-colorbot-sub");
const elMLatency = document.getElementById("m-latency");
const elMLatencySub = document.getElementById("m-latency-sub");

function setStatus(text, kind = "") {
  elStatus.textContent = text;
  elStatus.className = "status-pill" + (kind ? ` ${kind}` : "");
}

function getSelectedRadio(name) {
  const checked = document.querySelector(`input[name="${name}"]:checked`);
  return checked ? checked.value : null;
}

function loadImage(src) {
  if (state.imageCache.has(src)) {
    return Promise.resolve(state.imageCache.get(src));
  }
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      state.imageCache.set(src, img);
      resolve(img);
    };
    img.onerror = () => reject(new Error(`Failed to load image: ${src}`));
    img.src = src;
  });
}

async function ensureSession(key) {
  if (state.sessions[key]) {
    return state.sessions[key];
  }
  const pathMap = {
    yolov8n: "./models/yolov8n.onnx",
    yolov8s: "./models/yolov8s.onnx",
    agent: "./models/cs2_il_agent.onnx",
  };
  if (key === "yolov8s") {
    setStatus("Lazy-loading YOLOv8s (~44 MB)...", "");
    elModelNote.textContent = "Downloading YOLOv8s.onnx (~44 MB) on demand...";
  }
  const session = await ort.InferenceSession.create(pathMap[key], {
    executionProviders: ["wasm"],
  });
  state.sessions[key] = session;
  if (key === "yolov8s") {
    elModelNote.textContent = "YOLOv8s cached in browser memory (Black-Box active).";
  }
  return session;
}

// --- Feature Squeezing (Live JPEG + 3x3 Median Filter in JS/Canvas) ---

function applyJpegCompression(canvas, quality) {
  const dataUrl = canvas.toDataURL("image/jpeg", quality / 100.0);
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      resolve();
    };
    img.onerror = () => reject(new Error("JPEG re-encode failed"));
    img.src = dataUrl;
  });
}

function median9(a) {
  // Fast insertion sort for 9 elements; returns index 4 (median)
  for (let i = 1; i < 9; i++) {
    const v = a[i];
    let j = i - 1;
    while (j >= 0 && a[j] > v) {
      a[j + 1] = a[j];
      j--;
    }
    a[j + 1] = v;
  }
  return a[4];
}

function applyMedian3x3(imageData) {
  const w = imageData.width;
  const h = imageData.height;
  const src = imageData.data;
  const dst = new Uint8ClampedArray(src.length);
  const winR = new Uint8Array(9);
  const winG = new Uint8Array(9);
  const winB = new Uint8Array(9);

  for (let y = 0; y < h; y++) {
    const ym1 = y > 0 ? y - 1 : 0;
    const yp1 = y < h - 1 ? y + 1 : h - 1;
    const rowM1 = ym1 * w;
    const row0 = y * w;
    const rowP1 = yp1 * w;

    for (let x = 0; x < w; x++) {
      const xm1 = x > 0 ? x - 1 : 0;
      const xp1 = x < w - 1 ? x + 1 : w - 1;

      const idx0 = (rowM1 + xm1) * 4;
      const idx1 = (rowM1 + x) * 4;
      const idx2 = (rowM1 + xp1) * 4;
      const idx3 = (row0 + xm1) * 4;
      const idx4 = (row0 + x) * 4;
      const idx5 = (row0 + xp1) * 4;
      const idx6 = (rowP1 + xm1) * 4;
      const idx7 = (rowP1 + x) * 4;
      const idx8 = (rowP1 + xp1) * 4;

      winR[0] = src[idx0]; winR[1] = src[idx1]; winR[2] = src[idx2];
      winR[3] = src[idx3]; winR[4] = src[idx4]; winR[5] = src[idx5];
      winR[6] = src[idx6]; winR[7] = src[idx7]; winR[8] = src[idx8];

      winG[0] = src[idx0 + 1]; winG[1] = src[idx1 + 1]; winG[2] = src[idx2 + 1];
      winG[3] = src[idx3 + 1]; winG[4] = src[idx4 + 1]; winG[5] = src[idx5 + 1];
      winG[6] = src[idx6 + 1]; winG[7] = src[idx7 + 1]; winG[8] = src[idx8 + 1];

      winB[0] = src[idx0 + 2]; winB[1] = src[idx1 + 2]; winB[2] = src[idx2 + 2];
      winB[3] = src[idx3 + 2]; winB[4] = src[idx4 + 2]; winB[5] = src[idx5 + 2];
      winB[6] = src[idx6 + 2]; winB[7] = src[idx7 + 2]; winB[8] = src[idx8 + 2];

      dst[idx4] = median9(winR);
      dst[idx4 + 1] = median9(winG);
      dst[idx4 + 2] = median9(winB);
      dst[idx4 + 3] = 255;
    }
  }
  return new ImageData(dst, w, h);
}

// --- PSNR (Exact RGB MSE) ---

function computePsnr(cleanData, modData, roi = null) {
  const w = cleanData.width;
  const h = cleanData.height;
  const a = cleanData.data;
  const b = modData.data;

  const x1 = roi ? Math.max(0, roi[0]) : 0;
  const y1 = roi ? Math.max(0, roi[1]) : 0;
  const x2 = roi ? Math.min(w, roi[2]) : w;
  const y2 = roi ? Math.min(h, roi[3]) : h;

  let sumSq = 0;
  let count = 0;
  for (let y = y1; y < y2; y++) {
    let idx = (y * w + x1) * 4;
    for (let x = x1; x < x2; x++, idx += 4) {
      const dr = a[idx] - b[idx];
      const dg = a[idx + 1] - b[idx + 1];
      const db = a[idx + 2] - b[idx + 2];
      sumSq += dr * dr + dg * dg + db * db;
      count += 3;
    }
  }
  if (count === 0) return 99.9;
  const mse = sumSq / count;
  if (mse <= 1e-10) return 99.9;
  return 10.0 * Math.log10((255.0 * 255.0) / mse);
}

// --- YOLOv8 ONNX Inference (Letterbox 640x640, pad 114, class 0, NMS 0.45) ---

function computeIoU(a, b) {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  return inter / (areaA + areaB - inter + 1e-9);
}

function nms(boxes, iouThresh) {
  boxes.sort((a, b) => b.conf - a.conf);
  const kept = [];
  for (const box of boxes) {
    let suppress = false;
    for (const k of kept) {
      if (computeIoU(box, k) > iouThresh) {
        suppress = true;
        break;
      }
    }
    if (!suppress) kept.push(box);
  }
  return kept;
}

async function runYolo(session, srcCanvas) {
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const scale = Math.min(IMG_SIZE / w, IMG_SIZE / h);
  const nw = Math.round(w * scale);
  const nh = Math.round(h * scale);
  const padX = Math.floor((IMG_SIZE - nw) / 2);
  const padY = Math.floor((IMG_SIZE - nh) / 2);

  lbCtx.fillStyle = "rgb(114, 114, 114)";
  lbCtx.fillRect(0, 0, IMG_SIZE, IMG_SIZE);
  lbCtx.drawImage(srcCanvas, 0, 0, w, h, padX, padY, nw, nh);

  const rgba = lbCtx.getImageData(0, 0, IMG_SIZE, IMG_SIZE).data;
  const area = IMG_SIZE * IMG_SIZE;
  const inputArr = new Float32Array(3 * area);
  const inv255 = 1.0 / 255.0;

  for (let i = 0; i < area; i++) {
    const p = i * 4;
    inputArr[i] = rgba[p] * inv255;
    inputArr[area + i] = rgba[p + 1] * inv255;
    inputArr[2 * area + i] = rgba[p + 2] * inv255;
  }

  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const tensor = new ort.Tensor("float32", inputArr, [1, 3, IMG_SIZE, IMG_SIZE]);
  const results = await session.run({ [inputName]: tensor });
  const out = results[outputName];
  const data = out.data; // [1, 84, 8400]
  const numAnchors = out.dims[2];
  const clsRowOffset = (4 + TARGET_CLASS_ID) * numAnchors;

  const candidates = [];
  for (let i = 0; i < numAnchors; i++) {
    const conf = data[clsRowOffset + i];
    if (conf < CONF_THRESHOLD) continue;

    const cx = data[i];
    const cy = data[numAnchors + i];
    const bw = data[2 * numAnchors + i];
    const bh = data[3 * numAnchors + i];

    const x1 = Math.max(0, Math.min(w, (cx - bw * 0.5 - padX) / scale));
    const y1 = Math.max(0, Math.min(h, (cy - bh * 0.5 - padY) / scale));
    const x2 = Math.max(0, Math.min(w, (cx + bw * 0.5 - padX) / scale));
    const y2 = Math.max(0, Math.min(h, (cy + bh * 0.5 - padY) / scale));

    candidates.push({ x1, y1, x2, y2, conf });
  }

  return nms(candidates, NMS_IOU_THRESHOLD);
}

function checkRealisticRoiDet(dets, roi, w, h) {
  const [rx1, ry1, rx2, ry2] = roi;
  const roiW = Math.max(1, rx2 - rx1);
  const roiH = Math.max(1, ry2 - ry1);
  let best = null;
  for (const d of dets) {
    const bw = d.x2 - d.x1;
    const bh = d.y2 - d.y1;
    const dcx = (d.x1 + d.x2) * 0.5;
    const dcy = (d.y1 + d.y2) * 0.5;
    if (dcx < rx1 || dcx > rx2 || dcy < ry1 || dcy > ry2) continue;
    if (bw <= 1.35 * roiW && bh <= 1.35 * roiH && bw <= 0.40 * w && bh <= 0.40 * h) {
      if (!best || d.conf > best.conf) best = d;
    }
  }
  return best;
}

// --- CS2ProAimNet ONNX (Exact replica of src/agent.py) ---

function selectClosestTarget(dets, w, h) {
  if (!dets || dets.length === 0) return null;
  const halfW = w * 0.5;
  const halfH = h * 0.5;
  let bestDist = Infinity;
  let bestFeat = null;

  for (const d of dets) {
    const cx = (d.x1 + d.x2) * 0.5;
    const cy = (d.y1 + d.y2) * 0.5;
    const dx = (cx - halfW) / halfW;
    const dy = (cy - halfH) / halfH;
    const distSq = dx * dx + dy * dy;
    if (distSq < bestDist) {
      bestDist = distSq;
      const tw = Math.max(0, (d.x2 - d.x1) / w);
      const th = Math.max(0, (d.y2 - d.y1) / h);
      bestFeat = { dx, dy, tw, th, conf: d.conf, det: d };
    }
  }
  return bestFeat;
}

async function runProAgent(agentSession, dets, w, h) {
  const target = selectClosestTarget(dets, w, h);
  if (!target) {
    return { predYaw: 0, predPitch: 0, shootProb: 0, target: null };
  }
  const stateVec = new Float32Array([
    target.dx, target.dy, target.tw, target.th, target.conf, 0.0, 0.0,
  ]);
  const inputName = agentSession.inputNames[0];
  const outputName = agentSession.outputNames[0];
  const tensor = new ort.Tensor("float32", stateVec, [1, 7]);
  const res = await agentSession.run({ [inputName]: tensor });
  const out = res[outputName].data;
  const predYaw = out[0];
  const predPitch = out[1];
  const logit = Math.max(-20.0, Math.min(20.0, out[2]));
  const shootProb = 1.0 / (1.0 + Math.exp(-logit));
  return { predYaw, predPitch, shootProb, target };
}

// --- Non-AI Colorbot HSV (Exact OpenCV HSV scale H:0-179, S:0-255, V:0-255 + 3x3 Open) ---

function rgbToOpenCvHsv(r, g, b) {
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const diff = max - min;
  const v = max;
  const s = max === 0 ? 0 : Math.round((diff * 255) / max);

  let h = 0;
  if (diff !== 0) {
    if (max === r) {
      h = (60 * (g - b)) / diff;
    } else if (max === g) {
      h = 120 + (60 * (b - r)) / diff;
    } else {
      h = 240 + (60 * (r - g)) / diff;
    }
    if (h < 0) h += 360;
    h = Math.round(h / 2); // OpenCV H in [0, 179]
  }
  return [h, s, v];
}

function evaluateColorbotHsv(imageData, roi, cbCfg) {
  const w = imageData.width;
  const h = imageData.height;
  const data = imageData.data;
  const x1 = Math.max(0, Math.floor(roi[0]));
  const y1 = Math.max(0, Math.floor(roi[1]));
  const x2 = Math.min(w, Math.floor(roi[2]));
  const y2 = Math.min(h, Math.floor(roi[3]));
  const rw = x2 - x1;
  const rh = y2 - y1;
  if (rw <= 0 || rh <= 0) return { trigger: false, ratio: 0 };

  const lo = cbCfg.lower_hsv;
  const hi = cbCfg.upper_hsv;
  const mask = new Uint8Array(rw * rh);

  for (let y = 0; y < rh; y++) {
    for (let x = 0; x < rw; x++) {
      const idx = ((y1 + y) * w + (x1 + x)) * 4;
      const [hv, sv, vv] = rgbToOpenCvHsv(data[idx], data[idx + 1], data[idx + 2]);
      if (
        hv >= lo[0] && hv <= hi[0] &&
        sv >= lo[1] && sv <= hi[1] &&
        vv >= lo[2] && vv <= hi[2]
      ) {
        mask[y * rw + x] = 1;
      }
    }
  }

  // 3x3 Morphological Open (erode then dilate) matching cv2.morphologyEx(MORPH_OPEN, 3x3)
  const eroded = new Uint8Array(rw * rh);
  for (let y = 0; y < rh; y++) {
    for (let x = 0; x < rw; x++) {
      let ok = 1;
      for (let dy = -1; dy <= 1 && ok; dy++) {
        const ny = Math.min(rh - 1, Math.max(0, y + dy));
        for (let dx = -1; dx <= 1; dx++) {
          const nx = Math.min(rw - 1, Math.max(0, x + dx));
          if (mask[ny * rw + nx] === 0) {
            ok = 0;
            break;
          }
        }
      }
      eroded[y * rw + x] = ok;
    }
  }

  let count = 0;
  for (let y = 0; y < rh; y++) {
    for (let x = 0; x < rw; x++) {
      let hit = 0;
      for (let dy = -1; dy <= 1 && !hit; dy++) {
        const ny = Math.min(rh - 1, Math.max(0, y + dy));
        for (let dx = -1; dx <= 1; dx++) {
          const nx = Math.min(rw - 1, Math.max(0, x + dx));
          if (eroded[ny * rw + nx] === 1) {
            hit = 1;
            break;
          }
        }
      }
      if (hit) count++;
    }
  }

  const ratio = count / (rw * rh);
  return { trigger: ratio >= cbCfg.ratio_threshold, ratio };
}

// --- Drawing & UI Rendering ---

function drawMainCanvas(srcCanvas, dets, roi, isHoneypot, showRoi) {
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  elMainCanvas.width = w;
  elMainCanvas.height = h;
  mainCtx.drawImage(srcCanvas, 0, 0);

  if (isHoneypot && showRoi && roi) {
    const [rx1, ry1, rx2, ry2] = roi;
    mainCtx.strokeStyle = "#38bdf8";
    mainCtx.lineWidth = 1.5;
    mainCtx.strokeRect(rx1, ry1, rx2 - rx1, ry2 - ry1);
    mainCtx.font = "600 12px ui-monospace, monospace";
    mainCtx.fillStyle = "#38bdf8";
    mainCtx.fillText("HONEYPOT ROI", rx1, Math.max(14, ry1 - 5));
  }

  mainCtx.font = "600 13px ui-monospace, monospace";
  for (const d of dets) {
    let isFake = false;
    if (isHoneypot && roi) {
      const dcx = (d.x1 + d.x2) * 0.5;
      const dcy = (d.y1 + d.y2) * 0.5;
      isFake = dcx >= roi[0] && dcx <= roi[2] && dcy >= roi[1] && dcy <= roi[3];
    }
    const color = isFake ? "#ef4444" : "#22c55e";
    const label = isFake ? `FAKE person ${d.conf.toFixed(2)}` : `person ${d.conf.toFixed(2)}`;

    mainCtx.strokeStyle = color;
    mainCtx.lineWidth = 2;
    mainCtx.strokeRect(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1);

    const textW = mainCtx.measureText(label).width;
    const tx = Math.min(Math.max(4, d.x1), Math.max(4, w - textW - 10));
    const ty = Math.max(20, d.y1 - 4);
    mainCtx.fillStyle = color;
    mainCtx.fillRect(tx - 3, ty - 14, textW + 6, 17);
    mainCtx.fillStyle = "#ffffff";
    mainCtx.fillText(label, tx, ty - 1);
  }

  // Subtle center crosshair
  const cx = w * 0.5;
  const cy = h * 0.5;
  mainCtx.strokeStyle = "rgba(255, 255, 255, 0.85)";
  mainCtx.lineWidth = 1;
  mainCtx.beginPath();
  mainCtx.moveTo(cx - 8, cy);
  mainCtx.lineTo(cx + 8, cy);
  mainCtx.moveTo(cx, cy - 8);
  mainCtx.lineTo(cx, cy + 8);
  mainCtx.stroke();
}

function drawRoiZoom(cleanImg, pertImg, roi, roiPsnr) {
  const [x1, y1, x2, y2] = roi;
  const pad = 16;
  const zx1 = Math.max(0, x1 - pad);
  const zy1 = Math.max(0, y1 - pad);
  const zx2 = Math.min(cleanImg.width, x2 + pad);
  const zy2 = Math.min(cleanImg.height, y2 + pad);
  const zw = zx2 - zx1;
  const zh = zy2 - zy1;

  for (const [canvasEl, srcImg] of [[elZoomClean, cleanImg], [elZoomPerturbed, pertImg]]) {
    canvasEl.width = zw * 2;
    canvasEl.height = zh * 2;
    const ctx = canvasEl.getContext("2d");
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(srcImg, zx1, zy1, zw, zh, 0, 0, zw * 2, zh * 2);
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1.5;
    ctx.strokeRect((x1 - zx1) * 2, (y1 - zy1) * 2, (x2 - x1) * 2, (y2 - y1) * 2);
  }
  elZoomPsnr.textContent = `ROI PSNR: ${roiPsnr.toFixed(2)} dB`;
}

// --- Main Evaluation Pipeline ---

async function evaluateCurrentState() {
  if (state.isRunning) {
    state.pendingRun = true;
    return;
  }
  state.isRunning = true;
  state.pendingRun = false;

  try {
    const t0 = performance.now();
    const frameId = elFrameSelect.value;
    const mode = getSelectedRadio("attack-mode");
    const visionKey = getSelectedRadio("vision-model");
    const defenseEnabled = elDefenseEnable.checked;
    const jpegQuality = parseInt(elJpegQuality.value, 10);
    const medianEnabled = elDefenseMedian.checked;
    const showRoi = elShowRoi.checked;
    const showZoom = elShowZoom.checked;

    const frameEntry = state.manifest.frames.find((f) => f.id === frameId);
    const roi = frameEntry.roi;
    const isHoneypot = mode === "hp_standard" || mode === "hp_bpda";

    setStatus(`Running ${visionKey.toUpperCase()} + ONNX...`, "");

    const [cleanImg, activeImg, yoloSession, agentSession] = await Promise.all([
      loadImage(`./assets/${frameEntry.files.clean}`),
      loadImage(`./assets/${frameEntry.files[mode]}`),
      ensureSession(visionKey),
      ensureSession("agent"),
    ]);

    const w = cleanImg.width;
    const h = cleanImg.height;
    cleanCanvas.width = w;
    cleanCanvas.height = h;
    cleanCtx.drawImage(cleanImg, 0, 0);
    const cleanImgData = cleanCtx.getImageData(0, 0, w, h);

    procCanvas.width = w;
    procCanvas.height = h;
    procCtx.drawImage(activeImg, 0, 0);
    const preSqueezeData = procCtx.getImageData(0, 0, w, h);

    // Compute exact PSNR between clean and perturbed (pre-squeezing)
    const fullPsnr = computePsnr(cleanImgData, preSqueezeData, null);
    const roiPsnr = isHoneypot ? computePsnr(cleanImgData, preSqueezeData, roi) : null;

    // Live Feature Squeezing in JS/Canvas
    if (defenseEnabled) {
      await applyJpegCompression(procCanvas, jpegQuality);
      if (medianEnabled) {
        const sqData = procCtx.getImageData(0, 0, w, h);
        const medData = applyMedian3x3(sqData);
        procCtx.putImageData(medData, 0, 0);
      }
    }
    const postDefenseData = procCtx.getImageData(0, 0, w, h);

    // Run YOLO on processed frame (and on clean frame if PGD for disruption comparison)
    const dets = await runYolo(yoloSession, procCanvas);
    let cleanDets = null;
    if (mode === "pgd") {
      cleanDets = await runYolo(yoloSession, cleanCanvas);
    }

    // Run CS2ProAimNet ONNX
    const agentRes = await runProAgent(agentSession, dets, w, h);
    const fakeDet = isHoneypot ? checkRealisticRoiDet(dets, roi, w, h) : null;
    let agentStatus = "NORMAL";
    let agentClass = "status-ok";
    let displayAgent = agentRes;

    if (isHoneypot && fakeDet) {
      agentStatus = "BAITED TO HONEYPOT";
      agentClass = "status-alert";
      displayAgent = await runProAgent(agentSession, [fakeDet], w, h);
    } else if (mode === "pgd" && cleanDets) {
      const cleanAgent = await runProAgent(agentSession, cleanDets, w, h);
      const suppressed = dets.length < cleanDets.length || (cleanAgent.shootProb >= SHOOT_THRESHOLD && agentRes.shootProb < SHOOT_THRESHOLD);
      if (suppressed) {
        agentStatus = "DISRUPTED";
        agentClass = "status-warn";
      }
    }

    // Non-AI Colorbot HSV (simulated target-crossing)
    let cbRoi = roi;
    let cbContext = "Honeypot ROI";
    if (!isHoneypot) {
      const refDets = cleanDets && cleanDets.length > 0 ? cleanDets : dets;
      if (refDets.length > 0) {
        const d0 = refDets[0];
        cbRoi = [d0.x1, d0.y1, d0.x2, d0.y2];
        cbContext = "Target ROI";
      } else {
        cbRoi = [w * 0.5 - 24, h * 0.5 - 24, w * 0.5 + 24, h * 0.5 + 24];
        cbContext = "Crosshair";
      }
    }
    const cbRes = evaluateColorbotHsv(postDefenseData, cbRoi, state.manifest.colorbot);

    const elapsedMs = performance.now() - t0;

    // Draw outputs
    drawMainCanvas(procCanvas, dets, roi, isHoneypot, showRoi);

    if (isHoneypot && showZoom) {
      elZoomSection.classList.remove("hidden");
      drawRoiZoom(cleanImg, activeImg, roi, roiPsnr);
    } else {
      elZoomSection.classList.add("hidden");
    }

    // Update badges & telemetry cards
    elBadgeMode.textContent = `Mode: ${MODE_LABELS[mode]}`;
    elBadgeLatency.textContent = `Latency: ${elapsedMs.toFixed(0)} ms`;

    const meanConf = dets.length > 0 ? dets.reduce((s, d) => s + d.conf, 0) / dets.length : 0;
    const fakeTag = isHoneypot ? (fakeDet ? " (FAKE TRIGGERED)" : " (No Fake)") : "";
    elMTargets.textContent = `${dets.length}${fakeTag}`;
    elMTargets.className = "metric-value" + (fakeDet ? " status-alert" : "");
    elMTargetsSub.textContent =
      mode === "pgd" && cleanDets
        ? `Clean: ${cleanDets.length} | Mean conf: ${meanConf.toFixed(2)}`
        : `Mean conf: ${meanConf.toFixed(2)}`;

    elMPsnr.textContent = fullPsnr >= 99.0 ? "INF (Clean)" : `${fullPsnr.toFixed(2)} dB`;
    elMPsnrSub.textContent = roiPsnr !== null ? `ROI PSNR: ${roiPsnr.toFixed(2)} dB` : "Full-frame PSNR";

    elMAgent.textContent = agentStatus;
    elMAgent.className = `metric-value ${agentClass}`;
    elMAgentSub.textContent = `Aim (${displayAgent.predYaw.toFixed(2)}, ${displayAgent.predPitch.toFixed(2)}) | Shoot ${(displayAgent.shootProb * 100).toFixed(1)}%`;

    elMColorbot.textContent = cbRes.trigger ? "FIRE" : "HOLD";
    elMColorbot.className = "metric-value " + (cbRes.trigger ? "status-warn" : "status-ok");
    elMColorbotSub.textContent = `${cbContext} | HSV ${(cbRes.ratio * 100).toFixed(1)}%`;

    elMLatency.textContent = `${elapsedMs.toFixed(0)} ms`;
    const defTxt = defenseEnabled
      ? `JPEG ${jpegQuality}${medianEnabled ? " + Med3x3" : ""}`
      : "No Defense";
    elMLatencySub.textContent = `${visionKey.toUpperCase()} | ${defTxt}`;

    setStatus("Ready (Client-Side WASM)", "ready");
  } catch (err) {
    console.error(err);
    setStatus(`Error: ${err.message}`, "error");
  } finally {
    state.isRunning = false;
    if (state.pendingRun) {
      evaluateCurrentState();
    }
  }
}

function syncDefenseControls() {
  const enabled = elDefenseEnable.checked;
  elJpegRow.classList.toggle("disabled-block", !enabled);
  elMedianRow.classList.toggle("disabled-block", !enabled);
  elJpegVal.textContent = elJpegQuality.value;
}

async function init() {
  try {
    setStatus("Loading manifest & YOLOv8n...", "");
    const resp = await fetch("./assets/manifest.json");
    if (!resp.ok) throw new Error(`manifest.json HTTP ${resp.status}`);
    state.manifest = await resp.json();

    for (const f of state.manifest.frames) {
      const opt = document.createElement("option");
      opt.value = f.id;
      opt.textContent = f.label;
      elFrameSelect.appendChild(opt);
    }
    elFrameSelect.value = state.manifest.default_frame_id || state.manifest.frames[0].id;

    syncDefenseControls();

    // Wire events
    elFrameSelect.addEventListener("change", evaluateCurrentState);
    document.querySelectorAll('input[name="attack-mode"]').forEach((r) =>
      r.addEventListener("change", evaluateCurrentState)
    );
    document.querySelectorAll('input[name="vision-model"]').forEach((r) =>
      r.addEventListener("change", evaluateCurrentState)
    );
    elDefenseEnable.addEventListener("change", () => {
      syncDefenseControls();
      evaluateCurrentState();
    });
    elJpegQuality.addEventListener("input", () => {
      elJpegVal.textContent = elJpegQuality.value;
    });
    elJpegQuality.addEventListener("change", evaluateCurrentState);
    elDefenseMedian.addEventListener("change", evaluateCurrentState);
    elShowRoi.addEventListener("change", evaluateCurrentState);
    elShowZoom.addEventListener("change", evaluateCurrentState);

    // Preload YOLOv8n + CS2ProAimNet at startup (YOLOv8s stays lazy-loaded)
    await Promise.all([ensureSession("yolov8n"), ensureSession("agent")]);
    await evaluateCurrentState();
  } catch (err) {
    console.error(err);
    setStatus(`Init Error: ${err.message}`, "error");
  }
}

init();
