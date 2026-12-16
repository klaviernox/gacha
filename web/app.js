(() => {
  "use strict";

  const PALETTE = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2", "#db2777", "#4f46e5", "#0f766e"];

  // ==================== Worker Bridge ====================
  const worker = new Worker("worker.js");
  let nextTaskId = 1;
  let workerReady = false;
  let workerBusy = false;
  const pendingTasks = new Map();

  const $ = (id) => document.getElementById(id);

  function setStatus(mode, text) {
    const dot = $("workerDot");
    dot.className = `dot dot-${mode}`;
    $("workerStatusText").textContent = text;
  }

  function showError(msg) {
    const el = $("errorBanner");
    if (!msg) {
      el.hidden = true;
      el.textContent = "";
      return;
    }
    el.textContent = msg;
    el.hidden = false;
  }

  function updateProgress(show, stage = "", pct = 0, best = null) {
    const wrap = $("progressWrap");
    wrap.hidden = !show;
    if (!show) return;
    const p = Math.max(0, Math.min(100, Math.round(pct * 100)));
    const bestTxt = Number.isFinite(best) ? ` (best: ${formatNum(best)})` : "";
    $("progressStage").textContent = `${stage}${bestTxt}`;
    $("progressPct").textContent = `${p}%`;
    $("progressFill").style.width = `${p}%`;
  }

  function formatNum(v) {
    if (!Number.isFinite(v)) return "-";
    if (v === 0) return "0";
    const abs = Math.abs(v);
    if (abs < 1e-3 || abs >= 1e5) return v.toExponential(3);
    if (Number.isInteger(v)) return String(v);
    return v.toFixed(3);
  }

  function parseSeed(id, fallback = 42) {
    const v = parseInt($(id).value, 10);
    return Number.isFinite(v) && v >= 0 ? v : fallback;
  }

  function runWorkerTask(action, payload) {
    if (workerBusy) {
      return Promise.reject(new Error("Solver is currently running; please wait."));
    }
    showError("");
    workerBusy = true;
    setStatus("busy", "Computing in WASM Worker...");
    updateProgress(true, action, 0.02, NaN);

    const id = nextTaskId++;
    return new Promise((resolve, reject) => {
      pendingTasks.set(id, { resolve, reject });
      worker.postMessage({ id, action, payload });
    }).finally(() => {
      workerBusy = false;
      if (workerReady) {
        setStatus("ready", "WASM Ready");
      }
      updateProgress(false);
    });
  }

  worker.onmessage = (event) => {
    const msg = event.data;
    if (msg.type === "ready") {
      workerReady = true;
      setStatus("ready", "WASM Ready");
      runGridSolve();
      return;
    }
    if (msg.type === "fatal") {
      setStatus("error", "WASM Load Error");
      showError(`Failed to initialize WebAssembly module: ${msg.error}`);
      return;
    }
    if (msg.type === "progress") {
      updateProgress(true, msg.stage, msg.progress, msg.bestScore);
      return;
    }
    const pending = pendingTasks.get(msg.id);
    if (!pending) return;
    pendingTasks.delete(msg.id);
    if (msg.type === "error") {
      pending.reject(new Error(msg.error));
    } else if (msg.type === "result") {
      pending.resolve(msg.data);
    }
  };

  worker.onerror = (err) => {
    workerBusy = false;
    setStatus("error", "WASM Worker Error");
    updateProgress(false);
    const message = err?.message || "WebAssembly worker crashed unexpectedly.";
    showError(message);
    for (const [, pending] of pendingTasks) {
      pending.reject(new Error(message));
    }
    pendingTasks.clear();
  };

  function downloadSvg(filename, svgPayload) {
    runWorkerTask("exportSvg", svgPayload)
      .then((res) => {
        const blob = new Blob([res.svg], { type: "image/svg+xml;charset=utf-8" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
      })
      .catch((err) => showError(err.message));
  }

  function canvasCoords(canvas, clientX, clientY) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((clientX - rect.left) * canvas.width) / rect.width,
      y: ((clientY - rect.top) * canvas.height) / rect.height,
    };
  }

  // ==================== Shared Convergence Plotter ====================
  function drawConvergenceChart(canvas, seriesList, options = {}) {
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, W, H);

    const padL = 56, padR = 16, padT = 18, padB = 30;
    const pw = W - padL - padR;
    const ph = H - padT - padB;
    ctx.fillStyle = "#f8fafc";
    ctx.strokeStyle = "#cbd5e1";
    ctx.fillRect(padL, padT, pw, ph);
    ctx.strokeRect(padL, padT, pw, ph);

    const valid = seriesList.filter((s) => s.values && s.values.length > 0);
    if (valid.length === 0) {
      ctx.fillStyle = "#64748b";
      ctx.font = "12px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Run a benchmark to view convergence history", padL + pw / 2, padT + ph / 2);
      return;
    }

    const logY = Boolean(options.logY);
    const toVal = (v) => (logY ? Math.log10(Math.max(1e-16, v)) : v);
    let yMin = Infinity, yMax = -Infinity, maxLen = 1;
    for (const s of valid) {
      maxLen = Math.max(maxLen, s.values.length);
      for (const v of s.values) {
        const tv = toVal(v);
        if (Number.isFinite(tv)) {
          yMin = Math.min(yMin, tv);
          yMax = Math.max(yMax, tv);
        }
      }
    }
    if (!Number.isFinite(yMin) || yMin === yMax) {
      yMin -= 1;
      yMax += 1;
    }
    const ySpan = yMax - yMin;
    yMin -= ySpan * 0.05;
    yMax += ySpan * 0.05;

    const mapX = (idx, len) => padL + (len <= 1 ? pw / 2 : (idx / (len - 1)) * pw);
    const mapY = (raw) => {
      const tv = toVal(raw);
      return padT + ph - ((tv - yMin) / (yMax - yMin)) * ph;
    };

    ctx.strokeStyle = "#e2e8f0";
    ctx.font = "10.5px sans-serif";
    ctx.fillStyle = "#475569";
    for (let t = 0; t <= 4; ++t) {
      const frac = t / 4;
      const py = padT + ph - frac * ph;
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + pw, py);
      ctx.stroke();
      const rawTick = logY ? Math.pow(10, yMin + frac * (yMax - yMin)) : yMin + frac * (yMax - yMin);
      ctx.textAlign = "right";
      ctx.fillText(formatNum(rawTick), padL - 6, py + 3.5);
    }

    valid.forEach((s, idx) => {
      ctx.strokeStyle = s.color || PALETTE[idx % PALETTE.length];
      ctx.lineWidth = 2;
      ctx.beginPath();
      s.values.forEach((v, i) => {
        const px = mapX(i, s.values.length);
        const py = mapY(v);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    });

    if (typeof options.cursorFrac === "number" && options.cursorFrac >= 0) {
      const cx = padL + Math.max(0, Math.min(1, options.cursorFrac)) * pw;
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(cx, padT);
      ctx.lineTo(cx, padT + ph);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Compact legend top-right
    const lx = padL + pw - 118;
    const ly = padT + 8;
    ctx.fillStyle = "rgba(255,255,255,0.9)";
    ctx.strokeStyle = "#cbd5e1";
    ctx.fillRect(lx, ly, 112, 8 + valid.length * 15);
    ctx.strokeRect(lx, ly, 112, 8 + valid.length * 15);
    ctx.font = "10.5px sans-serif";
    ctx.textAlign = "left";
    valid.forEach((s, i) => {
      const color = s.color || PALETTE[i % PALETTE.length];
      ctx.fillStyle = color;
      ctx.fillRect(lx + 6, ly + 8 + i * 15, 12, 3);
      ctx.fillStyle = "#1e293b";
      ctx.fillText(s.label, lx + 22, ly + 13 + i * 15);
    });
  }

  // ==================== Navigation Tabs ====================
  const visitedTabs = new Set(["grid"]);
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const tab = btn.dataset.tab;
      $(`tab-${tab}`).classList.add("active");

      if (!visitedTabs.has(tab) && workerReady && !workerBusy) {
        visitedTabs.add(tab);
        if (tab === "tsp") runTspSolve();
        if (tab === "continuous") runContinuousTab();
      }
    });
  });

  // ==================== TAB 1: GRID ROUTING ====================
  const gridState = {
    rows: 11,
    cols: 11,
    cells: [],
    start: [0, 0],
    goal: [10, 10],
    keypoints: [],
    brush: "wall",
    painting: false,
    result: null,
    selectedParetoIdx: 0,
    overlayTop: true,
  };

  function setGridPreset(kind) {
    if (kind === "benchmark") {
      const layout = [
        "....#......",
        ".##.#.##...",
        ".#..H....#.",
        ".#.####..#.",
        "....H..H...",
        "###.#.####.",
        "....#....H.",
        ".#####.###.",
        ".H.........",
        "...###.###.",
        "......H....",
      ];
      gridState.rows = 11;
      gridState.cols = 11;
      $("gridSizeSelect").value = "11";
      gridState.cells = layout.map((r) => r.split(""));
      gridState.start = [0, 0];
      gridState.goal = [10, 10];
      gridState.keypoints = [[0, 8], [4, 1], [2, 6], [6, 2], [8, 8], [10, 1]];
    } else if (kind === "hazard") {
      const n = 15;
      gridState.rows = n;
      gridState.cols = n;
      $("gridSizeSelect").value = "15";
      gridState.cells = Array.from({ length: n }, () => Array(n).fill("."));
      for (let i = 2; i < 12; ++i) {
        gridState.cells[i][4] = i % 3 === 0 ? "H" : "#";
        gridState.cells[14 - i][10] = i % 2 === 0 ? "H" : "#";
      }
      gridState.cells[7][7] = "H";
      gridState.cells[3][7] = "H";
      gridState.cells[11][7] = "H";
      gridState.start = [0, 0];
      gridState.goal = [14, 14];
      gridState.keypoints = [[1, 12], [7, 2], [13, 3], [8, 12]];
    } else if (kind === "open") {
      const n = parseInt($("gridSizeSelect").value, 10) || 11;
      gridState.rows = n;
      gridState.cols = n;
      gridState.cells = Array.from({ length: n }, () => Array(n).fill("."));
      gridState.start = [0, 0];
      gridState.goal = [n - 1, n - 1];
      gridState.keypoints = [
        [1, n - 2],
        [Math.floor(n / 2), Math.floor(n / 2)],
        [n - 2, 1],
      ];
    } else if (kind === "random") {
      const n = 15;
      gridState.rows = n;
      gridState.cols = n;
      $("gridSizeSelect").value = "15";
      gridState.cells = Array.from({ length: n }, (_, r) =>
        Array.from({ length: n }, (__, c) => {
          if ((r === 0 && c === 0) || (r === n - 1 && c === n - 1)) return ".";
          const roll = Math.random();
          if (roll < 0.2) return "#";
          if (roll < 0.28) return "H";
          return ".";
        })
      );
      gridState.start = [0, 0];
      gridState.goal = [n - 1, n - 1];
      gridState.keypoints = [[1, 13], [7, 7], [13, 1]];
      for (const [kr, kc] of gridState.keypoints) gridState.cells[kr][kc] = ".";
    }
    gridState.result = null;
    $("btnExportGridSvg").disabled = true;
    gridState.result = null;
    $("btnExportGridSvg").disabled = true;
    drawGridCanvas();
  }

  function resizeGrid(n) {
    gridState.rows = n;
    gridState.cols = n;
    gridState.cells = Array.from({ length: n }, () => Array(n).fill("."));
    gridState.start = [0, 0];
    gridState.goal = [n - 1, n - 1];
    gridState.keypoints = [[1, n - 2], [n - 2, 1]];
    gridState.result = null;
    $("btnExportGridSvg").disabled = true;
    gridState.result = null;
    $("btnExportGridSvg").disabled = true;
    drawGridCanvas();
  }

  function getSelectedGridPaths() {
    const res = gridState.result;
    if (!res || !res.solvable || !res.solutions || res.solutions.length === 0) return [];
    if (gridState.overlayTop && res.solutions.length > 1) {
      const idxs = [];
      const addUniq = (i) => {
        if (!idxs.includes(i) && i >= 0 && i < res.solutions.length) idxs.push(i);
      };
      addUniq(0);
      let bestHaz = 0, bestJunc = 0;
      res.solutions.forEach((s, i) => {
        if (s.objectives.length >= 2 && s.objectives[1] < res.solutions[bestHaz].objectives[1]) bestHaz = i;
        if (s.objectives.length >= 3 && s.objectives[2] < res.solutions[bestJunc].objectives[2]) bestJunc = i;
      });
      addUniq(bestHaz);
      addUniq(bestJunc);
      addUniq(Math.floor(res.solutions.length / 2));
      return idxs.slice(0, 4).map((idx, c) => ({
        idx,
        sol: res.solutions[idx],
        color: PALETTE[c % PALETTE.length],
      }));
    }
    const idx = Math.min(gridState.selectedParetoIdx, res.solutions.length - 1);
    return [{ idx, sol: res.solutions[idx], color: PALETTE[0] }];
  }

  function drawGridCanvas() {
    const canvas = $("gridCanvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    const pad = 16;
    const cellSz = Math.floor(Math.min(W - pad * 2, H - pad * 2) / Math.max(gridState.rows, gridState.cols));
    const ox = (W - cellSz * gridState.cols) / 2;
    const oy = (H - cellSz * gridState.rows) / 2;

    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, W, H);

    for (let r = 0; r < gridState.rows; ++r) {
      for (let c = 0; c < gridState.cols; ++c) {
        const ch = gridState.cells[r][c];
        const x = ox + c * cellSz;
        const y = oy + r * cellSz;
        if (ch === "#") {
          ctx.fillStyle = "#334155";
          ctx.strokeStyle = "#1e293b";
        } else if (ch === "H") {
          ctx.fillStyle = "#fee2e2";
          ctx.strokeStyle = "#fca5a5";
        } else {
          ctx.fillStyle = "#f8fafc";
          ctx.strokeStyle = "#cbd5e1";
        }
        ctx.fillRect(x, y, cellSz, cellSz);
        ctx.strokeRect(x, y, cellSz, cellSz);

        if (ch === "H") {
          ctx.fillStyle = "#b91c1c";
          ctx.font = `600 ${Math.max(9, Math.floor(cellSz * 0.34))}px sans-serif`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText("H", x + cellSz / 2, y + cellSz / 2);
        }
      }
    }

    const activePaths = getSelectedGridPaths();
    activePaths.forEach((item, k) => {
      const cells = item.sol.path;
      if (!cells || cells.length < 2) return;
      const offset = activePaths.length === 1 ? 0 : (k - (activePaths.length - 1) / 2) * Math.max(2, cellSz * 0.08);
      ctx.strokeStyle = item.color;
      ctx.lineWidth = Math.max(2.5, cellSz * 0.14);
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.globalAlpha = 0.88;
      ctx.beginPath();
      cells.forEach(([r, c], i) => {
        const px = ox + (c + 0.5) * cellSz + offset;
        const py = oy + (r + 0.5) * cellSz + offset;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.globalAlpha = 1.0;
    });

    const drawMarker = ([r, c], fill, label) => {
      const cx = ox + (c + 0.5) * cellSz;
      const cy = oy + (r + 0.5) * cellSz;
      const rad = Math.max(6, cellSz * 0.31);
      ctx.beginPath();
      ctx.arc(cx, cy, rad, 0, Math.PI * 2);
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.lineWidth = 1.8;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();
      ctx.fillStyle = "#ffffff";
      ctx.font = `700 ${Math.max(9, Math.floor(rad * 0.95))}px sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, cx, cy + 0.5);
    };

    gridState.keypoints.forEach((kp) => drawMarker(kp, "#f59e0b", "K"));
    drawMarker(gridState.start, "#10b981", "S");
    drawMarker(gridState.goal, "#4f46e5", "G");
  }

  function applyBrushAt(clientX, clientY, isMove) {
    const canvas = $("gridCanvas");
    const pt = canvasCoords(canvas, clientX, clientY);
    const pad = 16;
    const cellSz = Math.floor(Math.min(canvas.width - pad * 2, canvas.height - pad * 2) / Math.max(gridState.rows, gridState.cols));
    const ox = (canvas.width - cellSz * gridState.cols) / 2;
    const oy = (canvas.height - cellSz * gridState.rows) / 2;
    const c = Math.floor((pt.x - ox) / cellSz);
    const r = Math.floor((pt.y - oy) / cellSz);
    if (r < 0 || r >= gridState.rows || c < 0 || c >= gridState.cols) return;

    const sameAsStart = r === gridState.start[0] && c === gridState.start[1];
    const sameAsGoal = r === gridState.goal[0] && c === gridState.goal[1];

    if (gridState.brush === "start") {
      if (!sameAsGoal) {
        gridState.start = [r, c];
        gridState.cells[r][c] = ".";
        gridState.keypoints = gridState.keypoints.filter(([kr, kc]) => kr !== r || kc !== c);
      }
    } else if (gridState.brush === "goal") {
      if (!sameAsStart) {
        gridState.goal = [r, c];
        gridState.cells[r][c] = ".";
        gridState.keypoints = gridState.keypoints.filter(([kr, kc]) => kr !== r || kc !== c);
      }
    } else if (gridState.brush === "keypoint" && !isMove) {
      if (!sameAsStart && !sameAsGoal) {
        gridState.cells[r][c] = ".";
        const idx = gridState.keypoints.findIndex(([kr, kc]) => kr === r && kc === c);
        if (idx >= 0) gridState.keypoints.splice(idx, 1);
        else gridState.keypoints.push([r, c]);
      }
    } else if (gridState.brush === "wall") {
      if (!sameAsStart && !sameAsGoal) {
        gridState.cells[r][c] = "#";
        gridState.keypoints = gridState.keypoints.filter(([kr, kc]) => kr !== r || kc !== c);
      }
    } else if (gridState.brush === "hazard") {
      if (!sameAsStart && !sameAsGoal) {
        gridState.cells[r][c] = "H";
      }
    } else if (gridState.brush === "erase") {
      gridState.cells[r][c] = ".";
      gridState.keypoints = gridState.keypoints.filter(([kr, kc]) => kr !== r || kc !== c);
    }

    gridState.result = null;
    $("btnExportGridSvg").disabled = true;
    drawGridCanvas();
  }

  $("gridCanvas").addEventListener("mousedown", (e) => {
    gridState.painting = true;
    applyBrushAt(e.clientX, e.clientY, false);
  });
  window.addEventListener("mouseup", () => {
    gridState.painting = false;
  });
  $("gridCanvas").addEventListener("mousemove", (e) => {
    const canvas = $("gridCanvas");
    const pt = canvasCoords(canvas, e.clientX, e.clientY);
    const pad = 16;
    const cellSz = Math.floor(Math.min(canvas.width - pad * 2, canvas.height - pad * 2) / Math.max(gridState.rows, gridState.cols));
    const ox = (canvas.width - cellSz * gridState.cols) / 2;
    const oy = (canvas.height - cellSz * gridState.rows) / 2;
    const c = Math.floor((pt.x - ox) / cellSz);
    const r = Math.floor((pt.y - oy) / cellSz);
    if (r >= 0 && r < gridState.rows && c >= 0 && c < gridState.cols) {
      const ch = gridState.cells[r][c];
      const lbl = ch === "#" ? "Obstacle" : ch === "H" ? "Hazard" : "Free";
      $("gridHoverInfo").textContent = `Cell (${r}, ${c}) — ${lbl}`;
    }
    if (gridState.painting && (gridState.brush === "wall" || gridState.brush === "hazard" || gridState.brush === "erase")) {
      applyBrushAt(e.clientX, e.clientY, true);
    }
  });

  document.querySelectorAll("#gridBrushes .brush-btn").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#gridBrushes .brush-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      gridState.brush = b.dataset.brush;
    });
  });

  $("gridPresetBench").addEventListener("click", () => setGridPreset("benchmark"));
  $("gridPresetHazard").addEventListener("click", () => setGridPreset("hazard"));
  $("gridPresetOpen").addEventListener("click", () => setGridPreset("open"));
  $("gridPresetRandom").addEventListener("click", () => setGridPreset("random"));
  $("gridSizeSelect").addEventListener("change", (e) => resizeGrid(parseInt(e.target.value, 10)));
  $("gridOverlayTop").addEventListener("change", (e) => {
    gridState.overlayTop = e.target.checked;
    gridState.result = null;
    $("btnExportGridSvg").disabled = true;
    drawGridCanvas();
  });

  function renderGridResults(res) {
    gridState.result = res;
    gridState.selectedParetoIdx = 0;
    $("btnExportGridSvg").disabled = !res.solvable;

    if (!res.solvable) {
      $("gridMetrics").innerHTML = `<strong>Unsolvable:</strong> Goal or a mandatory keypoint is unreachable.`;
    } else {
      $("gridMetrics").innerHTML =
        `<strong>Solved in ${res.time_ms.toFixed(2)} ms</strong> · Pareto front: <strong>${res.solutions.length}</strong> · ` +
        `Tarjan reduced graph: <strong>${res.reduced_nodes}</strong> nodes, <strong>${res.expansions}</strong> expansions` +
        (res.completed ? "" : " (capped)");
    }

    const ptBody = document.querySelector("#gridParetoTable tbody");
    ptBody.innerHTML = "";
    (res.solutions || []).forEach((s, idx) => {
      const tr = document.createElement("tr");
      if (idx === 0) tr.classList.add("selected");
      const objs = s.objectives || [];
      tr.innerHTML = `<td>#${idx + 1}</td><td>${Math.round(objs[0] ?? 0)}</td><td>${Math.round(objs[1] ?? 0)}</td><td>${Math.round(objs[2] ?? 0)}</td>`;
      tr.addEventListener("click", () => {
        gridState.selectedParetoIdx = idx;
        gridState.overlayTop = false;
        $("gridOverlayTop").checked = false;
        ptBody.querySelectorAll("tr").forEach((r) => r.classList.remove("selected"));
        tr.classList.add("selected");
        drawGridCanvas();
      });
      ptBody.appendChild(tr);
    });

    const ctBody = document.querySelector("#gridCompareTable tbody");
    ctBody.innerHTML = "";
    const convSeries = [];
    if (res.solvable && res.solutions.length > 0) {
      const trExact = document.createElement("tr");
      trExact.innerHTML = `<td>GridMOAStar (Exact)</td><td>${Math.round(res.solutions[0].objectives[0])}</td><td>${res.time_ms.toFixed(2)}</td>`;
      ctBody.appendChild(trExact);
    }
    (res.comparisons || []).forEach((c, idx) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${c.solver}</td><td>${c.cost}</td><td>${c.time_ms.toFixed(2)}</td>`;
      ctBody.appendChild(tr);
      if (c.history && c.history.length > 0) {
        convSeries.push({ label: c.solver, values: c.history, color: PALETTE[(idx + 1) % PALETTE.length] });
      }
    });
    drawConvergenceChart($("gridConvCanvas"), convSeries, { logY: false });
    gridState.result = null;
    $("btnExportGridSvg").disabled = true;
    drawGridCanvas();
  }

  function runGridSolve() {
    const payload = {
      rows: gridState.rows,
      cols: gridState.cols,
      grid: gridState.cells.map((r) => r.join("")),
      start: gridState.start,
      goal: gridState.goal,
      keypoints: gridState.keypoints,
      multi_objective: $("gridMultiObj").checked,
      compare_heuristics: $("gridCompareHeur").checked,
      max_expansions: parseInt($("gridMaxExp").value, 10) || 0,
      max_paths_per_group: 1,
      epochs: parseInt($("gridEpochs").value, 10) || 180,
      seed: parseSeed("gridSeed", 42),
    };
    runWorkerTask("solveGrid", payload)
      .then(renderGridResults)
      .catch((err) => showError(err.message));
  }

  $("btnRunGrid").addEventListener("click", runGridSolve);
  $("btnExportGridSvg").addEventListener("click", () => {
    const paths = getSelectedGridPaths().map((item) => {
      const o = item.sol.objectives;
      const lbl = o.length >= 3
        ? `len=${Math.round(o[0])}, haz=${Math.round(o[1])}, junc=${Math.round(o[2])}`
        : `len=${Math.round(o[0] ?? 0)}`;
      return { label: lbl, color: item.color, cells: item.sol.path };
    });
    downloadSvg("gacha_grid.svg", {
      kind: "grid",
      rows: gridState.rows,
      cols: gridState.cols,
      grid: gridState.cells.map((r) => r.join("")),
      start: gridState.start,
      goal: gridState.goal,
      keypoints: gridState.keypoints,
      paths,
      title: `GridMOAStar (${gridState.rows}x${gridState.cols}, ${gridState.keypoints.length} Keypoints)`,
    });
  });

  // ==================== TAB 2: TSP ARENA ====================
  const tspState = {
    cities: [],
    dragIdx: -1,
    result: null,
    activeSolverIdx: 0,
    frameIdx: 0,
    playing: false,
    timer: null,
  };

  function setTspPreset(kind) {
    tspStopPlayback();
    tspState.result = null;
    $("btnExportTspSvg").disabled = true;
    $("btnExportTspConvSvg").disabled = true;
    if (kind === "bench12") {
      tspState.cities = [
        [15, 20], [35, 12], [65, 18], [85, 30], [78, 58], [88, 82],
        [60, 90], [32, 82], [18, 68], [10, 44], [46, 48], [55, 65],
      ];
    } else if (kind === "rand18") {
      tspState.cities = Array.from({ length: 18 }, () => [
        +(8 + Math.random() * 84).toFixed(1),
        +(8 + Math.random() * 84).toFixed(1),
      ]);
    } else if (kind === "ring") {
      tspState.cities = Array.from({ length: 20 }, (_, i) => {
        const a = (i / 20) * Math.PI * 2;
        return [+(50 + 38 * Math.cos(a)).toFixed(1), +(50 + 38 * Math.sin(a)).toFixed(1)];
      });
    } else if (kind === "cluster") {
      const centers = [[24, 24], [76, 24], [24, 76], [76, 76]];
      tspState.cities = [];
      for (const [cx, cy] of centers) {
        for (let k = 0; k < 5; ++k) {
          tspState.cities.push([
            +(cx + (Math.random() - 0.5) * 18).toFixed(1),
            +(cy + (Math.random() - 0.5) * 18).toFixed(1),
          ]);
        }
      }
    }
    $("tspCityCount").textContent = `Cities: ${tspState.cities.length}`;
    drawTspCanvas();
  }

  function tspStopPlayback() {
    tspState.playing = false;
    if (tspState.timer) {
      clearInterval(tspState.timer);
      tspState.timer = null;
    }
    $("tspPlayBtn").textContent = "Play";
  }

  function drawTspCanvas() {
    const canvas = $("tspCanvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    const pad = 28;
    const mapX = (x) => pad + (x / 100) * (W - 2 * pad);
    const mapY = (y) => pad + (y / 100) * (H - 2 * pad);

    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#f8fafc";
    ctx.fillRect(0, 0, W, H);
    ctx.strokeStyle = "#cbd5e1";
    ctx.strokeRect(pad / 2, pad / 2, W - pad, H - pad);

    const solvers = tspState.result?.solvers || [];
    const curSolver = solvers[tspState.activeSolverIdx];
    let activeTour = null;
    let activeScore = null;
    let activeStep = null;

    if (curSolver) {
      const frames = curSolver.frames || [];
      if (frames.length > 0) {
        const fr = frames[Math.min(tspState.frameIdx, frames.length - 1)];
        activeTour = fr.tour;
        activeScore = fr.score;
        activeStep = fr.step;
      } else {
        activeTour = curSolver.best_tour;
        activeScore = curSolver.best_score;
      }
    }

    if (activeTour && activeTour.length === tspState.cities.length && activeTour.length >= 2) {
      ctx.strokeStyle = PALETTE[tspState.activeSolverIdx % PALETTE.length];
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      activeTour.forEach((cityIdx, i) => {
        const pt = tspState.cities[cityIdx];
        if (!pt) return;
        const px = mapX(pt[0]), py = mapY(pt[1]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      const firstPt = tspState.cities[activeTour[0]];
      if (firstPt) ctx.lineTo(mapX(firstPt[0]), mapY(firstPt[1]));
      ctx.stroke();
    }

    tspState.cities.forEach((pt, idx) => {
      const cx = mapX(pt[0]), cy = mapY(pt[1]);
      ctx.beginPath();
      ctx.arc(cx, cy, 5.5, 0, Math.PI * 2);
      ctx.fillStyle = "#0f172a";
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.fillStyle = "#475569";
      ctx.font = "10px sans-serif";
      ctx.fillText(String(idx), cx + 7, cy - 5);
    });

    if (curSolver) {
      $("tspPlaybackLabel").textContent = `Step ${activeStep ?? "-"} · L=${formatNum(activeScore)}`;
      const framesLen = Math.max(1, (curSolver.frames || []).length - 1);
      drawConvergenceChart(
        $("tspConvCanvas"),
        solvers.map((s, i) => ({ label: s.name, values: s.history, color: PALETTE[i % PALETTE.length] })),
        { logY: $("tspLogY").checked, cursorFrac: tspState.frameIdx / framesLen }
      );
    } else {
      $("tspPlaybackLabel").textContent = "Step -";
      drawConvergenceChart($("tspConvCanvas"), [], {});
    }
  }

  function findNearestTspCity(mx, my) {
    const canvas = $("tspCanvas");
    const pad = 28;
    const ux = ((mx - pad) / (canvas.width - 2 * pad)) * 100;
    const uy = ((my - pad) / (canvas.height - 2 * pad)) * 100;
    let bestIdx = -1, bestD2 = 16.0;
    tspState.cities.forEach(([cx, cy], idx) => {
      const d2 = (cx - ux) ** 2 + (cy - uy) ** 2;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestIdx = idx;
      }
    });
    return { bestIdx, ux: Math.max(2, Math.min(98, +ux.toFixed(1))), uy: Math.max(2, Math.min(98, +uy.toFixed(1))) };
  }

  $("tspCanvas").addEventListener("contextmenu", (e) => e.preventDefault());
  $("tspCanvas").addEventListener("mousedown", (e) => {
    const pt = canvasCoords($("tspCanvas"), e.clientX, e.clientY);
    const { bestIdx, ux, uy } = findNearestTspCity(pt.x, pt.y);
    if (e.button === 2) {
      if (bestIdx >= 0) {
        tspStopPlayback();
        tspState.cities.splice(bestIdx, 1);
        tspState.result = null;
        $("btnExportTspSvg").disabled = true;
        $("tspCityCount").textContent = `Cities: ${tspState.cities.length}`;
        drawTspCanvas();
      }
      return;
    }
    if (bestIdx >= 0) {
      tspStopPlayback();
      tspState.dragIdx = bestIdx;
    } else {
      tspStopPlayback();
      tspState.cities.push([ux, uy]);
      tspState.result = null;
      $("btnExportTspSvg").disabled = true;
      $("tspCityCount").textContent = `Cities: ${tspState.cities.length}`;
      drawTspCanvas();
    }
  });
  window.addEventListener("mousemove", (e) => {
    if (tspState.dragIdx < 0) return;
    const pt = canvasCoords($("tspCanvas"), e.clientX, e.clientY);
    const { ux, uy } = findNearestTspCity(pt.x, pt.y);
    tspState.cities[tspState.dragIdx] = [ux, uy];
    tspState.result = null;
    $("btnExportTspSvg").disabled = true;
    drawTspCanvas();
  });
  window.addEventListener("mouseup", () => {
    tspState.dragIdx = -1;
  });

  $("tspPreset12").addEventListener("click", () => setTspPreset("bench12"));
  $("tspPresetRand18").addEventListener("click", () => setTspPreset("rand18"));
  $("tspPresetRing").addEventListener("click", () => setTspPreset("ring"));
  $("tspPresetCluster").addEventListener("click", () => setTspPreset("cluster"));
  $("tspUndoCity").addEventListener("click", () => {
    tspStopPlayback();
    tspState.cities.pop();
    tspState.result = null;
    $("btnExportTspSvg").disabled = true;
    $("tspCityCount").textContent = `Cities: ${tspState.cities.length}`;
    drawTspCanvas();
  });
  $("tspClearCities").addEventListener("click", () => {
    tspStopPlayback();
    tspState.cities = [];
    tspState.result = null;
    $("btnExportTspSvg").disabled = true;
    $("tspCityCount").textContent = "Cities: 0";
    drawTspCanvas();
  });

  $("tspViewSolver").addEventListener("change", (e) => {
    tspState.activeSolverIdx = parseInt(e.target.value, 10) || 0;
    const frames = tspState.result?.solvers[tspState.activeSolverIdx]?.frames || [];
    $("tspPlaybackSlider").max = String(Math.max(0, frames.length - 1));
    tspState.frameIdx = Math.max(0, frames.length - 1);
    $("tspPlaybackSlider").value = String(tspState.frameIdx);
    drawTspCanvas();
  });
  $("tspLogY").addEventListener("change", drawTspCanvas);
  $("tspPlaybackSlider").addEventListener("input", (e) => {
    tspStopPlayback();
    tspState.frameIdx = parseInt(e.target.value, 10) || 0;
    drawTspCanvas();
  });
  $("tspPlayBtn").addEventListener("click", () => {
    const frames = tspState.result?.solvers[tspState.activeSolverIdx]?.frames || [];
    if (frames.length <= 1) return;
    if (tspState.playing) {
      tspStopPlayback();
      return;
    }
    if (tspState.frameIdx >= frames.length - 1) tspState.frameIdx = 0;
    tspState.playing = true;
    $("tspPlayBtn").textContent = "Pause";
    tspState.timer = setInterval(() => {
      if (tspState.frameIdx >= frames.length - 1) {
        tspStopPlayback();
        return;
      }
      tspState.frameIdx += 1;
      $("tspPlaybackSlider").value = String(tspState.frameIdx);
      drawTspCanvas();
    }, 65);
  });

  function runTspSolve() {
    if (tspState.cities.length < 3) {
      showError("Please add at least 3 cities on the canvas.");
      return;
    }
    const solvers = Array.from(document.querySelectorAll("#tspSolverChecks input:checked")).map((c) => c.value);
    if (solvers.length === 0) {
      showError("Select at least one TSP solver.");
      return;
    }
    tspStopPlayback();
    runWorkerTask("solveTsp", {
      cities: tspState.cities,
      solvers,
      population_size: parseInt($("tspPopSize").value, 10) || 40,
      epochs: parseInt($("tspEpochs").value, 10) || 120,
      seed: parseSeed("tspSeed", 42),
    })
      .then((res) => {
        tspState.result = res;
        tspState.activeSolverIdx = 0;
        const sel = $("tspViewSolver");
        sel.innerHTML = "";
        const tbody = document.querySelector("#tspTable tbody");
        tbody.innerHTML = "";

        res.solvers.forEach((s, idx) => {
          const opt = document.createElement("option");
          opt.value = String(idx);
          opt.textContent = `${s.name} (${formatNum(s.best_score)})`;
          sel.appendChild(opt);

          const tr = document.createElement("tr");
          if (idx === 0) tr.classList.add("selected");
          tr.innerHTML = `<td><span class="swatch-dot" style="background:${PALETTE[idx % PALETTE.length]}"></span>${s.name}</td>` +
            `<td>${formatNum(s.best_score)}</td><td>${s.converged_step}/${s.total_steps}</td><td>${s.time_ms.toFixed(2)}</td>`;
          tr.addEventListener("click", () => {
            sel.value = String(idx);
            sel.dispatchEvent(new Event("change"));
            tbody.querySelectorAll("tr").forEach((r) => r.classList.remove("selected"));
            tr.classList.add("selected");
          });
          tbody.appendChild(tr);
        });

        const frames = res.solvers[0]?.frames || [];
        $("tspPlaybackSlider").disabled = frames.length <= 1;
        $("tspPlayBtn").disabled = frames.length <= 1;
        $("tspPlaybackSlider").max = String(Math.max(0, frames.length - 1));
        tspState.frameIdx = Math.max(0, frames.length - 1);
        $("tspPlaybackSlider").value = String(tspState.frameIdx);
        $("btnExportTspSvg").disabled = false;
        $("btnExportTspConvSvg").disabled = false;
        drawTspCanvas();
      })
      .catch((err) => showError(err.message));
  }

  $("btnRunTsp").addEventListener("click", runTspSolve);
  $("btnExportTspSvg").addEventListener("click", () => {
    const s = tspState.result?.solvers[tspState.activeSolverIdx];
    if (!s) return;
    downloadSvg(`gacha_tsp_${s.id}.svg`, {
      kind: "tsp",
      cities: tspState.cities,
      tour: s.best_tour,
      title: `${s.name} TSP Tour (${tspState.cities.length} Cities, Len=${formatNum(s.best_score)})`,
    });
  });
  $("btnExportTspConvSvg").addEventListener("click", () => {
    if (!tspState.result) return;
    downloadSvg("gacha_tsp_convergence.svg", {
      kind: "convergence",
      title: `TSP Solver Convergence (${tspState.cities.length} Cities)`,
      x_label: "Iteration / Epoch",
      y_label: "Best Tour Length",
      log_y: $("tspLogY").checked,
      series: tspState.result.solvers.map((s, i) => ({
        label: s.name,
        color: PALETTE[i % PALETTE.length],
        values: s.history,
      })),
    });
  });

  // ==================== TAB 3: CONTINUOUS, NSGA-II & MIN-BALL ====================
  const contState = {
    mode: "landscape", // 'landscape' | 'nsga2' | 'minball'
    heatmapCacheKey: "",
    heatmapCanvas: null,
    landscapeResult: null,
    nsgaResult: null,
    minBallResult: null,
    minBallPoints: [],
    replaySolverIdx: 0,
    frameIdx: 0,
    playing: false,
    timer: null,
  };

  function contStopPlayback() {
    contState.playing = false;
    if (contState.timer) {
      clearInterval(contState.timer);
      contState.timer = null;
    }
    $("contPlayBtn").textContent = "Play";
  }

  function eval2DFunc(name, x, y) {
    if (name === "sphere") return x * x + y * y;
    if (name === "rastrigin") {
      return 20 + x * x - 10 * Math.cos(Math.PI * 2 * x) + y * y - 10 * Math.cos(Math.PI * 2 * y);
    }
    if (name === "rosenbrock") return 100 * (y - x * x) ** 2 + (1 - x) ** 2;
    if (name === "ackley") {
      const t1 = -20 * Math.exp(-0.2 * Math.sqrt(0.5 * (x * x + y * y)));
      const t2 = -Math.exp(0.5 * (Math.cos(Math.PI * 2 * x) + Math.cos(Math.PI * 2 * y)));
      return t1 + t2 + 20 + Math.E;
    }
    if (name === "griewank") {
      return (x * x + y * y) / 4000.0 - Math.cos(x) * Math.cos(y / Math.SQRT2) + 1.0;
    }
    if (name === "schwefel") {
      return 418.9828872724338 * 2 - (x * Math.sin(Math.sqrt(Math.abs(x))) + y * Math.sin(Math.sqrt(Math.abs(y))));
    }
    return 0;
  }

  function domainForFunc(name) {
    if (name === "rosenbrock") return [-2.5, 2.5];
    if (name === "ackley") return [-10.0, 10.0];
    if (name === "griewank") return [-30.0, 30.0];
    if (name === "schwefel") return [-500.0, 500.0];
    return [-5.12, 5.12];
  }

  function buildHeatmap(funcName, W, H) {
    const key = `${funcName}_${W}_${H}`;
    if (contState.heatmapCacheKey === key && contState.heatmapCanvas) {
      return contState.heatmapCanvas;
    }
    const off = document.createElement("canvas");
    off.width = W;
    off.height = H;
    const octx = off.getContext("2d");
    const img = octx.createImageData(W, H);
    const [low, high] = domainForFunc(funcName);
    const grid = new Float64Array(W * H);
    let minL = Infinity, maxL = -Infinity;
    for (let py = 0; py < H; ++py) {
      const y = high - (py / (H - 1)) * (high - low);
      for (let px = 0; px < W; ++px) {
        const x = low + (px / (W - 1)) * (high - low);
        const lv = Math.log1p(Math.max(0, eval2DFunc(funcName, x, y)));
        grid[py * W + px] = lv;
        if (lv < minL) minL = lv;
        if (lv > maxL) maxL = lv;
      }
    }
    const span = Math.max(1e-9, maxL - minL);
    for (let i = 0; i < grid.length; ++i) {
      const t = (grid[i] - minL) / span; // 0 = minimum (deep teal), 1 = peak (warm amber)
      const band = Math.abs((t * 10) % 1 - 0.5) < 0.04 ? 0.88 : 1.0;
      const r = Math.round((15 + 230 * Math.pow(t, 0.85)) * band);
      const g = Math.round((45 + 175 * (1 - Math.abs(t - 0.45) * 1.6)) * band);
      const b = Math.round((135 + 100 * (1 - t)) * band);
      const p = i * 4;
      img.data[p] = Math.max(0, Math.min(255, r));
      img.data[p + 1] = Math.max(0, Math.min(255, g));
      img.data[p + 2] = Math.max(0, Math.min(255, b));
      img.data[p + 3] = 255;
    }
    octx.putImageData(img, 0, 0);
    contState.heatmapCacheKey = key;
    contState.heatmapCanvas = off;
    return off;
  }

  function setMinBallPreset(kind) {
    contStopPlayback();
    contState.minBallResult = null;
    if (kind === "random") {
      contState.minBallPoints = Array.from({ length: 25 }, () => [
        +(18 + Math.random() * 64).toFixed(1),
        +(18 + Math.random() * 64).toFixed(1),
      ]);
    } else if (kind === "cluster") {
      contState.minBallPoints = [];
      for (const [cx, cy] of [[30, 32], [72, 34], [52, 74]]) {
        for (let i = 0; i < 10; ++i) {
          contState.minBallPoints.push([
            +(cx + (Math.random() - 0.5) * 18).toFixed(1),
            +(cy + (Math.random() - 0.5) * 18).toFixed(1),
          ]);
        }
      }
    }
    drawContinuousView();
  }

  function drawContinuousView() {
    const canvas = $("contMainCanvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    if (contState.mode === "landscape") {
      const funcName = contState.landscapeResult?.func || $("contFunc").value;
      const [low, high] = domainForFunc(funcName);
      const pad = 24;
      const pw = W - 2 * pad, ph = H - 2 * pad;
      const heat = buildHeatmap(funcName, pw, ph);
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, W, H);
      ctx.drawImage(heat, pad, pad);
      ctx.strokeStyle = "#cbd5e1";
      ctx.strokeRect(pad, pad, pw, ph);

      const mapX = (x) => pad + ((x - low) / (high - low)) * pw;
      const mapY = (y) => pad + ((high - y) / (high - low)) * ph;

      // Global optimum cross
      const opt = funcName === "rosenbrock"
        ? [1, 1]
        : funcName === "schwefel"
          ? [420.9687, 420.9687]
          : [0, 0];
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(mapX(opt[0]) - 6, mapY(opt[1]));
      ctx.lineTo(mapX(opt[0]) + 6, mapY(opt[1]));
      ctx.moveTo(mapX(opt[0]), mapY(opt[1]) - 6);
      ctx.lineTo(mapX(opt[0]), mapY(opt[1]) + 6);
      ctx.stroke();

      const solvers = contState.landscapeResult?.solvers || [];
      const cur = solvers[contState.replaySolverIdx];
      if (cur && cur.frames && cur.frames.length > 0) {
        const fr = cur.frames[Math.min(contState.frameIdx, cur.frames.length - 1)];
        const color = PALETTE[contState.replaySolverIdx % PALETTE.length];
        for (const [ax, ay] of fr.agents || []) {
          ctx.beginPath();
          ctx.arc(mapX(ax), mapY(ay), 4, 0, Math.PI * 2);
          ctx.fillStyle = color;
          ctx.fill();
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.2;
          ctx.stroke();
        }
        if (fr.best) {
          ctx.beginPath();
          ctx.arc(mapX(fr.best[0]), mapY(fr.best[1]), 6.5, 0, Math.PI * 2);
          ctx.fillStyle = "#facc15";
          ctx.fill();
          ctx.strokeStyle = "#0f172a";
          ctx.lineWidth = 1.8;
          ctx.stroke();
        }
        $("contPlaybackLabel").textContent = `Epoch ${fr.step} · f=${formatNum(fr.score)}`;
        drawConvergenceChart(
          $("contConvCanvas"),
          solvers.map((s, i) => ({ label: s.name, values: s.history, color: PALETTE[i % PALETTE.length] })),
          {
            logY: $("contLogY").checked,
            cursorFrac: contState.frameIdx / Math.max(1, cur.frames.length - 1),
          }
        );
      } else {
        $("contPlaybackLabel").textContent = "Epoch -";
        drawConvergenceChart($("contConvCanvas"), [], {});
      }
    } else if (contState.mode === "nsga2") {
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, W, H);
      const padL = 52, padR = 18, padT = 18, padB = 34;
      const pw = W - padL - padR, ph = H - padT - padB;
      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(padL, padT, pw, ph);
      ctx.strokeStyle = "#cbd5e1";
      ctx.strokeRect(padL, padT, pw, ph);

      const res = contState.nsgaResult;
      if (!res) {
        ctx.fillStyle = "#64748b";
        ctx.font = "13px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("Click 'Run Experiment' to evolve Pareto front", W / 2, H / 2);
        drawConvergenceChart($("contConvCanvas"), [], {});
        return;
      }
      const is3d = res.problem === "dtlz2";
      const [ax0, ax1] = is3d ? $("nsgaProj").value.split(",").map(Number) : [0, 1];
      const axisNames = ["f1", "f2", "f3"];
      const moSolvers = res.solvers && res.solvers.length > 0
        ? res.solvers
        : [{ id: "nsga2", name: res.solver || "NSGA-II", front: res.front, frames: res.frames }];

      const solverActivePts = moSolvers.map((s) => {
        const sFrames = s.frames || [];
        const sFr = sFrames.length > 0 ? sFrames[Math.min(contState.frameIdx, sFrames.length - 1)] : null;
        return { solver: s, pts: sFr ? sFr.front : (s.front || []), step: sFr ? sFr.step : "-" };
      });
      const allPts = [...(res.reference || [])];
      solverActivePts.forEach((item) => allPts.push(...item.pts));

      let xMin = 0, xMax = 1, yMin = -0.8, yMax = 1.2;
      if (allPts.length > 0) {
        xMin = Math.min(...allPts.map((p) => p[ax0] ?? 0));
        xMax = Math.max(...allPts.map((p) => p[ax0] ?? 0));
        yMin = Math.min(...allPts.map((p) => p[ax1] ?? 0));
        yMax = Math.max(...allPts.map((p) => p[ax1] ?? 0));
        const dx = Math.max(0.1, (xMax - xMin) * 0.08);
        const dy = Math.max(0.1, (yMax - yMin) * 0.08);
        xMin -= dx; xMax += dx; yMin -= dy; yMax += dy;
      }
      const mapX = (x) => padL + ((x - xMin) / (xMax - xMin)) * pw;
      const mapY = (y) => padT + ph - ((y - yMin) / (yMax - yMin)) * ph;

      (res.reference || []).forEach((p) => {
        ctx.beginPath();
        ctx.arc(mapX(p[ax0] ?? 0), mapY(p[ax1] ?? 0), 2.0, 0, Math.PI * 2);
        ctx.fillStyle = "#94a3b8";
        ctx.fill();
      });
      solverActivePts.forEach((item, sIdx) => {
        const color = PALETTE[sIdx % PALETTE.length];
        item.pts.forEach((p) => {
          ctx.beginPath();
          ctx.arc(mapX(p[ax0] ?? 0), mapY(p[ax1] ?? 0), 4.0, 0, Math.PI * 2);
          ctx.fillStyle = color;
          ctx.fill();
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 0.9;
          ctx.stroke();
        });
      });

      // Axis labels & multi-solver legend
      ctx.fillStyle = "#475569";
      ctx.font = "11px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(axisNames[ax0], padL + pw * 0.5, H - 8);
      ctx.save();
      ctx.translate(15, padT + ph * 0.5);
      ctx.rotate(-Math.PI * 0.5);
      ctx.fillText(axisNames[ax1], 0, 0);
      ctx.restore();

      let legY = padT + 14;
      const legX = padL + pw - 96;
      ctx.textAlign = "left";
      ctx.font = "11px sans-serif";
      ctx.fillStyle = "#64748b";
      ctx.fillText("PF* Reference", legX + 12, legY);
      ctx.beginPath();
      ctx.arc(legX + 4, legY - 4, 2.5, 0, Math.PI * 2);
      ctx.fillStyle = "#94a3b8";
      ctx.fill();
      legY += 16;
      moSolvers.forEach((s, sIdx) => {
        const color = PALETTE[sIdx % PALETTE.length];
        ctx.fillStyle = "#0f172a";
        ctx.fillText(s.name, legX + 12, legY);
        ctx.beginPath();
        ctx.arc(legX + 4, legY - 4, 3.5, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
        legY += 16;
      });

      const lead = solverActivePts[0];
      const stepTxt = lead ? lead.step : "-";
      $("contPlaybackLabel").textContent = `Epoch ${stepTxt} · ${moSolvers.length} MOEA(s)`;
      const maxFrames = Math.max(1, ...moSolvers.map((s) => (s.frames || []).length));
      drawConvergenceChart(
        $("contConvCanvas"),
        moSolvers.map((s, i) => ({
          label: `${s.name} |PF|`,
          values: (s.frames || []).map((f) => f.front.length),
          color: PALETTE[i % PALETTE.length],
        })),
        { logY: false, cursorFrac: contState.frameIdx / Math.max(1, maxFrames - 1) }
      );
    } else if (contState.mode === "minball") {
      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(0, 0, W, H);
      const pad = 28;
      const side = Math.min(W - 2 * pad, H - 2 * pad);
      const ox = (W - side) * 0.5;
      const oy = (H - side) * 0.5;
      const mapX = (x) => ox + (x / 100) * side;
      const mapY = (y) => oy + (y / 100) * side;
      const scaleR = side / 100;
      ctx.strokeStyle = "#cbd5e1";
      ctx.strokeRect(ox - 10, oy - 10, side + 20, side + 20);

      const solvers = contState.minBallResult?.solvers || [];
      const cur = solvers[contState.replaySolverIdx];
      if (cur && cur.frames && cur.frames.length > 0) {
        const fr = cur.frames[Math.min(contState.frameIdx, cur.frames.length - 1)];
        const [cx, cy] = fr.center;
        const r = fr.radius;
        ctx.beginPath();
        ctx.arc(mapX(cx), mapY(cy), Math.max(2, r * scaleR), 0, Math.PI * 2);
        ctx.fillStyle = "rgba(37, 99, 235, 0.12)";
        ctx.fill();
        ctx.strokeStyle = PALETTE[contState.replaySolverIdx % PALETTE.length];
        ctx.lineWidth = 2.4;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(mapX(cx), mapY(cy), 5, 0, Math.PI * 2);
        ctx.fillStyle = "#dc2626";
        ctx.fill();
        $("contPlaybackLabel").textContent = `Step ${fr.step} · R=${formatNum(r)}`;
        drawConvergenceChart(
          $("contConvCanvas"),
          solvers.map((s, i) => ({ label: s.name, values: s.history, color: PALETTE[i % PALETTE.length] })),
          {
            logY: $("contLogY").checked,
            cursorFrac: contState.frameIdx / Math.max(1, cur.frames.length - 1),
          }
        );
      } else {
        $("contPlaybackLabel").textContent = "Step -";
        drawConvergenceChart($("contConvCanvas"), [], {});
      }

      contState.minBallPoints.forEach(([px, py]) => {
        ctx.beginPath();
        ctx.arc(mapX(px), mapY(py), 4.5, 0, Math.PI * 2);
        ctx.fillStyle = "#0f172a";
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.2;
        ctx.stroke();
      });
    }
  }

  function updateContModeUI(mode) {
    contStopPlayback();
    contState.mode = mode;
    $("ctrl-landscape").hidden = mode !== "landscape";
    $("ctrl-nsga2").hidden = mode !== "nsga2";
    $("ctrl-minball").hidden = mode !== "minball";
    $("contLogYWrap").hidden = mode === "nsga2";
    $("contReplaySolver").hidden = mode === "nsga2";
    if (mode === "landscape") {
      $("contCanvasTitle").textContent = "2D Contour & Swarm Replay";
      $("contChartTitle").textContent = "Convergence Curve";
    } else if (mode === "nsga2") {
      $("contCanvasTitle").textContent = "Pareto Front Evolution";
      $("contChartTitle").textContent = "Pareto Archive Growth";
    } else {
      $("contCanvasTitle").textContent = "Minimum Enclosing Ball (Click Canvas)";
      $("contChartTitle").textContent = "Radius Convergence";
    }
    drawContinuousView();
  }

  document.querySelectorAll("#contSubMode .seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#contSubMode .seg-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      updateContModeUI(b.dataset.mode);
    });
  });

  $("contFunc").addEventListener("change", () => {
    contStopPlayback();
    contState.landscapeResult = null;
    $("btnExportContSvg").disabled = true;
    if (contState.mode === "landscape") drawContinuousView();
  });
  $("nsgaProblem").addEventListener("change", () => {
    $("nsgaProjWrap").hidden = $("nsgaProblem").value !== "dtlz2";
    if (contState.mode === "nsga2") drawContinuousView();
  });
  $("nsgaProj").addEventListener("change", () => {
    if (contState.mode === "nsga2") drawContinuousView();
  });
  $("contLogY").addEventListener("change", drawContinuousView);
  $("mbPresetRandom").addEventListener("click", () => setMinBallPreset("random"));
  $("mbPresetCluster").addEventListener("click", () => setMinBallPreset("cluster"));
  $("mbUndoBtn").addEventListener("click", () => {
    contStopPlayback();
    contState.minBallPoints.pop();
    contState.minBallResult = null;
    $("btnExportContSvg").disabled = true;
    drawContinuousView();
  });
  $("mbClearBtn").addEventListener("click", () => {
    contStopPlayback();
    contState.minBallPoints = [];
    contState.minBallResult = null;
    $("btnExportContSvg").disabled = true;
    drawContinuousView();
  });

  $("contMainCanvas").addEventListener("contextmenu", (e) => e.preventDefault());
  $("contMainCanvas").addEventListener("mousedown", (e) => {
    if (contState.mode !== "minball") return;
    contStopPlayback();
    const canvas = $("contMainCanvas");
    const pt = canvasCoords(canvas, e.clientX, e.clientY);
    const pad = 28;
    const side = Math.min(canvas.width - 2 * pad, canvas.height - 2 * pad);
    const ox = (canvas.width - side) * 0.5;
    const oy = (canvas.height - side) * 0.5;
    const ux = Math.max(3, Math.min(97, +(((pt.x - ox) / side) * 100).toFixed(1)));
    const uy = Math.max(3, Math.min(97, +(((pt.y - oy) / side) * 100).toFixed(1)));
    if (e.button === 2) {
      let best = -1, d2 = 20;
      contState.minBallPoints.forEach(([x, y], i) => {
        const cur = (x - ux) ** 2 + (y - uy) ** 2;
        if (cur < d2) { d2 = cur; best = i; }
      });
      if (best >= 0) contState.minBallPoints.splice(best, 1);
    } else {
      contState.minBallPoints.push([ux, uy]);
    }
    contState.minBallResult = null;
    $("btnExportContSvg").disabled = true;
    drawContinuousView();
  });

  function currentContFrames() {
    if (contState.mode === "landscape") {
      return contState.landscapeResult?.solvers[contState.replaySolverIdx]?.frames || [];
    }
    if (contState.mode === "nsga2") {
      const moSolvers = contState.nsgaResult?.solvers;
      if (moSolvers && moSolvers.length > 0) {
        return moSolvers.reduce(
          (longest, s) => ((s.frames?.length || 0) > longest.length ? s.frames : longest),
          []
        );
      }
      return contState.nsgaResult?.frames || [];
    }
    return contState.minBallResult?.solvers[contState.replaySolverIdx]?.frames || [];
  }

  $("contReplaySolver").addEventListener("change", (e) => {
    contState.replaySolverIdx = parseInt(e.target.value, 10) || 0;
    const frames = currentContFrames();
    $("contPlaybackSlider").max = String(Math.max(0, frames.length - 1));
    contState.frameIdx = Math.max(0, frames.length - 1);
    $("contPlaybackSlider").value = String(contState.frameIdx);
    drawContinuousView();
  });
  $("contPlaybackSlider").addEventListener("input", (e) => {
    contStopPlayback();
    contState.frameIdx = parseInt(e.target.value, 10) || 0;
    drawContinuousView();
  });
  $("contPlayBtn").addEventListener("click", () => {
    const frames = currentContFrames();
    if (frames.length <= 1) return;
    if (contState.playing) {
      contStopPlayback();
      return;
    }
    if (contState.frameIdx >= frames.length - 1) contState.frameIdx = 0;
    contState.playing = true;
    $("contPlayBtn").textContent = "Pause";
    contState.timer = setInterval(() => {
      if (contState.frameIdx >= frames.length - 1) {
        contStopPlayback();
        return;
      }
      contState.frameIdx += 1;
      $("contPlaybackSlider").value = String(contState.frameIdx);
      drawContinuousView();
    }, 70);
  });

  function populateContTable(rows) {
    const tbody = document.querySelector("#contTable tbody");
    tbody.innerHTML = "";
    rows.forEach((r, idx) => {
      const tr = document.createElement("tr");
      if (idx === contState.replaySolverIdx) tr.classList.add("selected");
      tr.innerHTML = `<td><span class="swatch-dot" style="background:${r.color}"></span>${r.name}</td>` +
        `<td>${r.metric}</td><td>${r.steps}</td><td>${r.timeMs.toFixed(2)}</td>`;
      if (r.onClick) tr.addEventListener("click", r.onClick);
      tbody.appendChild(tr);
    });
  }

  function runContinuousTab() {
    contStopPlayback();
    if (contState.mode === "landscape") {
      const solvers = Array.from(document.querySelectorAll("#contSolverChecks input:checked")).map((c) => c.value);
      if (solvers.length === 0) {
        showError("Select at least one continuous solver.");
        return;
      }
      runWorkerTask("solveContinuous", {
        func: $("contFunc").value,
        dim: 2,
        boundary: $("contBoundary").value,
        solvers,
        population_size: parseInt($("contPop").value, 10) || 35,
        epochs: parseInt($("contEpochs").value, 10) || 150,
        seed: parseSeed("contSeed", 42),
      })
        .then((res) => {
          contState.landscapeResult = res;
          contState.replaySolverIdx = 0;
          const sel = $("contReplaySolver");
          sel.innerHTML = "";
          res.solvers.forEach((s, i) => {
            const o = document.createElement("option");
            o.value = String(i);
            o.textContent = `${s.name} (${formatNum(s.best_score)})`;
            sel.appendChild(o);
          });
          populateContTable(
            res.solvers.map((s, i) => ({
              name: s.name,
              color: PALETTE[i % PALETTE.length],
              metric: formatNum(s.best_score),
              steps: `${s.converged_step}/${s.total_steps}`,
              timeMs: s.time_ms,
              onClick: () => {
                sel.value = String(i);
                sel.dispatchEvent(new Event("change"));
              },
            }))
          );
          const frames = res.solvers[0]?.frames || [];
          $("contPlaybackSlider").disabled = frames.length <= 1;
          $("contPlayBtn").disabled = frames.length <= 1;
          $("contPlaybackSlider").max = String(Math.max(0, frames.length - 1));
          contState.frameIdx = Math.max(0, frames.length - 1);
          $("contPlaybackSlider").value = String(contState.frameIdx);
          $("btnExportContSvg").disabled = false;
          $("contMetrics").innerHTML = `<strong>2D ${res.func_label}</strong> · [${res.low}, ${res.high}]<sup>2</sup>`;
          drawContinuousView();
        })
        .catch((err) => showError(err.message));
    } else if (contState.mode === "nsga2") {
      const solvers = Array.from(document.querySelectorAll("#nsgaSolverChecks input:checked")).map((c) => c.value);
      if (solvers.length === 0) {
        showError("Select at least one multi-objective solver.");
        return;
      }
      runWorkerTask("solveNsga2", {
        solvers,
        problem: $("nsgaProblem").value,
        dim: parseInt($("nsgaDim").value, 10) || 10,
        population_size: parseInt($("nsgaPop").value, 10) || 80,
        epochs: parseInt($("nsgaEpochs").value, 10) || 180,
        seed: parseSeed("nsgaSeed", 42),
      })
        .then((res) => {
          contState.nsgaResult = res;
          contState.replaySolverIdx = 0;
          const moSolvers = res.solvers && res.solvers.length > 0 ? res.solvers : [res];
          const maxFrames = Math.max(0, ...moSolvers.map((s) => (s.frames || []).length));
          $("contPlaybackSlider").disabled = maxFrames <= 1;
          $("contPlayBtn").disabled = maxFrames <= 1;
          $("contPlaybackSlider").max = String(Math.max(0, maxFrames - 1));
          contState.frameIdx = Math.max(0, maxFrames - 1);
          $("contPlaybackSlider").value = String(contState.frameIdx);
          $("btnExportContSvg").disabled = false;

          const bestHvItem = moSolvers.reduce((best, cur) => (cur.hv > best.hv ? cur : best), moSolvers[0]);
          $("contMetrics").innerHTML =
            `<strong>${res.problem.toUpperCase()} (${res.dim}D)</strong> · ` +
            `Best HV: <strong>${bestHvItem.name} (${formatNum(bestHvItem.hv)})</strong> · ` +
            `IGD+: <strong>${formatNum(bestHvItem.igd_plus)}</strong>`;

          populateContTable(
            moSolvers.map((s, i) => ({
              name: `${s.name || s.solver}`,
              color: PALETTE[i % PALETTE.length],
              metric: `HV=${formatNum(s.hv)} | IGD+=${formatNum(s.igd_plus)} | Sp=${formatNum(s.spacing)}`,
              steps: `${s.front_size} pts`,
              timeMs: s.time_ms,
              onClick: () => {
                contState.replaySolverIdx = i;
                document.querySelectorAll("#contTable tbody tr").forEach((r, rIdx) => {
                  r.classList.toggle("selected", rIdx === i);
                });
              },
            }))
          );
          drawContinuousView();
        })
        .catch((err) => showError(err.message));
    } else if (contState.mode === "minball") {
      if (contState.minBallPoints.length < 2) {
        showError("Place at least 2 points for Min-Ball.");
        return;
      }
      runWorkerTask("solveMinBall", {
        points: contState.minBallPoints,
        epochs: parseInt($("mbEpochs").value, 10) || 180,
        seed: parseSeed("mbSeed", 42),
      })
        .then((res) => {
          contState.minBallResult = res;
          contState.replaySolverIdx = 0;
          const sel = $("contReplaySolver");
          sel.innerHTML = "";
          res.solvers.forEach((s, i) => {
            const o = document.createElement("option");
            o.value = String(i);
            o.textContent = `${s.name} (R=${formatNum(s.radius)})`;
            sel.appendChild(o);
          });
          populateContTable(
            res.solvers.map((s, i) => ({
              name: s.name,
              color: PALETTE[i % PALETTE.length],
              metric: `R=${formatNum(s.radius)}`,
              steps: `${contState.minBallPoints.length} pts`,
              timeMs: s.time_ms,
              onClick: () => {
                sel.value = String(i);
                sel.dispatchEvent(new Event("change"));
              },
            }))
          );
          const frames = res.solvers[0]?.frames || [];
          $("contPlaybackSlider").disabled = frames.length <= 1;
          $("contPlayBtn").disabled = frames.length <= 1;
          $("contPlaybackSlider").max = String(Math.max(0, frames.length - 1));
          contState.frameIdx = Math.max(0, frames.length - 1);
          $("contPlaybackSlider").value = String(contState.frameIdx);
          $("btnExportContSvg").disabled = false;
          const s0 = res.solvers[0];
          $("contMetrics").innerHTML =
            `<strong>Best Radius:</strong> ${formatNum(s0.radius)} · Center (${formatNum(s0.center[0])}, ${formatNum(s0.center[1])})`;
          drawContinuousView();
        })
        .catch((err) => showError(err.message));
    }
  }

  $("btnRunCont").addEventListener("click", runContinuousTab);
  $("btnExportContSvg").addEventListener("click", () => {
    if (contState.mode === "landscape" && contState.landscapeResult) {
      const res = contState.landscapeResult;
      downloadSvg(`gacha_${res.func}_convergence.svg`, {
        kind: "convergence",
        title: `2D ${res.func_label} Convergence Comparison`,
        x_label: "Epoch",
        y_label: "Best Objective",
        log_y: $("contLogY").checked,
        series: res.solvers.map((s, i) => ({
          label: s.name,
          color: PALETTE[i % PALETTE.length],
          values: s.history,
        })),
      });
    } else if (contState.mode === "nsga2" && contState.nsgaResult) {
      const res = contState.nsgaResult;
      const moSolvers = res.solvers && res.solvers.length > 0 ? res.solvers : [res];
      const chosen = moSolvers[contState.replaySolverIdx] || moSolvers[0];
      const solverName = chosen.name || chosen.solver || "NSGA-II";
      downloadSvg(`gacha_${solverName.toLowerCase().replace(/[^a-z0-9]+/g, "")}_${res.problem}.svg`, {
        kind: "pareto",
        title: `${solverName} on ${res.dim}D ${res.problem.toUpperCase()} Pareto Front`,
        solver_label: solverName,
        points: chosen.front,
        reference: res.reference,
      });
    } else if (contState.mode === "minball" && contState.minBallResult) {
      const s = contState.minBallResult.solvers[contState.replaySolverIdx] || contState.minBallResult.solvers[0];
      downloadSvg("gacha_min_ball.svg", {
        kind: "min_ball",
        title: `Minimum Enclosing Ball (${s.name}, R=${formatNum(s.radius)})`,
        points: contState.minBallPoints,
        center: s.center,
        radius: s.radius,
      });
    }
  });

  // ==================== Initialize Defaults ====================
  setGridPreset("benchmark");
  setTspPreset("bench12");
  setMinBallPreset("cluster");
})();
