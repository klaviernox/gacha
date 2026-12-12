/* global createGeneGymModule, importScripts */

let wasmModulePromise = null;

function getModule() {
  if (!wasmModulePromise) {
    importScripts("./gene_gym.js");
    wasmModulePromise = createGeneGymModule();
  }
  return wasmModulePromise;
}

getModule()
  .then(() => {
    self.postMessage({ type: "ready" });
  })
  .catch((err) => {
    self.postMessage({
      type: "fatal",
      error: err && err.message ? err.message : String(err),
    });
  });

self.onmessage = async (event) => {
  const { id, action, payload } = event.data;
  try {
    const mod = await getModule();
    const reqJson = JSON.stringify(payload);
    const onProgress = (stage, progress, bestScore) => {
      self.postMessage({
        type: "progress",
        id,
        stage,
        progress,
        bestScore,
      });
    };

    let raw = "";
    switch (action) {
      case "solveGrid":
        raw = mod.solveGrid(reqJson, onProgress);
        break;
      case "solveTsp":
        raw = mod.solveTsp(reqJson, onProgress);
        break;
      case "solveContinuous":
        raw = mod.solveContinuous(reqJson, onProgress);
        break;
      case "solveNsga2":
        raw = mod.solveNsga2(reqJson, onProgress);
        break;
      case "solveMinBall":
        raw = mod.solveMinBall(reqJson, onProgress);
        break;
      case "exportSvg":
        raw = mod.exportSvg(reqJson);
        break;
      default:
        throw new Error(`Unknown worker action: ${action}`);
    }

    const parsed = JSON.parse(raw);
    if (!parsed.ok) {
      self.postMessage({ type: "error", id, error: parsed.error || "Unknown C++ error" });
      return;
    }
    self.postMessage({ type: "result", id, action, data: parsed });
  } catch (err) {
    self.postMessage({
      type: "error",
      id,
      error: err && err.message ? err.message : String(err),
    });
  }
};
