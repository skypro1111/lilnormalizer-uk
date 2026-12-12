// Web Worker for 100% in-browser Ukrainian TTS text normalization (normalizer v6_ft FP32 ONNX).
// Nothing is sent to any server: after loading WASM runtime & model once, everything runs offline in RAM.
"use strict";

const RUNTIME_FOLDER = new URL("vendor/ort-1.20.1/", self.location.href).href;
const RUNTIME_BINARY = "ort-wasm-simd-threaded.wasm";
const RUNTIME_BINARY_BYTES = 11246032;
const CACHE_NAME = "normalizer-v6ft-fp32-v1";
const PROGRESS_INTERVAL = 80;

// Minimal valid ONNX model (Identity float32[1]) to trigger streaming WASM download first.
const TINY_MODEL = "CAg6NwoQCgF4EgF5IghJZGVudGl0eRIBZ1oPCgF4EgoKCAgBEgQKAggBYg8KAXkSCgoICAESBAoCCAFCAhAR";

importScripts(RUNTIME_FOLDER + "ort.wasm.min.js", "normalizer_core.js?v=1");

let cfg = null;
let vocab = null;
let encSess = null;
let spanSess = null;
let decSess = null;
let activeThreads = 1;

const post = (msg) => self.postMessage(msg);
const lastProgress = {};

function stage(key, state, details) {
  post(Object.assign({ type: "stage", key, state }, details));
}

function progress(key, received, total) {
  const now = performance.now();
  const finished = total > 0 && received >= total;
  if (!finished && key in lastProgress && now - lastProgress[key] < PROGRESS_INTERVAL) return;
  lastProgress[key] = now;
  stage(key, "run", total > 0 ? { received, total } : { received });
}

function countRuntimeDownload() {
  const plainFetch = self.fetch;
  self.fetch = async function (...args) {
    const response = await plainFetch.apply(self, args);
    try {
      const target = args[0];
      const url = String(target && typeof target === "object" && "url" in target ? target.url : target);
      if (!url.split(/[?#]/)[0].endsWith(RUNTIME_BINARY) || !response.ok || !response.body) return response;
      const total = Number(response.headers.get("content-length")) || RUNTIME_BINARY_BYTES;
      let received = 0;
      const counter = new TransformStream({
        transform(chunk, controller) {
          received += chunk.byteLength;
          progress("engine", received, total);
          controller.enqueue(chunk);
        },
      });
      return new Response(response.body.pipeThrough(counter), {
        status: response.status,
        statusText: response.statusText,
        headers: response.headers,
      });
    } catch {
      return response;
    }
  };
}

async function fetchCachedBytes(url, onChunk, fallbackTotal) {
  const cache = "caches" in self ? await caches.open(CACHE_NAME).catch(() => null) : null;
  if (cache) {
    const hit = await cache.match(url);
    if (hit && hit.ok) {
      const buf = await hit.arrayBuffer();
      onChunk(buf.byteLength, true);
      return { bytes: new Uint8Array(buf), cached: true };
    }
  }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} при завантаженні ${url}`);
  const total = Number(resp.headers.get("content-length")) || fallbackTotal || 0;

  if (!resp.body) {
    const buf = await resp.arrayBuffer();
    if (cache) cache.put(url, new Response(buf.slice(0), { headers: resp.headers })).catch(() => {});
    onChunk(buf.byteLength, false);
    return { bytes: new Uint8Array(buf), cached: false };
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    onChunk(value.byteLength, false);
  }
  const out = new Uint8Array(received);
  let off = 0;
  for (let i = 0; i < chunks.length; i++) {
    out.set(chunks[i], off);
    off += chunks[i].byteLength;
  }
  if (cache) {
    const headers = new Headers(resp.headers);
    headers.set("content-length", String(received));
    cache.put(url, new Response(out.buffer.slice(0), { status: 200, headers })).catch(() => {});
  }
  return { bytes: out, cached: false };
}

function decodeBase64(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

async function init() {
  try {
    countRuntimeDownload();

    // 1. Load config.json first so we know exact model file sizes
    const cfgResp = await fetch("model/config.json", { cache: "no-store" });
    if (!cfgResp.ok) throw new Error(`HTTP ${cfgResp.status} при завантаженні model/config.json`);
    cfg = await cfgResp.json();
    vocab = new NormalizerCore.Vocab(cfg.vocab_chars, cfg.specials);

    // 2. Boot WASM SIMD runtime
    stage("engine", "run");
    const canThread = Boolean(self.crossOriginIsolated && typeof SharedArrayBuffer !== "undefined");
    const cores = navigator.hardwareConcurrency || 2;
    activeThreads = canThread ? Math.min(4, Math.max(1, cores - 1)) : 1;

    ort.env.wasm.wasmPaths = RUNTIME_FOLDER;
    ort.env.wasm.numThreads = activeThreads;
    ort.env.wasm.simd = true;
    ort.env.wasm.proxy = false;

    const tinySess = await ort.InferenceSession.create(decodeBase64(TINY_MODEL), {
      executionProviders: ["wasm"],
      intraOpNumThreads: activeThreads,
    });
    if (tinySess.release) await tinySess.release();
    stage("engine", "done", { threads: activeThreads });

    // 3. Download/cache the 3 ONNX graphs with combined progress
    const files = ["encoder.onnx", "spans.onnx", "decoder_step.onnx"];
    const totalModelBytes = files.reduce((acc, f) => acc + (cfg.files[f] || 0), 0);
    let loadedBytes = 0;
    let allCached = true;
    stage("model", "run", { received: 0, total: totalModelBytes });

    const buffers = {};
    for (const fn of files) {
      const res = await fetchCachedBytes(
        `model/${fn}?v=${cfg.version}`,
        (delta) => {
          loadedBytes += delta;
          progress("model", loadedBytes, totalModelBytes);
        },
        cfg.files[fn] || 0
      );
      buffers[fn] = res.bytes;
      if (!res.cached) allCached = false;
    }
    stage("model", "done", { cached: allCached, received: loadedBytes, total: totalModelBytes });

    // 4. Create ONNX Runtime sessions
    stage("init", "run");
    const sessOpts = {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
      intraOpNumThreads: activeThreads,
      interOpNumThreads: 1,
    };
    encSess = await ort.InferenceSession.create(buffers["encoder.onnx"], sessOpts);
    spanSess = await ort.InferenceSession.create(buffers["spans.onnx"], sessOpts);
    decSess = await ort.InferenceSession.create(buffers["decoder_step.onnx"], sessOpts);
    stage("init", "done");

    post({
      type: "ready",
      version: cfg.version,
      step: cfg.step,
      params: cfg.params,
      modelBytes: totalModelBytes,
      threads: activeThreads,
    });
  } catch (err) {
    post({ type: "error", message: String(err && err.message ? err.message : err) });
  }
}

// Helper: append step_k (L, N, H, 1, dh) onto past_k (L, N, H, P, dh) -> (L, N, H, P+1, dh)
function concatCache(pastData, stepData, L, N, H, P, dh) {
  const newP = P + 1;
  const out = new Float32Array(L * N * H * newP * dh);
  const oldStride = P * dh;
  const newStride = newP * dh;
  const totalHeads = L * N * H;
  for (let idx = 0; idx < totalHeads; idx++) {
    const srcOff = idx * oldStride;
    const dstOff = idx * newStride;
    out.set(pastData.subarray(srcOff, srcOff + oldStride), dstOff);
    out.set(stepData.subarray(idx * dh, (idx + 1) * dh), dstOff + oldStride);
  }
  return out;
}

// Helper: slice batch axis N (axis 1 of (L, N, H, P, dh)) for active spans
function sliceCacheBatch(data, keepIdx, L, oldN, H, P, dh) {
  const newN = keepIdx.length;
  const headBlock = H * P * dh;
  const out = new Float32Array(L * newN * headBlock);
  for (let l = 0; l < L; l++) {
    const srcLayer = l * oldN * headBlock;
    const dstLayer = l * newN * headBlock;
    for (let j = 0; j < newN; j++) {
      const k = keepIdx[j];
      const sOff = srcLayer + k * headBlock;
      out.set(data.subarray(sOff, sOff + headBlock), dstLayer + j * headBlock);
    }
  }
  return out;
}

function sliceMaskBatch(data, keepIdx, W) {
  const out = new Uint8Array(keepIdx.length * W);
  for (let j = 0; j < keepIdx.length; j++) {
    const sOff = keepIdx[j] * W;
    out.set(data.subarray(sOff, sOff + W), j * W);
  }
  return out;
}

function makeInt64(arr) {
  const b = new BigInt64Array(arr.length);
  for (let i = 0; i < arr.length; i++) b[i] = BigInt(arr[i]);
  return b;
}

async function normalizeText(text) {
  const t0 = performance.now();
  const chars = Array.from(text);
  if (chars.length === 0) {
    return { output: "", spans: [], segments: [], elapsedMs: 0, charCount: 0, threads: activeThreads };
  }

  const wins = NormalizerCore.planWindows(chars, cfg.max_len, cfg.overlap);
  const found = [];
  const L_dec = cfg.dec_layers;
  const H = cfg.heads;
  const dh = cfg.dh;
  const D = cfg.d;
  const V = cfg.vocab_size;
  const BOS = cfg.specials.BOS;
  const EOS = cfg.specials.EOS;
  const classes = cfg.taxonomy.classes;
  const attrValues = cfg.taxonomy.attr_values;

  for (let wi = 0; wi < wins.length; wi++) {
    const w = wins[wi];
    const chunkChars = chars.slice(w.start, w.end);
    const { ids, offs } = vocab.encode(chunkChars);
    if (!ids.length) continue;

    const L_tok = ids.length;
    const idsTensor = new ort.Tensor("int64", makeInt64(ids), [1, L_tok]);
    const maskBytes = new Uint8Array(L_tok);
    maskBytes.fill(1);
    const maskTensor = new ort.Tensor("bool", maskBytes, [1, L_tok]);

    // 1. Part 1 encoder + BIOES emissions
    const encOut = await encSess.run({ ids: idsTensor, mask: maskTensor });
    const path = NormalizerCore.viterbi(
      encOut.emissions.data,
      L_tok,
      cfg.crf.trans,
      cfg.crf.start,
      cfg.crf.end
    );
    const tokSpans = NormalizerCore.spansFromTags(path);

    const sb = [];
    const ss = [];
    const se = [];
    const meta = [];
    for (let i = 0; i < tokSpans.length; i++) {
      const [ts, te] = tokSpans[i];
      const [relCs, relCe] = NormalizerCore.tokenSpanToChars(offs, chunkChars.length, ts, te);
      const cs = relCs + w.start;
      const ce = relCe + w.start;
      if (cs >= w.coreLo && cs < w.coreHi) {
        sb.push(0);
        ss.push(ts);
        se.push(te);
        meta.push({ cs, ce, ts, te });
      }
    }
    if (!sb.length) continue;

    // 2. Part 2 + Part 3 memory & cross-KV
    const N0 = sb.length;
    let winW = 1;
    for (let i = 0; i < N0; i++) {
      const ws = Math.max(0, ss[i] - cfg.ctx);
      const we = Math.min(L_tok, se[i] + cfg.ctx);
      if (we - ws > winW) winW = we - ws;
    }

    const spOut = await spanSess.run({
      hidden: encOut.hidden,
      mask: maskTensor,
      sb: new ort.Tensor("int64", makeInt64(sb), [N0]),
      ss: new ort.Tensor("int64", makeInt64(ss), [N0]),
      se: new ort.Tensor("int64", makeInt64(se), [N0]),
      win_w: new ort.Tensor("int64", makeInt64([winW]), [1]),
    });

    // Extract Part 1 class & Part 2 attributes for inspection table
    const spanInfos = [];
    const clsData = spOut.cls.data;
    const nCls = classes.length;
    const attrDatas = [spOut.case.data, spOut.gender.data, spOut.number.data, spOut.animacy.data, spOut.mode.data];
    for (let i = 0; i < N0; i++) {
      const clsIdx = NormalizerCore.argmaxRow(clsData, i * nCls, nCls);
      const aVals = [];
      for (let a = 0; a < 5; a++) {
        const sz = attrValues[a].length;
        aVals.push(attrValues[a][NormalizerCore.argmaxRow(attrDatas[a], i * sz, sz)]);
      }
      spanInfos.push({
        start: meta[i].cs,
        end: meta[i].ce,
        raw: chars.slice(meta[i].cs, meta[i].ce).join(""),
        cls: classes[clsIdx],
        case_: aVals[0],
        gender: aVals[1],
        number: aVals[2],
        animacy: aVals[3],
        mode: aVals[4],
      });
    }

    // 3. Part 3 KV-cached autoregressive decoding
    const prefixData = spOut.prefix.data; // (N0, 2, D)
    const p0Vec = new Float32Array(N0 * D);
    const p1Vec = new Float32Array(N0 * D);
    for (let i = 0; i < N0; i++) {
      p0Vec.set(prefixData.subarray(i * 2 * D, i * 2 * D + D), i * D);
      p1Vec.set(prefixData.subarray(i * 2 * D + D, i * 2 * D + 2 * D), i * D);
    }

    let curN = N0;
    let crossK = spOut.cross_k.data;
    let crossV = spOut.cross_v.data;
    let memMask = spOut.mem_mask.data;

    const zerosTok = new BigInt64Array(N0);
    const bosTok = new BigInt64Array(N0);
    bosTok.fill(BigInt(BOS));
    const zerosVec = new Float32Array(N0 * D);
    const trueFlag = new ort.Tensor("bool", new Uint8Array([1]), [1]);
    const falseFlag = new ort.Tensor("bool", new Uint8Array([0]), [1]);

    // pos = 0 (prefix class)
    const d0 = await decSess.run({
      tok_id: new ort.Tensor("int64", zerosTok, [N0]),
      prefix_vec: new ort.Tensor("float32", p0Vec, [N0, D]),
      use_prefix: trueFlag,
      pos: new ort.Tensor("int64", makeInt64([0]), [1]),
      past_k: new ort.Tensor("float32", new Float32Array(L_dec * N0 * H * 1 * dh), [L_dec, N0, H, 1, dh]),
      past_v: new ort.Tensor("float32", new Float32Array(L_dec * N0 * H * 1 * dh), [L_dec, N0, H, 1, dh]),
      past_valid: new ort.Tensor("bool", new Uint8Array([0]), [1]),
      cross_k: new ort.Tensor("float32", crossK, [L_dec, N0, H, winW, dh]),
      cross_v: new ort.Tensor("float32", crossV, [L_dec, N0, H, winW, dh]),
      mem_mask: new ort.Tensor("bool", memMask, [N0, winW]),
    });
    let pk = d0.step_k.data;
    let pv = d0.step_v.data;
    let P = 1;

    // pos = 1 (prefix form)
    const d1 = await decSess.run({
      tok_id: new ort.Tensor("int64", zerosTok, [N0]),
      prefix_vec: new ort.Tensor("float32", p1Vec, [N0, D]),
      use_prefix: trueFlag,
      pos: new ort.Tensor("int64", makeInt64([1]), [1]),
      past_k: new ort.Tensor("float32", pk, [L_dec, N0, H, P, dh]),
      past_v: new ort.Tensor("float32", pv, [L_dec, N0, H, P, dh]),
      past_valid: new ort.Tensor("bool", new Uint8Array([1]), [1]),
      cross_k: new ort.Tensor("float32", crossK, [L_dec, N0, H, winW, dh]),
      cross_v: new ort.Tensor("float32", crossV, [L_dec, N0, H, winW, dh]),
      mem_mask: new ort.Tensor("bool", memMask, [N0, winW]),
    });
    pk = concatCache(pk, d1.step_k.data, L_dec, N0, H, P, dh);
    pv = concatCache(pv, d1.step_v.data, L_dec, N0, H, P, dh);
    P = 2;

    // pos = 2 (BOS -> first character logits)
    const valid2 = new Uint8Array(2);
    valid2.fill(1);
    const d2 = await decSess.run({
      tok_id: new ort.Tensor("int64", bosTok, [N0]),
      prefix_vec: new ort.Tensor("float32", zerosVec, [N0, D]),
      use_prefix: falseFlag,
      pos: new ort.Tensor("int64", makeInt64([2]), [1]),
      past_k: new ort.Tensor("float32", pk, [L_dec, N0, H, P, dh]),
      past_v: new ort.Tensor("float32", pv, [L_dec, N0, H, P, dh]),
      past_valid: new ort.Tensor("bool", valid2, [2]),
      cross_k: new ort.Tensor("float32", crossK, [L_dec, N0, H, winW, dh]),
      cross_v: new ort.Tensor("float32", crossV, [L_dec, N0, H, winW, dh]),
      mem_mask: new ort.Tensor("bool", memMask, [N0, winW]),
    });
    pk = concatCache(pk, d2.step_k.data, L_dec, N0, H, P, dh);
    pv = concatCache(pv, d2.step_v.data, L_dec, N0, H, P, dh);
    P = 3;

    let logitsData = d2.logits.data;
    const maxLens = ss.map((s, idx) => Math.min(16 * (se[idx] - s) + 32, cfg.max_decode));
    let active = [];
    const outs = [];
    for (let i = 0; i < N0; i++) {
      active.push(i);
      outs.push([]);
    }

    let pos = 3;
    let step = 0;
    while (active.length > 0) {
      const keepJ = [];
      const nextToks = [];
      for (let j = 0; j < active.length; j++) {
        const spanIdx = active[j];
        const tk = step >= maxLens[spanIdx] ? EOS : NormalizerCore.argmaxRow(logitsData, j * V, V);
        if (tk === EOS) continue;
        outs[spanIdx].push(tk);
        keepJ.push(j);
        nextToks.push(tk);
      }
      if (!keepJ.length) break;

      if (keepJ.length < active.length) {
        pk = sliceCacheBatch(pk, keepJ, L_dec, curN, H, P, dh);
        pv = sliceCacheBatch(pv, keepJ, L_dec, curN, H, P, dh);
        crossK = sliceCacheBatch(crossK, keepJ, L_dec, curN, H, winW, dh);
        crossV = sliceCacheBatch(crossV, keepJ, L_dec, curN, H, winW, dh);
        memMask = sliceMaskBatch(memMask, keepJ, winW);
        active = keepJ.map((j) => active[j]);
        curN = active.length;
      }

      const validP = new Uint8Array(P);
      validP.fill(1);
      const dn = await decSess.run({
        tok_id: new ort.Tensor("int64", makeInt64(nextToks), [curN]),
        prefix_vec: new ort.Tensor("float32", new Float32Array(curN * D), [curN, D]),
        use_prefix: falseFlag,
        pos: new ort.Tensor("int64", makeInt64([pos]), [1]),
        past_k: new ort.Tensor("float32", pk, [L_dec, curN, H, P, dh]),
        past_v: new ort.Tensor("float32", pv, [L_dec, curN, H, P, dh]),
        past_valid: new ort.Tensor("bool", validP, [P]),
        cross_k: new ort.Tensor("float32", crossK, [L_dec, curN, H, winW, dh]),
        cross_v: new ort.Tensor("float32", crossV, [L_dec, curN, H, winW, dh]),
        mem_mask: new ort.Tensor("bool", memMask, [curN, winW]),
      });
      pk = concatCache(pk, dn.step_k.data, L_dec, curN, H, P, dh);
      pv = concatCache(pv, dn.step_v.data, L_dec, curN, H, P, dh);
      P += 1;
      logitsData = dn.logits.data;
      pos += 1;
      step += 1;
    }

    for (let i = 0; i < N0; i++) {
      spanInfos[i].norm = vocab.decode(outs[i]);
      found.push(spanInfos[i]);
    }
  }

  const merged = NormalizerCore.mergeAndSplice(chars, found);
  return {
    output: merged.output,
    spans: merged.spans,
    segments: merged.segments,
    elapsedMs: performance.now() - t0,
    charCount: chars.length,
    threads: activeThreads,
  };
}

self.onmessage = async (ev) => {
  const msg = ev.data || {};
  if (msg.type === "init") {
    await init();
  } else if (msg.type === "normalize") {
    try {
      const res = await normalizeText(String(msg.text || ""));
      post(Object.assign({ type: "result", id: msg.id }, res));
    } catch (err) {
      post({ type: "error", id: msg.id, message: String(err && err.message ? err.message : err) });
    }
  }
};
