// Pure-JS core for Ukrainian TTS text normalizer (mirrors normalizer/src/{vocab,taxonomy,infer}.py).
// Works identically in Web Worker and Node/browser main thread. Zero external dependencies.
"use strict";

(function (global) {
  const _utf8Enc = new TextEncoder();
  const _utf8Dec = new TextDecoder("utf-8", { fatal: false });

  const TAG_O = 0, TAG_B = 1, TAG_I = 2, TAG_E = 3, TAG_S = 4;

  class Vocab {
    constructor(charsStr, specials) {
      this.chars = Array.from(charsStr);
      this.PAD = specials.PAD;
      this.BOS = specials.BOS;
      this.EOS = specials.EOS;
      this.MASK = specials.MASK;
      this.BYTE0 = specials.BYTE0;
      this.FIRST_CHAR = specials.FIRST_CHAR;
      this.charToId = new Map();
      for (let i = 0; i < this.chars.length; i++) {
        this.charToId.set(this.chars[i], this.FIRST_CHAR + i);
      }
    }

    encode(chars) {
      const ids = [];
      const offs = [];
      for (let k = 0; k < chars.length; k++) {
        const ch = chars[k];
        const tid = this.charToId.get(ch);
        if (tid !== undefined) {
          ids.push(tid);
          offs.push(k);
        } else {
          const bytes = _utf8Enc.encode(ch);
          for (let j = 0; j < bytes.length; j++) {
            ids.push(this.BYTE0 + bytes[j]);
            offs.push(k);
          }
        }
      }
      return { ids, offs };
    }

    decode(ids) {
      let out = "";
      let byteBuf = [];
      const flushBytes = () => {
        if (byteBuf.length) {
          out += _utf8Dec.decode(new Uint8Array(byteBuf));
          byteBuf = [];
        }
      };
      for (let i = 0; i < ids.length; i++) {
        const id = ids[i];
        if (id === this.EOS) break;
        if (id >= this.BYTE0 && id < this.FIRST_CHAR) {
          byteBuf.push(id - this.BYTE0);
          continue;
        }
        flushBytes();
        if (id >= this.FIRST_CHAR) {
          const ch = this.chars[id - this.FIRST_CHAR];
          if (ch !== undefined) out += ch;
        }
      }
      flushBytes();
      return out;
    }
  }

  function tokenSpanToChars(offs, nChars, ts, te) {
    const cs = offs[ts];
    let ce = nChars;
    if (te < offs.length) {
      const lastChar = offs[te - 1];
      let nextChar = offs[te];
      if (nextChar === lastChar) {
        ce = lastChar + 1;
      } else {
        ce = nextChar;
      }
    }
    return [cs, ce];
  }

  function viterbi(emissions, length, trans, start, end) {
    const n = start.length; // 5
    const score = new Float32Array(n);
    for (let j = 0; j < n; j++) score[j] = start[j] + emissions[j];

    const bps = length > 1 ? new Int32Array((length - 1) * n) : null;
    const nextScore = new Float32Array(n);

    for (let t = 1; t < length; t++) {
      const emBase = t * n;
      const bpBase = (t - 1) * n;
      for (let to = 0; to < n; to++) {
        let bestVal = -Infinity;
        let bestFrom = 0;
        for (let fr = 0; fr < n; fr++) {
          const val = score[fr] + trans[fr][to];
          if (val > bestVal) {
            bestVal = val;
            bestFrom = fr;
          }
        }
        nextScore[to] = bestVal + emissions[emBase + to];
        bps[bpBase + to] = bestFrom;
      }
      score.set(nextScore);
    }

    let bestTag = 0;
    let bestFinal = -Infinity;
    for (let j = 0; j < n; j++) {
      const val = score[j] + end[j];
      if (val > bestFinal) {
        bestFinal = val;
        bestTag = j;
      }
    }

    const path = new Array(length);
    let tag = bestTag;
    path[length - 1] = tag;
    for (let t = length - 2; t >= 0; t--) {
      tag = bps[t * n + tag];
      path[t] = tag;
    }
    return path;
  }

  function spansFromTags(tags) {
    const spans = [];
    let start = null;
    for (let k = 0; k < tags.length; k++) {
      const t = tags[k];
      if (t === TAG_S) {
        spans.push([k, k + 1]);
        start = null;
      } else if (t === TAG_B) {
        start = k;
      } else if (t === TAG_E && start !== null) {
        spans.push([start, k + 1]);
        start = null;
      } else if (t === TAG_O) {
        start = null;
      }
    }
    return spans;
  }

  function planWindows(chars, maxLen, overlap) {
    const n = chars.length;
    if (n <= maxLen) return [{ start: 0, end: n, coreLo: 0, coreHi: n }];

    // Build sentence-end cut indices in code-point coordinates
    const text = chars.join("");
    const codeUnitToCp = new Int32Array(text.length + 1);
    let cu = 0;
    for (let cp = 0; cp < n; cp++) {
      const len = chars[cp].length;
      for (let j = 0; j < len; j++) codeUnitToCp[cu + j] = cp;
      cu += len;
    }
    codeUnitToCp[text.length] = n;

    const cutSet = new Set([0, n]);
    const sentRe = /[.!?…]+["»)\]]*\s+/g;
    let m;
    while ((m = sentRe.exec(text)) !== null) {
      cutSet.add(codeUnitToCp[m.index + m[0].length]);
    }
    const cuts = Array.from(cutSet).sort((a, b) => a - b);

    const wins = [];
    const half = Math.floor(overlap / 2);
    let a = 0;
    while (a < n) {
      let bestFit = -1;
      for (let i = 0; i < cuts.length; i++) {
        const c = cuts[i];
        if (c > a && c <= a + maxLen - overlap) bestFit = c;
      }
      if (bestFit !== -1) {
        wins.push({
          start: Math.max(0, a - half),
          end: Math.min(n, bestFit + half),
          coreLo: a,
          coreHi: bestFit,
        });
        a = bestFit;
        continue;
      }
      let b = n;
      for (let i = 0; i < cuts.length; i++) {
        if (cuts[i] > a) {
          b = cuts[i];
          break;
        }
      }
      let pos = a;
      let lo = a;
      while (true) {
        const end = Math.min(pos + maxLen, b);
        const hi = end === b ? b : end - half;
        wins.push({ start: pos, end, coreLo: lo, coreHi: hi });
        if (end === b) break;
        let nxt = end - overlap;
        const limit = Math.min(nxt + half, hi);
        for (let k = nxt; k < limit; k++) {
          if (/\s/.test(chars[k])) {
            nxt = k + 1;
            break;
          }
        }
        pos = nxt;
        lo = hi;
      }
      a = b;
    }
    return wins;
  }

  function mergeAndSplice(chars, rawSpans) {
    const sorted = rawSpans.slice().sort((a, b) => a.start - b.start || a.end - b.end);
    const kept = [];
    for (let i = 0; i < sorted.length; i++) {
      const s = sorted[i];
      if (kept.length && s.start < kept[kept.length - 1].end) continue;
      kept.push(s);
    }
    const parts = [];
    const segments = []; // [{ type: 'plain'|'span', text, span? }]
    let cur = 0;
    for (let i = 0; i < kept.length; i++) {
      const sp = kept[i];
      if (sp.start > cur) {
        const plain = chars.slice(cur, sp.start).join("");
        parts.push(plain);
        segments.push({ type: "plain", text: plain });
      }
      parts.push(sp.norm);
      segments.push({ type: "span", text: sp.norm, span: sp });
      cur = sp.end;
    }
    if (cur < chars.length) {
      const tail = chars.slice(cur).join("");
      parts.push(tail);
      segments.push({ type: "plain", text: tail });
    }
    return { output: parts.join(""), spans: kept, segments };
  }

  function argmaxRow(data, offset, len) {
    let best = 0;
    let bestVal = data[offset];
    for (let i = 1; i < len; i++) {
      const v = data[offset + i];
      if (v > bestVal) {
        bestVal = v;
        best = i;
      }
    }
    return best;
  }

  global.NormalizerCore = {
    Vocab,
    tokenSpanToChars,
    viterbi,
    spansFromTags,
    planWindows,
    mergeAndSplice,
    argmaxRow,
  };
})(typeof self !== "undefined" ? self : globalThis);
