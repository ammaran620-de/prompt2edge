/* Prompt2Edge browser runtime: the same steps as p2e/runtime (letterbox, decode + per-class NMS,
   per-class thresholds, IoU tracker, debounced rules with cooldown), written for the browser.
   Works in a page (window.P2E) and in Node (module.exports) so it can be tested against the Python runtime. */
(function (root) {
  'use strict';

  function letterbox(w, h, size) {
    const r = Math.min(size / h, size / w);
    const nw = Math.round(w * r), nh = Math.round(h * r);
    const dw = (size - nw) / 2, dh = (size - nh) / 2;
    return { r, nw, nh, left: Math.round(dw - 0.1), top: Math.round(dh - 0.1) };
  }

  // RGBA pixels of the letterboxed size x size image -> float32 CHW in 0..1 (the model's input)
  function toInput(rgba, size) {
    const n = size * size, out = new Float32Array(3 * n);
    for (let i = 0, j = 0; i < n; i++, j += 4) {
      out[i] = rgba[j] / 255; out[n + i] = rgba[j + 1] / 255; out[2 * n + i] = rgba[j + 2] / 255;
    }
    return out;
  }

  function iou(a, b) {
    const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
    const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    const inter = ix * iy, ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return ua > 0 ? inter / ua : 0;
  }

  // YOLO head output (4 + nc, N), row-major -> boxes in model pixels after per-class NMS and per-class thresholds
  function decode(data, nc, n, classConf, iouThr) {
    const minConf = Math.min.apply(null, classConf);
    const cand = [];
    for (let k = 0; k < n; k++) {
      let best = -1, s = 0;
      for (let c = 0; c < nc; c++) { const v = data[(4 + c) * n + k]; if (v > s) { s = v; best = c; } }
      if (best < 0 || s < minConf) continue;
      const cx = data[k], cy = data[n + k], w = data[2 * n + k], h = data[3 * n + k];
      cand.push({ box: [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], score: s, cls: best });
    }
    cand.sort((a, b) => b.score - a.score);
    const keep = [];
    for (const d of cand) {
      if (keep.length >= 300) break;
      if (keep.some(k => k.cls === d.cls && iou(k.box, d.box) > iouThr)) continue;
      keep.push(d);
    }
    return keep.filter(d => d.score >= classConf[d.cls]);
  }

  function toFrame(dets, lb, fw, fh) {
    const clip = (v, hi) => Math.max(0, Math.min(hi, v));
    return dets.map(d => ({ cls: d.cls, score: d.score, box: [
      clip((d.box[0] - lb.left) / lb.r, fw), clip((d.box[1] - lb.top) / lb.r, fh),
      clip((d.box[2] - lb.left) / lb.r, fw), clip((d.box[3] - lb.top) / lb.r, fh)] }));
  }

  // Greedy IoU tracker per class (p2e/runtime/tracker.py)
  class Tracker {
    constructor(iouMatch = 0.3, maxMissed = 10, minHits = 2) {
      this.iouMatch = iouMatch; this.maxMissed = maxMissed; this.minHits = minHits; this.tracks = []; this.next = 1;
    }
    update(dets) {
      const used = new Set();
      const classes = new Set(dets.map(d => d.cls).concat(this.tracks.map(t => t.cls)));
      for (const c of classes) {
        const ts = this.tracks.filter(t => t.cls === c), ds = dets.map((d, i) => i).filter(i => dets[i].cls === c);
        const pairs = [];
        for (const t of ts) for (const i of ds) pairs.push([iou(t.box, dets[i].box), t, i]);
        pairs.sort((a, b) => b[0] - a[0]);
        const doneT = new Set();
        for (const [v, t, i] of pairs) {
          if (v < this.iouMatch) break;
          if (doneT.has(t) || used.has(i)) continue;
          t.box = dets[i].box.slice(); t.score = dets[i].score; t.hits++; t.missed = -1;
          doneT.add(t); used.add(i);
        }
      }
      for (const t of this.tracks) t.missed++;
      dets.forEach((d, i) => { if (!used.has(i)) this.tracks.push({ id: this.next++, cls: d.cls, box: d.box.slice(), score: d.score, hits: 1, missed: 0 }); });
      this.tracks = this.tracks.filter(t => t.missed <= this.maxMissed);
      return this.tracks.filter(t => t.missed === 0 && t.hits >= this.minHits);
    }
  }

  const REGIONS = { top: [0, 0.30], torso: [0.18, 0.65], full: [0, 1] };
  function regionBox(b, region) { const [lo, hi] = REGIONS[region], h = b[3] - b[1]; return [b[0], b[1] + lo * h, b[2], b[1] + hi * h]; }
  function overlap(item, reg) {
    const ix = Math.max(0, Math.min(item[2], reg[2]) - Math.max(item[0], reg[0]));
    const iy = Math.max(0, Math.min(item[3], reg[3]) - Math.max(item[1], reg[1]));
    return ix * iy / Math.max(1e-6, (item[2] - item[0]) * (item[3] - item[1]));
  }
  function hasItem(subject, items, region, minOverlap) { const reg = regionBox(subject, region); return items.some(it => overlap(it, reg) >= minOverlap); }
  function gap(a, b) {
    const dx = Math.max(0, Math.max(a[0], b[0]) - Math.min(a[2], b[2])), dy = Math.max(0, Math.max(a[1], b[1]) - Math.min(a[3], b[3]));
    return Math.hypot(dx, dy);
  }

  // Zones are polygons in shares of the frame. A point on the edge counts as inside, as on the server.
  function pointInPolygon(x, y, poly) {
    const eps = 1e-6, n = poly.length;
    for (let i = 0; i < n; i++) {
      const [x1, y1] = poly[i], [x2, y2] = poly[(i + 1) % n];
      const cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1);
      if (Math.abs(cross) <= eps * Math.max(1, Math.abs(x2 - x1) + Math.abs(y2 - y1)) &&
          x >= Math.min(x1, x2) - eps && x <= Math.max(x1, x2) + eps && y >= Math.min(y1, y2) - eps && y <= Math.max(y1, y2) + eps) return true;
    }
    let inside = false;
    for (let i = 0; i < n; i++) {
      const [x1, y1] = poly[i], [x2, y2] = poly[(i + 1) % n];
      if ((y1 > y) !== (y2 > y) && x < (x2 - x1) * (y - y1) / ((y2 - y1) || 1e-9) + x1) inside = !inside;
    }
    return inside;
  }
  function segmentsCross(a, b, c, d) {
    const side = (p, q, r) => (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
    return (side(c, d, a) > 0) !== (side(c, d, b) > 0) && (side(a, b, c) > 0) !== (side(a, b, d) > 0);
  }
  // A person stands at the bottom centre of their box. When the box is cut off by the bottom of the frame the
  // feet are out of view, so the lowest quarter of the visible body stands in for them, as on the server.
  const CUT_OFF = 0.01, LOWER_BODY = 0.25;
  function inZone(box, poly, wh) {
    const fx = (box[0] + box[2]) / 2 / wh[0], fy = box[3] / wh[1];
    if (pointInPolygon(fx, fy, poly)) return true;
    if (box[3] < (1 - CUT_OFF) * wh[1]) return false;
    const top = fy - LOWER_BODY * (box[3] - box[1]) / wh[1];
    if (pointInPolygon(fx, top, poly)) return true;
    return poly.some((p, i) => segmentsCross([fx, top], [fx, fy], p, poly[(i + 1) % poly.length]));
  }

  function violates(rule, names, subject, tracks, wh) {
    const p = rule.params || {}, idx = n => names.indexOf(n);
    if (rule.kind === 'zone_presence') return !!(p.polygon && wh) && inZone(subject.box, p.polygon, wh);
    if (p.polygon && wh && !inZone(subject.box, p.polygon, wh)) return false;
    if (rule.kind === 'missing_item') {
      const items = tracks.filter(t => t.cls === idx(p.item)).map(t => t.box);
      return !hasItem(subject.box, items, p.region || 'full', p.min_overlap ?? 0.3);
    }
    if (rule.kind === 'proximity') {
      const h = subject.box[3] - subject.box[1];
      const others = tracks.filter(t => t.cls === idx(p.other)).map(t => t.box).filter(o => overlap(subject.box, o) < (p.skip_inside ?? 0.6));
      return others.some(o => gap(subject.box, o) <= (p.max_gap_heights ?? 0.5) * h);
    }
    if (rule.kind === 'presence') return true;
    return false;
  }

  // Debounced rules: a violation must hold in min_frames of the last window frames; one alert per subject per cooldown
  class Rules {
    // `zones` maps rule name -> polygon for this camera. A restricted-area rule (zone_presence) runs only where it
    // has a zone; any other rule with a zone only judges people whose feet are inside it.
    constructor(spec, zones) {
      this.spec = spec; this.hist = new Map(); this.last = new Map(); zones = zones || {};
      this.rules = spec.rules.filter(r => r.kind !== 'zone_presence' || zones[r.name])
        .map(r => zones[r.name] ? Object.assign({}, r, {params: Object.assign({}, r.params, {polygon: zones[r.name]})}) : r);
    }
    // `judge(rule, track, tracks, wh)` may give a frame's vote for a rule (the two-stage hard hat and vest check);
    // null or undefined leaves it to the detector check, as on the server.
    update(tracks, now, wh, judge) {
      const out = [], names = this.spec.classes;
      for (const rule of this.rules) {
        const subj = names.indexOf((rule.params || {}).subject || 'person');
        for (const t of tracks) {
          if (t.cls !== subj) continue;
          const key = rule.name + '#' + t.id;
          const h = this.hist.get(key) || [];
          const v = judge ? judge(rule, t, tracks, wh) : null;
          h.push(v === null || v === undefined ? violates(rule, names, t, tracks, wh) : !!v);
          while (h.length > (rule.window || 8)) h.shift();
          this.hist.set(key, h);
          const held = h.filter(Boolean).length;
          if (held >= (rule.min_frames || 5) && now - (this.last.get(key) ?? -1e12) >= 1000 * (rule.cooldown_s ?? 30)) {
            this.last.set(key, now);
            out.push({ rule, track: t });
          }
        }
      }
      return out;
    }
    reject(cand, now) { // the second look said no: drop the evidence; this subject can be judged again after the cooldown
      const key = cand.rule.name + '#' + cand.track.id;
      this.hist.set(key, []); this.last.set(key, now);
    }
    pending(track) { // rules still checking for this subject (shown amber, like the live view)
      return this.rules.some(r => { const h = this.hist.get(r.name + '#' + track.id); return h && h.length && h[h.length - 1]; });
    }
  }

  // Region for the zoomed second look: the subject (plus any other box the rule needs), widened by `expand`
  function cropRegion(box, others, w, h, expand = 0.25) {
    const all = [box].concat(others || []);
    const x1 = Math.min(...all.map(b => b[0])), y1 = Math.min(...all.map(b => b[1]));
    const x2 = Math.max(...all.map(b => b[2])), y2 = Math.max(...all.map(b => b[3]));
    const pw = (x2 - x1) * expand, ph = (y2 - y1) * expand;
    const cx1 = Math.floor(Math.max(0, x1 - pw)), cy1 = Math.floor(Math.max(0, y1 - ph));
    const cx2 = Math.floor(Math.min(w, x2 + pw)), cy2 = Math.floor(Math.min(h, y2 + ph));
    return { x: cx1, y: cy1, w: Math.max(1, cx2 - cx1), h: Math.max(1, cy2 - cy1) };
  }

  // Square close-up of a body region for the second-stage classifier (p2e/runtime/twostage.py square_crop):
  // the region of the person box, padded 15% on each side, clipped to the frame. Null when too small.
  function squareRegion(box, region, w, h, pad = 0.15) {
    const [x1, y1, x2, y2] = regionBox(box, region);
    const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2, side = Math.max(x2 - x1, y2 - y1) * (1 + 2 * pad);
    const a = Math.trunc(Math.max(0, cx - side / 2)), b = Math.trunc(Math.max(0, cy - side / 2));
    const c = Math.trunc(Math.min(w, cx + side / 2)), d = Math.trunc(Math.min(h, cy + side / 2));
    if (c - a < 4 || d - b < 4) return null;
    return { x: a, y: b, w: c - a, h: d - b };
  }

  // A frame's two-stage vote (TwoStage.vote): p is the classifier's chance the item is missing (null: no crop).
  // mode "two": the classifier alone; "both": the classifier and the detector check must both say missing.
  function twoStageVote(rule, names, subject, tracks, wh, p, threshold, mode) {
    const poly = (rule.params || {}).polygon;
    if (poly && wh && !inZone(subject.box, poly, wh)) return false;
    const flag = p !== null && p !== undefined && p >= threshold;
    if (mode === 'both') return flag && violates(rule, names, subject, tracks, wh);
    if (mode === 'either') return flag || violates(rule, names, subject, tracks, wh);
    return flag;
  }

  const api = { squareRegion, twoStageVote, regionBox, letterbox, toInput, decode, toFrame, Tracker, Rules, violates, iou, cropRegion, pointInPolygon, inZone };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.P2E = api;
})(typeof window !== 'undefined' ? window : globalThis);
