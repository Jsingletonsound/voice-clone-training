/* Voice clone listening page: page behaviour.
   Numbers come from data/summary.json and data/sibilants.json, clip timing from data/players.json,
   the spectrogram pictures from data/spectrograms.json and every sentence from data/text.json.
   The models are whatever summary.json's design lists, in its order. */
(() => {
  "use strict";

  const $ = (sel, el = document) => el.querySelector(sel);
  const $$ = (sel, el = document) => Array.from(el.querySelectorAll(sel));
  const h = (tag, attrs = {}, ...kids) => {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "style") el.setAttribute("style", v);
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat()) if (kid != null) el.append(kid.nodeType ? kid : document.createTextNode(kid));
    return el;
  };
  const SVGNS = "http://www.w3.org/2000/svg";
  const s = (tag, attrs = {}, parent) => {
    const el = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs)) if (v != null) el.setAttribute(k, v);
    if (parent) parent.append(el);
    return el;
  };
  const MINUS = "−";

  let S = null; // summary.json
  let B = null; // sibilants.json
  let T = null; // text.json
  let P = null; // players.json
  let G = null; // spectrograms.json
  let M = null; // measures.json
  let V = null; // voice_quality.json
  let F4 = null; // figure4.json: the paper's Figure 4 panels
  let PJ = null; // paper.json: the paper's numbers that aren't in the results files
  let MODELS = [];
  const C = {};  // resolved colours, for SVG

  /* ------------------------------------------------------------------ data */
  const TWINS = { summary: "__SUMMARY__", sibilants: "__SIBILANTS__", measures: "__MEASURES__", voice_quality: "__VOICE_QUALITY__",
    text: "__TEXT__", players: "__PLAYERS__", spectrograms: "__SPECTROGRAMS__", figure4: "__FIGURE4__", paper: "__PAPER__" };
  const script = (src) => new Promise((ok, no) => {
    const el = document.createElement("script");
    el.src = src; el.onload = ok; el.onerror = no;
    document.head.append(el);
  });

  const FROM_DISK = location.protocol === "file:";
  async function load() {
    const names = Object.keys(TWINS);
    if (FROM_DISK) {
      await Promise.all(names.map((n) => script(`data/${n}.js`)));
      return names.map((n) => window[TWINS[n]]);
    }
    try {
      return await Promise.all(names.map((n) => fetch(`data/${n}.json`).then((r) => {
        if (!r.ok) throw new Error(`data/${n}.json: HTTP ${r.status}`);
        return r.json();
      })));
    } catch (e) {
      // Opened from disk, browsers block fetch(): read the .js twins instead.
      await Promise.all(names.map((n) => script(`data/${n}.js`)));
      return names.map((n) => window[TWINS[n]]);
    }
  }

  /* ------------------------------------------------------------------ values */
  // A path walks the JSON: "*" takes every child, "key=value" every array element whose key
  // equals value, "main:L2" (or "main:*", "main:L2:best") the takes summary.json lists as main.
  function mainSet(seg) {
    const [, L, m] = seg.split(":");
    const lines = L === "*" ? Object.keys(S.main) : [L];
    return new Set(lines.flatMap((l) => Object.entries(S.main[l] || {}).filter(([mm]) => !m || mm === m).flatMap(([, ns]) => ns)));
  }

  function walk(root, path) {
    let cur = [root];
    for (const seg of path.split(".")) {
      const next = [];
      for (const o of cur) {
        if (o == null || typeof o !== "object") continue;
        if (seg === "*") next.push(...Object.values(o));
        else if (seg.startsWith("main:")) {
          const set = mainSet(seg);
          if (Array.isArray(o)) next.push(...o.filter((e) => set.has(e.name || e.take)));
          else next.push(...Object.keys(o).filter((k) => set.has(k)).map((k) => o[k]));
        } else if (seg.startsWith("prefix:")) {
          const pre = seg.slice(7);
          next.push(...Object.keys(o).filter((k) => k.startsWith(pre)).map((k) => o[k]));
        } else if (seg.includes("=") && Array.isArray(o)) {
          const [k, v] = seg.split("=");
          next.push(...o.filter((e) => String(e[k]) === v));
        } else if (o[seg] !== undefined) next.push(o[seg]);
      }
      cur = next;
    }
    return cur;
  }

  function raw(spec) {
    if (spec.diff) return raw(spec.diff[0]) - raw(spec.diff[1]);
    let xs;
    if (spec.ltas_hz) {
      const L = S.ltas_l2, c = L.centers_hz;
      const i = c.reduce((b, f, k) => (Math.abs(f - spec.ltas_hz) < Math.abs(c[b] - spec.ltas_hz) ? k : b), 0);
      xs = MODELS.map((m) => L[m][i] - L.me[i]);
    } else if (!spec.formant_hz) {
      const root = { summary: S, sibilants: B, players: P, spectrograms: G, measures: M, voice_quality: V, figure4: F4, paper: PJ }[spec.src || "summary"];
      xs = (spec.paths || [spec.path]).flatMap((p) => walk(root, p));
    }
    if (spec.formant_hz) {
      // How far each formant of each take sits from my read's, in Hz (percent of my read's formant).
      const takes = walk(S, `takes.${spec.formant_hz}`);
      xs = takes.flatMap((t) => [1, 2, 3, 4].map((k) => Math.abs(t[`F${k}_pct`]) / 100 * S.reads[t.line].formants_line[`F${k}_hz`]));
      return Math.max(...xs);
    }
    if (spec.below) { const ref = raw(spec.below); xs = xs.map((v) => ref - v); }
    if (spec.agg === "count") return xs.length;
    if (!xs.length) throw new Error(`no value at ${JSON.stringify(spec)}`);
    if (typeof xs[0] === "string" || Array.isArray(xs[0])) return xs[0];
    if (spec.abs) xs = xs.map(Math.abs);
    if (spec.scale) xs = xs.map((v) => v * spec.scale);
    const byAbs = [...xs].sort((a, b) => Math.abs(a) - Math.abs(b));
    switch (spec.agg) {
      case "min": return Math.min(...xs);
      case "max": return Math.max(...xs);
      case "mean": return xs.reduce((a, b) => a + b, 0) / xs.length;
      case "spread": return Math.max(...xs) - Math.min(...xs);
      case "maxabs": return Math.max(...xs.map(Math.abs));
      case "nearest0": return byAbs[0];
      case "farthest0": return byAbs[byAbs.length - 1];
      default:
        if (xs.length !== 1) throw new Error(`${xs.length} values at ${JSON.stringify(spec)}`);
        return xs[0];
    }
  }

  const WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"];
  const fixed = (v, d) => { const t = Math.abs(v).toFixed(d); return (v < 0 && +t !== 0 ? MINUS : "") + t; };
  const signed = (v, d) => { const t = Math.abs(v).toFixed(d); return (+t === 0 ? "" : v < 0 ? MINUS : "+") + t; };
  const decimals = (v) => Math.max(1, (String(v).split(".")[1] || "").length);
  const FMT = {
    1: (v) => fixed(v, 1),
    2: (v) => fixed(v, 2),
    int: (v) => { const r = Math.round(v); return (r < 0 ? MINUS : "") + Math.abs(r); },
    round10: (v) => String(Math.round(v / 10) * 10),
    s1: (v) => signed(v, 1),
    word: (v) => WORDS[v] || String(v),
    Word: (v) => { const w = WORDS[v] || String(v); return w[0].toUpperCase() + w.slice(1); },
    text: (v) => String(v),
    count_word: (v) => WORDS[v.length] || String(v.length),
    list: (v) => v.join(", "),
  };
  // A table cell keeps the precision summary.json gives it, with its sign.
  const asData = (v) => signed(v, decimals(v));

  function token(name) {
    const spec = T.values[name];
    if (!spec) throw new Error(`text.json uses {${name}} but values doesn't define it`);
    return h("span", { class: "num", "data-num": `t:${name}` }, FMT[spec.fmt](raw(spec)));
  }

  function rich(str, parent = document.createDocumentFragment()) {
    for (const p of String(str).split(/(\*\*[^*]+\*\*|\{[A-Za-z0-9_]+\})/)) {
      if (!p) continue;
      if (p.startsWith("**") && p.endsWith("**")) parent.append(rich(p.slice(2, -2), h("strong")));
      else if (/^\{[A-Za-z0-9_]+\}$/.test(p)) parent.append(token(p.slice(1, -1)));
      else parent.append(p);
    }
    return parent;
  }
  const textAt = (path) => path.split(".").reduce((o, k) => (o == null ? o : o[k]), T);

  /* ------------------------------------------------------------------ takes */
  const byName = (n) => S.takes.find((t) => t.name === n);
  const lineName = (L) => `Line ${L.replace(/^L/, "")}`;
  const keyOf = (model) => (model === "me" ? "me" : /cs100$/.test(model) ? "cs100" : model);
  const mk = (key, extra = "") => h("span", { class: `mk ${extra}`.trim(), "data-m": key, style: `--c:var(--${key})`, "aria-hidden": "true" });
  const me = (L) => ({ id: `${L}_me`, key: "me", label: T.labels.me });
  function take(id, label) {
    const model = id.endsWith("_me") ? "me" : (P.clips[id] || {}).model;
    const key = keyOf(model);
    return { id, key, label: label || (key === "cs100" ? T.labels.cs100 : T.labels[key]) };
  }
  // The take that stands for a model on a line at Clone strength 0%: the first "main" take, or on
  // a line with several, the one at the chosen setting.
  function mainTake(L, m, setting) {
    const names = (S.main[L] || {})[m] || [];
    return (setting && names.find((n) => (byName(n) || {}).setting === setting)) || names[0];
  }
  const pairs = () => S.clone_strength_paired.pairs;
  const settingOf = (n) => (byName(n) || {}).setting;

  /* ------------------------------------------------------------------ audio */
  const Engine = {
    ctx: null, buffers: {}, media: {}, active: null,
    // Web Audio starts each take on the sample. Opened from disk, browsers block fetch(), so the
    // players fall back to plain <audio> elements, which play local files everywhere.
    mode: FROM_DISK ? "media" : "webaudio",
    el(id) {
      if (!this.media[id]) {
        const a = new Audio(`audio/${id}.mp3`);
        a.preload = "auto";
        this.media[id] = a;
      }
      return this.media[id];
    },
    // Call synchronously inside the click handler so iOS/Safari unlock the context.
    context() {
      if (!this.ctx) {
        try { if (navigator.audioSession) navigator.audioSession.type = "playback"; } catch (e) { /* older Safari */ }
        this.ctx = new (window.AudioContext || window.webkitAudioContext)();
      }
      if (this.ctx.state !== "running") this.ctx.resume().catch(() => {});
      return this.ctx;
    },
    buffer(id) {
      if (!this.buffers[id]) {
        this.context();
        this.buffers[id] = fetch(`audio/${id}.mp3`)
          .then((r) => { if (!r.ok) throw new Error(`audio/${id}.mp3: HTTP ${r.status}`); return r.arrayBuffer(); })
          .then((b) => new Promise((ok, no) => this.ctx.decodeAudioData(b, ok, no)))
          .then((buf) => { buf.lead = this.lead(buf, id); return buf; })
          .catch((e) => { delete this.buffers[id]; throw e; });
      }
      return this.buffers[id];
    },
    // Safari decodes these MP3s 12 ms later than ffmpeg and Chrome do. Each decode is lined up on
    // the clip's first sample above P.align_level, so every cue lands on the same audio everywhere.
    lead(buf, id) {
      const want = (P.clips[id] || {}).first_sample_s, level = P.align_level;
      if (want == null || !level) return 0;
      const d = buf.getChannelData(0), sr = buf.sampleRate, lim = Math.min(d.length, Math.round((want + 0.05) * sr));
      for (let i = 0; i < lim; i++) {
        if (Math.abs(d[i]) >= level) { const off = i / sr - want; return Math.abs(off) <= 0.03 ? off : 0; }
      }
      return 0;
    },
    voice(buf, at, until, fadeIn = 0.008, fadeOut = 0.012) {
      const src = this.ctx.createBufferSource();
      const g = this.ctx.createGain();
      src.buffer = buf;
      src.connect(g).connect(this.ctx.destination);
      const t = this.ctx.currentTime;
      g.gain.setValueAtTime(0, t);
      g.gain.linearRampToValueAtTime(1, t + fadeIn);
      src.start(t, Math.min(Math.max(0, at + (buf.lead || 0)), buf.duration));
      const end = until != null && until > at ? t + (until - at) : null;
      if (end != null) {
        // A cued excerpt stops at its out-point with its own fade.
        g.gain.setValueAtTime(1, Math.max(t + fadeIn, end - fadeOut));
        g.gain.linearRampToValueAtTime(0, end);
        src.stop(end + 0.005);
      }
      return { src, g, t0: t, at, end, fadeOut };
    },
    release(v) {
      if (!v) return;
      if (v.media) { v.media.pause(); return; }
      const t = this.ctx.currentTime;
      if (v.end != null && t >= v.end - v.fadeOut) return; // its own end fade is already running
      try {
        v.g.gain.cancelScheduledValues(t);
        v.g.gain.setValueAtTime(v.g.gain.value, t);
        v.g.gain.linearRampToValueAtTime(0, t + 0.01);
        v.src.stop(t + 0.012);
      } catch (e) { /* already stopped */ }
    },
    // Only one clip sounds at a time.
    stopAll(except) {
      if (this.active && this.active !== except) this.active.finish();
    },
  };

  /* ------------------------------------------------------------------ player */
  // Click a take: it plays from the start (or from its cue), and the spectrogram switches to it.
  // Click the playing take again to stop. cfg: {name, takes: [{id, key, label}], cuts, shade}, or
  // instead of name and takes, groups: [{name, takes}], picked with a row of chips (a line, a pair).
  class Player {
    constructor(cfg) {
      this.cfg = cfg;
      this.groups = cfg.groups || [{ name: cfg.name, takes: cfg.takes }];
      this.gi = 0;
      this.takes = this.usable(0);
      this.cuts = cfg.cuts || null;
      this.playing = false;
      this.voice = null;
      this.gen = 0;
      this.ticking = false;
      this.root = h("div", { class: "player", role: "group", "aria-label": cfg.label || this.groups[0].name || this.takes.map((x) => x.label).join(", "),
        "data-cue": cfg.cue || null, "data-groups": this.groups.length });
      this.build();
      this.cur = (cfg.startOnShade && this.takes.find((x) => cfg.shade && cfg.shade[x.id])) || this.takes[0];
      this.show();
    }

    // Where the take plays from and to, on its own timeline.
    start(x) { return this.cuts ? this.cuts[x.id][0] : 0; }
    end(x) { return this.cuts ? this.cuts[x.id][1] : P.clips[x.id].duration_s; }

    usable(i) { return this.groups[i].takes.filter((x) => P.clips[x.id] && G.clips[x.id]); }

    fillTakes() {
      this.btns = new Map();
      this.takesEl.replaceChildren();
      for (const x of this.takes) {
        const b = h("button", { type: "button", class: "take", "data-take": x.id, "data-m": x.key, style: `--c:var(--${x.key})`, "aria-pressed": "false" },
          mk(x.key), x.label);
        b.addEventListener("click", () => this.press(x));
        this.btns.set(x, b);
        this.takesEl.append(b);
      }
    }

    // A player with several groups: stop, swap in the group's takes, show its first.
    setGroup(i) {
      if (i === this.gi) return;
      if (this.playing) this.finish();
      this.gi = i;
      this.takes = this.usable(i);
      this.fillTakes();
      this.cur = this.takes[0];
      this.nameEl.textContent = this.groups[i].name || "";
      this.chips.forEach((c, k) => c.setAttribute("aria-pressed", String(k === i)));
      this.show();
    }

    build() {
      this.takesEl = h("div", { class: "takes", role: "group", "aria-label": "Takes" });
      this.fillTakes();
      this.chips = this.groups.length > 1 ? this.groups.map((g, i) =>
        h("button", { type: "button", class: "group", "data-group": i, "aria-pressed": String(i === 0), onclick: () => this.setGroup(i) }, g.name)) : [];
      this.nameEl = h("span", { class: "player-name" }, this.groups[0].name || "");
      this.img = h("img", { alt: "", decoding: "async", loading: "lazy", draggable: "false" });
      this.shade = h("div", { class: "shade" });
      this.head = h("div", { class: "playhead" });
      this.tag = h("span", { class: "tag" });
      const fmax = G.rule.f_max_hz;
      const khz = (f) => h("span", { class: "khz", style: `top:${(1 - f / fmax) * 100}%` }, `${f / 1000} kHz`);
      this.spec = h("div", { class: "spec" },
        h("div", { class: "spec-view" }, this.img, this.shade, this.head),
        this.tag, ...G.rule.band_lines_hz.map(khz), h("span", { class: "axis" }, rich(T.ui.axis)));
      this.timeEl = h("span", { class: "time", "aria-live": "off" }, "");
      this.root.append(
        ...(this.chips.length ? [h("div", { class: "groups", role: "group", "aria-label": this.cfg.label || "" }, this.chips)] : []),
        h("div", { class: "player-bar" }, this.nameEl, this.takesEl),
        this.spec,
        h("div", { class: "player-note" }, h("span", {}, this.cfg.note || T.ui.play_hint), this.timeEl));
    }

    // The visible stretch of the spectrogram: the whole take, or just the cued excerpt.
    view(x) {
      const dur = G.clips[x.id].duration_s;
      const a = this.start(x), b = Math.min(this.end(x), dur);
      return { a, b, dur };
    }

    show() {
      const x = this.cur, { a, b, dur } = this.view(x);
      this.spec.style.setProperty("--c", `var(--${x.key})`);
      this.img.src = G.clips[x.id].file;
      this.img.style.width = `${(dur / (b - a)) * 100}%`;
      this.img.style.left = `${(-a / (b - a)) * 100}%`;
      this.tag.textContent = `${x.label} · ${T.ui.spectrogram}`;
      const w = this.cfg.shade && this.cfg.shade[x.id];
      this.shade.style.display = w ? "block" : "none";
      if (w) {
        this.shade.style.left = `${((w[0] - a) / (b - a)) * 100}%`;
        this.shade.style.width = `${((w[1] - w[0]) / (b - a)) * 100}%`;
      }
      for (const [t, btn] of this.btns) {
        btn.setAttribute("aria-pressed", String(t === x));
        btn.classList.toggle("playing", t === x && this.playing);
      }
      this.root.dataset.current = x.id;
      this.render(this.start(x));
    }

    render(p) {
      const { a, b } = this.view(this.cur);
      this.head.style.left = `${Math.min(Math.max((p - a) / (b - a), 0), 1) * 100}%`;
      this.timeEl.textContent = this.playing ? `${p.toFixed(2)} s` : "";
    }

    press(x) {
      if (Engine.mode === "webaudio") Engine.context();
      if (x === this.cur && this.playing) { this.finish(); return; }
      this.cur = x;
      this.play();
    }

    play() {
      Engine.stopAll(this);
      Engine.active = this;
      this.playing = true;
      this.root.classList.add("is-playing");
      this.pos = this.start(this.cur);
      this.show();
      // Load the player's other takes too, so the next click starts at once.
      this.takes.forEach((x) => (Engine.mode === "media" ? Engine.el(x.id) : Engine.buffer(x.id).catch(() => {})));
      this.start_();
    }

    async start_() {
      const gen = ++this.gen;
      Engine.release(this.voice);
      this.voice = null;
      if (Engine.mode === "media") return this.startMedia(gen);
      let buf;
      try { buf = await Engine.buffer(this.cur.id); } catch (e) {
        if (gen !== this.gen) return;
        console.warn("Web Audio unavailable, using <audio>", e);
        Engine.mode = "media";
        return this.startMedia(gen);
      }
      if (gen !== this.gen || !this.playing) return;
      const c = this.cuts && this.cuts[this.cur.id];
      this.root.dataset.lead = (buf.lead || 0).toFixed(3);   // how far this browser's decode was shifted
      this.voice = c ? Engine.voice(buf, this.pos, c[1], c[3], c[4]) : Engine.voice(buf, this.pos, null);
      this.startTicking();
    }

    async startMedia(gen) {
      const el = Engine.el(this.cur.id);
      try {
        el.currentTime = this.pos;
        await el.play();
      } catch (e) {
        if (gen === this.gen) { console.error(e); this.finish(); this.timeEl.textContent = T.ui.no_audio; }
        return;
      }
      if (gen !== this.gen || !this.playing) {
        const o = Engine.active;
        if (!(o && o.playing && Engine.el(o.cur.id) === el)) el.pause();
        return;
      }
      this.voice = { media: el };
      // An <audio> element has no scheduled stop: end a cued excerpt on a timer too, since animation
      // frames pause in a background tab.
      if (this.cuts) {
        clearTimeout(this.stopTimer);
        const check = () => {
          if (gen !== this.gen || !this.playing) return;
          const left = this.end(this.cur) - el.currentTime;
          if (left <= 0.004 || el.ended) this.finish();
          else this.stopTimer = setTimeout(check, Math.max(4, Math.min(left * 1000 - 2, 50)));
        };
        check();
      }
      this.startTicking();
    }

    now() {
      if (!this.playing || !this.voice) return this.pos;
      if (this.voice.media) return this.voice.media.currentTime;
      return this.voice.at + (Engine.ctx.currentTime - this.voice.t0);
    }

    startTicking() {
      if (!this.ticking) { this.ticking = true; requestAnimationFrame(() => this.tick()); }
    }

    tick() {
      if (!this.playing) { this.ticking = false; return; }
      const p = this.now();
      const over = this.cuts ? p >= this.end(this.cur) - 0.005 : p >= this.end(this.cur) + 0.02;
      if (over || (this.voice && this.voice.media && this.voice.media.ended)) {
        this.finish();
        this.ticking = false;
        return;
      }
      this.render(Math.min(p, this.end(this.cur)));
      requestAnimationFrame(() => this.tick());
    }

    finish() {
      clearTimeout(this.stopTimer);
      this.gen++;
      Engine.release(this.voice);
      this.voice = null;
      this.playing = false;
      if (Engine.active === this) Engine.active = null;
      this.root.classList.remove("is-playing");
      this.show();
    }
  }
  const player = (cfg) => new Player(cfg).root;

  /* ------------------------------------------------------------------ charts */
  // Charts draw in the paper's colours: my read is the light line, the three training amounts one
  // blue from dim to bright, Best at Clone strength 100% orange.
  const NARROW = () => window.innerWidth < 600;
  const FS = () => (NARROW() ? 12 : 11);
  const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
  function niceStep(span) {
    const r = span / 5, p = 10 ** Math.floor(Math.log10(r)), n = r / p;
    return (n < 1.5 ? 1 : n < 3 ? 2 : n < 7 ? 5 : 10) * p;
  }
  const tickText = (v, step) => (v === 0 ? "0" : signed(v, step < 1 ? 1 : 0));

  // A mark per voice: circle, diamond, square or triangle, ringed in the figure background; open, a
  // single take at 50%.
  function mark(parent, key, x, y, r = 5.5, open = false) {
    const a = open ? { fill: C.ink2, stroke: C[key], "stroke-width": 1.6 } : { fill: C[key], stroke: C.ink2, "stroke-width": 1.5 };
    if (key === "better" || open) return s("rect", { x: x - r * 0.8, y: y - r * 0.8, width: r * 1.6, height: r * 1.6, transform: `rotate(45 ${x} ${y})`, ...a }, parent);
    if (key === "best") return s("rect", { x: x - r * 0.85, y: y - r * 0.85, width: r * 1.7, height: r * 1.7, rx: 1.5, ...a }, parent);
    if (key === "cs100") return s("path", { d: `M${x} ${y - r * 1.1}L${x + r} ${y + r * 0.75}L${x - r} ${y + r * 0.75}Z`, ...a }, parent);
    return s("circle", { cx: x, cy: y, r, ...a }, parent);
  }

  // SVG text whose {values} read from the data, like rich() for HTML.
  function svgText(parent, attrs, str) {
    const t = s("text", attrs, parent);
    for (const p of String(str).split(/(\{[A-Za-z0-9_]+\})/)) {
      if (!p) continue;
      if (/^\{[A-Za-z0-9_]+\}$/.test(p)) {
        const name = p.slice(1, -1), spec = T.values[name];
        if (!spec) throw new Error(`text.json uses {${name}} but values doesn't define it`);
        s("tspan", { "data-num": `t:${name}` }, t).textContent = FMT[spec.fmt](raw(spec));
      } else t.append(document.createTextNode(p));
    }
    return t;
  }

  function tipFor(wrap) {
    let tip = $(".tip", wrap);
    if (!tip) { tip = h("div", { class: "tip", role: "tooltip" }); wrap.append(tip); }
    return tip;
  }
  function placeTip(wrap, tip, cx, top) {
    tip.style.display = "block";
    const w = tip.offsetWidth, W = wrap.clientWidth;
    tip.style.left = `${w >= W - 8 ? W / 2 : Math.min(Math.max(cx, w / 2 + 4), W - w / 2 - 4)}px`;
    tip.style.top = `${top}px`;
  }
  function hover(wrap, el, text) {
    el.setAttribute("tabindex", "0");
    el.setAttribute("class", "hit");
    s("title", {}, el).textContent = text;
    const show = () => {
      const tip = tipFor(wrap), r = el.getBoundingClientRect(), w = wrap.getBoundingClientRect();
      tip.textContent = text;
      placeTip(wrap, tip, r.left + r.width / 2 - w.left, r.top - w.top);
    };
    const hide = () => { tipFor(wrap).style.display = "none"; };
    el.addEventListener("pointerenter", show);
    el.addEventListener("pointerleave", hide);
    el.addEventListener("focus", show);
    el.addEventListener("blur", hide);
  }

  // Legend items: {key, label, kind}: a voice's mark, a solid or dashed line, or the open 50% diamond.
  const legend = (items) => h("div", { class: "legend" }, items.map((it) =>
    h("span", {}, mk(it.key, { line: "swatch", dash: "dash", open: "open" }[it.kind] || ""), it.label)));

  // Gridlines and labels for a y range.
  function yAxis(svg, { y, lo, hi, step, ml, W, mr, fs, title, H, fmt = tickText }) {
    for (let v = lo; v <= hi + 1e-9; v += step) {
      s("line", { x1: ml, x2: W - mr, y1: y(v), y2: y(v), stroke: C.line }, svg);
      s("text", { x: ml - 7, y: y(v) + 4, "text-anchor": "end", "font-size": fs, fill: C.muted }, svg).textContent = fmt(+v.toFixed(6), step);
    }
    if (title) s("text", { transform: `translate(11 ${H / 2}) rotate(-90)`, "text-anchor": "middle", "font-size": fs - 1, fill: C.muted }, svg).textContent = title;
  }
  const panel = (title, wrap) => h("div", { class: "panel" }, h("div", { class: "panel-title" }, title), wrap);

  // Figure 1: the method's loop, ear side and measurement side.
  function figure1() {
    const F = T.figure1, step = (n) => F.steps.find((x) => x.n === n);
    const narrow = NARROW(), fs = FS();
    const W = narrow ? 320 : 640, bw = narrow ? 250 : 200, bh = 46;
    const pos = narrow
      ? Object.fromEntries(F.steps.map((st, i) => [st.n, { x: 46 + bw / 2, y: 58 + i * 74 }]))
      : { 1: { x: 166, y: 82 }, 2: { x: 166, y: 156 }, 3: { x: 480, y: 156 }, 4: { x: 480, y: 230 }, 5: { x: 166, y: 230 } };
    const H = narrow ? 58 + (F.steps.length - 1) * 74 + 40 : 272;
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${F.title}: ${F.steps.map((x) => `${x.n} ${x.name}`).join(", ")}` });
    const defs = s("defs", {}, svg);
    const m = s("marker", { id: "arrow", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, defs);
    s("path", { d: "M0 0L10 5L0 10Z", fill: C.muted }, m);
    s("text", { x: 0, y: 14, "font-size": fs + 1, "font-weight": 600, fill: C.text }, svg).textContent = F.title;
    if (!narrow) {
      for (const [x, label] of [[8, F.ear], [328, F.measure]]) {
        s("rect", { x, y: 30, width: 304, height: H - 34, rx: 10, fill: C.panel2 }, svg);
        s("text", { x: x + 12, y: 50, "font-size": fs - 1, fill: C.muted }, svg).textContent = label;
      }
    }
    const arrow = (d) => s("path", { d, fill: "none", stroke: C.muted, "stroke-width": 1.3, "marker-end": "url(#arrow)" }, svg);
    for (const st of F.steps) {
      const p = pos[st.n];
      s("rect", { x: p.x - bw / 2, y: p.y - bh / 2, width: bw, height: bh, rx: 8, fill: C.ink, stroke: st.key ? C.better : C.line2, "stroke-width": st.key ? 2 : 1 }, svg);
      s("text", { x: p.x, y: p.y - 4, "text-anchor": "middle", "font-size": fs, "font-weight": 600, fill: C.text }, svg).textContent = `${st.n} ${st.name}`;
      s("text", { x: p.x, y: p.y + 13, "text-anchor": "middle", "font-size": fs - 2, fill: C.muted }, svg).textContent = st.note;
      if (narrow) s("text", { x: p.x - bw / 2, y: p.y - bh / 2 - 5, "font-size": fs - 3, fill: C.muted }, svg).textContent = st.side === "ear" ? F.ear : F.measure;
    }
    const order = F.steps.map((st) => st.n);
    for (let i = 0; i < order.length; i++) {
      const a = pos[order[i]], b = pos[order[(i + 1) % order.length]];
      if (i === order.length - 1) {   // back to the start: round the left edge
        const lx = narrow ? 18 : 40;
        arrow(`M${a.x - bw / 2} ${a.y}H${lx}V${b.y}H${b.x - bw / 2 - 2}`);
      } else if (Math.abs(a.x - b.x) < 1) {
        const ax = narrow ? a.x + bw / 2 - 22 : a.x;
        arrow(`M${ax} ${a.y + (b.y > a.y ? bh / 2 : -bh / 2)}V${b.y + (b.y > a.y ? -bh / 2 - 2 : bh / 2 + 2)}`);
      }
      else arrow(`M${a.x + (b.x > a.x ? bw / 2 : -bw / 2)} ${a.y}H${b.x + (b.x > a.x ? -bw / 2 - 2 : bw / 2 + 2)}`);
    }
    return h("figure", { "data-chart": "fig1" }, h("div", { class: "chart" }, svg), h("figcaption", {}, rich(F.caption)));
  }

  // Figure 2: pitch and upper formant level per line, each training amount at 0%.
  function figure2() {
    const F = T.figure2, lines = Object.keys(S.reads).filter((L) => S.main[L]);
    const grid = h("div", { class: "panels2" });
    for (const [field, title, axis, zero, unit] of [["pitch_st", F.a_title, F.a_axis, F.a_zero, F.a_unit], ["upper_db", F.b_title, F.b_axis, F.b_zero, F.b_unit]]) {
      const pts = lines.flatMap((L) => MODELS.map((m) => {
        const vals = (S.main[L][m] || []).map((n) => byName(n)[field]);
        return { L, m, v: S.by_line[L][m][field], lo: Math.min(...vals), hi: Math.max(...vals), n: vals.length };
      }));
      const all = pts.flatMap((p) => [p.lo, p.hi, p.v, 0]);
      const step = niceStep(Math.max(...all) - Math.min(...all));
      const lo = Math.floor(Math.min(...all) / step) * step - step, hi = Math.ceil(Math.max(...all) / step) * step + step;
      const W = 320, H = 250, ml = 46, mr = 8, mt = 10, mb = 26, fs = FS();
      const y = (v) => mt + ((hi - v) / (hi - lo)) * (H - mt - mb);
      const slot = (W - ml - mr) / lines.length;
      const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${title}, ${axis}` });
      yAxis(svg, { y, lo, hi, step, ml, W, mr, fs, title: axis, H });
      s("line", { x1: ml, x2: W - mr, y1: y(0), y2: y(0), stroke: C.me, "stroke-width": 1.6 }, svg);
      s("text", { x: W - mr - 2, y: y(0) - 5, "text-anchor": "end", "font-size": fs - 1, fill: C.text2 }, svg).textContent = zero;
      lines.forEach((L, i) => {
        s("text", { x: ml + slot * (i + 0.5), y: H - 6, "text-anchor": "middle", "font-size": fs, fill: C.text2 }, svg).textContent = lineName(L);
      });
      const wrap = h("div", { class: "chart" }, svg);
      for (const p of pts) {
        const cx = ml + slot * (lines.indexOf(p.L) + 0.5) + (MODELS.indexOf(p.m) - (MODELS.length - 1) / 2) * slot * 0.22;
        if (p.n > 1) s("line", { x1: cx, x2: cx, y1: y(p.lo), y2: y(p.hi), stroke: C[p.m], "stroke-width": 2, "data-num": `range:${p.L}:${p.m}:${field}`, "data-v": `${p.lo},${p.hi}` }, svg);
        const g = s("g", { "data-num": `bl-v:${p.L}:${p.m}:${field}`, "data-v": p.v }, svg);
        mark(g, p.m, cx, y(p.v));
        hover(wrap, g, `${T.legend[p.m]}, ${lineName(p.L)}: ${asData(p.v)} ${unit}${p.n > 1 ? ` (${asData(p.lo)} to ${asData(p.hi)})` : ""}`);
      }
      grid.append(panel(title, wrap));
    }
    return h("figure", { "data-chart": "fig2" }, grid,
      legend([...MODELS.map((m) => ({ key: m, label: T.legend[m] })), { key: "me", label: T.legend.me, kind: "line" }]),
      h("figcaption", {}, rich(F.caption)));
  }

  // Figure 3: line 2's long term spectrum, and each voice's difference from my read.
  function figure3() {
    const F = T.figure3, L = S.ltas_l2, f = L.centers_hz;
    const csNames = Object.keys(V).filter((n) => n.startsWith("best_cs100_L2"));
    const curve = { me: L.me, cs100: f.map((_, i) => mean(csNames.map((n) => V[n].ltas[i]))) };
    MODELS.forEach((m) => { curve[m] = L[m]; });
    const keys = [...MODELS, "cs100"];
    const diff = Object.fromEntries(keys.map((k) => [k, curve[k].map((v, i) => v - L.me[i])]));
    const narrow = NARROW(), fs = FS(), W = narrow ? 340 : 640, ml = 46, mr = narrow ? 12 : 64;
    const fLo = 90, fHi = 11000;
    const x = (hz) => ml + (Math.log(hz / fLo) / Math.log(fHi / fLo)) * (W - ml - mr);
    const ticks = [125, 250, 500, 1000, 2000, 4000, 8000];
    const style = (k) => (k === "me" ? { stroke: C.me, "stroke-width": 2.6 } : k === "cs100" ? { stroke: C.cs100, "stroke-width": 2, "stroke-dasharray": "6 4" } : { stroke: C[k], "stroke-width": 1.7 });
    const path = (vs, y) => vs.map((v, i) => `${i ? "L" : "M"}${x(f[i]).toFixed(1)} ${y(v).toFixed(1)}`).join("");
    function draw(title, axis, series, H, zero) {
      const all = Object.values(series).flat().concat(zero ? [0] : []);
      const step = 5, lo = Math.floor(Math.min(...all) / step) * step, hi = Math.ceil(Math.max(...all) / step) * step;
      const mt = 8, mb = 30, y = (v) => mt + ((hi - v) / (hi - lo)) * (H - mt - mb);
      const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${title}, ${axis}` });
      yAxis(svg, { y, lo, hi, step, ml, W, mr, fs, title: axis, H: H - mb, fmt: (v) => (v === 0 ? "0" : fixed(v, 0)) });
      for (const hz of ticks) {
        s("line", { x1: x(hz), x2: x(hz), y1: mt, y2: H - mb, stroke: C.line, "stroke-dasharray": "2 4" }, svg);
        s("text", { x: x(hz), y: H - mb + 15, "text-anchor": "middle", "font-size": fs, fill: C.muted }, svg).textContent = hz >= 1000 ? `${hz / 1000}k` : `${hz}`;
      }
      if (zero) {
        s("line", { x1: ml, x2: W - mr, y1: y(0), y2: y(0), stroke: C.me, "stroke-width": 1.6 }, svg);
        if (!narrow) s("text", { x: W - mr + 6, y: y(0) + 4, "font-size": fs - 1, fill: C.text2 }, svg).textContent = zero;
      }
      for (const [k, vs] of Object.entries(series)) {
        s("path", { d: path(vs, y), fill: "none", "stroke-linejoin": "round", ...style(k), "data-num": `${zero ? "ltasd" : "ltas"}:${k}`, "data-v": vs.join(",") }, svg);
        if (zero) vs.forEach((v, i) => s("circle", { cx: x(f[i]), cy: y(v), r: 2.2, fill: k === "cs100" ? C.cs100 : C[k] }, svg));
      }
      const wrap = h("div", { class: "chart" }, svg);
      const cross = s("line", { y1: mt, y2: H - mb, stroke: C.text2, "stroke-width": 1, opacity: 0 }, svg);
      const hit = s("rect", { x: ml, y: mt, width: W - ml - mr, height: H - mt - mb, fill: "transparent" }, svg);
      const tip = tipFor(wrap);
      hit.addEventListener("pointermove", (e) => {
        const r = svg.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * W;
        const i = f.reduce((b, hz, k) => (Math.abs(x(hz) - px) < Math.abs(x(f[b]) - px) ? k : b), 0);
        cross.setAttribute("x1", x(f[i])); cross.setAttribute("x2", x(f[i])); cross.setAttribute("opacity", 1);
        const hz = f[i] >= 1000 ? `${(f[i] / 1000).toFixed(2)} kHz` : `${Math.round(f[i])} Hz`;
        tip.textContent = [hz, ...Object.keys(series).map((k) => `${k === "cs100" ? T.labels.cs100 : T.labels[k]} ${zero ? signed(series[k][i], 1) : fixed(series[k][i], 1)} dB`)].join("\n");
        placeTip(wrap, tip, (x(f[i]) / W) * r.width, r.height * 0.6);
      });
      hit.addEventListener("pointerleave", () => { cross.setAttribute("opacity", 0); tip.style.display = "none"; });
      return panel(title, wrap);
    }
    const a = draw(F.a_title, F.a_axis, { ...Object.fromEntries(keys.map((k) => [k, curve[k]])), me: curve.me }, narrow ? 230 : 250, null);
    const b = draw(F.b_title, F.b_axis, diff, narrow ? 210 : 220, F.b_zero);
    return h("figure", { "data-chart": "fig3" }, a, b,
      legend([{ key: "me", label: T.legend.me, kind: "line" }, ...MODELS.map((m) => ({ key: m, label: T.legend[m], kind: "line" })),
        { key: "cs100", label: rich(F.cs100_legend), kind: "dash" }]),
      h("figcaption", {}, rich(F.caption)));
  }

  // Figure 4: the S of "So" on line 3, one panel per voice, one fixed dBFS scale.
  function figure4() {
    const F = T.figure4, R = F4.rule;
    const row = h("div", { class: "so-row" });
    const kticks = [];
    for (let hz = R.top_hz; hz >= 0; hz -= 4000) kticks.push(hz);
    row.append(h("div", { class: "so-axis", "aria-hidden": "true" }, h("span", { class: "so-axis-title" }, F.axis),
      h("div", { class: "so-ticks" }, kticks.map((hz) => h("span", {}, String(hz / 1000))))));
    for (const p of F4.panels) {
      const key = keyOf(p.model);
      row.append(h("div", { class: "so-panel" }, h("div", { class: "so-label" }, mk(key), " ", F.labels[key]),
        h("div", { class: "so-img" }, h("img", { src: p.file, alt: `${F.labels[key]}: spectrogram of the S of "So"`, loading: "lazy" }))));
    }
    const dbs = [];
    for (let v = R.db_top; v >= R.db_floor; v -= 20) dbs.push(v);
    row.append(h("div", { class: "so-bar", "aria-hidden": "true" }, h("div", { class: "so-grad" }),
      h("div", { class: "so-ticks" }, dbs.map((v) => h("span", {}, v === 0 ? "0" : fixed(v, 0)))), h("span", { class: "so-axis-title" }, F.scale)));
    return h("figure", { "data-chart": "fig4" }, row, h("figcaption", {}, rich(F.caption)));
  }

  // Figure 5: the six Clone strength pairs, 0% to 100%, and the single take at 50%.
  function figure5() {
    const F = T.figure5, pairs = S.clone_strength_paired.pairs, cs50 = S.clone_strength_l2["50"];
    const fs = FS(), grid = h("div", { class: "panels2" });
    const xAxis = (svg, x, H, mb) => {
      for (const pct of [0, 50, 100]) s("text", { x: x(pct), y: H - mb + 15, "text-anchor": "middle", "font-size": fs, fill: C.text2 }, svg).textContent = `${pct}%`;
      s("text", { x: (x(0) + x(100)) / 2, y: H - 4, "text-anchor": "middle", "font-size": fs - 1, fill: C.muted }, svg).textContent = F.x_axis;
    };
    {   // (a) upper formant level
      const vals = pairs.flatMap((p) => [p.cs0_dev.upper_db, p.cs100_dev.upper_db]).concat(cs50.upper_db, 0);
      const step = 2, lo = Math.floor(Math.min(...vals) / step) * step - step, hi = Math.ceil(Math.max(...vals) / step) * step + 2 * step;
      const W = 320, H = 270, ml = 46, mr = 10, mt = 10, mb = 40;
      const y = (v) => mt + ((hi - v) / (hi - lo)) * (H - mt - mb), x = (pct) => ml + 24 + (pct / 100) * (W - ml - mr - 48);
      const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${F.a_title}, ${F.a_axis}` });
      yAxis(svg, { y, lo, hi, step, ml, W, mr, fs, title: F.a_axis, H: H - mb });
      s("line", { x1: ml, x2: W - mr, y1: y(0), y2: y(0), stroke: C.me, "stroke-width": 1.6 }, svg);
      s("text", { x: ml + 4, y: y(0) - 5, "font-size": fs - 1, fill: C.text2 }, svg).textContent = F.a_zero;
      F.a_note.forEach((line, i) => svgText(svg, { x: ml + 4, y: mt + 12 + i * (fs + 3), "font-size": fs - 1, fill: C.text2, class: "svgnote" }, line));
      const wrap = h("div", { class: "chart" }, svg);
      for (const p of pairs) s("line", { x1: x(0), x2: x(100), y1: y(p.cs0_dev.upper_db), y2: y(p.cs100_dev.upper_db), stroke: C.line2, "stroke-width": 1.4 }, svg);
      for (const p of pairs) for (const [k, n, v, pct] of [["best", p.cs0, p.cs0_dev.upper_db, 0], ["cs100", p.cs100, p.cs100_dev.upper_db, 100]]) {
        const g = s("g", { "data-num": `pair:${n}:upper_db`, "data-v": v }, svg);
        mark(g, k, x(pct), y(v), 5);
        hover(wrap, g, `${k === "best" ? T.labels.cs0 : T.labels.cs100}, ${lineName(p.line)} ${p.setting}: ${asData(v)} dB`);
      }
      const g = s("g", { "data-num": "cs50:upper_db", "data-v": cs50.upper_db }, svg);
      mark(g, "cs100", x(50), y(cs50.upper_db), 5, true);
      hover(wrap, g, `${T.labels.cs50}: ${asData(cs50.upper_db)} dB`);
      s("text", { x: x(50), y: y(cs50.upper_db) + 18, "text-anchor": "middle", "font-size": fs - 2, fill: C.muted }, svg).textContent = T.labels.cs50;
      xAxis(svg, x, H, mb);
      grid.append(panel(F.a_title, wrap));
    }
    {   // (b) median pitch, with my reads and the training recordings' range
      const band = PJ.training_pitch_hz, hz50 = M[cs50.name].f0_median_hz;
      const vals = pairs.flatMap((p) => [p.cs0_dev.f0_median_hz, p.cs100_dev.f0_median_hz]).concat(hz50, band, Object.values(S.reads).map((r) => r.f0_median_hz));
      const step = 10, lo = Math.floor((Math.min(...vals) - 4) / step) * step, hi = Math.ceil((Math.max(...vals) + 4) / step) * step;
      const W = 320, H = 270, ml = 46, mr = 66, mt = 10, mb = 40;
      const y = (v) => mt + ((hi - v) / (hi - lo)) * (H - mt - mb), x = (pct) => ml + 18 + (pct / 100) * (W - ml - mr - 30);
      const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${F.b_title}, ${F.b_axis}` });
      s("rect", { x: ml, y: y(band[1]), width: W - ml - mr, height: y(band[0]) - y(band[1]), fill: C.panel2, "data-num": "band", "data-v": band.join(",") }, svg);
      yAxis(svg, { y, lo, hi, step, ml, W, mr, fs, title: F.b_axis, H: H - mb, fmt: (v) => String(v) });
      F.band.forEach((line, i) => svgText(svg, { x: ml + 4, y: y(band[0]) - 6 - (F.band.length - 1 - i) * (fs + 1), "font-size": fs - 1, fill: C.muted, class: "svgnote" }, line));
      const wrap = h("div", { class: "chart" }, svg);
      for (const p of pairs) s("line", { x1: x(0), x2: x(100), y1: y(p.cs0_dev.f0_median_hz), y2: y(p.cs100_dev.f0_median_hz), stroke: C.line2, "stroke-width": 1.4 }, svg);
      for (const p of pairs) for (const [k, n, v, pct] of [["best", p.cs0, p.cs0_dev.f0_median_hz, 0], ["cs100", p.cs100, p.cs100_dev.f0_median_hz, 100]]) {
        const g = s("g", { "data-num": `pairhz:${n}`, "data-v": v }, svg);
        mark(g, k, x(pct), y(v), 5);
        hover(wrap, g, `${k === "best" ? T.labels.cs0 : T.labels.cs100}, ${lineName(p.line)} ${p.setting}: ${Math.round(v)} Hz`);
      }
      const g = s("g", { "data-num": "cs50:f0_median_hz", "data-v": hz50 }, svg);
      mark(g, "cs100", x(50), y(hz50), 5, true);
      hover(wrap, g, `${T.labels.cs50}: ${Math.round(hz50)} Hz`);
      for (const [L, r] of Object.entries(S.reads)) {
        const yy = y(r.f0_median_hz);
        s("line", { x1: W - mr + 4, x2: W - mr + 14, y1: yy, y2: yy, stroke: C.me, "stroke-width": 2, "data-num": `read:${L}`, "data-v": r.f0_median_hz }, svg);
        const lab = s("text", { x: W - mr + 17, y: yy - 2, "font-size": fs - 1, fill: C.text2, class: "svgnote" }, svg);
        s("tspan", { x: W - mr + 17 }, lab).textContent = `${F.my_read.split(",")[0]},`;
        s("tspan", { x: W - mr + 17, dy: "1.1em" }, lab).textContent = `${F.my_read.split(",").slice(1).join(",").trim()} ${L.replace(/^L/, "")}`;
      }
      xAxis(svg, x, H, mb);
      grid.append(panel(F.b_title, wrap));
    }
    return h("figure", { "data-chart": "fig5" }, grid,
      legend([{ key: "best", label: T.labels.cs0 }, { key: "cs100", label: T.labels.cs100 }, { key: "cs100", label: T.labels.cs50, kind: "open" },
        { key: "me", label: T.legend.me, kind: "line" }]),
      h("figcaption", {}, rich(F.caption)));
  }

  /* ------------------------------------------------------------------ sections */
  const slot = (name) => $(`[data-render="${name}"]`);
  const listen = (label, ...players) => h("div", { class: "listen" }, h("div", { class: "listen-k" }, rich(label)), ...players);
  // A table that stacks into labelled blocks on a phone.
  const stackTable = (head, rows, caption) => h("div", { class: "table-scroll" }, h("table", { class: "stack" },
    h("thead", {}, h("tr", {}, head.map((c) => h("th", { scope: "col" }, c)))),
    h("tbody", {}, rows.map((r) => h("tr", {}, r.map((c, i) => (i === 0
      ? h("th", { scope: "row", "data-label": head[0] }, c)
      : h("td", { "data-label": head[i] }, c)))))),
    h("caption", {}, rich(caption))));

  function renderTop() {
    for (const el of $$("[data-text]")) rich(textAt(el.dataset.text), el);
    slot("links").append(...T.links.map((l) => h("li", {}, h("a", { href: l.href, class: l.primary ? "primary" : null }, l.label))));
    // The full paper again at the foot of the page.
    const paper = T.links.find((l) => l.primary);
    if (paper) slot("paper").append(h("a", { href: paper.href, class: "primary" }, paper.label));
    slot("toc").append(...Object.entries(T.sections).map(([id, name]) => h("li", {}, h("a", { href: `#${id}` }, name))));
  }

  function renderSummary() {
    const sm = T.summary, L = sm.line;
    const p = pairs().find((q) => q.line === L && q.setting === sm.setting) || pairs().find((q) => q.line === L);
    const side = (cls, str, key, label) => h("div", { class: "side" }, h("span", { class: `v ${cls}` }, rich(str)), h("span", { class: "at" }, mk(key), " ", label));
    slot("summary").append(
      h("p", { class: "lead" }, rich(sm.sentences.join(" "))),
      player({ name: `${lineName(L)} · ${p.setting}`, takes: [me(L), take(p.cs0, T.labels.cs0), take(p.cs100, T.labels.cs100)] }),
      h("div", { class: "stats" }, sm.stats.map((st) => h("div", { class: "stat" },
        h("div", { class: "k" }, rich(st.label)),
        h("div", { class: "pair" }, side("at0", st.at0, "best", T.labels.cs0), h("span", { class: "arrow", "aria-hidden": "true" }, "→"),
          side("", st.at100, "cs100", T.labels.cs100))))));
  }

  function renderMethod() {
    const t2 = T.table2;
    const rows = Object.keys(S.reads).map((L) => [L.replace(/^L/, ""),
      h("span", {}, h("span", { class: "audio-tag mono" }, t2.rows[L].tag), " ", `"${T.lines[L]}"`), t2.rows[L].tests]);
    slot("method").append(figure1(), stackTable(t2.head, rows, t2.caption));
  }

  function renderResults() {
    const pick = T.listen_setting || {};
    const lineGroups = Object.keys(S.reads).map((L) => {
      const names = MODELS.map((m) => mainTake(L, m, pick[L])).filter(Boolean);
      const st = pick[L] || names.map(settingOf).find(Boolean);
      return { name: lineName(L) + (st ? ` · ${st}` : ""), takes: [me(L), ...names.map((n) => take(n))] };
    });
    const p2 = pairs().find((q) => q.line === "L2" && q.setting === pick.L2) || pairs().find((q) => q.line === "L2");
    const l2 = MODELS.map((m) => mainTake("L2", m, pick.L2)).filter(Boolean);
    const so = F4.panels.map((p) => take(p.take, keyOf(p.model) === "best" ? T.labels.cs0 : keyOf(p.model) === "me" ? T.labels.me : null));
    slot("results").append(
      stackTable(T.table1.head, T.table1.rows.map((r) => r.map((c) => rich(c))), T.table1.caption),
      h("div", { class: "sub" }, figure2(), listen(T.figure2.listen, player({ label: rich(T.figure2.listen).textContent, groups: lineGroups }))),
      h("div", { class: "sub" }, figure3(), listen(T.figure3.listen,
        player({ name: `${lineName("L2")}${pick.L2 ? ` · ${pick.L2}` : ""}`, takes: [me("L2"), ...l2.map((n) => take(n)), take(p2.cs100, T.labels.cs100)] }))),
      h("div", { class: "sub" }, figure4(), listen(T.figure4.listen,
        player({ name: lineName("L3"), takes: so, cue: "so", cuts: P.cuts.so, note: T.ui.cue_hint }))),
      h("div", { class: "sub" }, figure5(), listen(T.figure5.listen, player({ label: rich(T.figure5.listen).textContent, groups: pairs().map((q) =>
        ({ name: `${lineName(q.line)} · ${q.setting}`, takes: [me(q.line), take(q.cs0, T.labels.cs0), take(q.cs100, T.labels.cs100)] })) }))));
  }

  /* ------------------------------------------------------------------ start */
  load().then((data) => {
    [S, B, M, V, T, P, G, F4, PJ] = data;
    MODELS = S.design.models;
    const cs = getComputedStyle(document.documentElement);
    for (const k of ["me", "good", "better", "best", "cs100", "line", "muted", "text", "ink"]) C[k] = cs.getPropertyValue(`--${k}`).trim();
    C.text2 = cs.getPropertyValue("--text-2").trim();
    C.ink2 = cs.getPropertyValue("--ink-2").trim();
    C.line2 = cs.getPropertyValue("--line-2").trim();
    C.panel2 = cs.getPropertyValue("--panel-2").trim();
    renderTop();
    renderSummary();
    renderMethod();
    renderResults();
    document.documentElement.dataset.ready = "1";
  }).catch((e) => {
    console.error(e);
    document.documentElement.dataset.ready = "error";
    const main = $("#main");
    if (main) main.prepend(h("div", { class: "wrap" }, h("p", {}, `This page couldn't load its data: ${e.message}`)));
  });
})();
