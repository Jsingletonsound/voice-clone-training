// Browser checks for the page on Chromium and WebKit, at desktop and phone width, with all audio muted.
//   python3 tools/check.py && node tools/test_pages.js                serves this folder locally
//   PAGE_URL="https://jsingletonsound.github.io/voice-clone-training/" node tools/test_pages.js
// Needs the playwright package (on NODE_PATH or in node_modules) with Chromium and WebKit installed
// (npx playwright install chromium webkit), and tools/.expected.json from tools/check.py.
//
// Checks: every player plays every take in every group of its chips (on a phone, one take), from its
// cue, and stops when clicked again; only one clip plays at a time; every spectrogram loads and
// switches with its take; Figures 1 to 5 render, with Figure 4's five panels loaded; there's no
// horizontal scroll; no console errors; and every number on the page equals the value
// tools/check.py worked out, in Python, from the data files.
"use strict";
const fs = require("fs");
const http = require("http");
const path = require("path");
const { chromium, webkit } = require("playwright");

const ROOT = path.resolve(__dirname, "..");
const EXPECTED = JSON.parse(fs.readFileSync(path.join(__dirname, ".expected.json"), "utf8"));
const P = JSON.parse(fs.readFileSync(path.join(ROOT, "data", "players.json"), "utf8"));
const F4 = JSON.parse(fs.readFileSync(path.join(ROOT, "data", "figure4.json"), "utf8"));
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".png": "image/png", ".mp3": "audio/mpeg", ".pdf": "application/pdf" };

// Nothing reaches the speakers: Web Audio goes through a gain of zero, <audio> plays muted.
const MUTE = `(() => {
  const connect = AudioNode.prototype.connect, quiet = new WeakMap();
  AudioNode.prototype.connect = function (d, ...r) {
    if (typeof AudioDestinationNode !== "undefined" && d instanceof AudioDestinationNode) {
      let g = quiet.get(d.context);
      if (!g) { g = d.context.createGain(); g.gain.value = 0; connect.call(g, d); quiet.set(d.context, g); }
      return connect.call(this, g, ...r);
    }
    return connect.call(this, d, ...r);
  };
  const play = HTMLMediaElement.prototype.play;
  HTMLMediaElement.prototype.play = function () { this.muted = true; this.volume = 0; return play.call(this); };
})();`;

const fails = [];
const fail = (where, msg) => fails.push(`${where}: ${msg}`);

function serve() {
  const srv = http.createServer((q, s) => {
    const f = path.join(ROOT, decodeURIComponent(q.url.split("?")[0]).replace(/\/$/, "/index.html"));
    if (!f.startsWith(ROOT)) { s.writeHead(403); s.end(); return; }
    fs.readFile(f, (e, b) => {
      if (e) { s.writeHead(404); s.end(); return; }
      s.writeHead(200, { "content-type": TYPES[path.extname(f)] || "application/octet-stream" });
      s.end(b);
    });
  });
  return new Promise((ok) => srv.listen(0, "127.0.0.1", () => ok(srv)));
}

async function numbers(page, where) {
  const got = await page.$$eval("[data-num]", (els) => els.map((e) => ({ k: e.dataset.num, v: e.getAttribute("data-v"), t: e.textContent })));
  const seen = new Set();
  for (const { k, v, t } of got) {
    seen.add(k);
    if (!(k in EXPECTED)) { fail(where, `number ${k} has no expected value`); continue; }
    const want = EXPECTED[k];
    if (Array.isArray(want)) {
      const got = String(v || "").split(",").map(Number);
      if (got.length !== want.length || got.some((g, j) => Math.abs(g - want[j]) > 1e-9)) fail(where, `${k}: ${v} vs ${want.join(",")}`);
    } else if (v != null) {
      if (Math.abs(Number(v) - Number(want)) > 1e-9) fail(where, `${k}: ${v} vs ${want}`);
    } else if (t !== String(want)) fail(where, `${k}: "${t}" vs "${want}"`);
  }
  const tokens = Object.keys(EXPECTED).filter((k) => k.startsWith("t:"));
  const unused = tokens.filter((k) => !seen.has(k));
  if (unused.length) fail(where, `values never shown: ${unused.join(", ")}`);
  return got.length;
}

// Click a take and wait until it's running (muted): the player's clock has moved on from where the
// take starts. Returns the first time seen past the start, or null.
async function playTake(page, player, take, start) {
  const btn = player.locator(`button.take[data-take="${take}"]`);
  await btn.click();
  return page.waitForFunction(([el, id, t0]) => {
    const t = parseFloat((el.querySelector(".time") || {}).textContent);
    return el.classList.contains("is-playing") && el.dataset.current === id && Number.isFinite(t) && t > t0 + 0.05 ? t : false;
  }, [await player.elementHandle(), take, start], { timeout: 8000 }).then((h) => h.jsonValue()).catch(() => null);
}

async function run(browserType, vp, label, url) {
  const browser = await browserType.launch(browserType === chromium ? { args: ["--mute-audio", "--autoplay-policy=no-user-gesture-required"] } : {});
  const where = `${browserType.name()} ${label}`;
  try {
    const page = await browser.newPage({ viewport: vp, hasTouch: label === "phone" });
    await page.addInitScript(MUTE);
    page.on("pageerror", (e) => fail(where, `page error: ${e}`));
    page.on("console", (m) => { if (m.type() === "error") fail(where, `console: ${m.text()}`); });
    await page.goto(url);
    await page.waitForFunction(() => document.documentElement.dataset.ready, null, { timeout: 20000 });
    if (await page.evaluate(() => document.documentElement.dataset.ready) !== "1") fail(where, "page didn't load its data");

    const n = await numbers(page, where);
    const scroll = await page.evaluate(() => [document.documentElement.scrollWidth, window.innerWidth]);
    if (scroll[0] > scroll[1]) fail(where, `horizontal scroll: ${scroll[0]} px wide in a ${scroll[1]} px window`);

    const so = await page.$$eval('figure[data-chart="fig4"] .so-img img', (ims) => ims.map((im) => im.getAttribute("src")));
    const charts = await page.$$eval("figure[data-chart]", (fs) => fs.map((f) => { const g = f.querySelector("svg, .so-row"); return { id: f.dataset.chart, h: g ? g.getBoundingClientRect().height : 0, marks: f.querySelectorAll("[data-num]").length }; }));
    // Figure 1 is a diagram and Figure 4 pictures, so only the charts carry numbers.
    for (const c of charts) if (c.h < 60 || (!c.marks && !["fig1", "fig4"].includes(c.id))) fail(where, `figure ${c.id} didn't render (${c.h} px, ${c.marks} marks)`);
    if (charts.map((c) => c.id).join() !== "fig1,fig2,fig3,fig4,fig5") fail(where, `figures ${charts.map((c) => c.id).join()}`);
    if (so.join() !== F4.panels.map((q) => q.file).join()) fail(where, `figure 4 panels ${so.join()}`);
    for (const src of so) {
      await page.waitForFunction((u) => { const im = document.querySelector(`figure[data-chart="fig4"] img[src="${u}"]`); im.scrollIntoView(); return im.complete && im.naturalWidth > 0; }, src, { timeout: 8000 })
        .catch(() => fail(where, `figure 4 panel ${src} didn't load`));
    }

    const players = page.locator(".player");
    const count = await players.count();
    let played = 0;
    for (let i = 0; i < count; i++) {
      const pl = players.nth(i);
      await pl.scrollIntoViewIfNeeded();
      // The first take's spectrogram loads once the player scrolls into view.
      await page.waitForFunction((el) => { const im = el.querySelector(".spec-view img"); return im.complete && im.naturalWidth > 0; }, await pl.elementHandle(), { timeout: 8000 })
        .catch(() => fail(where, `player ${i}: its first spectrogram didn't load in view`));
      const cue = await pl.evaluate((el) => el.dataset.cue || null);
      const cut = cue ? P.cuts[cue] : null;
      if (cue && !cut) fail(where, `player ${i} is cued on ${cue}, which players.json doesn't cut`);
      // A player with chips (a line, a pair) is checked in every group; on a phone, in its last one.
      const groups = Number(await pl.evaluate((el) => el.dataset.groups || 1));
      for (const gi of label === "phone" ? [groups - 1] : [...Array(groups).keys()]) {
      if (groups > 1) {
        await pl.locator(`button.group[data-group="${gi}"]`).click();
        if (await pl.evaluate((el, k) => el.querySelector(`button.group[data-group="${k}"]`).getAttribute("aria-pressed"), gi) !== "true") fail(where, `player ${i}: chip ${gi} didn't select`);
      }
      const takes = await pl.locator("button.take").evaluateAll((bs) => bs.map((b) => b.dataset.take));
      for (const id of label === "phone" ? takes.slice(0, 1) : takes) {
        const start = cut && cut[id] ? cut[id][0] : 0;
        const t = await playTake(page, pl, id, start);
        if (t == null) { fail(where, `player ${i} take ${id} didn't play on from its start at ${start} s`); continue; }
        played++;
        if (t > start + 2) fail(where, `player ${i} take ${id} first seen at ${t} s, cue ${start} s`);
        const img = await pl.evaluate((el) => { const im = el.querySelector(".spec-view img"); return { src: im.getAttribute("src"), ok: im.complete && im.naturalWidth > 0 }; });
        if (img.src !== `spectrograms/${id}.png`) fail(where, `player ${i} shows ${img.src} for ${id}`);
        await page.waitForFunction((el) => { const im = el.querySelector(".spec-view img"); return im.complete && im.naturalWidth > 0; }, await pl.elementHandle(), { timeout: 8000 })
          .catch(() => fail(where, `spectrogram for ${id} didn't load`));
        const others = await page.$$eval(".player.is-playing", (els) => els.length);
        if (others !== 1) fail(where, `${others} players playing at once`);
      }
      // Clicking the playing take again stops it.
      const last = label === "phone" ? takes[0] : takes[takes.length - 1];
      await pl.locator(`button.take[data-take="${last}"]`).click();
      const stopped = await pl.evaluate((el) => !el.classList.contains("is-playing"));
      if (!stopped) fail(where, `player ${i} didn't stop on a second click`);
      }
    }
    console.log(`${where}: ${n} numbers checked, ${charts.length} charts, ${count} players, ${played} takes played`);
    await page.close();
  } finally {
    await browser.close();
  }
}

(async () => {
  const srv = process.env.PAGE_URL ? null : await serve();
  const url = process.env.PAGE_URL || `http://127.0.0.1:${srv.address().port}/`;
  try {
    for (const bt of [chromium, webkit]) {
      await run(bt, { width: 1280, height: 900 }, "desktop", url);
      await run(bt, { width: 375, height: 812 }, "phone", url);
    }
  } finally {
    if (srv) srv.close();
  }
  for (const f of fails) console.log("FAIL ", f);
  console.log(fails.length ? `${fails.length} problem(s)` : "OK");
  process.exit(fails.length ? 1 : 0);
})();
