#!/usr/bin/env python3
"""Build a self-contained, offline HTML tool to review auto-label frames.

Produces <run>/review/ containing:
  index.html    -- open this locally in a browser
  manifest.js   -- frame list + boxes (loaded via <script>, no fetch/CORS issues)
  frames/       -- downscaled JPEGs

The reviewer marks each frame keep / discard, may per-box delete or
re-class detections, draw new boxes for missed objects, and zoom/pan
the image. Decisions export to review_decisions.json, consumed by
apply_review.py.
"""
import argparse, json, os, sys
from pathlib import Path
import cv2
import yaml


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="Auto-label run dir with raw/accepted.jsonl.")
    ap.add_argument("--frames", default="", help="Original frame dir. Defaults to summary.json frames_dir.")
    ap.add_argument("--class-yaml",
                    default="/fs/ess/PAS2099/louis/label_2d/configs/data_640.yaml")
    ap.add_argument("--max-side", type=int, default=1280, help="Downscale longest side of review JPEGs.")
    ap.add_argument("--quality", type=int, default=80, help="JPEG quality for review images.")
    ap.add_argument("--html-only", action="store_true",
                    help="Only rewrite index.html (skip image regeneration).")
    args = ap.parse_args()

    run = Path(args.run)
    out = run / "review"
    if args.html_only:
        out.mkdir(parents=True, exist_ok=True)
        (out / "index.html").write_text(INDEX_HTML)
        print(f"rewrote {out / 'index.html'}")
        return

    accepted = run / "raw" / "accepted.jsonl"
    if not accepted.exists():
        sys.exit(f"not found: {accepted}")

    frames_dir = Path(args.frames) if args.frames else \
        Path(json.loads((run / "summary.json").read_text())["frames_dir"])

    names = yaml.safe_load(Path(args.class_yaml).read_text())["names"]
    if isinstance(names, dict):
        classes = {int(k): v for k, v in names.items()}
    else:
        classes = {i: n for i, n in enumerate(names)}

    fdir = out / "frames"
    fdir.mkdir(parents=True, exist_ok=True)

    records = [json.loads(l) for l in accepted.read_text().splitlines() if l.strip()]
    manifest_frames = []
    for i, rec in enumerate(records):
        name = rec["image"]
        src = frames_dir / name
        im = cv2.imread(str(src))
        if im is None:
            print(f"  skip unreadable {name}")
            continue
        h, w = im.shape[:2]
        scale = min(1.0, args.max_side / max(h, w))
        if scale < 1.0:
            im = cv2.resize(im, (round(w * scale), round(h * scale)),
                            interpolation=cv2.INTER_AREA)
        jpg = name.rsplit(".", 1)[0] + ".jpg"
        cv2.imwrite(str(fdir / jpg), im, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
        boxes = []
        for d in rec.get("detections", []):
            x1, y1, x2, y2 = d["box_xyxy"]
            boxes.append([d["class_id"],
                          round(x1 / w, 5), round(y1 / h, 5),
                          round(x2 / w, 5), round(y2 / h, 5),
                          round(float(d.get("score", 0)), 3)])
        manifest_frames.append({"name": name, "img": f"frames/{jpg}", "boxes": boxes})
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(records)} frames")

    manifest = {"run": run.name, "classes": classes, "frames": manifest_frames}
    (out / "manifest.js").write_text("window.MANIFEST = " + json.dumps(manifest) + ";\n")
    (out / "index.html").write_text(INDEX_HTML)

    n_box = sum(len(f["boxes"]) for f in manifest_frames)
    print(f"\nreview bundle: {out}")
    print(f"  frames: {len(manifest_frames)}   boxes: {n_box}")
    print(f"  open {out / 'index.html'} in a browser (copy the whole 'review' folder).")


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Auto-label Review</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin:0; font-family:system-ui,Arial,sans-serif; background:#15171c; color:#e6e6e6; }
  header { display:flex; gap:12px; align-items:center; flex-wrap:wrap;
           padding:8px 14px; background:#1e2128; border-bottom:1px solid #333; }
  header h1 { font-size:15px; margin:0 8px 0 0; }
  .stat { font-size:13px; padding:3px 9px; border-radius:5px; background:#2a2e38; }
  .stat b { font-variant-numeric:tabular-nums; }
  .stat.clk { cursor:pointer; }
  .stat.clk:hover { background:#353a47; }
  .stat.act { outline:2px solid currentColor; }
  #savebadge[data-state="idle"]   { color:#8a92a3; }
  #savebadge[data-state="dirty"]  { color:#f0b53d; }
  #savebadge[data-state="saving"] { color:#7ab8ff; }
  #savebadge[data-state="ok"]     { color:#46d369; }
  #savebadge[data-state="err"]    { color:#ff5d5d; }
  .keepc { color:#46d369; } .disc { color:#ff5d5d; }
  .undc { color:#f0b53d; } .editc { color:#7ab8ff; }
  button { font:inherit; padding:6px 12px; border:1px solid #444; border-radius:6px;
           background:#2a2e38; color:#e6e6e6; cursor:pointer; }
  button:hover { background:#353a47; }
  button.keep { background:#1f6b34; border-color:#2c8f47; }
  button.discard { background:#7a2330; border-color:#a83440; }
  button.del { background:#5a5f6b; border-color:#777; }
  button.on { background:#1d5fa8; border-color:#3a82d2; }
  select, input { font:inherit; background:#2a2e38; color:#e6e6e6;
                  border:1px solid #444; border-radius:5px; padding:5px 7px; }
  #wrap { display:flex; height:calc(100vh - 56px); }
  #stage { flex:1; display:flex; align-items:center; justify-content:center;
           position:relative; overflow:hidden; background:#0c0d10;
           padding:9px; box-sizing:border-box; }
  #stage.v-keep    { box-shadow: inset 0 0 0 9px #46d369; }   /* green: keep */
  #stage.v-discard { box-shadow: inset 0 0 0 9px #ff5d5d; }   /* red:   discard */
  #stage.v-undec   { box-shadow: inset 0 0 0 9px #f0b53d; }   /* amber: undecided */
  canvas { max-width:100%; max-height:100%; cursor:crosshair; }
  #stage.draw canvas { cursor:cell; }
  #drawhint { position:absolute; top:8px; left:50%; transform:translateX(-50%);
              background:#1d5fa8; padding:4px 12px; border-radius:6px; font-size:12px;
              display:none; }
  #stage.draw #drawhint { display:block; }
  #side { width:272px; background:#1e2128; border-left:1px solid #333;
          padding:12px; overflow:auto; font-size:13px; }
  #side h3 { margin:10px 0 6px; font-size:11px; text-transform:uppercase;
             letter-spacing:.5px; color:#8a92a3; }
  .verdict { font-size:15px; font-weight:bold; padding:4px 10px; border-radius:6px; }
  .fname { font-variant-numeric:tabular-nums; }
  kbd { background:#2a2e38; border:1px solid #444; border-radius:4px;
        padding:1px 5px; font-size:11px; }
  #help { font-size:12px; color:#8a92a3; line-height:1.7; }
  #bar { height:4px; background:#2a2e38; }
  #barfill { height:100%; background:#46d369; width:0; transition:width .15s; }
  .boxrow { display:flex; align-items:center; gap:6px; padding:3px 5px;
            border-radius:5px; cursor:pointer; margin:2px 0; }
  .boxrow:hover { background:#2a2e38; }
  .boxrow.sel { background:#34415c; outline:1px solid #7ab8ff; }
  .boxrow.del .lbl { text-decoration:line-through; color:#888; }
  .swatch { width:11px; height:11px; border-radius:2px; flex:none; }
  .tag { font-size:10px; padding:0 4px; border-radius:3px; background:#3a82d2; color:#fff; }
  #editor,#drawpanel,#viewpanel,#trainpanel { background:#23262e; border:1px solid #3a3f4b;
            border-radius:7px; padding:9px; margin-top:6px; }
  #classpicker { position:absolute; display:none; z-index:20;
    background:#23262e; border:1px solid #4a5566; border-radius:7px; padding:4px;
    max-height:330px; overflow:auto; font-size:12px;
    box-shadow:0 6px 20px rgba(0,0,0,.55); }
  #classpicker .crow { display:flex; gap:8px; padding:3px 8px; border-radius:4px;
    cursor:pointer; white-space:nowrap; }
  #classpicker .crow:hover { background:#2f3543; }
  #classpicker .crow.hl { background:#1d5fa8; }
  #classpicker .ci { color:#9aa7b8; width:16px; text-align:right;
    font-variant-numeric:tabular-nums; }
  #classpicker .phint { color:#8a92a3; padding:4px 8px 2px; font-size:11px;
    border-top:1px solid #3a3f4b; margin-top:3px; }
</style>
</head>
<body>
<header>
  <h1>Auto-label Review</h1>
  <span class="stat">Frame <b id="pos">0</b>/<b id="total">0</b></span>
  <span class="stat fname" id="fname">-</span>
  <span class="stat" id="srcinfo" style="display:none">-</span>
  <span class="stat" id="dupinfo" style="display:none" title="This frame has byte-identical copies elsewhere in the manifest.">dup -</span>
  <label style="display:flex;gap:4px;align-items:center;font-size:12px"
         title="Skip byte-identical duplicate frames during navigation.">
    <input type="checkbox" id="hidedupes" checked> skip dupes
  </label>
  <span class="stat keepc clk" id="chipKeep" title="click: show only kept">keep <b id="nkeep">0</b></span>
  <span class="stat disc clk" id="chipDisc" title="click: show only discarded">discard <b id="ndisc">0</b></span>
  <span class="stat undc clk" id="chipUnd" title="click: show only undecided">left <b id="nund">0</b></span>
  <span class="stat editc">box edits <b id="nedit">0</b></span>
  <span class="stat">zoom <b id="zoom">100%</b></span>
  <span style="flex:1"></span>
  <label>group
    <select id="group"><option value="">all groups</option></select>
  </label>
  <label>show
    <select id="filter">
      <option value="all">all</option>
      <option value="undecided">undecided</option>
      <option value="keep">kept</option>
      <option value="discard">discarded</option>
    </select>
  </label>
  <button id="toggle">boxes: on</button>
  <button id="savebtn" title="Persist decisions to <run>/review_decisions.json on the server">Save</button>
  <span class="stat" id="savebadge" data-state="idle">idle</span>
  <button id="importbtn">import</button>
  <button id="export">export decisions</button>
  <input type="file" id="importfile" accept=".json" style="display:none">
</header>
<div id="bar"><div id="barfill"></div></div>
<div id="wrap">
  <div id="stage">
    <canvas id="cv"></canvas>
    <div id="drawhint">DRAW MODE &mdash; drag to add a box &middot; right-drag to pan</div>
    <div id="classpicker"></div>
  </div>
  <div id="side">
    <div><span class="verdict" id="verdict">-</span></div>
    <h3>Frame decision</h3>
    <button class="keep" id="bkeep">Keep <kbd>K</kbd></button>
    <button class="discard" id="bdisc">Discard <kbd>D</kbd></button>
    <button id="bundo" style="margin-top:6px">Clear decision <kbd>U</kbd></button>

    <h3>View</h3>
    <div id="viewpanel">
      <button id="bzoomin">Zoom +</button>
      <button id="bzoomout">Zoom &minus;</button>
      <button id="bzoomreset" style="margin-top:6px">Reset zoom <kbd>0</kbd></button>
      <div style="color:#8a92a3;margin-top:6px;font-size:12px">
        scroll wheel = zoom at cursor &middot; right-drag = pan
        &middot; in select mode left-drag also pans</div>
    </div>

    <h3>Quick model</h3>
    <div id="trainpanel">
      <label style="font-size:12px;display:block">base model
        <select id="basemodel" style="width:100%;margin-top:3px"></select>
      </label>
      <label style="font-size:12px;display:block;margin-top:6px">depth
        <select id="traindepth">
          <option value="light">light &mdash; fast, rough</option>
          <option value="medium" selected>medium &mdash; balanced</option>
          <option value="heavy">heavy &mdash; slow, best</option>
        </select>
      </label>
      <button id="trainbtn" style="margin-top:8px">&#9889; Train 2D</button>
      <div id="trainbarwrap" style="display:none; height:7px; margin-top:8px;
           background:#2a2e38; border-radius:4px; overflow:hidden">
        <div id="trainbarfill" style="height:100%; width:0;
             background:#7ab8ff; transition:width .3s"></div>
      </div>
      <div id="trainmsg" style="margin-top:6px; font-size:12px;
           color:#8a92a3">&nbsp;</div>
      <div style="margin-top:4px; font-size:12px; color:#8a92a3">
        fine-tunes on your keep frames; then <kbd>Q</kbd> runs it on the
        current frame.</div>
    </div>

    <h3>Add box</h3>
    <div id="drawpanel">
      <button id="drawbtn">Draw mode: off <kbd>A</kbd></button>
      <div style="margin-top:8px">new box class
        <select id="newcls"></select>
      </div>
      <button id="sambtn" style="margin-top:8px">SAM track: off <kbd>T</kbd></button>
      <button id="retrackbtn" style="margin-top:6px">Re-track forward <kbd>R</kbd></button>
      <div id="trackstatus" style="margin-top:6px;color:#7ab8ff;font-size:12px">&nbsp;</div>
    </div>

    <h3>Boxes <span id="boxcount" style="color:#8a92a3"></span></h3>
    <button id="adjustbtn">Keyboard adjust: off <kbd>Y</kbd></button>
    <button id="selbtn">Select mode: off <kbd>S</kbd></button>
    <button id="rmbtn" class="discard" style="margin-top:6px">&#10005; Remove selected <kbd>X</kbd></button>
    <div id="boxlist" style="margin-top:6px">-</div>
    <details id="suppresspanel" style="margin-top:8px">
      <summary style="cursor:pointer;color:#8a92a3">Auto-disable AI classes</summary>
      <div id="suppresslist" style="margin-top:6px;display:grid;gap:4px"></div>
    </details>

    <div id="noedit" style="color:#8a92a3;margin-top:6px">
      Click a box on the image or above to edit it.</div>
    <div id="editor" style="display:none">
      <div id="selinfo" style="margin-bottom:6px"></div>
      <label>class
        <select id="clssel"></select>
      </label>
      <div style="margin-top:8px">
        <button class="del" id="bdel">Delete box <kbd>Del</kbd></button>
        <button id="bresetbox" style="margin-top:6px">Reset / remove box</button>
      </div>
    </div>

    <h3>Navigate</h3>
    <button id="bprev">&larr; Prev</button>
    <button id="bnext">Next &rarr;</button>
    <button id="bnextund" style="margin-top:6px">Jump to next undecided</button>
    <div style="margin-top:6px">go to # <input id="jump" type="number" min="1" style="width:70px"></div>

    <h3>Shortcuts</h3>
    <div id="help">
      <kbd>K</kbd>/<kbd>F</kbd> keep &nbsp; <kbd>D</kbd> discard frame<br>
      <kbd>J</kbd>/<kbd>Z</kbd>/<kbd>&larr;</kbd> prev frame
        &nbsp; <kbd>L</kbd>/<kbd>C</kbd>/<kbd>&rarr;</kbd> next frame<br>
      <kbd>U</kbd> clear decision &nbsp; <kbd>B</kbd> toggle boxes<br>
      <kbd>A</kbd> draw &nbsp; <kbd>T</kbd> SAM track &nbsp; <kbd>S</kbd> select
        &nbsp; <kbd>R</kbd> re-track<br>
      <kbd>Q</kbd> tap = predict-assist &middot; hold 5 s = Train 2D
        &nbsp; <kbd>0</kbd> reset zoom<br>
      <kbd>N</kbd> next undecided &nbsp; <kbd>Tab</kbd> cycle boxes<br>
      <kbd>X</kbd> remove sel. (predicted&rarr;gray, drawn&rarr;deleted)
        &nbsp; <kbd>Del</kbd> delete / restore<br>
      <kbd>S</kbd> then one drag = select many; <kbd>Shift</kbd>+drag or
      <kbd>Shift</kbd>+click any time to select / toggle; drag a selected box
      to move them all &middot; <kbd>Esc</kbd> deselect
    </div>
    <h3>Notes</h3>
    <div id="help">When you draw a box &mdash; or <b>double-click an existing box</b>
      &mdash; a <b>class list pops up</b> next to it:
      <kbd>&uarr;</kbd><kbd>&darr;</kbd> or type the index number to set its class.
      A predicted box's status (class change / delete) carries to the matching
      box on the next frame each time you advance.
      With <b>SAM track</b> on (<kbd>S</kbd>) a drawn box is propagated forward
      by SAM 2.1; with it off it is copied to the next frame. Propagation runs
      when you <b>advance frame</b> (Next / Keep / Discard) — so adjust the box
      and set its class first. Fix drift later with a drag, then <kbd>R</kbd>
      to re-track from that frame on.
      Select a box, then <b>drag its body to move</b> or
      <b>drag a white handle to resize</b>. Deleted boxes turn
      <b style="color:#999">gray</b> (revertible); drawn boxes are tagged
      <span class="tag">T</span> (SAM-tracked) or <span class="tag">+</span>
      (drawn / copied). Progress autosaves in this browser;
      use <b>export decisions</b> for apply_review.py.</div>
  </div>
</div>
<script src="manifest.js"></script>
<script>
const M = window.MANIFEST;
const FR = M.frames, CLS = M.classes;
const CLS_IDS = Object.keys(CLS).map(Number).sort((a,b)=>a-b);
const KEY = "review::" + M.run;
let idx = 0, showBoxes = true, selBox = -1, drawMode = false;

let store = JSON.parse(localStorage.getItem(KEY) || "{}");
let decisions = store.decisions || (store.run ? {} : store) || {};
let edits = store.edits || {};   // edits[name][origIdx] = {del?:1, cls?:int}
let adds  = store.adds  || {};   // adds[name] = [{cls,x1,y1,x2,y2,del}]
let suppressedClasses = new Set(store.suppressedClasses || []);
let work = [];                   // rebuilt per frame: combined orig + added boxes
let view = { z: 1, ox: 0, oy: 0 };  // zoom factor + pan offset (canvas px)
let editAction = null, editHandle = null, origBox = null;  // move/resize state
let picker = { open: false, bi: -1, buf: "" }, bufTimer = null;  // class picker
let samMode = false;   // SAM tracking on draw; off = naive next-frame copy
let adjustMode = false, followTarget = null; // keyboard nudge + selected-box follow

const palette = ["#ff5d5d","#46d369","#4d9bff","#f0b53d","#c77dff","#3fd0d0",
  "#ff9d4d","#8ad94d","#ff6fb5","#9aa7ff","#d0c04d","#4dd0b0","#e08a8a",
  "#7ad0ff","#d4a0ff","#a0ffd0","#ffd0a0","#d0d0d0"];
const colorOf = c => palette[c % palette.length];
const clamp01 = v => Math.min(1, Math.max(0, v));

// Byte-identical duplicates discovered offline by precompute_duplicates.py.
// CLUSTER_OF[name] = sorted list of all names sharing this frame's bytes.
// CANONICAL_OF[name] = first (alphabetical) member of that cluster.
// Frames where CANONICAL_OF[name] !== name are hidden when #hidedupes is checked.
let CLUSTER_OF = {};
let CANONICAL_OF = {};
function setDuplicates(clusters) {
  CLUSTER_OF = {}; CANONICAL_OF = {};
  for (const c of (clusters || [])) {
    if (!c || c.length < 2) continue;
    for (const n of c) { CLUSTER_OF[n] = c; CANONICAL_OF[n] = c[0]; }
  }
}

// Group = filename with the trailing _NNN (frame number) and extension stripped.
const GROUP_OF = name => {
  const base = name.replace(/\.[^./]+$/, "");
  const m = base.match(/^(.+)_(\d+)$/);
  return m ? m[1] : base;
};
const GROUPS = (() => {
  const counts = {};
  for (const f of FR) {
    const g = GROUP_OF(f.name);
    counts[g] = (counts[g] || 0) + 1;
  }
  return Object.keys(counts).sort().map(g => ({ name: g, count: counts[g] }));
})();

const $ = id => document.getElementById(id);
const cv = $("cv"), ctx = cv.getContext("2d");
const img = new Image();

// Scale the canvas to fit the stage (preserving aspect ratio) so a small image
// like a 640px-wide JPEG fills the viewport instead of sitting in the centre.
function fitCanvasToStage() {
  const stage = $("stage");
  // CSS gives #stage 9px padding on each side.
  const sw = Math.max(1, stage.clientWidth - 18);
  const sh = Math.max(1, stage.clientHeight - 18);
  if (!cv.width || !cv.height) return;
  const scale = Math.min(sw / cv.width, sh / cv.height);
  cv.style.width = (cv.width * scale) + "px";
  cv.style.height = (cv.height * scale) + "px";
}

function getEdit(name, i) { return (edits[name] && edits[name][i]) || {}; }

function buildWork() {
  const fr = FR[idx], name = fr.name;
  work = [];
  fr.boxes.forEach((b, oi) => {
    const e = getEdit(name, oi);
    const g = e.box || [b[1], b[2], b[3], b[4]];
    work.push({ src: "orig", oi, cls: e.cls != null ? e.cls : b[0],
      x1: g[0], y1: g[1], x2: g[2], y2: g[3], score: b[5],
      del: !!e.del, changed: e.cls != null || !!e.box });
  });
  (adds[name] || []).forEach((a, ai) => {
    work.push({ src: "add", ai, cls: a.cls, sam: !!a.sam,
      x1: a.x1, y1: a.y1, x2: a.x2, y2: a.y2, score: null, del: !!a.del });
  });
}

function countEdits() {
  let n = 0;
  for (const k in edits) n += Object.keys(edits[k]).length;
  for (const k in adds) n += adds[k].length;
  return n;
}

function visibleList() {
  const f = $("filter").value;
  const g = $("group").value;        // "" = every group
  const hideDupes = $("hidedupes") && $("hidedupes").checked;
  return FR.map((_, i) => i).filter(i => {
    const fr = FR[i];
    if (hideDupes && CANONICAL_OF[fr.name] && CANONICAL_OF[fr.name] !== fr.name) return false;
    if (g && GROUP_OF(fr.name) !== g) return false;
    if (f === "all") return true;
    const d = decisions[fr.name];
    if (f === "undecided") return !d;
    return d === f;
  });
}

let dragRect = null;  // [x1,y1,x2,y2] normalised, while drawing
let multiSel = new Set();                   // multi-selected work indices
let qDown = false, qHoldFired = false;      // tap Q = predict, hold 5s = Train 2D
let qHoldTimer = null, qHoldTickTimer = null;
let selecting = false, selectRect = null;   // rubber-band select in progress
let selectMode = false;                     // S toggles drag-to-select
let groupOrig = null, groupB = null;        // group-move state

// ---- zoom / pan helpers (canvas internal px == image px at z=1) ----
function clampView() {
  if (view.z <= 1) { view.z = 1; view.ox = 0; view.oy = 0; return; }
  view.ox = Math.min(0, Math.max(cv.width * (1 - view.z), view.ox));
  view.oy = Math.min(0, Math.max(cv.height * (1 - view.z), view.oy));
}
function canvasXY(e) {  // client coords -> canvas internal px
  const r = cv.getBoundingClientRect();
  return [(e.clientX - r.left) * (cv.width / r.width),
          (e.clientY - r.top) * (cv.height / r.height)];
}
function imgNorm(e) {   // client coords -> normalised image coords (0..1)
  const [cx, cy] = canvasXY(e);
  return [clamp01((cx - view.ox) / (cv.width * view.z)),
          clamp01((cy - view.oy) / (cv.height * view.z))];
}
function pointInMultiSel(nx, ny) {
  for (const i of multiSel) {
    const b = work[i];
    if (b && nx >= b.x1 && nx <= b.x2 && ny >= b.y1 && ny <= b.y2) return true;
  }
  return false;
}
function hitTest(nx, ny) {   // smallest box containing the point, or -1
  let best = -1, bestArea = Infinity;
  work.forEach((b, i) => {
    if (nx >= b.x1 && nx <= b.x2 && ny >= b.y1 && ny <= b.y2) {
      const a = (b.x2 - b.x1) * (b.y2 - b.y1);
      if (a < bestArea) { bestArea = a; best = i; }
    }
  });
  return best;
}

function draw() {
  cv.width = img.naturalWidth || 1;
  cv.height = img.naturalHeight || 1;
  fitCanvasToStage();
  clampView();
  const r = cv.getBoundingClientRect();
  const dispScale = (r.width / cv.width) || 1;   // canvas-px -> screen-px
  const lw = 2 / dispScale, fs = 13 / dispScale;
  const W = cv.width * view.z, H = cv.height * view.z;
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(img, view.ox, view.oy, W, H);
  if (showBoxes) {
    ctx.font = fs + "px system-ui";
    // when focused on a box / zoomed in / drawing, fade the other boxes so the
    // underlying image stays visible; label backgrounds are always see-through.
    const focus = drawMode || view.z > 1.001 || selBox >= 0 || multiSel.size > 0;
    work.forEach((b, i) => {
      const isSel = i === selBox || multiSel.has(i);
      const a = (focus && !isSel) ? 0.22 : 1;
      const X = view.ox + b.x1 * W, Y = view.oy + b.y1 * H;
      const BW = (b.x2 - b.x1) * W, BH = (b.y2 - b.y1) * H;
      const col = b.del ? "#7f7f7f" : colorOf(b.cls);
      ctx.globalAlpha = a;
      ctx.lineWidth = isSel ? lw * 2 : lw;
      ctx.setLineDash(b.del ? [6 / dispScale, 4 / dispScale] : []);
      ctx.strokeStyle = col;
      ctx.strokeRect(X, Y, BW, BH);
      ctx.setLineDash([]);
      if (isSel) {
        ctx.lineWidth = lw * 0.8; ctx.strokeStyle = "#fff";
        ctx.strokeRect(X - lw * 2, Y - lw * 2, BW + lw * 4, BH + lw * 4);
      }
      let t = (b.del ? "x " : "") + (CLS[b.cls] || b.cls);
      if (b.score != null) t += " " + b.score;
      if (b.src === "add") t += b.sam ? " T" : " +";   // T = SAM-tracked
      const tw = ctx.measureText(t).width + 8 / dispScale, th = 16 / dispScale;
      ctx.globalAlpha = a * (isSel ? 0.78 : 0.6);
      ctx.fillStyle = col;
      ctx.fillRect(X, Math.max(0, Y - th), tw, th);
      ctx.globalAlpha = a;
      ctx.fillStyle = b.del ? "#fff" : "#000";
      ctx.fillText(t, X + 4 / dispScale, Math.max(th - 5 / dispScale, Y - 5 / dispScale));
    });
    ctx.globalAlpha = 1;
    // resize handles on the selected box
    if (selBox >= 0 && selBox < work.length && !work[selBox].del) {
      const b = work[selBox];
      const X = view.ox + b.x1 * W, Y = view.oy + b.y1 * H;
      const hs = 9 / dispScale;
      ctx.lineWidth = 1 / dispScale; ctx.strokeStyle = "#000";
      for (const hd of handleDefs(X, Y, (b.x2 - b.x1) * W, (b.y2 - b.y1) * H)) {
        ctx.fillStyle = "#fff";
        ctx.fillRect(hd.x - hs / 2, hd.y - hs / 2, hs, hs);
        ctx.strokeRect(hd.x - hs / 2, hd.y - hs / 2, hs, hs);
      }
    }
  }
  if (dragRect) {
    ctx.lineWidth = lw; ctx.setLineDash([5 / dispScale, 4 / dispScale]);
    ctx.strokeStyle = "#fff";
    ctx.strokeRect(view.ox + dragRect[0] * W, view.oy + dragRect[1] * H,
      (dragRect[2] - dragRect[0]) * W, (dragRect[3] - dragRect[1]) * H);
    ctx.setLineDash([]);
  }
  if (selectRect) {
    ctx.lineWidth = lw; ctx.setLineDash([6 / dispScale, 4 / dispScale]);
    ctx.strokeStyle = "#3fd0d0";
    ctx.strokeRect(view.ox + selectRect[0] * W, view.oy + selectRect[1] * H,
      (selectRect[2] - selectRect[0]) * W, (selectRect[3] - selectRect[1]) * H);
    ctx.setLineDash([]);
  }
  $("zoom").textContent = Math.round(view.z * 100) + "%";
}

function refresh() { buildWork(); draw(); renderBoxList(); renderEditor(); updateStats(); }

function render() {
  const fr = FR[idx];
  if (!adjustMode) selBox = -1;
  dragRect = null;
  multiSel.clear(); selecting = false; selectRect = null;
  closePicker();
  // keep current zoom/pan so navigating frames stays zoomed at the same spot
  buildWork();
  if (adjustMode) restoreFollowSelection();
  img.onload = () => {
    if (adjustMode && selBox >= 0) centerSelectedBox();
    draw();
  };
  img.src = fr.img;
  // Counter + jump input both use the position within whatever subset is active
  // (group and/or show filter). When everything is unfiltered we show globals.
  const subsetActive = $("filter").value !== "all" || !!$("group").value;
  let posShown, totalShown;
  if (subsetActive) {
    const vis = visibleList();
    const p = vis.indexOf(idx);
    posShown = (p >= 0) ? (p + 1) : null;
    totalShown = vis.length;
  } else {
    posShown = idx + 1;
    totalShown = FR.length;
  }
  $("pos").textContent = posShown != null ? posShown : "-";
  $("total").textContent = totalShown;
  $("jump").value = posShown != null ? posShown : "";
  $("jump").max = totalShown || 1;
  $("fname").textContent = fr.name;
  const di = $("dupinfo");
  const dc = CLUSTER_OF[fr.name];
  if (dc && dc.length > 1) {
    di.textContent = "dup × " + dc.length + (CANONICAL_OF[fr.name] === fr.name ? " (canonical)" : "");
    di.style.display = "";
  } else { di.style.display = "none"; }
  const si = $("srcinfo");
  if (fr.split || fr.src) {
    si.textContent = (fr.split || "") + (fr.src ? " · " + fr.src : "");
    si.style.display = "";
  } else { si.style.display = "none"; }
  $("boxcount").textContent = "(" + work.length + ")";
  renderBoxList();
  renderEditor();
  const v = decisions[fr.name], vd = $("verdict");
  if (v === "keep") { vd.textContent = "KEEP"; vd.style.background = "#1f6b34"; }
  else if (v === "discard") { vd.textContent = "DISCARD"; vd.style.background = "#7a2330"; }
  else { vd.textContent = "undecided"; vd.style.background = "#3a3320"; }
  const stg = $("stage");
  stg.classList.remove("v-keep", "v-discard", "v-undec");
  stg.classList.add(v === "keep" ? "v-keep"
                  : v === "discard" ? "v-discard" : "v-undec");
  updateStats();
}

function renderBoxList() {
  $("boxcount").textContent = "(" + work.length + ")";
  if (!work.length) { $("boxlist").innerHTML =
    '<span style="color:#888">no boxes &mdash; use draw mode to add</span>'; return; }
  $("boxlist").innerHTML = work.map((b, i) => {
    return `<div class="boxrow ${i === selBox || multiSel.has(i) ? 'sel' : ''} ${b.del ? 'del' : ''}" data-i="${i}">
      <span class="swatch" style="background:${b.del ? '#7f7f7f' : colorOf(b.cls)}"></span>
      <span class="lbl">#${i} ${CLS[b.cls] || b.cls}${b.changed ? ' *' : ''}
        ${b.score != null ? '<span style="color:#8a92a3">' + b.score + '</span>' : ''}</span>
      ${b.src === "add" ? '<span class="tag">' + (b.sam ? 'T' : '+') + '</span>' : ''}
    </div>`;
  }).join("");
  [...$("boxlist").querySelectorAll(".boxrow")].forEach(r =>
    r.onclick = () => selectBox(+r.dataset.i));
}

function renderEditor() {
  if (multiSel.size > 0) {
    $("editor").style.display = "none";
    $("noedit").style.display = "block";
    $("noedit").textContent = multiSel.size + " boxes selected — use Remove,"
      + " or click one box to edit it.";
    return;
  }
  $("noedit").textContent = "Click a box on the image or above to edit it.";
  if (selBox < 0 || selBox >= work.length) {
    $("editor").style.display = "none";
    $("noedit").style.display = "block";
    return;
  }
  const b = work[selBox];
  $("editor").style.display = "block";
  $("noedit").style.display = "none";
  $("selinfo").innerHTML = b.src === "add"
    ? `Box <b>#${selBox}</b> &middot; <span class="tag">${b.sam ? 'T' : '+'}</span> `
      + (b.sam ? "SAM-tracked box" : "drawn box")
    : `Box <b>#${selBox}</b> &middot; score ${b.score}`
      + ` &middot; original: <b>${CLS[FR[idx].boxes[b.oi][0]] || FR[idx].boxes[b.oi][0]}</b>`;
  $("clssel").value = b.cls;
  const bd = $("bdel");
  bd.innerHTML = b.del ? 'Restore box <kbd>Del</kbd>' : 'Delete box <kbd>Del</kbd>';
  bd.classList.toggle("del", !b.del);
  bd.classList.toggle("discard", !!b.del);
}

function selectBox(i) {
  multiSel.clear(); selBox = i;
  if (adjustMode) {
    followTarget = targetForBox(i);
    if (followTarget) centerSelectedBox();
  }
  draw(); renderBoxList(); renderEditor();
}
// X / Remove: AI-predicted (orig) boxes are marked deleted (gray, revertible);
// newly drawn / SAM-tracked boxes are removed from the dataset entirely.
function removeSelected() {
  let targets;
  if (multiSel.size) targets = [...multiSel];
  else if (selBox >= 0) targets = [selBox];
  else { setTrackStatus("nothing selected to remove"); return; }
  const name = FR[idx].name;
  let grayed = 0;
  const spliceAi = [];
  for (const i of targets) {
    const b = work[i];
    if (b.src === "orig") {
      setEditOrig(b.oi, { del: 1 });        // prediction -> deleted (revertible)
      grayed++;
    } else {
      const a = adds[name] && adds[name][b.ai];
      if (a) {
        if (a.tid) {
          removeTrackForward(a.tid, idx);   // drop the rest of the track
          endTrackBefore(a.tid, idx);       // and stop it re-extending here
        }
        spliceAi.push(b.ai);                // drawn box -> remove outright
      }
    }
  }
  // splice added boxes highest-index-first so earlier indices stay valid
  spliceAi.sort((x, y) => y - x).forEach(ai => adds[name].splice(ai, 1));
  if (adds[name] && !adds[name].length) delete adds[name];
  save();
  setTrackStatus(`removed ${spliceAi.length} drawn, grayed ${grayed} predicted`);
  multiSel.clear(); selBox = -1;
  refresh();
}

function updateStats() {
  let k = 0, d = 0;
  for (const f of FR) {
    if (decisions[f.name] === "keep") k++;
    else if (decisions[f.name] === "discard") d++;
  }
  $("nkeep").textContent = k;
  $("ndisc").textContent = d;
  $("nund").textContent = FR.length - k - d;
  $("nedit").textContent = countEdits();
  $("barfill").style.width = (100 * (k + d) / FR.length) + "%";
  const fo = $("filter").options;
  fo[0].text = "all (" + FR.length + ")";
  fo[1].text = "undecided (" + (FR.length - k - d) + ")";
  fo[2].text = "kept (" + k + ")";
  fo[3].text = "discarded (" + d + ")";
  syncFilterUI();
}
function syncFilterUI() {
  const f = $("filter").value;
  $("chipKeep").classList.toggle("act", f === "keep");
  $("chipDisc").classList.toggle("act", f === "discard");
  $("chipUnd").classList.toggle("act", f === "undecided");
}
function setFilter(f) { $("filter").value = f; step(0); }

function boxGeom(b) { return [b.x1, b.y1, b.x2, b.y2]; }
function targetForBox(i) {
  if (i < 0 || i >= work.length) return null;
  const b = work[i];
  if (!b || b.del) return null;
  if (b.src === "add") {
    const a = adds[FR[idx].name] && adds[FR[idx].name][b.ai];
    if (a && a.tid) return { kind: "add", tid: a.tid, cls: b.cls, box: boxGeom(b) };
  }
  return { kind: "match", cls: b.cls, box: boxGeom(b) };
}
function restoreFollowSelection() {
  if (!adjustMode || !followTarget) return false;
  let best = -1, bestScore = -1;
  work.forEach((b, i) => {
    if (b.del) return;
    if (followTarget.kind === "add") {
      const a = b.src === "add" && adds[FR[idx].name] && adds[FR[idx].name][b.ai];
      if (a && a.tid === followTarget.tid) { best = i; bestScore = 2; }
      return;
    }
    if (b.cls !== followTarget.cls) return;
    const v = iouAB({ x1: followTarget.box[0], y1: followTarget.box[1],
                      x2: followTarget.box[2], y2: followTarget.box[3] }, b);
    if (v > bestScore) { bestScore = v; best = i; }
  });
  if (best >= 0 && (followTarget.kind === "add" || bestScore >= 0.05)) {
    selBox = best;
    followTarget = targetForBox(best) || followTarget;
    return true;
  }
  selBox = -1;
  return false;
}
function centerSelectedBox() {
  if (selBox < 0 || selBox >= work.length) return;
  const b = work[selBox];
  const w = img.naturalWidth || cv.width || 1;
  const h = img.naturalHeight || cv.height || 1;
  if (img.naturalWidth && (cv.width !== w || cv.height !== h)) {
    cv.width = w; cv.height = h; fitCanvasToStage();
  }
  view.ox = w / 2 - ((b.x1 + b.x2) / 2) * w * view.z;
  view.oy = h / 2 - ((b.y1 + b.y2) / 2) * h * view.z;
  clampView();
}
function toggleAdjustMode() {
  adjustMode = !adjustMode;
  $("adjustbtn").innerHTML = "Keyboard adjust: " + (adjustMode ? "on" : "off") + " <kbd>Y</kbd>";
  $("adjustbtn").classList.toggle("on", adjustMode);
  followTarget = adjustMode ? targetForBox(selBox) : null;
  if (adjustMode && selBox >= 0) centerSelectedBox();
  setTrackStatus(adjustMode
    ? "keyboard adjust on — arrows nudge selected box; z/c keeps it selected"
    : "keyboard adjust off");
  draw(); renderBoxList(); renderEditor();
}

function save() {
  localStorage.setItem(KEY, JSON.stringify({
    run: M.run, decisions, edits, adds,
    suppressedClasses: [...suppressedClasses]
  }));
}

// Persistent on-disk save: writes <run>/review_decisions.json on the server.
// Coalesces rapid clicks (e.g. typing through many frames) into one POST.
let saveTimer = null, savePending = false, saveInFlight = false;
function setSaveBadge(state, msg) {
  const el = $("savebadge");
  if (!el) return;
  el.textContent = msg || state;
  el.dataset.state = state;            // "idle" | "dirty" | "saving" | "ok" | "err"
}
function serverSave(force) {
  savePending = true;
  if (saveInFlight) return;            // a save is running; flag it dirty
  if (saveTimer && !force) return;     // debounce
  const fire = () => {
    saveTimer = null;
    if (!savePending) return;
    savePending = false; saveInFlight = true;
    setSaveBadge("saving", "saving…");
    fetch("save", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decisions, edits, adds,
                             suppressedClasses: [...suppressedClasses] })
    }).then(r => r.json()).then(d => {
      saveInFlight = false;
      setSaveBadge(d.ok ? "ok" : "err", d.ok ? "saved" : "err: " + (d.error || "?"));
      if (savePending) serverSave(true);   // changes came in mid-flight
    }, () => {
      saveInFlight = false;
      setSaveBadge("err", "save: server unreachable");
    });
  };
  if (force) fire();
  else saveTimer = setTimeout(fire, 600);
}
// Mark every local save dirty so it gets pushed to the server.
const _localSave = save;
save = function () { _localSave(); setSaveBadge("dirty", "unsaved"); serverSave(); };

function setEditOrig(oi, patch) {
  const name = FR[idx].name;
  edits[name] = edits[name] || {};
  const e = Object.assign({}, edits[name][oi], patch);
  delete e._auto;                         // direct UI edits are user decisions
  delete e._classAuto;
  // If user explicitly sets the class back to the AI's original prediction,
  // drop cls (nothing to override) but keep _userSet so auto-propagation from
  // earlier frames cannot silently overwrite this box again.
  if (e.cls != null && e.cls === FR[idx].boxes[oi][0]) { delete e.cls; e._userSet = 1; }
  // keep del even when 0 (explicit "restored") so the status carries forward
  const hasReal = Object.keys(e).some(k => !k.startsWith("_"));
  if (hasReal || e._userSet) edits[name][oi] = e;
  else { delete edits[name][oi]; if (!Object.keys(edits[name]).length) delete edits[name]; }
  save();
}

function applyClass(c) {
  const b = work[selBox], name = FR[idx].name;
  if (b.src === "orig") {
    setEditOrig(b.oi, { cls: c });   // carried forward on frame advance
  } else {
    const a = adds[name][b.ai];
    a.cls = c; save();
    if (a.tid) propagateClass(a.tid, c);     // class applies to the whole track
  }
  refresh();
}
function applyDel() {
  const b = work[selBox], name = FR[idx].name;
  if (b.src === "orig") {
    setEditOrig(b.oi, { del: b.del ? 0 : 1 });   // carried forward on advance
  } else {
    const a = adds[name][b.ai];
    const wasDel = a.del;
    a.del = wasDel ? 0 : 1;
    // deleting a tracked box drops the rest of that track forward AND marks
    // the previous frame's box terminal, so re-advancing won't re-create it
    if (a.tid) {
      if (!wasDel) { removeTrackForward(a.tid, idx); endTrackBefore(a.tid, idx); }
      else clearTrackEnd(a.tid, idx);        // restored -> track may resume
    }
    save();
  }
  refresh();
}
function resetBox() {
  const b = work[selBox], name = FR[idx].name;
  if (b.src === "orig") {
    if (edits[name]) { delete edits[name][b.oi];
      if (!Object.keys(edits[name]).length) delete edits[name]; }
  } else {
    const a = adds[name][b.ai];
    if (a && a.tid) endTrackBefore(a.tid, idx);
    adds[name].splice(b.ai, 1);
    if (!adds[name].length) delete adds[name];
    selBox = -1;
  }
  save(); refresh();
}
// boxes drawn from now on get a track id (tid). Drawing a box asks the SAM 2.1
// backend to propagate it forward across the frames the object stays visible;
// if the backend is unreachable it falls back to a naive 1-frame copy. Boxes
// added before (no tid) are never projected.
function newTid() {
  return "t" + Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
}
function aiPredOverlap(fi, box, th=0.5) {
  if (fi < 0 || fi >= FR.length) return false;
  const nm = FR[fi].name;
  return FR[fi].boxes.some((bx, oi) => {
    const e = getEdit(nm, oi);
    if (e.del) return false;          // user disabled this prediction
    const g = e.box || [bx[1], bx[2], bx[3], bx[4]];
    return iouAB(box, { x1: g[0], y1: g[1], x2: g[2], y2: g[3] }) >= th;
  });
}
function projectTo(fi, tid, cls, x1, y1, x2, y2, sam) {
  if (fi < 0 || fi >= FR.length) return;
  const nm = FR[fi].name;
  adds[nm] = adds[nm] || [];
  const e = adds[nm].find(a => a.tid === tid);
  const a = { x1, y1, x2, y2 };
  if (aiPredOverlap(fi, a)) {
    if (e && !e.edited) {             // remove stale auto-projection duplicate
      adds[nm] = adds[nm].filter(o => o !== e);
      if (!adds[nm].length) delete adds[nm];
      save();
    }
    return;
  }
  if (e) {
    if (e.edited) return;          // hand-adjusted box — keep the user's version
    e.cls = cls; e.x1 = x1; e.y1 = y1; e.x2 = x2; e.y2 = y2;
    e.sam = sam ? 1 : 0;
  } else {
    // skip if a manual box is already here (high IoU) — avoids duplicating a
    // box you labelled earlier (worked ahead, then came back to track)
    if (adds[nm].some(o => !o.del && iouAB(a, o) >= 0.5)) return;
    adds[nm].push({ cls, x1, y1, x2, y2, del: 0, tid, sam: sam ? 1 : 0 });
  }
  save();
}
function propagateClass(tid, cls) {       // class change applies to whole track
  for (const nm in adds)
    for (const a of adds[nm]) if (a.tid === tid) a.cls = cls;
  save();
}
function removeTrackForward(tid, afterIdx) {   // drop a track's boxes past afterIdx
  for (let fi = afterIdx + 1; fi < FR.length; fi++) {
    const nm = FR[fi].name;
    if (!adds[nm]) continue;
    adds[nm] = adds[nm].filter(a => a.tid !== tid);
    if (!adds[nm].length) delete adds[nm];
  }
  save();
}
// mark the track's box on frame fi-1 as terminal — flushFrameTracks won't
// propagate an end-flagged box, so a deleted track stays deleted on re-advance.
function endTrackBefore(tid, fi) {
  if (fi - 1 < 0 || !adds[FR[fi - 1].name]) return;
  const prev = adds[FR[fi - 1].name].find(a => a.tid === tid);
  if (prev) prev.end = 1;
}
function clearTrackEnd(tid, fi) {              // allow the track to resume
  if (fi - 1 < 0 || !adds[FR[fi - 1].name]) return;
  const prev = adds[FR[fi - 1].name].find(a => a.tid === tid);
  if (prev) delete prev.end;
}
function iou(a, bx) {                     // a={x1,y1,x2,y2}; bx=[cls,x1,y1,x2,y2,..]
  const ix1 = Math.max(a.x1, bx[1]), iy1 = Math.max(a.y1, bx[2]);
  const ix2 = Math.min(a.x2, bx[3]), iy2 = Math.min(a.y2, bx[4]);
  const iw = Math.max(0, ix2 - ix1), ih = Math.max(0, iy2 - iy1), inter = iw * ih;
  const uni = (a.x2 - a.x1) * (a.y2 - a.y1)
            + (bx[3] - bx[1]) * (bx[4] - bx[2]) - inter;
  return uni > 0 ? inter / uni : 0;
}
function iouAB(a, b) {                    // IoU of two {x1,y1,x2,y2} boxes
  const ix1 = Math.max(a.x1, b.x1), iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2), iy2 = Math.min(a.y2, b.y2);
  const iw = Math.max(0, ix2 - ix1), ih = Math.max(0, iy2 - iy1), inter = iw * ih;
  const uni = (a.x2 - a.x1) * (a.y2 - a.y1)
            + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return uni > 0 ? inter / uni : 0;
}
function setOrigEditAt(frameName, oi, origCls, patch, auto=false) {
  edits[frameName] = edits[frameName] || {};
  const cur = edits[frameName][oi];
  if (auto && cur && cur._auto !== 1) return false;  // never overwrite a user decision
  const e = Object.assign({}, cur, patch);
  if (auto) e._auto = 1;
  else delete e._auto;
  if (e.cls != null && e.cls === origCls) delete e.cls;
  // keep del even when 0 (explicit "restored") so the status carries forward
  if (Object.keys(e).filter(k => !k.startsWith("_")).length) edits[frameName][oi] = e;
  else {
    delete edits[frameName][oi];
    if (!Object.keys(edits[frameName]).length) delete edits[frameName];
  }
  return true;
}
function applySuppressedClasses() {
  let changed = false;
  const suppressed = new Set([...suppressedClasses].map(Number));
  for (const fr of FR) {
    const nm = fr.name;
    fr.boxes.forEach((bx, oi) => {
      const cls = Number(bx[0]);
      const cur = edits[nm] && edits[nm][oi];
      if (suppressed.has(cls)) {
        // Preserve direct user decisions. Auto-propagated edits are still fair game.
        if (cur && cur._auto !== 1 && cur._classAuto === undefined) return;
        edits[nm] = edits[nm] || {};
        edits[nm][oi] = Object.assign({}, cur || {}, { del: 1, _classAuto: cls });
        changed = true;
      } else if (cur && Number(cur._classAuto) === cls) {
        const e = Object.assign({}, cur);
        delete e._classAuto;
        if (e.del === 1) delete e.del;
        if (Object.keys(e).filter(k => !k.startsWith("_")).length) edits[nm][oi] = e;
        else {
          delete edits[nm][oi];
          if (!Object.keys(edits[nm]).length) delete edits[nm];
        }
        changed = true;
      }
    });
  }
  if (changed) { save(); refresh(); }
}
function renderSuppressList() {
  const el = $("suppresslist");
  if (!el) return;
  el.innerHTML = CLS_IDS.map(c => `
    <label style="display:flex;gap:7px;align-items:center;font-size:12px">
      <input type="checkbox" class="supcls" data-c="${c}" ${suppressedClasses.has(c) ? "checked" : ""}>
      <span class="swatch" style="background:${colorOf(c)}"></span>
      <span>${c}: ${CLS[c]}</span>
    </label>`).join("");
  [...el.querySelectorAll(".supcls")].forEach(cb => {
    cb.onchange = e => {
      const c = Number(e.target.dataset.c);
      if (e.target.checked) suppressedClasses.add(c);
      else suppressedClasses.delete(c);
      applySuppressedClasses();
      e.target.blur();
    };
  });
}
function setTrackStatus(msg) { $("trackstatus").textContent = msg; }
// steps: 1 = carry one frame forward (per-advance); >1 = full re-track ahead.
function trackForward(fromIdx, tid, box, steps) {
  setTrackStatus("SAM tracking…");
  // two-arg .then: the error handler fires ONLY for a failed fetch/JSON parse
  // (backend unreachable) — never for an exception inside the success handler.
  fetch("track", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ frame_index: fromIdx, box: box, steps: steps })
  }).then(r => r.json()).then(
    d => {                                       // backend responded
      if (d.error) { setTrackStatus("SAM error: " + d.error); return; }
      const src = (adds[FR[fromIdx].name] || []).find(a => a.tid === tid);
      const cls = src ? src.cls : +$("newcls").value;
      if (steps > 1) removeTrackForward(tid, fromIdx);   // re-track replaces tail
      const tracked = d.tracked || [];
      tracked.forEach(t =>
        projectTo(t.frame_index, tid, cls,
                  t.box[0], t.box[1], t.box[2], t.box[3], true));
      if (tracked.length === 0 && steps === 1 && src) {
        // SAM lost the object — keep it alive by copying the box forward
        projectTo(fromIdx + 1, tid, cls, src.x1, src.y1, src.x2, src.y2, false);
        setTrackStatus("SAM lost it — copied box to next frame");
      } else {
        setTrackStatus(`SAM tracked ${tracked.length} frame(s)`
                       + ` · ${d.secs}s gpu${d.gpu}`);
      }
      refresh();
    },
    () => {                                      // backend unreachable
      const src = (adds[FR[fromIdx].name] || []).find(a => a.tid === tid);
      if (src) projectTo(fromIdx + 1, tid, src.cls,
                         src.x1, src.y1, src.x2, src.y2, false);
      setTrackStatus("SAM backend unavailable — naive 1-frame copy");
      refresh();
    }
  );
}
function retrack() {                   // R: re-track selected box many frames ahead
  if (selBox < 0 || work[selBox].src !== "add") {
    setTrackStatus("re-track: select a drawn box first"); return;
  }
  const a = adds[FR[idx].name][work[selBox].ai];
  if (a && a.tid) {
    delete a.end;                      // explicit re-track clears the stop
    trackForward(idx, a.tid, [a.x1, a.y1, a.x2, a.y2], 30);
  }
}
function addBox(x1, y1, x2, y2) {
  const name = FR[idx].name;
  const tid = newTid(), cls = +$("newcls").value;
  adds[name] = adds[name] || [];
  adds[name].push({ cls, x1, y1, x2, y2, del: 0, tid, sam: 0 });
  save(); buildWork();
  selBox = work.length - 1;
  draw(); renderBoxList(); renderEditor(); updateStats();
  setTrackStatus(samMode ? "SAM will track this box on frame advance"
                         : "box carries to next frame on advance");
}
// on every frame advance, carry EACH manually-added box one frame forward:
// SAM-track it (toggle on) or plain-copy it (off). Uses the box's current
// position, so any adjustment you made on this frame propagates.
function flushFrameTracks() {
  const fr = FR[idx], name = fr.name;
  // (a) added boxes: SAM-track / copy each one frame forward
  const arr = adds[name];
  if (arr) {
    for (const a of arr.slice()) {       // slice: trackForward mutates adds async
      if (a.del || !a.tid || a.end) continue;   // a.end = track stopped here
      if (samMode) trackForward(idx, a.tid, [a.x1, a.y1, a.x2, a.y2], 1);
      else projectTo(idx + 1, a.tid, a.cls, a.x1, a.y1, a.x2, a.y2, false);
    }
  }
  // (b) AI-predicted box propagation is disabled — each frame is edited independently.
}
// ---- Quick model: in-tool fine-tune ("Train 2D") + predict-assist (P) ----
let trainPoll = null, modelReady = false;
function startTrain() {
  if (samMode) toggleSam();                  // free the GPU for training
  $("trainbtn").disabled = true;
  $("trainbarwrap").style.display = "block";
  $("trainbarfill").style.width = "0%";
  $("trainmsg").textContent = "submitting…";
  fetch("train", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ decisions: decisions, edits: edits, adds: adds,
                           depth: $("traindepth").value,
                           model: $("basemodel").value || null,
                           group: $("group").value || null })
  }).then(r => r.json()).then(
    d => {
      if (d.error) {
        $("trainmsg").textContent = "error: " + d.error;
        $("trainbtn").disabled = false; return;
      }
      if (!trainPoll) trainPoll = setInterval(pollTrain, 1500);
    },
    () => {
      $("trainmsg").textContent = "backend unreachable";
      $("trainbtn").disabled = false;
    });
}
function pollTrain() {
  fetch("train_status").then(r => r.json()).then(s => {
    const pct = s.total ? Math.round(100 * (s.epoch || 0) / s.total) : 0;
    $("trainbarfill").style.width = pct + "%";
    $("trainmsg").textContent =
      s.status === "training" ? `epoch ${s.epoch}/${s.total} — ${s.msg}`
                              : (s.msg || s.status);
    if (s.status === "done") {
      clearInterval(trainPoll); trainPoll = null;
      modelReady = true;
      $("trainbtn").disabled = false;
      const g = $("group").value;
      $("trainbtn").innerHTML = "⚡ Re-train 2D " + (g
        ? `<span style="color:#7ab8ff">(${g})</span>`
        : `<span style="color:#8a92a3">(all groups)</span>`);
      $("trainbarfill").style.width = "100%";
    } else if (s.status === "error") {
      clearInterval(trainPoll); trainPoll = null;
      $("trainbtn").disabled = false;
    }
  }, () => {});
}
function predictHere() {
  if (!modelReady) {
    const base = $("basemodel").value;
    if (base) {
      loadBaseModel(base);
      setTrackStatus("loading model — press Q again in a moment");
    } else {
      setTrackStatus("no trained model yet — click Train 2D");
    }
    return;
  }
  const fi = idx;
  setTrackStatus("running model on this frame…");
  fetch("predict", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ frame_index: fi })
  }).then(r => r.json()).then(
    d => {
      if (d.error) { setTrackStatus("predict: " + d.error); return; }
      if (idx !== fi) { setTrackStatus("predict: frame changed"); return; }
      applyPredictions(d.dets || []);
    },
    () => setTrackStatus("predict backend unreachable"));
}
function applyPredictions(dets) {
  const name = FR[idx].name;
  let added = 0, reclassed = 0;
  for (const det of dets) {
    const db = { x1: det.box[0], y1: det.box[1], x2: det.box[2], y2: det.box[3] };
    let best = -1, bestIou = 0.5;
    work.forEach((w, i) => {
      if (w.del) return;
      const v = iouAB(db, w);
      if (v >= bestIou) { bestIou = v; best = i; }
    });
    if (best < 0) {                          // nothing here -> add a new box
      adds[name] = adds[name] || [];
      adds[name].push({ cls: det.cls, x1: db.x1, y1: db.y1, x2: db.x2,
                        y2: db.y2, del: 0, tid: newTid(), sam: 0 });
      added++;
    } else if (work[best].cls !== det.cls) {  // box here, wrong class -> fix it
      const w = work[best];
      if (w.src === "orig") setEditOrig(w.oi, { cls: det.cls });
      else adds[name][w.ai].cls = det.cls;
      reclassed++;
    }                                         // same class -> leave it
  }
  save();
  setTrackStatus(`model: +${added} new box(es), ${reclassed} re-classed`);
  refresh();
}
function toggleSelect() {
  selectMode = !selectMode;
  $("selbtn").textContent = "Select mode: " + (selectMode ? "on" : "off");
  $("selbtn").classList.toggle("on", selectMode);
  setTrackStatus(selectMode
    ? "select mode — drag once to select (then back to normal)"
    : "select mode off");
}
function toggleSam() {
  samMode = !samMode;
  $("sambtn").textContent = "SAM track: " + (samMode ? "on" : "off");
  $("sambtn").classList.toggle("on", samMode);
  setTrackStatus(samMode ? "SAM tracking enabled"
                         : "SAM off — drawn boxes copy to next frame");
}

// ---- class picker popup (shown only on double-click) ----
function openPicker(i) {
  picker.open = true; picker.bi = i; picker.buf = "";
  renderPicker();
  $("classpicker").style.display = "block";
  positionPicker();
}
function closePicker() {
  picker.open = false; $("classpicker").style.display = "none";
}
function renderPicker() {
  if (!picker.open || picker.bi < 0 || picker.bi >= work.length) return;
  const cur = work[picker.bi].cls, pk = $("classpicker");
  pk.innerHTML = CLS_IDS.map(c =>
    `<div class="crow ${c === cur ? 'hl' : ''}" data-c="${c}">
       <span class="ci">${c}</span><span>${CLS[c]}</span></div>`).join("")
    + '<div class="phint">&uarr;&darr; choose &middot; type index &middot; Enter / Esc close</div>';
  [...pk.querySelectorAll(".crow")].forEach(r =>
    r.onclick = () => { pickClass(+r.dataset.c); closePicker(); });
  const hl = pk.querySelector(".hl");
  if (hl) hl.scrollIntoView({ block: "nearest" });
}
function positionPicker() {
  if (!picker.open) return;
  const b = work[picker.bi];
  const cr = cv.getBoundingClientRect(), sr = $("stage").getBoundingClientRect();
  const ds = cr.width / cv.width;
  const W = cv.width * view.z, H = cv.height * view.z;
  const offX = cr.left - sr.left, offY = cr.top - sr.top;
  const pk = $("classpicker"), pw = pk.offsetWidth, ph = pk.offsetHeight;
  let left = offX + (view.ox + b.x2 * W) * ds + 8;
  if (left + pw > sr.width) left = offX + (view.ox + b.x1 * W) * ds - pw - 8;
  left = Math.max(2, Math.min(left, sr.width - pw - 2));
  let top = offY + (view.oy + b.y1 * H) * ds;
  top = Math.max(2, Math.min(top, sr.height - ph - 2));
  pk.style.left = left + "px";
  pk.style.top = top + "px";
}
function pickClass(c) {
  if (picker.bi < 0 || picker.bi >= work.length) return;
  selBox = picker.bi;
  applyClass(c);
  renderPicker();
}

function setVerdict(v, advance) {
  const name = FR[idx].name;
  // Apply the verdict to every byte-identical duplicate so they stay in sync.
  const cluster = CLUSTER_OF[name] || [name];
  for (const n of cluster) {
    if (v === null) delete decisions[n]; else decisions[n] = v;
  }
  save();
  if (v !== null && advance) step(1);
  else render();
}
function step(dir) {
  flushFrameTracks();
  const vis = visibleList();
  if (!vis.length) { render(); return; }
  let p = vis.indexOf(idx);
  if (p === -1) idx = vis.find(i => i >= idx) ?? vis[vis.length - 1];
  else idx = vis[Math.min(vis.length - 1, Math.max(0, p + dir))];
  render();
}
function nextUndecided() {
  flushFrameTracks();
  for (let i = idx + 1; i < FR.length; i++)
    if (!decisions[FR[i].name]) { idx = i; render(); return; }
  for (let i = 0; i <= idx; i++)
    if (!decisions[FR[i].name]) { idx = i; render(); return; }
  alert("No undecided frames left.");
}
function toggleDraw() {
  drawMode = !drawMode;
  $("drawbtn").textContent = "Draw mode: " + (drawMode ? "on" : "off");
  $("drawbtn").classList.toggle("on", drawMode);
  $("stage").classList.toggle("draw", drawMode);
}

function zoomAt(cx, cy, factor) {
  const oldZ = view.z;
  const nz = Math.min(8, Math.max(1, oldZ * factor));
  if (nz === oldZ) return;
  const nx = (cx - view.ox) / (cv.width * oldZ);
  const ny = (cy - view.oy) / (cv.height * oldZ);
  view.z = nz;
  view.ox = cx - nx * cv.width * nz;
  view.oy = cy - ny * cv.height * nz;
  clampView(); draw();
}
function resetView() { view = { z: 1, ox: 0, oy: 0 }; draw(); }

// ---- box move / resize ----
function handleDefs(X, Y, BW, BH) {
  return [
    { id: "nw", x: X, y: Y }, { id: "n", x: X + BW / 2, y: Y }, { id: "ne", x: X + BW, y: Y },
    { id: "w", x: X, y: Y + BH / 2 }, { id: "e", x: X + BW, y: Y + BH / 2 },
    { id: "sw", x: X, y: Y + BH }, { id: "s", x: X + BW / 2, y: Y + BH },
    { id: "se", x: X + BW, y: Y + BH }];
}
function handleAt(cx, cy, b) {
  const W = cv.width * view.z, H = cv.height * view.z;
  const X = view.ox + b.x1 * W, Y = view.oy + b.y1 * H;
  const r = cv.getBoundingClientRect();
  const tol = 10 / ((r.width / cv.width) || 1);
  for (const hd of handleDefs(X, Y, (b.x2 - b.x1) * W, (b.y2 - b.y1) * H))
    if (Math.abs(cx - hd.x) <= tol && Math.abs(cy - hd.y) <= tol) return hd.id;
  return null;
}
const CURSORS = { nw: "nwse-resize", se: "nwse-resize", ne: "nesw-resize",
  sw: "nesw-resize", n: "ns-resize", s: "ns-resize", w: "ew-resize", e: "ew-resize" };
function hoverCursor(e) {
  let cur = drawMode ? "cell" : "crosshair";
  const n = imgNorm(e);
  if (multiSel.size > 0 && pointInMultiSel(n[0], n[1])) {
    cv.style.cursor = "move"; return;
  }
  if (selBox >= 0 && selBox < work.length && !work[selBox].del) {
    const b = work[selBox], cc = canvasXY(e);
    const h = handleAt(cc[0], cc[1], b);
    if (h) cur = CURSORS[h];
    else if (n[0] >= b.x1 && n[0] <= b.x2 && n[1] >= b.y1 && n[1] <= b.y2) cur = "move";
  }
  cv.style.cursor = cur;
}
function setGeom(i, x1, y1, x2, y2) {
  const b = work[i], name = FR[idx].name;
  const X1 = clamp01(Math.min(x1, x2)), X2 = clamp01(Math.max(x1, x2));
  const Y1 = clamp01(Math.min(y1, y2)), Y2 = clamp01(Math.max(y1, y2));
  if (b.src === "orig") setEditOrig(b.oi, { box: [X1, Y1, X2, Y2] });
  else {
    const a = adds[name][b.ai];
    a.x1 = X1; a.y1 = Y1; a.x2 = X2; a.y2 = Y2;
    a.edited = 1;          // hand-adjusted — tracking must not overwrite it
    save();
  }
}
function nudgeSelectedBox(dx, dy) {
  if (!adjustMode || selBox < 0 || selBox >= work.length) return false;
  const b = work[selBox];
  if (!b || b.del) return false;
  const bw = b.x2 - b.x1, bh = b.y2 - b.y1;
  let x1 = b.x1 + dx, y1 = b.y1 + dy;
  x1 = Math.max(0, Math.min(1 - bw, x1));
  y1 = Math.max(0, Math.min(1 - bh, y1));
  setGeom(selBox, x1, y1, x1 + bw, y1 + bh);
  buildWork();
  restoreFollowSelection();
  if (selBox >= 0) followTarget = targetForBox(selBox);
  centerSelectedBox();
  draw(); renderBoxList(); renderEditor(); updateStats();
  return true;
}
function resizeSelectedBox(dir) {
  if (!adjustMode || selBox < 0 || selBox >= work.length) return false;
  const b = work[selBox];
  if (!b || b.del) return false;
  const px = 1;
  const sx = px / Math.max(1, cv.width);
  const sy = px / Math.max(1, cv.height);
  let { x1, y1, x2, y2 } = b;
  const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2;
  let bw = x2 - x1, bh = y2 - y1;
  if (dir === "arrowright") bw += sx;
  else if (dir === "arrowleft") bw = Math.max(sx, bw - sx);
  else if (dir === "arrowup") bh += sy;
  else if (dir === "arrowdown") bh = Math.max(sy, bh - sy);
  x1 = cx - bw / 2; x2 = cx + bw / 2;
  y1 = cy - bh / 2; y2 = cy + bh / 2;
  setGeom(selBox, x1, y1, x2, y2);
  buildWork();
  restoreFollowSelection();
  if (selBox >= 0) followTarget = targetForBox(selBox);
  centerSelectedBox();
  draw(); renderBoxList(); renderEditor(); updateStats();
  return true;
}

// class dropdowns
const optsHtml = CLS_IDS.map(c => `<option value="${c}">${c}: ${CLS[c]}</option>`).join("");
$("clssel").innerHTML = optsHtml;
$("newcls").innerHTML = optsHtml;
$("newcls").value = CLS_IDS.includes(1) ? 1 : CLS_IDS[0];
renderSuppressList();
applySuppressedClasses();
$("clssel").onchange = e => { if (selBox >= 0) applyClass(+e.target.value); e.target.blur(); };
$("newcls").onchange = e => e.target.blur();
$("bdel").onclick = () => { if (selBox >= 0) applyDel(); };
$("bresetbox").onclick = () => { if (selBox >= 0) resetBox(); };
$("rmbtn").onclick = removeSelected;

$("bkeep").onclick = () => setVerdict("keep", true);
$("bdisc").onclick = () => setVerdict("discard", true);
$("bundo").onclick = () => setVerdict(null, false);
$("bprev").onclick = () => step(-1);
$("bnext").onclick = () => step(1);
$("bnextund").onclick = nextUndecided;
$("drawbtn").onclick = toggleDraw;
$("adjustbtn").onclick = toggleAdjustMode;
$("sambtn").onclick = toggleSam;
$("selbtn").onclick = toggleSelect;
$("retrackbtn").onclick = retrack;
$("trainbtn").onclick = startTrain;
$("bzoomin").onclick = () => zoomAt(cv.width / 2, cv.height / 2, 1.4);
$("bzoomout").onclick = () => zoomAt(cv.width / 2, cv.height / 2, 1 / 1.4);
$("bzoomreset").onclick = resetView;
$("filter").onchange = e => { step(0); e.target.blur(); };
$("hidedupes").onchange = e => { step(0); e.target.blur(); };
$("savebtn").onclick = () => serverSave(true);
// load duplicate clusters (computed offline by precompute_duplicates.py)
fetch("duplicates.json").then(r => r.ok ? r.json() : null).then(d => {
  if (!d || !d.clusters) return;
  setDuplicates(d.clusters);
  step(0);                 // re-evaluate visible list with dupes hidden
  render();                // and refresh the dup badge
}).catch(() => {});
// populate the Train 2D base-model dropdown (server scans runs/detect).
// Predict-assist loads the selected model on demand so opening a review page
// stays lightweight over a remote web tunnel.
function loadBaseModel(path) {
  if (!path) return;
  setTrackStatus("loading model…");
  fetch("load_model", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: path })
  }).then(r => r.json()).then(d => {
    if (d.error) { setTrackStatus("load model: " + d.error); return; }
    modelReady = true;
    setTrackStatus("model ready — press Q to predict on the current frame");
  }, () => setTrackStatus("load model: server unreachable"));
}
fetch("models").then(r => r.json()).then(d => {
  const ms = (d && d.models) || [];
  if (!ms.length) {
    $("basemodel").innerHTML = '<option value="">(no models found)</option>';
    return;
  }
  $("basemodel").innerHTML = ms.map(m =>
    `<option value="${m.path}"${m.default ? " selected" : ""}>${m.label}</option>`).join("");
  setTrackStatus("model not loaded — change model or press Q to load");
}).catch(() => {
  $("basemodel").innerHTML = '<option value="">(server unreachable)</option>';
});
$("basemodel").onchange = e => { loadBaseModel(e.target.value); e.target.blur(); };
// load any pre-existing server-side review_decisions.json (one-time pull at boot)
fetch("decisions").then(r => r.ok ? r.json() : null).then(d => {
  if (!d) return;
  // only merge if we have *no* local decisions yet — don't clobber in-progress work
  if (Object.keys(decisions).length === 0) {
    decisions = d.decisions || {}; edits = d.edits || {}; adds = d.adds || {};
    suppressedClasses = new Set(d.suppressedClasses || []);
    renderSuppressList();
    applySuppressedClasses();
    _localSave(); refresh(); updateStats();
    setSaveBadge("ok", "loaded from disk");
  }
}).catch(() => {});
$("group").innerHTML = `<option value="">all groups (${FR.length})</option>`
  + GROUPS.map(g => `<option value="${g.name}">${g.name} (${g.count})</option>`).join("");
function refreshTrainScopeLabel() {
  // Show whether Train 2D will use the whole dataset or just the active group.
  const g = $("group").value;
  $("trainbtn").innerHTML = "⚡ Train 2D " + (g
    ? `<span style="color:#7ab8ff">(${g})</span>`
    : `<span style="color:#8a92a3">(all groups)</span>`);
}
$("group").onchange = e => {
  // When focusing a group, jump to its first frame (don't stay on an out-of-group idx).
  const vis = visibleList();
  if (vis.length && vis.indexOf(idx) === -1) idx = vis[0];
  step(0); refreshTrainScopeLabel(); e.target.blur();
};
refreshTrainScopeLabel();
$("chipKeep").onclick = () => setFilter($("filter").value === "keep" ? "all" : "keep");
$("chipDisc").onclick = () => setFilter($("filter").value === "discard" ? "all" : "discard");
$("chipUnd").onclick = () => setFilter($("filter").value === "undecided" ? "all" : "undecided");
$("toggle").onclick = () => {
  showBoxes = !showBoxes;
  $("toggle").textContent = "boxes: " + (showBoxes ? "on" : "off");
  draw();
};
$("jump").onchange = e => {
  const n = parseInt(e.target.value, 10);
  const subsetActive = $("filter").value !== "all" || !!$("group").value;
  if (subsetActive) {
    const vis = visibleList();
    if (n >= 1 && n <= vis.length) { flushFrameTracks(); idx = vis[n - 1]; render(); }
  } else if (n >= 1 && n <= FR.length) {
    flushFrameTracks(); idx = n - 1; render();
  }
  e.target.blur();
};

// keep keyboard shortcuts alive: drop focus from controls after use so the
// window keydown handler is not blocked by a focused button / select / input.
document.querySelectorAll("button").forEach(b =>
  b.addEventListener("click", () => b.blur()));
document.querySelectorAll("select").forEach(s =>
  s.addEventListener("change", () => s.blur()));

function isTypingTarget(t) {
  if (!t || !t.tagName) return false;
  const tag = t.tagName.toUpperCase();
  if (tag === "TEXTAREA" || tag === "SELECT") return true;
  if (tag !== "INPUT") return false;
  const typ = (t.type || "").toLowerCase();
  return !["checkbox", "radio", "button", "submit", "reset"].includes(typ);
}

// wheel = zoom at cursor
cv.addEventListener("wheel", e => {
  e.preventDefault();
  const [cx, cy] = canvasXY(e);
  zoomAt(cx, cy, e.deltaY < 0 ? 1.25 : 1 / 1.25);
}, { passive: false });
cv.addEventListener("contextmenu", e => e.preventDefault());

// mouse: right-drag (or select-mode left-drag) pans; draw-mode left-drag draws;
// a left click without movement selects a box.
let mDown = false, mBtn = 0, mMoved = false;
let startNorm = null, startCanvas = null, panStart = null;
cv.addEventListener("mousedown", e => {
  if (picker.open) closePicker();
  mDown = true; mBtn = e.button; mMoved = false;
  startNorm = imgNorm(e);
  startCanvas = canvasXY(e);
  panStart = { ox: view.ox, oy: view.oy };
  dragRect = null; selectRect = null;
  editAction = null; editHandle = null; selecting = false;
  if (mBtn !== 0) return;
  // 1. drag inside a selected box while a multi-selection exists -> move group
  if (!e.shiftKey && multiSel.size > 0
      && pointInMultiSel(startNorm[0], startNorm[1])) {
    editAction = "group";
    groupOrig = [...multiSel].map(i => ({ i,
      x1: work[i].x1, y1: work[i].y1, x2: work[i].x2, y2: work[i].y2 }));
    groupB = {
      x1: Math.min(...groupOrig.map(g => g.x1)),
      y1: Math.min(...groupOrig.map(g => g.y1)),
      x2: Math.max(...groupOrig.map(g => g.x2)),
      y2: Math.max(...groupOrig.map(g => g.y2)) };
    return;
  }
  // 2. select mode (S) or Shift -> rubber-band multi-select
  if (selectMode || e.shiftKey) { selecting = true; return; }
  // 3. handle / body of the single selected box -> resize / move
  if (selBox >= 0 && selBox < work.length && !work[selBox].del) {
    const b = work[selBox];
    const h = handleAt(startCanvas[0], startCanvas[1], b);
    if (h) { editAction = "resize"; editHandle = h; }
    else if (startNorm[0] >= b.x1 && startNorm[0] <= b.x2
          && startNorm[1] >= b.y1 && startNorm[1] <= b.y2) editAction = "move";
    if (editAction) origBox = [b.x1, b.y1, b.x2, b.y2];
  }
});
cv.addEventListener("mousemove", e => {
  if (!mDown) { hoverCursor(e); return; }
  const cc = canvasXY(e);
  if (Math.abs(cc[0] - startCanvas[0]) > 3 || Math.abs(cc[1] - startCanvas[1]) > 3)
    mMoved = true;
  if (selecting) {
    if (mMoved) {
      const p = imgNorm(e);
      selectRect = [Math.min(startNorm[0], p[0]), Math.min(startNorm[1], p[1]),
                    Math.max(startNorm[0], p[0]), Math.max(startNorm[1], p[1])];
      draw();
    }
    return;
  }
  if (editAction === "group" && mMoved) {
    const p = imgNorm(e);
    let dx = p[0] - startNorm[0], dy = p[1] - startNorm[1];
    dx = Math.max(-groupB.x1, Math.min(1 - groupB.x2, dx));
    dy = Math.max(-groupB.y1, Math.min(1 - groupB.y2, dy));
    for (const g of groupOrig) {
      const w = work[g.i];
      w.x1 = g.x1 + dx; w.x2 = g.x2 + dx;
      w.y1 = g.y1 + dy; w.y2 = g.y2 + dy;
    }
    draw();
    return;
  }
  if (editAction && mMoved) {
    const p = imgNorm(e);
    let [x1, y1, x2, y2] = origBox;
    if (editAction === "move") {
      let dx = p[0] - startNorm[0], dy = p[1] - startNorm[1];
      x1 += dx; x2 += dx; y1 += dy; y2 += dy;
      if (x1 < 0) { x2 -= x1; x1 = 0; }
      if (x2 > 1) { x1 -= x2 - 1; x2 = 1; }
      if (y1 < 0) { y2 -= y1; y1 = 0; }
      if (y2 > 1) { y1 -= y2 - 1; y2 = 1; }
    } else {
      if (editHandle.includes("w")) x1 = p[0];
      if (editHandle.includes("e")) x2 = p[0];
      if (editHandle.includes("n")) y1 = p[1];
      if (editHandle.includes("s")) y2 = p[1];
    }
    const b = work[selBox];
    b.x1 = Math.min(x1, x2); b.x2 = Math.max(x1, x2);
    b.y1 = Math.min(y1, y2); b.y2 = Math.max(y1, y2);
    draw();
    return;
  }
  const isPan = mBtn === 2 || (mBtn === 0 && !drawMode);
  const isDraw = mBtn === 0 && drawMode;
  if (isPan && mMoved) {
    view.ox = panStart.ox + (cc[0] - startCanvas[0]);
    view.oy = panStart.oy + (cc[1] - startCanvas[1]);
    clampView(); draw();
  } else if (isDraw && mMoved) {
    const p = imgNorm(e);
    dragRect = [Math.min(startNorm[0], p[0]), Math.min(startNorm[1], p[1]),
                Math.max(startNorm[0], p[0]), Math.max(startNorm[1], p[1])];
    draw();
  }
});
window.addEventListener("mouseup", e => {
  if (!mDown) return;
  mDown = false;
  if (selecting) {
    if (mMoved && selectRect) {               // rubber-band: boxes centred in rect
      multiSel.clear();
      work.forEach((b, i) => {
        const cx = (b.x1 + b.x2) / 2, cy = (b.y1 + b.y2) / 2;
        if (cx >= selectRect[0] && cx <= selectRect[2]
         && cy >= selectRect[1] && cy <= selectRect[3]) multiSel.add(i);
      });
    } else {                                  // shift-click: toggle one box
      const i = hitTest(startNorm[0], startNorm[1]);
      if (i >= 0) { multiSel.has(i) ? multiSel.delete(i) : multiSel.add(i); }
    }
    selBox = -1; selecting = false; selectRect = null;
    if (selectMode) {                  // one-shot: leave select mode after the gesture
      selectMode = false;
      $("selbtn").textContent = "Select mode: off";
      $("selbtn").classList.remove("on");
    }
    setTrackStatus(multiSel.size + " box(es) selected");
    draw(); renderBoxList(); renderEditor();
    return;
  }
  if (editAction) {
    if (mMoved && editAction === "group") {
      for (const g of groupOrig) {
        const w = work[g.i];
        setGeom(g.i, w.x1, w.y1, w.x2, w.y2);
      }
      refresh();
    } else if (mMoved) {
      const b = work[selBox];
      setGeom(selBox, b.x1, b.y1, b.x2, b.y2);
      refresh();
    }
    editAction = null; editHandle = null;
    return;
  }
  if (mBtn === 0 && drawMode && mMoved && dragRect &&
      dragRect[2] - dragRect[0] > 0.004 && dragRect[3] - dragRect[1] > 0.004) {
    addBox(dragRect[0], dragRect[1], dragRect[2], dragRect[3]);
    dragRect = null;
    return;
  }
  dragRect = null;
  if (mBtn === 0 && !mMoved) selectBox(hitTest(startNorm[0], startNorm[1]));
  else draw();
});
cv.addEventListener("dblclick", e => {
  e.preventDefault();
  const n = imgNorm(e);
  const i = hitTest(n[0], n[1]);
  if (i >= 0) { selectBox(i); openPicker(i); }
});

$("export").onclick = () => {
  const blob = new Blob([JSON.stringify(
    { run: M.run, decisions, edits, adds,
      suppressedClasses: [...suppressedClasses] }, null, 1)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "review_decisions.json";
  a.click();
};
$("importbtn").onclick = () => $("importfile").click();
$("importfile").onchange = e => {
  const file = e.target.files[0];
  if (!file) return;
  const r = new FileReader();
  r.onload = () => {
    try {
      const obj = JSON.parse(r.result);
      decisions = obj.decisions || obj;
      edits = obj.edits || {};
      adds = obj.adds || {};
      suppressedClasses = new Set(obj.suppressedClasses || []);
      renderSuppressList();
      applySuppressedClasses();
      save(); render();
      alert("Imported " + Object.keys(decisions).length + " decisions, "
        + countEdits() + " box edits.");
    } catch (err) { alert("Bad JSON: " + err); }
  };
  r.readAsText(file);
};

window.addEventListener("keydown", e => {
  if (isTypingTarget(e.target)) return;
  if (picker.open) {                       // class picker captures keys
    if (e.key === "Escape" || e.key === "Enter") closePicker();
    else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      let p = CLS_IDS.indexOf(work[picker.bi].cls)
            + (e.key === "ArrowDown" ? 1 : -1);
      p = Math.max(0, Math.min(CLS_IDS.length - 1, p));
      pickClass(CLS_IDS[p]);
    } else if (/^[0-9]$/.test(e.key)) {
      picker.buf += e.key;
      let n = parseInt(picker.buf, 10);
      if (!CLS_IDS.includes(n)) { picker.buf = e.key; n = parseInt(e.key, 10); }
      if (CLS_IDS.includes(n)) pickClass(n);
      clearTimeout(bufTimer);
      bufTimer = setTimeout(() => { picker.buf = ""; }, 800);
    }
    e.preventDefault();
    return;
  }
  const k = e.key.toLowerCase();
  if (k === "y") {
    toggleAdjustMode();
    e.preventDefault();
    return;
  }
  else if (adjustMode && ["arrowleft", "arrowright", "arrowup", "arrowdown"].includes(k)) {
    if (e.altKey) {
      if (!resizeSelectedBox(k)) setTrackStatus("keyboard adjust: select a box first");
      e.preventDefault();
      return;
    }
    const px = e.shiftKey ? 5 : 1;
    const stepX = px / Math.max(1, cv.width);
    const stepY = px / Math.max(1, cv.height);
    const dx = k === "arrowleft" ? -stepX : (k === "arrowright" ? stepX : 0);
    const dy = k === "arrowup" ? -stepY : (k === "arrowdown" ? stepY : 0);
    if (!nudgeSelectedBox(dx, dy)) setTrackStatus("keyboard adjust: select a box first");
    e.preventDefault();
    return;
  }
  else if (k === "q") {                                    // tap = predict, hold 5s = Train 2D
    if (!e.repeat && !qDown) {
      qDown = true; qHoldFired = false;
      const t0 = Date.now();
      qHoldTimer = setTimeout(() => {
        qHoldFired = true;
        setTrackStatus("hold complete — starting Train 2D");
        startTrain();
      }, 5000);
      qHoldTickTimer = setInterval(() => {
        if (qHoldFired) return;
        const left = Math.ceil((5000 - (Date.now() - t0)) / 1000);
        if (left > 0) setTrackStatus(
          `hold Q ${left}s to Train 2D (release = predict)`);
      }, 250);
    }
    e.preventDefault();
    return;
  }
  if (k === "k" || k === "f") setVerdict("keep", true);
  else if (k === "d") setVerdict("discard", true);
  else if (k === "u") setVerdict(null, false);
  else if (k === "j" || k === "z" || k === "arrowleft") step(-1);
  else if (k === "l" || k === "c" || k === "arrowright") step(1);
  else if (k === "n") nextUndecided();
  else if (k === "b") $("toggle").click();
  else if (k === "a") toggleDraw();
  else if (k === "s") toggleSelect();
  else if (k === "t") toggleSam();
  else if (k === "x") removeSelected();
  else if (k === "r") retrack();
  else if (k === "0") resetView();
  else if (k === "=" || k === "+") zoomAt(cv.width / 2, cv.height / 2, 1.4);
  else if (k === "-") zoomAt(cv.width / 2, cv.height / 2, 1 / 1.4);
  else if (k === "delete" || k === "backspace") {
    if (multiSel.size) removeSelected();
    else if (selBox >= 0) applyDel();
  }
  else if (k === "escape") selectBox(-1);
  else if (k === "tab") {
    if (work.length) selectBox(((selBox < 0 ? -1 : selBox) + (e.shiftKey ? -1 : 1)
      + work.length) % work.length);
  } else return;
  e.preventDefault();
});
window.addEventListener("keyup", e => {
  if (!e.key || e.key.toLowerCase() !== "q" || !qDown) return;
  if (qHoldTimer) { clearTimeout(qHoldTimer); qHoldTimer = null; }
  if (qHoldTickTimer) { clearInterval(qHoldTickTimer); qHoldTickTimer = null; }
  const fired = qHoldFired;
  qDown = false; qHoldFired = false;
  if (!fired) predictHere();                  // quick tap -> predict-assist
});
window.addEventListener("resize", draw);

render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
