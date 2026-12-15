"""3D view of a training run (three.js, bundled so it works offline).

Inside the model: every transformer layer with its real weight matrices (attention Q/K/V/O, MLP gate/up/down).
The original weights are frozen glass; each matrix's LoRA adapter grows and deepens in colour in proportion to how
much it currently changes that matrix (||scale * B @ A||, measured during training). Pulses show the forward pass
and the correction flowing back. Real examples from the run's data are shown, with the answer words highlighted.

Loss landscape: a ball travels down a valley; its height follows the real training loss (terrain is illustrative).

Explanations: a guided 7-step tour, click any adapter for details, a replay slider over the run, and loss expressed
as the model's average confidence in the correct next word (e^-loss).

The scene lives in an iframe and polls a hidden textbox (#mt3d-data) that the app updates every 2 seconds.
"""
from __future__ import annotations

import html
import json
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

ATTN_ORDER = ["q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "Wqkv", "query_key_value", "out_proj", "dense"]
MLP_ORDER = ["gate_proj", "up_proj", "down_proj", "gate_up_proj", "fc1", "fc2", "c_fc", "c_proj", "w1", "w2", "w3"]


def _examples(cfg: dict, n: int = 5) -> list[dict]:
    """A few real training examples (question and answer), shortened, for the 'now reading' panel."""
    from medtune.data import read_jsonl
    d = Path(cfg.get("data_dir", ""))
    out = []
    if cfg.get("method") == "dpo":
        for r in read_jsonl(d / "pairs.jsonl")[:200]:
            q = next((m["content"] for m in r["messages"] if m["role"] == "user"), "")
            out.append((q, r["chosen"]))
    else:
        for r in read_jsonl(d / "train.jsonl")[:400]:
            if "messages" in r and len(r["messages"]) >= 2:
                q = next((m["content"] for m in reversed(r["messages"][:-1]) if m["role"] == "user"), "")
                out.append((q, r["messages"][-1]["content"]))
    random.Random(7).shuffle(out)

    def cut(s, k):
        s = " ".join(s.split())
        return s if len(s) <= k else s[:k].rsplit(" ", 1)[0] + " …"
    return [{"q": cut(q, 210), "a": cut(a, 170)} for q, a in out[:n] if q and a]


def data_json(run_dir: Path | None, alive: bool = False, crashed: bool = False) -> str:
    if not run_dir or not run_dir.exists():
        return json.dumps({"run": None})
    from medtune.data import read_jsonl
    from medtune.train import read_status
    st = read_status(run_dir)
    ev = read_jsonl(run_dir / "log.jsonl")
    try:
        cfg = json.loads((run_dir / "config.json").read_text())
    except Exception:
        cfg = {}
    state = st.get("state", "starting")
    if state in ("starting", "loading", "training", "evaluating") and not alive and (
            crashed or time.time() - st.get("updated", time.time()) > 600):
        state = "interrupted"
    loss = sorted({e["step"]: e["loss"] for e in ev if e.get("event") == "log" and "loss" in e}.items())
    val = sorted({e["step"]: e["eval_loss"] for e in ev if e.get("event") == "log" and "eval_loss" in e}.items())
    if len(loss) > 300:
        k = len(loss) / 300
        loss = [loss[int(i * k)] for i in range(300)] + [loss[-1]]
    lora = [e for e in ev if e.get("event") == "lora"]
    params = next((e for e in reversed(ev) if e.get("event") == "params"), {})
    times = [(e["time"], e["step"]) for e in ev if e.get("event") == "log" and "loss" in e][-6:]
    spm = ((times[-1][1] - times[0][1]) / (times[-1][0] - times[0][0]) * 60) if len(times) >= 2 and times[-1][0] > times[0][0] else 0

    # adapter measurements per matrix (newer runs) or per attention/MLP group (older runs)
    def mods_of(e):
        if e.get("mods"):
            return e["mods"]
        return {"attention": e.get("attn", []), "mlp": e.get("mlp", [])}
    keys = list(mods_of(lora[-1]).keys()) if lora else []
    attn_keys = [k for k in ATTN_ORDER if k in keys] or [k for k in keys if k == "attention"]
    mlp_keys = [k for k in MLP_ORDER if k in keys] or [k for k in keys if k == "mlp"]
    other = [k for k in keys if k not in attn_keys + mlp_keys]
    mlp_keys += other
    if len(lora) > 40:
        k = len(lora) / 40
        hist_src = [lora[int(i * k)] for i in range(40)] + [lora[-1]]
    else:
        hist_src = lora
    hist = [{"step": e["step"], "m": {kk: mods_of(e).get(kk, []) for kk in attn_keys + mlp_keys}} for e in hist_src]
    layers = params.get("layers") or (len(next(iter(mods_of(lora[-1]).values()), [])) if lora else None)
    bs = int(cfg.get("batch_size", 1)) * int(cfg.get("grad_accum", 1))
    watch = [e for e in ev if e.get("event") == "watch"]
    if len(watch) > 60:
        k = len(watch) / 60
        watch = [watch[int(i * k)] for i in range(60)] + [watch[-1]]
    watch = [{k: e.get(k) for k in ("step", "source", "name", "reads", "read_tokens", "answer_tokens", "tokens", "worst",
                                    "confidence")} for e in watch]
    return json.dumps({
        "run": run_dir.name, "state": state, "step": st.get("step") or 0, "total": st.get("total_steps") or 0,
        "progress": st.get("progress") or 0, "spm": round(spm, 2), "layers": layers,
        "attn_keys": attn_keys, "mlp_keys": mlp_keys, "hist": hist,
        "loss": [[s, round(l, 4)] for s, l in loss], "val": [[s, round(l, 4)] for s, l in val],
        "model": str(cfg.get("base_model", "")).replace("\\", "/").split("/")[-1], "method": cfg.get("method", "sft"),
        "trainable": params.get("trainable"), "total_params": params.get("total"), "rank": cfg.get("lora_r", 16),
        "batch": bs, "examples": (st.get("step") or 0) * bs, "samples": _examples(cfg), "watch": watch,
    })


SCENE_JS = r"""
(function () {
  const $ = (s) => document.querySelector(s);
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let data = null, raw = '';
  function readData() {
    try {
      const el = parent.document.querySelector('#mt3d-data textarea, #mt3d-data input');
      if (el && el.value && el.value !== raw) { raw = el.value; data = JSON.parse(raw); onData(); }
    } catch (e) {}
  }
  function isDark() { try { return parent.document.body.classList.contains('dark') ||
      !!parent.document.querySelector('.gradio-container.dark, html.dark'); } catch (e) { return false; } }

  const NAMES = { q_proj: 'Query (Q)', k_proj: 'Key (K)', v_proj: 'Value (V)', o_proj: 'Output (O)', qkv_proj: 'Q·K·V combined',
    Wqkv: 'Q·K·V combined', query_key_value: 'Q·K·V combined', out_proj: 'Output', dense: 'Output', gate_proj: 'Gate', up_proj: 'Up',
    down_proj: 'Down', gate_up_proj: 'Gate + Up', fc1: 'Up (fc1)', fc2: 'Down (fc2)', attention: 'Attention (all)', mlp: 'MLP (all)' };
  const SHORT = { q_proj: 'Q', k_proj: 'K', v_proj: 'V', o_proj: 'O', gate_proj: 'gate', up_proj: 'up', down_proj: 'down' };
  const ROLE = {
    q_proj: 'For each word, what it is looking for in the other words.',
    k_proj: 'What each word offers; matched against the queries to decide which words to pay attention to.',
    v_proj: 'The information that is passed along once words attend to each other.',
    o_proj: 'Combines what the attention heads found and writes it back into the word.',
    qkv_proj: 'Queries, keys and values computed together: how words look at each other.',
    gate_proj: 'Decides which of the MLP’s stored patterns switch on for this word.',
    up_proj: 'Expands the word into a much larger space where patterns are matched.',
    down_proj: 'Compresses the result back, adding what was retrieved to the word.',
    attention: 'Lets each word gather information from the other words.',
    mlp: 'Processes each word on its own; often associated with stored knowledge.' };

  const PAL = {
    light: { bg: 0xF3F6F8, glass: 0xA9BCCB, edge: 0x6A7B8B, idle: 0xD0D9DF, lo: 0x34AFA6, hi: 0x033F3C, back: 0xD08A1E, up: 0x19B3AA,
             plate: 0x34475A, attnHL: 0x2F6FB3, mlpHL: 0x8E5BC2, terrainLo: 0x0B6B67, terrainHi: 0xE9EFF2, ball: 0x1B2A3A, sky: [0xFFFFFF, 0xD9E3EA] },
    dark:  { bg: 0x10171D, glass: 0x5D6E7E, edge: 0x8A9BAA, idle: 0x2A3743, lo: 0x1C7F79, hi: 0x7DF7EA, back: 0xF0B35A, up: 0x3FE0D3,
             plate: 0xA9B9C8, attnHL: 0x6FA8F0, mlpHL: 0xB892EA, terrainLo: 0x1E9C94, terrainHi: 0x223040, ball: 0xE6EDF3, sky: [0x2A3846, 0x0C1217] },
  };
  let P = isDark() ? PAL.dark : PAL.light;

  // ---------------------------------------------------------------- renderer, light, environment
  const wrap = $('#stage');
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(2, devicePixelRatio || 1));
  // colours are authored as display colours: no sRGB conversion or tone mapping, so they render exactly as designed
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  wrap.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 300);
  const hemi = new THREE.HemisphereLight(0xffffff, 0x3a4652, 0.55); scene.add(hemi);
  const sun = new THREE.DirectionalLight(0xffffff, 1.15); sun.position.set(7, 14, 9); sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024); Object.assign(sun.shadow.camera, { left: -9, right: 9, top: 12, bottom: -4, near: 1, far: 40 });
  sun.shadow.bias = -0.0005; scene.add(sun);
  const pmrem = new THREE.PMREMGenerator(renderer);
  function makeEnv() {
    const s = new THREE.Scene(), g = new THREE.SphereGeometry(40, 32, 16), c = new Float32Array(g.attributes.position.count * 3);
    const top = new THREE.Color(P.sky[0]), bot = new THREE.Color(P.sky[1]), t = new THREE.Color();
    for (let i = 0; i < g.attributes.position.count; i++) { const y = g.attributes.position.getY(i) / 40;
      t.copy(bot).lerp(top, (y + 1) / 2); c[i * 3] = t.r; c[i * 3 + 1] = t.g; c[i * 3 + 2] = t.b; }
    g.setAttribute('color', new THREE.BufferAttribute(c, 3));
    s.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ side: THREE.BackSide, vertexColors: true })));
    for (const [x, y, z] of [[18, 22, 8], [-20, 16, -6], [4, 26, -18]]) { const p = new THREE.Mesh(new THREE.PlaneGeometry(14, 6),
      new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide })); p.position.set(x, y, z); p.lookAt(0, 0, 0); s.add(p); }
    return pmrem.fromScene(s, 0.03).texture;
  }
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(60, 60), new THREE.ShadowMaterial({ opacity: 0.1 }));
  floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; scene.add(floor);

  // ---------------------------------------------------------------- camera: drag / wheel / smooth moves
  const orbit = { az: 0.95, el: 0.3, dist: 18, target: new THREE.Vector3(0, 4, 0), lastUser: 0 };
  let goal = null;
  function moveTo(g) { goal = { az: g.az ?? orbit.az, el: g.el ?? orbit.el, dist: g.dist ?? orbit.dist, target: (g.target || orbit.target).clone() }; }
  let drag = null, downAt = null;
  const cvs = renderer.domElement;
  cvs.addEventListener('pointerdown', (e) => { drag = { x: e.clientX, y: e.clientY }; downAt = { x: e.clientX, y: e.clientY }; orbit.lastUser = performance.now(); goal = null; cvs.setPointerCapture(e.pointerId); });
  cvs.addEventListener('pointermove', (e) => { if (!drag) return;
    orbit.az -= (e.clientX - drag.x) * 0.008; orbit.el = Math.max(-0.05, Math.min(1.35, orbit.el + (e.clientY - drag.y) * 0.006));
    drag = { x: e.clientX, y: e.clientY }; orbit.lastUser = performance.now(); });
  cvs.addEventListener('pointerup', (e) => { drag = null; if (downAt && Math.hypot(e.clientX - downAt.x, e.clientY - downAt.y) < 5) pick(e); });
  cvs.addEventListener('wheel', (e) => { e.preventDefault(); goal = null; orbit.dist = Math.max(5, Math.min(45, orbit.dist * (1 + Math.sign(e.deltaY) * 0.08))); orbit.lastUser = performance.now(); }, { passive: false });
  function placeCamera(dt) {
    if (goal) { const k = Math.min(1, dt * 2.6); orbit.az += (goal.az - orbit.az) * k; orbit.el += (goal.el - orbit.el) * k;
      orbit.dist += (goal.dist - orbit.dist) * k; orbit.target.lerp(goal.target, k);
      if (Math.abs(goal.dist - orbit.dist) < 0.02 && Math.abs(goal.az - orbit.az) < 0.002) goal = null; }
    camera.position.set(orbit.target.x + orbit.dist * Math.cos(orbit.el) * Math.sin(orbit.az),
                        orbit.target.y + orbit.dist * Math.sin(orbit.el),
                        orbit.target.z + orbit.dist * Math.cos(orbit.el) * Math.cos(orbit.az));
    camera.lookAt(orbit.target);
  }

  // ---------------------------------------------------------------- scene 1: the model, matrix by matrix
  const modelGroup = new THREE.Group(); scene.add(modelGroup);
  let N = 0, GAP = 0.3, KEYS = [], NA = 0, T = 0, W = 5.4, D = 2.7, TW = 0.6, BASE = 0.7;
  let tiles, adapters, frames, pulseUp, pulseDown, particles, inPlate, outPlate, hl = {}, sel;
  const tmp = new THREE.Object3D(), col = new THREE.Color();
  let level = [], flash = [];
  function tileX(j) { const gap = 0.55, unit = (W - gap - (T - 1) * 0.07) / T;
    TW = unit; return -W / 2 + unit / 2 + j * (unit + 0.07) + (j >= NA ? gap : 0); }
  function layerY(i) { return BASE + i * GAP; }
  function topY() { return BASE + (N - 1) * GAP; }
  function clearGroup(g) { while (g.children.length) { const c = g.children.pop(); if (c.geometry) c.geometry.dispose(); } }

  function buildModel(n, attnKeys, mlpKeys) {
    clearGroup(modelGroup);
    N = n; KEYS = [...attnKeys, ...mlpKeys]; NA = attnKeys.length; T = KEYS.length || 2;
    if (!KEYS.length) { KEYS = ['attention', 'mlp']; NA = 1; T = 2; }
    GAP = Math.max(0.13, Math.min(0.3, 6.8 / n));
    for (let j = 0; j < T; j++) tileX(j);
    const glassMat = new THREE.MeshPhysicalMaterial({ color: P.glass, roughness: 0.06, metalness: 0, clearcoat: 1, clearcoatRoughness: 0.08,
      transparent: true, opacity: 0.34, envMapIntensity: 1.3, depthWrite: false });
    tiles = new THREE.InstancedMesh(new THREE.BoxGeometry(TW, 0.045, D), glassMat, N * T);
    tiles.userData.kind = 'tile'; tmp.scale.set(1, 1, 1); tmp.rotation.set(0, 0, 0);
    for (let i = 0; i < N; i++) for (let j = 0; j < T; j++) { tmp.position.set(tileX(j), layerY(i), 0); tmp.updateMatrix(); tiles.setMatrixAt(i * T + j, tmp.matrix); }
    modelGroup.add(tiles);
    const fg = new THREE.EdgesGeometry(new THREE.BoxGeometry(W + 0.25, 0.05, D + 0.2));
    frames = new THREE.Group();
    for (let i = 0; i < N; i++) { const l = new THREE.LineSegments(fg, new THREE.LineBasicMaterial({ color: P.edge, transparent: true, opacity: 0.22 }));
      l.position.y = layerY(i); frames.add(l); }
    frames.children.forEach((l) => { l.material.opacity = 0.14; });
    modelGroup.add(frames);
    adapters = new THREE.InstancedMesh(new THREE.BoxGeometry(TW * 0.9, 0.04, D * 0.3),
      new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0.0, envMapIntensity: 0.25 }), N * T);
    adapters.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(N * T * 3), 3);
    adapters.castShadow = true; adapters.userData.kind = 'adapter';
    modelGroup.add(adapters);
    level = new Array(N * T).fill(0); flash = new Array(N * T).fill(0);
    const plateMat = new THREE.MeshStandardMaterial({ color: P.plate, roughness: 0.45, metalness: 0.2, envMapIntensity: 1 });
    inPlate = new THREE.Mesh(new THREE.BoxGeometry(W + 0.9, 0.18, D + 0.7), plateMat); inPlate.position.y = 0.3; modelGroup.add(inPlate);
    outPlate = new THREE.Mesh(new THREE.BoxGeometry(W + 0.9, 0.18, D + 0.7), plateMat); outPlate.position.y = topY() + 0.45; modelGroup.add(outPlate);
    const glow = (c) => new THREE.MeshBasicMaterial({ color: c, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false });
    pulseUp = new THREE.Mesh(new THREE.BoxGeometry(W + 0.6, 0.05, D + 0.5), glow(P.up)); modelGroup.add(pulseUp);
    pulseDown = new THREE.Mesh(new THREE.BoxGeometry(W + 0.6, 0.05, D + 0.5), glow(P.back)); modelGroup.add(pulseDown);
    const pg = new THREE.BufferGeometry(), cnt = 220, pos = new Float32Array(cnt * 3);
    for (let i = 0; i < cnt; i++) { pos[i * 3] = (Math.random() - 0.5) * W; pos[i * 3 + 2] = (Math.random() - 0.5) * D; }
    pg.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    particles = new THREE.Points(pg, new THREE.PointsMaterial({ color: P.up, size: 0.08, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }));
    modelGroup.add(particles);
    // highlight volumes for the tour and selection
    const H = topY() - BASE + 0.4, cy = (BASE + topY()) / 2;
    const vol = (w, h, d, x, y, c) => { const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), new THREE.MeshBasicMaterial({ color: c, transparent: true, opacity: 0, depthWrite: false }));
      const e = new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), new THREE.LineBasicMaterial({ color: c, transparent: true, opacity: 0 }));
      m.add(e); m.position.set(x, y, 0); m.userData.edge = e; modelGroup.add(m); return m; };
    const xa0 = tileX(0) - TW / 2, xa1 = tileX(NA - 1) + TW / 2, xm0 = tileX(NA) - TW / 2, xm1 = tileX(T - 1) + TW / 2;
    hl.attn = vol(xa1 - xa0 + 0.2, H, D + 0.3, (xa0 + xa1) / 2, cy, P.attnHL);
    hl.mlp = vol(xm1 - xm0 + 0.2, H, D + 0.3, (xm0 + xm1) / 2, cy, P.mlpHL);
    hl.tower = vol(W + 0.5, H, D + 0.5, 0, cy, P.up);
    hl.in = vol(W + 1.1, 0.4, D + 0.9, 0, 0.3, P.up);
    hl.out = vol(W + 1.1, 0.4, D + 0.9, 0, topY() + 0.45, P.back);
    sel = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(TW + 0.1, 0.22, D + 0.1)), new THREE.LineBasicMaterial({ color: P.back }));
    sel.visible = false; modelGroup.add(sel);
    if (!tour.on) moveTo(towerView());
  }
  function towerView() { return { az: 0.95, el: 0.3, dist: Math.max(13, (topY() + 1) * 1.65 + 7), target: new THREE.Vector3(0, (BASE + topY()) / 2, 0) }; }

  // adapter levels from the latest measurement, or from the replay snapshot
  let replay = null;
  function snapshot() { const h = (data && data.hist) || []; return h.length ? h[replay == null ? h.length - 1 : replay] : null; }
  function setLevels() {
    const s = snapshot(); level.fill(0);
    if (!s || !N) return;
    let mx = 1e-12;
    const last = data.hist[data.hist.length - 1];      // normalise to the end of the run so replay shows growth
    for (const k of KEYS) for (const v of (last.m[k] || [])) mx = Math.max(mx, v);
    for (let j = 0; j < T; j++) { const arr = s.m[KEYS[j]] || []; for (let i = 0; i < N; i++) level[i * T + j] = Math.min(1, (arr[i] || 0) / mx); }
  }
  function drawAdapters(dt, emph) {
    const idle = new THREE.Color(P.idle), lo = new THREE.Color(P.lo), hi = new THREE.Color(P.hi), back = new THREE.Color(P.back);
    const maxH = Math.min(3.4, GAP / 0.04 * 0.8);
    for (let k = 0; k < N * T; k++) {
      const i = Math.floor(k / T), j = k % T, lv = Math.pow(level[k], 0.7);   // perceptual boost so moderate change is visible
      flash[k] = Math.max(0, flash[k] - dt * 2.0);
      const h = 1 + lv * maxH + flash[k] * 0.9 + (emph ? 0.6 * (0.5 + 0.5 * Math.sin(performance.now() / 260)) : 0);
      tmp.position.set(tileX(j), layerY(i) + 0.022 + 0.02 * h, D / 2 - D * 0.17); tmp.scale.set(1, h, 1); tmp.updateMatrix();
      adapters.setMatrixAt(k, tmp.matrix);
      if (lv <= 0.001) col.copy(idle); else col.copy(idle).lerp(lo, Math.min(1, lv * 2.2)).lerp(hi, Math.max(0, (lv - 0.35) / 0.65));
      if (flash[k] > 0) col.lerp(back, Math.min(0.7, flash[k] * 0.6));
      adapters.setColorAt(k, col);
    }
    adapters.instanceMatrix.needsUpdate = true; adapters.instanceColor.needsUpdate = true;
  }

  // ---------------------------------------------------------------- scene 2: loss landscape
  const landGroup = new THREE.Group(); scene.add(landGroup); landGroup.visible = false;
  const R0 = 4.6, HMAX = 4.2;
  function surf(x, z) { const r = Math.hypot(x, z);
    return HMAX * Math.pow(Math.min(r / R0, 1.15), 1.6) + 0.35 * Math.sin(x * 1.3 + 0.4) * Math.cos(z * 1.1) * Math.min(1, r / 2) + 0.18 * Math.sin(r * 3.1) * Math.min(1, r / 1.5); }
  const tGeo = new THREE.PlaneGeometry(12, 12, 140, 140); tGeo.rotateX(-Math.PI / 2);
  const tpos = tGeo.attributes.position, tcol = new Float32Array(tpos.count * 3);
  for (let i = 0; i < tpos.count; i++) tpos.setY(i, surf(tpos.getX(i), tpos.getZ(i)));
  tGeo.setAttribute('color', new THREE.BufferAttribute(tcol, 3)); tGeo.computeVertexNormals();
  const terrain = new THREE.Mesh(tGeo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.92, metalness: 0, side: THREE.DoubleSide, envMapIntensity: 0.12 }));
  terrain.receiveShadow = true; landGroup.add(terrain);
  const wire = new THREE.Mesh(tGeo, new THREE.MeshBasicMaterial({ color: P.edge, wireframe: true, transparent: true, opacity: 0.07 })); landGroup.add(wire);
  function colorTerrain() { const lo = new THREE.Color(P.terrainLo), hi = new THREE.Color(P.terrainHi);
    for (let i = 0; i < tpos.count; i++) { const t = Math.min(1, Math.max(0, tpos.getY(i) / (HMAX * 1.1))); col.copy(lo).lerp(hi, Math.pow(t, 0.55));
      tcol[i * 3] = col.r; tcol[i * 3 + 1] = col.g; tcol[i * 3 + 2] = col.b; } tGeo.attributes.color.needsUpdate = true; }
  colorTerrain();
  const ball = new THREE.Mesh(new THREE.SphereGeometry(0.22, 40, 20), new THREE.MeshPhysicalMaterial({ color: P.ball, roughness: 0.25, clearcoat: 0.6, metalness: 0.0, envMapIntensity: 0.35 }));
  ball.castShadow = true; landGroup.add(ball);
  let trail = null; const valDots = new THREE.Group(); landGroup.add(valDots);
  let lossRange = [0, 1];
  const lossT = (l) => Math.min(1.05, Math.max(0, (l - lossRange[0]) / Math.max(1e-6, lossRange[1] - lossRange[0])));
  function landPoint(t, l) { const a = t * Math.PI * 3.2 + 0.6, r = 0.35 + (R0 - 0.35) * Math.pow(lossT(l), 1 / 1.6);
    const x = r * Math.cos(a), z = r * Math.sin(a); return new THREE.Vector3(x, surf(x, z) + 0.1, z); }
  function totalSteps() { const L = data.loss || []; return Math.max(data.total || 0, L.length ? L[L.length - 1][0] : 1, 1); }
  function buildTrail() {
    if (trail) { landGroup.remove(trail); trail.geometry.dispose(); trail = null; }
    valDots.clear();
    const L = (data && data.loss) || []; if (L.length < 2) return;
    const ls = L.map((p) => p[1]); lossRange = [Math.min(...ls) * 0.9, Math.max(...ls)];
    const pts = L.map(([s, l]) => landPoint(s / totalSteps(), l));
    trail = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), Math.min(700, pts.length * 4), 0.06, 8, false),
      new THREE.MeshStandardMaterial({ color: P.terrainLo, emissive: P.up, emissiveIntensity: 0.25, roughness: 0.4, envMapIntensity: 0.2 }));
    trail.castShadow = true; landGroup.add(trail);
    for (const [s, l] of (data.val || [])) { const d = new THREE.Mesh(new THREE.OctahedronGeometry(0.14), new THREE.MeshStandardMaterial({ color: P.back, roughness: 0.35 }));
      d.material.envMapIntensity = 0.25; d.position.copy(landPoint(s / totalSteps(), l)); d.position.y += 0.28; d.castShadow = true; valDots.add(d); }
    trail.userData.start = pts[0].clone();
  }
  function lossAt(step) { const L = data.loss || []; let best = L[0]; for (const p of L) { if (p[0] <= step) best = p; } return best; }

  // ---------------------------------------------------------------- overlay
  const ov = { title: $('#t-title'), sub: $('#t-sub'), facts: $('#t-facts'), caption: $('#t-caption'), legend: $('#t-legend'),
               note: $('#t-note'), info: $('#info'), ex: $('#example'), exQ: $('#ex-q'), exA: $('#ex-a'), rep: $('#replay'), repL: $('#replay-label') };
  const labels = { inp: $('#l-in'), out: $('#l-out'), top: $('#l-top'), bot: $('#l-bot'), attn: $('#l-attn'), mlp: $('#l-mlp'), start: $('#l-start'), now: $('#l-now') };
  let view = 'model';
  const fmtN = (n) => !n ? '?' : n >= 1e9 ? (n / 1e9).toFixed(2) + 'B' : n >= 1e6 ? (n / 1e6).toFixed(1) + 'M' : n >= 1e3 ? (n / 1e3).toFixed(0) + 'K' : String(n);
  const conf = (l) => Math.round(Math.exp(-l) * 100);
  function hot() {
    const s = snapshot(); if (!s) return null;
    const per = []; let sa = 0, sm = 0;
    for (let i = 0; i < N; i++) { let t = 0; KEYS.forEach((k, j) => { const v = (s.m[k] || [])[i] || 0; t += v; if (j < NA) sa += v; else sm += v; }); per.push([t, i + 1]); }
    const idx = per.sort((a, b) => b[0] - a[0]).slice(0, Math.min(4, N)).map((x) => x[1]).sort((a, b) => a - b);
    return { idx, part: sa > sm * 1.15 ? 'mostly in attention (how words relate)' : sm > sa * 1.15 ? 'mostly in the MLP blocks (often linked to stored knowledge)' : 'in attention and MLP alike' };
  }
  const STATE = { training: 'Training', done: 'Finished', stopped: 'Stopped', interrupted: 'Interrupted', error: 'Failed', loading: 'Preparing', starting: 'Starting', evaluating: 'Evaluating' };
  let exIdx = 0, liveWatch = null;
  const SRC = { cms: 'Real public plan (CMS)', import: 'Your past configuration', review: 'Analyst correction',
                sample: 'Made-up sample plan', own: 'Your data', file: 'Your file' };
  const srcName = (s) => !s ? 'Training data' : SRC[s] || SRC[String(s).split(':')[0]] || String(s).replace(/_/g, ' ');
  function watchNow() {
    const W = (data && data.watch) || []; if (!W.length) return null;
    const s = replay != null ? snapshot() : null; if (!s) return W[W.length - 1];
    let best = W[0]; for (const w of W) { if (w.step <= s.step) best = w; } return best;
  }
  function esc(t) { return String(t).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]); }
  function showExample() {
    if (view !== 'model') { ov.ex.style.display = 'none'; return; }
    const w = watchNow(); liveWatch = w;
    if (w) {
      const W = data.watch, earlier = w.name ? W.find((x) => x.name === w.name && x.step < w.step) : null;
      const chips = (w.tokens || []).map(([t, p]) => {
        const cls = p >= 0.7 ? 'ok' : p >= 0.3 ? 'mid' : 'bad';
        const shown = /^<\|.*\|>$|^<\/?s>$|^<eos>$/.test(t.trim()) ? '[end]' : t.replace(/\uFFFD/g, '·');
        return `<span class="tk ${cls}" title="Model was ${Math.round(p * 100)}% sure of this">${esc(shown).replace(/\n/g, '↵')}</span>`; }).join('');
      const more = w.answer_tokens > (w.tokens || []).length ? `<span class="more">… ${w.answer_tokens - w.tokens.length} more</span>` : '';
      const miss = (w.worst || []).filter((m) => !/\uFFFD/.test(m.expected + m.guessed)).map((m) => `expected <b>${esc(m.expected)}</b>, guessed <b>${esc(m.guessed)}</b>`).join('; ');
      ov.ex.innerHTML = `<div class="h">${replay != null ? 'At step ' + w.step : 'Learning from now'} · step ${w.step} <span class="src">${esc(srcName(w.source))}</span></div>`
        + (w.name ? `<div class="nm">${esc(w.name)}</div>` : '')
        + `<div class="lbl">Reads ${(w.read_tokens || 0).toLocaleString()} tokens</div><div class="rd">${esc(w.reads || '')}${w.reads && w.reads.length >= 300 ? ' …' : ''}</div>`
        + `<div class="lbl">Must write, word piece by word piece</div><div class="tks">${chips}${more}</div>`
        + (miss ? `<div class="miss">Biggest misses: ${miss}</div>` : '')
        + `<div class="cf"><b>${Math.round((w.confidence || 0) * 100)}%</b> sure of the right pieces on average`
        + (earlier ? ` (same document at step ${earlier.step}: ${Math.round(earlier.confidence * 100)}%)` : '') + `. Red pieces push the adapters hardest.</div>`
        + `<div class="key"><span class="tk ok">sure</span><span class="tk mid">unsure</span><span class="tk bad">wrong</span></div>`;
      ov.ex.style.display = 'block'; placeExample(); return;
    }
    const S = (data && data.samples) || [];
    if (!S.length) { ov.ex.style.display = 'none'; return; }
    const e = S[exIdx % S.length]; ov.ex.style.display = 'block';
    ov.ex.innerHTML = '<div class="h">A real example from your training data</div><span id="ex-q"></span><span id="ex-a"></span>';
    ov.ex.querySelector('#ex-q').textContent = e.q; ov.ex.querySelector('#ex-a').textContent = e.a;
    placeExample();
  }
  function placeExample() { const c = document.querySelector('.card').getBoundingClientRect(); ov.ex.style.top = (c.bottom + 10) + 'px'; }
  addEventListener('resize', placeExample);
  function covered(el) {
    const r = el.getBoundingClientRect();
    for (const p of document.querySelectorAll('.panel')) { if (p.offsetParent === null || getComputedStyle(p).display === 'none') continue;
      const q = p.getBoundingClientRect(); if (r.left < q.right && r.right > q.left && r.top < q.bottom && r.bottom > q.top) return true; }
    return false;
  }
  function onData() {
    if (!data || !data.run) { ov.title.textContent = 'No run selected'; ov.sub.textContent = 'Start a run, or pick one in “Watching run”.';
      ov.facts.innerHTML = ''; ov.rep.parentElement.style.display = 'none'; if (!N) buildModel(24, [], []); caption(); return; }
    const n = data.layers || 24;
    const keySig = (data.attn_keys || []).join() + '|' + (data.mlp_keys || []).join();
    if (n !== N || keySig !== buildModel.sig) { buildModel.sig = keySig; buildModel(n, data.attn_keys || [], data.mlp_keys || []); }
    const H = data.hist || [];
    ov.rep.max = Math.max(0, H.length - 1); if (replay == null) ov.rep.value = ov.rep.max;
    ov.rep.parentElement.style.display = H.length > 1 ? 'block' : 'none';
    setLevels(); buildTrail(); facts(); caption(); showExample(); placeExample();
  }
  function facts() {
    ov.title.textContent = data.run;
    ov.sub.innerHTML = `<span class="pill ${data.state}">${STATE[data.state] || data.state}</span> ${data.model ? data.model + ', ' : ''}${N} layers × ${T} matrices`;
    const L = data.loss || [], s = snapshot();
    const cur = replay != null && s ? lossAt(s.step) : L[L.length - 1], first = L[0];
    const rows = [];
    if (replay != null && s) rows.push(['Replaying', `step ${s.step} of ${data.total || '?'}`]);
    else if (data.total) rows.push(['Step', `${data.step} of ${data.total}`]);
    if (cur) rows.push(['Training loss', `${cur[1].toFixed(3)}${first ? ` <small>(${((cur[1] - first[1]) / first[1] * 100).toFixed(0)}%)</small>` : ''}`]);
    if (cur) rows.push(['Confidence in the correct next word', `${conf(cur[1])}%${first ? ` <small>(was ${conf(first[1])}%)</small>` : ''}`]);
    if (data.trainable) rows.push(['Weights trained', `${fmtN(data.trainable)} of ${fmtN(data.total_params)}`]);
    const h = hot(); rows.push(['Changing most', h ? `layers ${h.idx.join(', ')}` : (data.state === 'training' ? 'measuring…' : 'no measurements')]);
    ov.facts.innerHTML = rows.map(([k, v]) => `<div><span>${k}</span><b>${v}</b></div>`).join('');
  }
  function caption() {
    if (tour.on) return;
    let t = '';
    if (!data || !data.run) t = 'Pick a run to see what happens inside the model while it learns. Click “Explain step by step” for a guided tour.';
    else if (view === 'land') { const L = data.loss || [];
      t = L.length ? `Loss measures how surprised the model is by the correct answer: lower is better. It went from ${L[0][1].toFixed(2)} to ${L[L.length - 1][1].toFixed(2)}, so the model now gives the correct next word about ${conf(L[L.length - 1][1])}% probability on average, up from ${conf(L[0][1])}%.` : 'The path appears after the first logged steps.'; }
    else { const h = hot();
      if (data.state === 'training') t = `Right now the model reads ${data.batch || '?'} examples per step, compares its predictions with the answers, and nudges its adapters, about ${data.spm ? Math.round(data.spm) : '?'} times a minute. ` + (h ? `Learning is concentrated in layers ${h.idx.join(', ')}, ${h.part}.` : 'Adapter measurements appear after the first logged steps.');
      else t = (STATE[data.state] || 'Run') + '. ' + (h ? `Learning ended up concentrated in layers ${h.idx.join(', ')}, ${h.part}. Drag the replay slider to watch it build up.` : 'This run has no adapter measurements (trained before they were recorded).'); }
    ov.caption.textContent = t;
  }
  function legend() {
    ov.legend.innerHTML = view === 'model'
      ? '<span><i class="sw glass"></i>Original weights (frozen)</span><span><i class="sw ad"></i>LoRA adapter: taller and deeper = changing more</span><span><i class="sw up"></i>Reading an example</span><span><i class="sw back"></i>Correction flowing back</span>'
      : '<span><i class="sw up"></i>Path so far (height = real training loss)</span><span><i class="sw back"></i>Validation checks</span><span><i class="sw ball"></i>Now</span>';
    ov.note.textContent = view === 'model'
      ? 'Real: layers, matrices, adapter changes and the examples. Illustrative: pulse timing. Click any adapter for details.'
      : 'Real: the height of the path (training loss). Illustrative: the terrain, which stands in for a surface with millions of dimensions.';
  }
  function setView(v) {
    view = v; modelGroup.visible = v === 'model'; landGroup.visible = v === 'land'; ov.info.style.display = 'none'; if (sel) sel.visible = false;
    document.querySelectorAll('.views button[data-v]').forEach((b) => b.classList.toggle('on', b.dataset.v === v));
    legend(); caption(); showExample();
    if (!tour.on) moveTo(v === 'land' ? { az: 0.95, el: 0.78, dist: 17, target: new THREE.Vector3(0, 1, 0) } : towerView());
  }
  document.querySelectorAll('.views button[data-v]').forEach((b) => b.addEventListener('click', () => { endTour(); setView(b.dataset.v); }));
  ov.rep.addEventListener('input', () => { const H = data.hist || []; replay = +ov.rep.value >= H.length - 1 ? null : +ov.rep.value;
    ov.repL.textContent = replay == null ? 'Live' : `Step ${H[replay].step}`; setLevels(); facts(); caption(); showExample(); });
  $('#replay-live').addEventListener('click', () => { replay = null; ov.rep.value = ov.rep.max; ov.repL.textContent = 'Live'; setLevels(); facts(); caption(); showExample(); });

  // ---------------------------------------------------------------- click an adapter for details
  const ray = new THREE.Raycaster(), mouse = new THREE.Vector2();
  function pick(e) {
    if (view !== 'model' || !adapters) return;
    const r = cvs.getBoundingClientRect(); mouse.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(mouse, camera);
    const hit = ray.intersectObjects([adapters, tiles], false)[0];
    if (!hit || hit.instanceId == null) { ov.info.style.display = 'none'; sel.visible = false; return; }
    const i = Math.floor(hit.instanceId / T), j = hit.instanceId % T, k = KEYS[j];
    sel.position.set(tileX(j), layerY(i) + 0.06, 0); sel.visible = true;
    const s = snapshot(), all = [];
    if (s) for (const kk of KEYS) for (const v of (s.m[kk] || [])) all.push(v);
    const v = s ? ((s.m[k] || [])[i] || 0) : 0, rank = all.filter((x) => x > v).length + 1, share = all.reduce((a, b) => a + b, 0);
    let trend = '';
    const H = data && data.hist || [];
    if (H.length >= 3) { const end = replay == null ? H.length - 1 : replay, a = (H[Math.max(0, end - 3)].m[k] || [])[i] || 0;
      trend = v > a * 1.08 ? 'still growing' : v < a * 0.95 ? 'shrinking' : 'levelling off'; }
    const group = j < NA ? 'Attention' : 'MLP';
    ov.info.innerHTML = `<button class="x" aria-label="Close">×</button><h4>Layer ${i + 1} · ${group} · ${NAMES[k] || k}</h4>
      <p>${ROLE[k] || ''}</p>
      ${s ? `<div><span>Adapter change</span><b>${v.toFixed(3)}</b></div><div><span>Rank</span><b>${rank} of ${all.length}</b></div>
      <div><span>Share of all learning</span><b>${share ? (v / share * 100).toFixed(1) : 0}%</b></div>${trend ? `<div><span>Trend</span><b>${trend}</b></div>` : ''}`
        : '<p>No measurements for this run.</p>'}
      <p class="small">The glass is the original weight matrix, frozen. The small block in front is its LoRA adapter (rank ${data && data.rank || '?'}): two thin matrices whose product is added to the original. Its size is ‖B·A‖, how much it changes the matrix.</p>`;
    ov.info.style.display = 'block'; ov.info.querySelector('.x').onclick = () => { ov.info.style.display = 'none'; sel.visible = false; };
  }

  // ---------------------------------------------------------------- guided tour
  const tour = { on: false, i: 0, focus: null };
  function steps() {
    const L = (data && data.loss) || [], first = L[0], last = L[L.length - 1], h = data ? hot() : null;
    const pct = data && data.trainable && data.total_params ? (data.trainable / data.total_params * 100).toFixed(2) : '?';
    const tv = towerView();
    return [
      { t: 'Reading an example', v: 'model', cam: { az: 0.7, el: 0.12, dist: 11, target: new THREE.Vector3(0, 0.6, 0) }, f: 'in',
        x: `Each training step the model reads a batch of your examples (${data && data.batch || 'several'} at a time). The text is split into tokens (word pieces) and turned into numbers that enter at the bottom. The panel on the left shows the real example in the current batch: what it reads, and the answer it must write, each word piece coloured by how sure the model was of it (green sure, amber unsure, red wrong). Watch the same document turn green as training goes on.` },
      { t: `Up through ${N} layers`, v: 'model', cam: tv, f: 'tower',
        x: `The numbers pass up through ${N} layers. Each layer refines every token using what the layers below worked out, so early layers handle wording and later layers handle meaning and the answer.` },
      { t: 'Attention and MLP', v: 'model', cam: { ...tv, az: 0.35 }, f: 'parts',
        x: `Every layer has two parts. Attention (blue, ${NA} matri${NA > 1 ? 'ces' : 'x'}: ${KEYS.slice(0, NA).map((k) => SHORT[k] || NAMES[k] || k).join(', ')}) lets each token look at the others, for example linking “it” back to “metformin”. The MLP (purple, ${T - NA}: ${KEYS.slice(NA).map((k) => SHORT[k] || NAMES[k] || k).join(', ')}) processes each token on its own and is often associated with stored knowledge.` },
      { t: 'Frozen weights, small adapters', v: 'model', cam: { ...tv, dist: tv.dist * 0.72, el: 0.42 }, f: 'adapters',
        x: `The original ${fmtN(data && data.total_params)} weights (glass) stay frozen. LoRA adds a small adapter to each matrix, two thin matrices of rank ${data && data.rank || 16}, so only ${fmtN(data && data.trainable)} weights (${pct}%) are trained. That is why fine-tuning fits on one GPU, and why the result is a small file.` },
      { t: 'Compare with the answer', v: 'model', cam: { ...tv, el: 0.55, target: new THREE.Vector3(0, topY(), 0), dist: tv.dist * 0.75 }, f: 'out',
        x: last ? `At the top the model predicts the answer one token at a time, and each prediction is compared with your correct answer. The mismatch is the loss: now ${last[1].toFixed(2)}, which means the model gives the correct next token about ${conf(last[1])}% probability on average (it started at ${conf(first[1])}%).`
          : 'At the top the model predicts the answer one token at a time, and each prediction is compared with your correct answer. The mismatch is called the loss.' },
      { t: 'The correction flows back', v: 'model', cam: tv, f: 'back',
        x: `The error flows back down (amber) and nudges every adapter a little, most where it helps: ${h ? `so far layers ${h.idx.join(', ')}, ${h.part}` : 'measurements appear after the first steps'}. One trip up and down is one training step${data && data.total ? `; this run has done ${data.step} of ${data.total}` : ''}.` },
      { t: 'Over many steps, the loss falls', v: 'land', cam: { az: 0.95, el: 0.78, dist: 17, target: new THREE.Vector3(0, 1, 0) }, f: null,
        x: last ? `Each step moves the model a little downhill. The path follows your real loss, from ${first[1].toFixed(2)} to ${last[1].toFixed(2)}. Amber markers are checks on held-out validation data: if they rise while the training loss keeps falling, the model is memorising rather than learning, and early stopping can end the run.`
          : 'Each step moves the model a little downhill. The path appears once training has logged some steps.' },
    ];
  }
  function showStep() {
    const S = steps(), s = S[tour.i];
    if (s.v !== view) setView(s.v);
    moveTo(s.cam); tour.focus = s.f;
    $('#tour-n').textContent = `${tour.i + 1} of ${S.length}`; $('#tour-t').textContent = s.t; $('#tour-x').textContent = s.x;
    $('#tour-prev').disabled = tour.i === 0; $('#tour-next').textContent = tour.i === S.length - 1 ? 'Finish' : 'Next';
    ov.ex.classList.toggle('focus', s.f === 'in');
  }
  function startTour() { tour.on = true; tour.i = 0; ov.info.style.display = 'none'; document.body.classList.add('touring'); showStep(); }
  function endTour() { if (!tour.on) return; tour.on = false; tour.focus = null; document.body.classList.remove('touring'); ov.ex.classList.remove('focus'); caption(); }
  $('#tour-btn').addEventListener('click', startTour);
  $('#tour-prev').addEventListener('click', () => { tour.i = Math.max(0, tour.i - 1); showStep(); });
  $('#tour-next').addEventListener('click', () => { const n = steps().length; if (tour.i >= n - 1) { endTour(); setView('model'); } else { tour.i++; showStep(); } });
  $('#tour-close').addEventListener('click', () => { endTour(); });
  addEventListener('keydown', (e) => { if (!tour.on) return; if (e.key === 'ArrowRight') $('#tour-next').click(); if (e.key === 'ArrowLeft') $('#tour-prev').click(); if (e.key === 'Escape') endTour(); });

  function setHL(name, on, t) { const m = hl[name]; if (!m) return; const o = on ? 0.07 + 0.05 * Math.sin(t * 3) : 0;
    m.material.opacity += (o - m.material.opacity) * 0.15; m.userData.edge.material.opacity += ((on ? 0.8 : 0) - m.userData.edge.material.opacity) * 0.15; }

  let placed = [];
  function project(v3, el, show) {
    if (!el) return; if (!show) { el.style.display = 'none'; return; }
    const p = v3.clone().project(camera); if (p.z > 1) { el.style.display = 'none'; return; }
    el.style.display = 'block'; el.style.left = ((p.x + 1) / 2 * wrap.clientWidth) + 'px'; el.style.top = ((1 - p.y) / 2 * wrap.clientHeight) + 'px';
    const r = el.getBoundingClientRect();
    const clash = placed.some((q) => r.left < q.right && r.right > q.left && r.top < q.bottom && r.bottom > q.top);
    const hide = clash || covered(el); el.style.visibility = hide ? 'hidden' : 'visible'; if (!hide) placed.push(r);
  }

  // ---------------------------------------------------------------- loop
  function resize() { const w = wrap.clientWidth, h = wrap.clientHeight; renderer.setSize(w, h, false); camera.aspect = w / h;
    camera.setViewOffset(w, h, 0, h * 0.07, w, h); camera.updateProjectionMatrix(); }
  addEventListener('resize', resize);
  let clock = performance.now(), phase = 0, tick = 0, cycles = 0;
  function applyTheme(force) {
    const d = isDark(), np = d ? PAL.dark : PAL.light; if (np === P && !force) return; P = np;
    document.body.classList.toggle('dark', d); scene.background = new THREE.Color(P.bg); scene.environment = makeEnv(); colorTerrain();
    if (N) { const n = N, a = KEYS.slice(0, NA), m = KEYS.slice(NA); buildModel(n, a, m); setLevels(); }
    ball.material.color.set(P.ball); wire.material.color.set(P.edge); if (data) buildTrail();
  }
  function frame(now) {
    const dt = Math.min(0.1, (now - clock) / 1000); clock = now; const t = now / 1000;
    if ((tick += dt) > 1) { tick = 0; applyTheme(false); readData(); }
    const training = data && data.state === 'training' && replay == null;
    if (!goal && !tour.on && !reduced && now - orbit.lastUser > 7000) orbit.az += dt * (training ? 0.1 : 0.04);
    placeCamera(dt);
    if (view === 'model' && N) {
      const H = topY(), animate = (training || (tour.on && ['in', 'tower', 'out', 'back'].includes(tour.focus))) && !reduced;
      const cycle = Math.max(1.6, Math.min(4.5, data && data.spm ? 60 / data.spm : 2.6));
      if (animate) {
        const before = phase; phase = (phase + dt / cycle) % 1; if (phase < before) { cycles++; if (cycles % 3 === 0 && !liveWatch) { exIdx++; showExample(); } }
        if (phase < 0.5) { const k = phase / 0.5; pulseUp.position.y = 0.3 + k * (H + 0.2); pulseUp.material.opacity = 0.5 * Math.sin(Math.PI * k);
          pulseDown.material.opacity = 0; particles.material.opacity = 0.85 * Math.sin(Math.PI * k);
          const pa = particles.geometry.attributes.position; for (let i = 0; i < pa.count; i++) pa.setY(i, pulseUp.position.y - Math.random() * 0.9); pa.needsUpdate = true;
        } else { const k = (phase - 0.5) / 0.5, y = H + 0.2 - k * (H - 0.1); pulseDown.position.y = y; pulseDown.material.opacity = 0.45 * Math.sin(Math.PI * k);
          pulseUp.material.opacity = 0; particles.material.opacity = 0;
          const li = Math.round((y - BASE) / GAP); if (li >= 0 && li < N) for (let j = 0; j < T; j++) { const q = li * T + j; flash[q] = Math.max(flash[q], (liveWatch ? 0.1 + 0.4 * (1 - (liveWatch.confidence || 0)) : 0.25) + level[q]); } }
      } else { pulseUp.material.opacity = 0; pulseDown.material.opacity = 0; particles.material.opacity = 0; }
      const f = tour.on ? tour.focus : null;
      setHL('in', f === 'in', t); setHL('out', f === 'out', t); setHL('tower', f === 'tower', t);
      setHL('attn', f === 'parts' && Math.sin(t * 0.9) > -0.2, t); setHL('mlp', f === 'parts' && Math.sin(t * 0.9) < 0.2, t);
      drawAdapters(dt, f === 'adapters');
      const showParts = tour.on && f === 'parts';
      placed = [];
      // anchor labels to the tower's visible left edge and front, so they stay put as the camera turns
      const ca = Math.cos(orbit.az), sa = Math.sin(orbit.az), R = Math.hypot(W, D) / 2 + 0.7;
      const left = (y) => new THREE.Vector3(-ca * R, y, sa * R), front = (y, d) => new THREE.Vector3(sa * d, y, ca * d);
      labels.out.textContent = liveWatch ? `Writes the answer: ${Math.round((liveWatch.confidence || 0) * 100)}% sure of the right pieces` : 'Prediction, compared with the answer';
      labels.inp.textContent = liveWatch ? `Reads ${liveWatch.name ? liveWatch.name.slice(0, 48) : srcName(liveWatch.source)} (${(liveWatch.read_tokens || 0).toLocaleString()} tokens)` : 'Example goes in';
      project(new THREE.Vector3(0, H + 0.95, 0), labels.out, true);
      project(front(-0.2, D / 2 + 1.2), labels.inp, true);
      project(left(BASE), labels.bot, true);
      project(left(H), labels.top, true); labels.top.textContent = `Layer ${N}`;
      project(new THREE.Vector3(hl.attn ? hl.attn.position.x : -1.5, H + 0.42, D / 2 + 0.2), labels.attn, showParts);
      project(new THREE.Vector3(hl.mlp ? hl.mlp.position.x : 1.5, H + 0.42, D / 2 + 0.2), labels.mlp, showParts);
      project(null, labels.start, false); project(null, labels.now, false);
    } else {
      placed = []; ['inp', 'out', 'top', 'bot', 'attn', 'mlp'].forEach((k) => project(null, labels[k], false));
      const L = (data && data.loss) || [];
      if (L.length >= 2) { const s = snapshot(), cur = replay != null && s ? lossAt(s.step) : L[L.length - 1];
        const target = landPoint(cur[0] / totalSteps(), cur[1]); target.y += 0.2; ball.position.lerp(target, Math.min(1, dt * 3));
        project((trail && trail.userData.start ? trail.userData.start.clone() : landPoint(0, L[0][1])).add(new THREE.Vector3(0, 0.45, 0)), labels.start, true);
        labels.start.textContent = `Start: loss ${L[0][1].toFixed(2)} (${conf(L[0][1])}% confident)`;
        project(ball.position.clone().add(new THREE.Vector3(0, 0.55, 0)), labels.now, true);
        labels.now.textContent = `${replay != null ? 'Step ' + cur[0] : data.state === 'training' ? 'Now' : 'End'}: loss ${cur[1].toFixed(2)} (${conf(cur[1])}%)`;
      } else { ball.position.set(R0 * 0.8, surf(R0 * 0.8, 0) + 0.3, 0); project(null, labels.start, false); project(null, labels.now, false); }
    }
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  }
  applyTheme(true); resize(); buildModel(24, [], []); setView('model'); readData(); onData();
  requestAnimationFrame(frame); setInterval(readData, 700);
})();
"""

PAGE = """<!doctype html><html><head><meta charset="utf-8"><style>
:root{--ink:#1B2A3A;--soft:#5A6B7B;--card:rgba(255,255,255,.9);--rule:#DDE3E7;--teal:#0F7C78;--amber:#B87412}
body.dark{--ink:#E6EDF3;--soft:#9AAAB8;--card:rgba(22,31,40,.9);--rule:#2A3642;--teal:#3FD1C5;--amber:#F0B35A}
html,body{margin:0;height:100%;overflow:hidden;font-family:"Public Sans","Segoe UI",system-ui,sans-serif;color:var(--ink);background:#F3F6F8}
body.dark{background:#10171D}
#stage{position:absolute;inset:0} #stage canvas{display:block;width:100%;height:100%;cursor:grab}
.panel{position:absolute;background:var(--card);border:1px solid var(--rule);border-radius:6px;backdrop-filter:blur(5px)}
.card{left:14px;top:14px;width:min(340px,calc(100% - 28px));padding:12px 14px}
#t-title{font-weight:800;font-size:16px;word-break:break-all} #t-sub{font-size:13px;color:var(--soft);margin:3px 0 8px}
.pill{display:inline-block;font-size:11.5px;font-weight:700;padding:0 8px;border-radius:999px;border:1px solid currentColor;margin-right:4px}
.pill.training,.pill.evaluating{color:var(--teal)}.pill.done{color:#2E7D4F}.pill.error{color:#B4233C}.pill.stopped,.pill.interrupted{color:var(--amber)}
body.dark .pill.done{color:#5CC98A}
#t-facts div{display:flex;justify-content:space-between;gap:12px;font-size:13px;padding:4px 0;border-top:1px solid var(--rule)}
#t-facts span{color:var(--soft)} #t-facts b{text-align:right;font-variant-numeric:tabular-nums} #t-facts small{font-weight:400;opacity:.75}
.rep{margin-top:8px;font-size:12.5px;color:var(--soft)} .rep input{width:100%;accent-color:var(--teal)}
.rep .row{display:flex;justify-content:space-between;align-items:center}
.rep button{font:inherit;font-size:12px;border:1px solid var(--rule);background:transparent;color:var(--ink);border-radius:4px;padding:1px 8px;cursor:pointer}
.views{right:14px;top:14px;display:flex;padding:3px;gap:2px}
.views button{font:inherit;font-size:13px;font-weight:600;border:0;background:transparent;color:var(--ink);padding:6px 11px;border-radius:4px;cursor:pointer}
.views button.on{background:var(--teal);color:#fff} body.dark .views button.on{color:#0B2422}
.views button#tour-btn{border-left:1px solid var(--rule);border-radius:0 4px 4px 0;color:var(--teal)}
.views button:focus-visible,.tour button:focus-visible{outline:2px solid var(--teal);outline-offset:2px}
.hint{position:absolute;right:16px;top:58px;font-size:12px;color:var(--soft)}
#info{right:14px;top:84px;width:min(300px,calc(100% - 28px));padding:12px 14px;display:none;font-size:13px}
#info h4{margin:0 22px 6px 0;font-size:14px} #info p{margin:4px 0 8px;line-height:1.45} #info .small{font-size:12px;color:var(--soft)}
#info div{display:flex;justify-content:space-between;padding:3px 0;border-top:1px solid var(--rule)} #info span{color:var(--soft)}
#info .x{position:absolute;right:8px;top:6px;border:0;background:transparent;color:var(--soft);font-size:18px;cursor:pointer}
#example{left:14px;width:min(360px,calc(100% - 28px));padding:10px 14px;font-size:13px;line-height:1.45;display:none;transition:box-shadow .3s;max-height:46%;overflow:auto}
#example.focus{box-shadow:0 0 0 2px var(--teal)}
#example .h{font-size:11.5px;font-weight:700;color:var(--soft);margin-bottom:3px}
#ex-q{color:var(--soft)} #ex-a{color:var(--teal);font-weight:600;display:block;margin-top:3px}
#example .src{float:right;font-weight:700;color:var(--teal)} #example .nm{font-weight:700;margin-bottom:3px;word-break:break-word}
#example .rd{color:var(--soft);font-size:12px;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden;margin-bottom:5px}
#example .lbl{font-size:11px;font-weight:700;color:var(--soft)} #example .cnt{white-space:nowrap;font-weight:600}
#example .tks{line-height:1.9;font-family:ui-monospace,Consolas,monospace;font-size:11.5px;max-height:8.2em;overflow:hidden}
.tk{display:inline-block;padding:0 2px;border-radius:3px;margin:0 1px 2px 0;white-space:pre;line-height:1.5} .tk.ok{background:rgba(15,124,120,.16)}
.tk.mid{background:rgba(184,116,18,.22)} .tk.bad{background:rgba(180,35,60,.25)} .more{color:var(--soft);font-size:11px}
#example .miss{font-size:12px;margin-top:4px} #example .cf{font-size:12px;margin-top:4px}
#example .key{margin-top:5px;font-size:11px;display:flex;gap:6px}
.foot{left:14px;right:14px;bottom:12px;padding:8px 12px;font-size:12.5px}
#t-caption{font-size:13.5px;line-height:1.45;margin-bottom:5px}
#t-legend{display:flex;flex-wrap:wrap;gap:4px 16px;margin-bottom:3px}
.sw{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.sw.glass{background:#B8C7D3}.sw.ad{background:linear-gradient(90deg,#E2E8EC,#6CC5BE,#07514E)}.sw.up{background:#19B3AA}.sw.back{background:#D08A1E}.sw.ball{background:var(--ink);border-radius:50%}
body.dark .sw.ad{background:linear-gradient(90deg,#2A3743,#1C7F79,#7DF7EA)}
#t-note{color:var(--soft)}
.tour{left:14px;right:14px;bottom:12px;padding:12px 14px;display:none}
body.touring .tour{display:block} body.touring .foot{display:none}
.tour .top{display:flex;justify-content:space-between;align-items:baseline;gap:10px}
#tour-t{font-weight:800;font-size:15px} #tour-n{font-size:12px;color:var(--soft)}
#tour-x{font-size:14px;line-height:1.5;margin:6px 0 10px;max-width:90ch}
.tour .btns{display:flex;gap:8px;justify-content:flex-end}
.tour button{font:inherit;font-size:13px;font-weight:600;border:1px solid var(--rule);background:transparent;color:var(--ink);padding:6px 14px;border-radius:4px;cursor:pointer}
.tour button#tour-next{background:var(--teal);border-color:var(--teal);color:#fff} body.dark .tour button#tour-next{color:#0B2422}
.tour button:disabled{opacity:.4;cursor:default}
.lab{position:absolute;transform:translate(-50%,-50%);font-size:12px;font-weight:600;white-space:nowrap;pointer-events:none;padding:1px 6px;border-radius:3px;background:var(--card)}
#l-attn{color:#2F6FB3} #l-mlp{color:#8E5BC2} body.dark #l-attn{color:#6FA8F0} body.dark #l-mlp{color:#B892EA}
@media (max-width:700px){.hint,#example{display:none!important}.card{top:58px}#info{top:auto;bottom:110px}}
</style></head><body>
<div id="stage"></div>
<div class="panel card"><div id="t-title">Loading…</div><div id="t-sub"></div><div id="t-facts"></div>
  <div class="rep" style="display:none"><div class="row"><span>Replay the run: <b id="replay-label">Live</b></span><button id="replay-live">Live</button></div>
  <input id="replay" type="range" min="0" max="0" value="0" aria-label="Replay the run"></div></div>
<div class="panel views"><button data-v="model" class="on">Inside the model</button><button data-v="land">Loss landscape</button><button id="tour-btn">Explain step by step</button></div>
<div class="hint">Drag to rotate, scroll to zoom, click an adapter</div>
<div class="panel" id="info"></div>
<div class="panel" id="example"><div class="h">A real example from your training data</div><span id="ex-q"></span><span id="ex-a"></span></div>
<div class="lab" id="l-in">Example goes in</div><div class="lab" id="l-out">Prediction, compared with the answer</div>
<div class="lab" id="l-bot">Layer 1</div><div class="lab" id="l-top">Layer</div><div class="lab" id="l-attn">Attention</div><div class="lab" id="l-mlp">MLP</div>
<div class="lab" id="l-start"></div><div class="lab" id="l-now"></div>
<div class="panel foot"><div id="t-caption"></div><div id="t-legend"></div><div id="t-note"></div></div>
<div class="panel tour" role="dialog" aria-label="Guided tour"><div class="top"><span id="tour-t"></span><span id="tour-n"></span></div><div id="tour-x"></div>
  <div class="btns"><button id="tour-close">Close</button><button id="tour-prev">Back</button><button id="tour-next">Next</button></div></div>
<script>__THREE__</script>
<script>__SCENE__</script>
</body></html>"""


def iframe_html(height: int = 700) -> str:
    three = (ROOT / "static" / "three.min.js").read_text(encoding="utf-8")
    page = PAGE.replace("__THREE__", three.replace("</script", "<\\/script")).replace("__SCENE__", SCENE_JS)
    return (f'<iframe title="3D view of training" srcdoc="{html.escape(page, quote=True)}" '
            f'style="width:100%;height:{height}px;border:1px solid var(--rule, #DDE3E7);border-radius:6px;display:block" '
            f'loading="lazy"></iframe>')
