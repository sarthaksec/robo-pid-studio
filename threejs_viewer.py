"""Interactive 60 FPS Three.js WebGL arm viewer with in-3D keyframe authoring."""
from __future__ import annotations

import base64
from functools import lru_cache
import json
import pathlib
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import streamlit as st

ASSETS_DIR = pathlib.Path(__file__).resolve().parent / "assets"


@lru_cache(maxsize=1)
def _load_vendor_assets() -> Tuple[str, str, str, str, str]:
    """Load local Three.js vendor scripts and base64-encoded GLB models."""
    three_js = (ASSETS_DIR / "vendor" / "three.min.js").read_text(encoding="utf-8")
    orbit_js = (ASSETS_DIR / "vendor" / "OrbitControls.js").read_text(encoding="utf-8")
    gltf_js = (ASSETS_DIR / "vendor" / "GLTFLoader.js").read_text(encoding="utf-8")
    expressive_b64 = base64.b64encode((ASSETS_DIR / "RobotExpressive.glb").read_bytes()).decode("ascii")
    reachy_b64 = base64.b64encode((ASSETS_DIR / "Reachy2Arm.glb").read_bytes()).decode("ascii")
    return three_js, orbit_js, gltf_js, expressive_b64, reachy_b64


_COMPONENT_HTML = """
<div class="studio-shell">
  <div class="toolbar">
    <div class="group">
      <span class="label">Playback</span>
      <button id="btnPlayPause" class="active" type="button">Pause</button>
      <button id="btnReplay" type="button">Replay</button>
      <button id="btnLoop" type="button">Loop: Off</button>
      <select id="speedSel" title="Playback speed">
        <option value="0.5">0.5x</option>
        <option value="1" selected>1.0x</option>
        <option value="2">2.0x</option>
      </select>
    </div>
    <div class="group">
      <span class="label">Camera</span>
      <button class="cam-btn active" data-cam="iso" type="button">Iso</button>
      <button class="cam-btn" data-cam="front" type="button">Front</button>
      <button class="cam-btn" data-cam="side" type="button">Side</button>
      <button class="cam-btn" data-cam="top" type="button">Top</button>
      <button class="cam-btn" data-cam="follow" type="button">Follow</button>
      <button class="cam-btn" data-cam="free" type="button">Free</button>
    </div>
  </div>

  <div class="toolbar kf-bar">
    <div class="group">
      <span class="label">3D Keyframes</span>
      <button id="btnPlaceMode" class="place-on" type="button">Place in 3D: On</button>
      <button id="btnAutoRun" class="active" type="button">Auto-Run: On</button>
      <span class="z-wrap">
        <span class="sub-label">Plane Z</span>
        <input id="placeZSlider" type="range" min="0" max="1.4" step="0.02" value="0.45" />
        <span id="placeZVal" class="mono">0.45 m</span>
      </span>
    </div>
    <div class="group">
      <button id="btnCaptureHand" type="button">Capture Hand</button>
      <button id="btnUndoKf" type="button">Undo</button>
      <button id="btnClearKf" type="button">Clear</button>
      <button id="btnApplyKf" class="primary" type="button">Run Path (0)</button>
    </div>
  </div>

  <div id="viewport">
    <div id="hud">Loading 3D scene...</div>
    <div id="kfHint" class="kf-hint" style="display:none;">Click workspace plane to drop keyframe; drag to orbit</div>
  </div>

  <div class="timeline">
    <span class="label">Timeline</span>
    <input id="scrubber" type="range" min="0" max="1" step="0.001" value="0" />
    <span id="timeReadout" class="mono readout">0.00 s</span>
  </div>
</div>
"""

_COMPONENT_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
.studio-shell {
  width: 100%;
  background: #0b0f17;
  color: #e2e8f0;
  border: 1px solid #263144;
  border-radius: 10px;
  overflow: hidden;
}
.toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 8px 12px;
  background: #131924;
  border-bottom: 1px solid #232d3f;
}
.kf-bar {
  background: #101621;
}
.group {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}
.label {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #94a3b8;
  font-weight: 700;
  margin-right: 4px;
}
.sub-label {
  font-size: 12px;
  color: #94a3b8;
}
.z-wrap {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  background: #1a2232;
  border: 1px solid #2b374d;
  border-radius: 6px;
  padding: 3px 8px;
}
.z-wrap input[type="range"] {
  width: 96px;
  accent-color: #22d3ee;
  cursor: pointer;
}
button {
  background: #1e2738;
  color: #e2e8f0;
  border: 1px solid #334155;
  border-radius: 6px;
  padding: 5px 10px;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  transition: background 0.14s, border-color 0.14s;
}
button:hover { background: #2a364d; border-color: #60a5fa; }
button.active { background: #2563eb; border-color: #60a5fa; color: #ffffff; font-weight: 600; }
button.place-on { background: #0891b2; border-color: #22d3ee; color: #ffffff; font-weight: 600; }
button.primary { background: #059669; border-color: #34d399; color: #ffffff; font-weight: 600; }
button.primary:hover { background: #10b981; }
button:disabled { opacity: 0.45; cursor: not-allowed; }
select {
  background: #1e2738;
  color: #e2e8f0;
  border: 1px solid #334155;
  border-radius: 6px;
  padding: 4px 8px;
  font-size: 12px;
}
#viewport {
  position: relative;
  width: 100%;
  height: 500px;
  background: radial-gradient(circle at 50% 35%, #131b2b 0%, #090d14 100%);
}
#hud {
  position: absolute;
  top: 10px;
  left: 12px;
  background: rgba(11, 15, 23, 0.82);
  border: 1px solid #263144;
  border-radius: 7px;
  padding: 7px 10px;
  font-size: 12px;
  line-height: 1.45;
  color: #cbd5e1;
  pointer-events: none;
}
.kf-hint {
  position: absolute;
  bottom: 10px;
  left: 50%;
  transform: translateX(-50%);
  background: rgba(8, 145, 178, 0.88);
  color: #ffffff;
  font-size: 12px;
  font-weight: 600;
  padding: 5px 12px;
  border-radius: 999px;
  pointer-events: none;
}
.timeline {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 8px 12px;
  background: #131924;
  border-top: 1px solid #232d3f;
}
.timeline input[type="range"] {
  flex: 1;
  accent-color: #3b82f6;
  cursor: pointer;
}
.mono {
  font-variant-numeric: tabular-nums;
  font-size: 12px;
  color: #cbd5e1;
}
.readout {
  min-width: 68px;
  text-align: right;
}
"""


def _build_v2_js() -> str:
    """Build the ES module JavaScript for the st.components.v2 Three.js viewer."""
    three_js, orbit_js, gltf_js, expressive_b64, reachy_b64 = _load_vendor_assets()
    return f"""
const THREE_CODE = {json.dumps(three_js)};
const ORBIT_CODE = {json.dumps(orbit_js)};
const GLTF_CODE = {json.dumps(gltf_js)};
const EXPRESSIVE_B64 = {json.dumps(expressive_b64)};
const REACHY_B64 = {json.dumps(reachy_b64)};

function ensureThreeLoaded() {{
  if (!window.THREE) {{
    (0, eval)(THREE_CODE);
  }}
  if (!window.THREE.OrbitControls) {{
    (0, eval)("var THREE = window.THREE;\\n" + ORBIT_CODE);
  }}
  if (!window.THREE.GLTFLoader) {{
    (0, eval)("var THREE = window.THREE;\\n" + GLTF_CODE);
  }}
}}

function makeBadgeSprite(text, bgColor) {{
  const canvas = document.createElement("canvas");
  canvas.width = 96;
  canvas.height = 48;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = bgColor || "#0891b2";
  ctx.beginPath();
  if (ctx.roundRect) {{
    ctx.roundRect(8, 6, 80, 34, 10);
  }} else {{
    ctx.rect(8, 6, 80, 34);
  }}
  ctx.fill();
  ctx.strokeStyle = "#e0f2fe";
  ctx.lineWidth = 3;
  ctx.stroke();
  ctx.fillStyle = "#ffffff";
  ctx.font = "bold 22px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, 48, 24);
  const tex = new THREE.CanvasTexture(canvas);
  const mat = new THREE.SpriteMaterial({{ map: tex, depthTest: false }});
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(0.14, 0.07, 1);
  return sprite;
}}

export default function(component) {{
  ensureThreeLoaded();
  const {{ data, parentElement, setTriggerValue }} = component;
  const DATA = data;

  const container = parentElement.getElementById("viewport");
  const hud = parentElement.getElementById("hud");
  const kfHint = parentElement.getElementById("kfHint");
  const scrubber = parentElement.getElementById("scrubber");
  const timeReadout = parentElement.getElementById("timeReadout");
  const btnPlayPause = parentElement.getElementById("btnPlayPause");
  const btnReplay = parentElement.getElementById("btnReplay");
  const btnLoop = parentElement.getElementById("btnLoop");
  const speedSel = parentElement.getElementById("speedSel");
  const camButtons = Array.from(parentElement.querySelectorAll(".cam-btn"));

  const btnPlaceMode = parentElement.getElementById("btnPlaceMode");
  const btnAutoRun = parentElement.getElementById("btnAutoRun");
  const placeZSlider = parentElement.getElementById("placeZSlider");
  const placeZVal = parentElement.getElementById("placeZVal");
  const btnCaptureHand = parentElement.getElementById("btnCaptureHand");
  const btnUndoKf = parentElement.getElementById("btnUndoKf");
  const btnClearKf = parentElement.getElementById("btnClearKf");
  const btnApplyKf = parentElement.getElementById("btnApplyKf");

  if (!container) return () => {{}};

  container.style.height = `${{Math.max(400, (DATA.height || 680) - 135)}}px`;

  const reach = DATA.l1 + DATA.l2;
  const rMin = Math.abs(DATA.l1 - DATA.l2);
  const baseH = DATA.baseHeight;
  const nFrames = DATA.times.length;
  const maxTime = DATA.times[nFrames - 1] || 1.0;
  const is2D = !!DATA.is2D;

  // Configure Plane Z slider bounds
  const zMin = is2D ? baseH : (DATA.enforceFloor ? 0.0 : baseH - reach);
  const zMax = is2D ? baseH : baseH + reach;
  placeZSlider.min = zMin.toFixed(2);
  placeZSlider.max = zMax.toFixed(2);
  const savedState = window.__roboViewerState || (window.__roboViewerState = {{}});
  let placeZ = is2D ? baseH : Math.min(zMax, Math.max(zMin, savedState.placeZ ?? (baseH + 0.12)));
  placeZSlider.value = placeZ.toFixed(2);
  placeZVal.textContent = `${{placeZ.toFixed(2)}} m`;
  if (is2D) placeZSlider.disabled = true;

  function kinTo3D(x, y, z) {{
    return new THREE.Vector3(x, z, -y);
  }}
  function threeToKin(v) {{
    return [v.x, -v.z, v.y];
  }}

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x090d14);

  const initW = Math.max(320, container.clientWidth || 800);
  const initH = Math.max(320, container.clientHeight || 500);
  const camera = new THREE.PerspectiveCamera(45, initW / initH, 0.02, 40);
  const renderer = new THREE.WebGLRenderer({{ antialias: true }});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(initW, initH);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  container.insertBefore(renderer.domElement, container.firstChild);

  const controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;

  // Lights
  scene.add(new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.95));
  const dirLight = new THREE.DirectionalLight(0xffffff, 1.15);
  dirLight.position.set(2.5 * reach, 3.2 * reach, 2.2 * reach);
  dirLight.castShadow = true;
  dirLight.shadow.mapSize.set(1024, 1024);
  scene.add(dirLight);
  const fillLight = new THREE.DirectionalLight(0x93c5fd, 0.45);
  fillLight.position.set(-2.0 * reach, 1.5 * reach, -2.0 * reach);
  scene.add(fillLight);

  // Ground grid & floor disc
  const gridSize = Math.max(2.0, Math.ceil(reach * 2.6 * 2) / 2);
  scene.add(new THREE.GridHelper(gridSize, 16, 0x334155, 0x1a2333));

  const floorMesh = new THREE.Mesh(
    new THREE.CircleGeometry(reach * 1.35, 64),
    new THREE.MeshStandardMaterial({{ color: 0x0f172a, roughness: 0.92, metalness: 0.05, transparent: true, opacity: 0.72 }})
  );
  floorMesh.rotation.x = -Math.PI / 2;
  floorMesh.position.y = -0.002;
  floorMesh.receiveShadow = true;
  scene.add(floorMesh);

  const ringPts = [];
  for (let i = 0; i <= 96; i++) {{
    const a = (i / 96) * Math.PI * 2;
    ringPts.push(new THREE.Vector3(reach * Math.cos(a), 0.002, reach * Math.sin(a)));
  }}
  scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(ringPts), new THREE.LineBasicMaterial({{ color: 0x475569 }})));

  // Pedestal
  const pedHeight = Math.max(0.05, baseH);
  const pedRadius = 0.062 * reach;
  const pedMesh = new THREE.Mesh(
    new THREE.CylinderGeometry(pedRadius * 0.85, pedRadius * 1.25, pedHeight, 24),
    new THREE.MeshStandardMaterial({{ color: 0x475569, metalness: 0.5, roughness: 0.45 }})
  );
  pedMesh.position.set(0, pedHeight * 0.5, 0);
  pedMesh.castShadow = true;
  pedMesh.receiveShadow = true;
  scene.add(pedMesh);

  // Planned trajectory curve (waypoints shown via K1..Kn badges)
  if (DATA.planned) {{
    const pPts = [];
    for (let i = 0; i < DATA.planned[0].length; i++) {{
      pPts.push(kinTo3D(DATA.planned[0][i], DATA.planned[1][i], DATA.planned[2][i]));
    }}
    const pLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(pPts),
      new THREE.LineDashedMaterial({{ color: 0x94a3b8, dashSize: 0.04, gapSize: 0.025 }})
    );
    pLine.computeLineDistances();
    scene.add(pLine);
  }}

  // Simulated end-effector trail
  const trailPositions = new Float32Array(nFrames * 3);
  const trailGeo = new THREE.BufferGeometry();
  trailGeo.setAttribute("position", new THREE.BufferAttribute(trailPositions, 3));
  trailGeo.setDrawRange(0, 0);
  scene.add(new THREE.Line(trailGeo, new THREE.LineBasicMaterial({{ color: 0x00cc96 }})));

  // Optional ghost baseline
  let ghostLine = null;
  let ghostTrailGeo = null;
  if (DATA.ghostElbow && DATA.ghostEnd) {{
    ghostTrailGeo = new THREE.BufferGeometry();
    ghostTrailGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(nFrames * 3), 3));
    ghostTrailGeo.setDrawRange(0, 0);
    scene.add(new THREE.Line(ghostTrailGeo, new THREE.LineBasicMaterial({{ color: 0xa855f7, transparent: true, opacity: 0.55 }})));

    const gArmGeo = new THREE.BufferGeometry();
    gArmGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(9), 3));
    ghostLine = new THREE.Line(gArmGeo, new THREE.LineBasicMaterial({{ color: 0xc084fc, transparent: true, opacity: 0.7 }}));
    scene.add(ghostLine);
  }}

  // ------------------------------------------------------------------
  // In-3D Keyframe Authoring Group (Plane + Hover Reticle + Draft Markers)
  // ------------------------------------------------------------------
  let placeMode = savedState.placeMode ?? true;
  let autoRun = savedState.autoRun ?? true;
  let draftKeyframes = (DATA.initialKeyframes || []).map((pt) => [...pt]);

  const placePlaneGroup = new THREE.Group();
  const planeDisc = new THREE.Mesh(
    new THREE.CircleGeometry(reach * 1.05, 64),
    new THREE.MeshBasicMaterial({{ color: 0x06b6d4, transparent: true, opacity: 0.14, side: THREE.DoubleSide, depthWrite: false }})
  );
  planeDisc.rotation.x = -Math.PI / 2;
  const planeRingPts = [];
  for (let i = 0; i <= 72; i++) {{
    const a = (i / 72) * Math.PI * 2;
    planeRingPts.push(new THREE.Vector3(reach * Math.cos(a), 0, reach * Math.sin(a)));
  }}
  const planeRing = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(planeRingPts),
    new THREE.LineBasicMaterial({{ color: 0x22d3ee, transparent: true, opacity: 0.6 }})
  );
  placePlaneGroup.add(planeDisc, planeRing);
  placePlaneGroup.position.y = placeZ;
  placePlaneGroup.visible = placeMode;
  scene.add(placePlaneGroup);

  const cursorGroup = new THREE.Group();
  const cursorSphere = new THREE.Mesh(
    new THREE.SphereGeometry(0.028 * reach, 16, 12),
    new THREE.MeshStandardMaterial({{ color: 0x22d3ee, emissive: 0x0e7490 }})
  );
  const stemGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, -1, 0)]);
  const cursorStem = new THREE.Line(stemGeo, new THREE.LineBasicMaterial({{ color: 0x22d3ee, transparent: true, opacity: 0.65 }}));
  cursorGroup.add(cursorSphere, cursorStem);
  cursorGroup.visible = false;
  scene.add(cursorGroup);

  const kfVisualGroup = new THREE.Group();
  scene.add(kfVisualGroup);

  function isKinPointReachable(x, y, z) {{
    const dSh = DATA.shoulderOffset || 0;
    const rXy2 = x * x + y * y;
    if (rXy2 < dSh * dSh - 1e-6) return false;
    const rArm2 = Math.max(0, rXy2 - dSh * dSh);
    const d = Math.sqrt(rArm2 + (z - baseH) * (z - baseH));
    if (d < rMin - 1e-6 || d > reach + 1e-6) return false;
    if (!is2D && DATA.enforceFloor && z < -1e-6) return false;
    return true;
  }}

  function rebuildKeyframeVisuals() {{
    while (kfVisualGroup.children.length > 0) {{
      kfVisualGroup.remove(kfVisualGroup.children[0]);
    }}
    const pts3d = [];
    draftKeyframes.forEach((pt, idx) => {{
      const p3 = kinTo3D(pt[0], pt[1], pt[2]);
      pts3d.push(p3);
      const ok = isKinPointReachable(pt[0], pt[1], pt[2]);
      const col = ok ? 0x22d3ee : 0xef4444;
      const sphere = new THREE.Mesh(
        new THREE.SphereGeometry(0.027 * reach, 16, 12),
        new THREE.MeshStandardMaterial({{ color: col, emissive: ok ? 0x155e75 : 0x7f1d1d }})
      );
      sphere.position.copy(p3);
      kfVisualGroup.add(sphere);

      const dropLine = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([p3, new THREE.Vector3(p3.x, 0, p3.z)]),
        new THREE.LineBasicMaterial({{ color: col, transparent: true, opacity: 0.4 }})
      );
      kfVisualGroup.add(dropLine);

      const badge = makeBadgeSprite(`K${{idx + 1}}`, ok ? "#0891b2" : "#dc2626");
      badge.position.set(p3.x, p3.y + 0.08 * reach, p3.z);
      kfVisualGroup.add(badge);
    }});

    if (pts3d.length >= 2) {{
      const pathLine = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(pts3d),
        new THREE.LineBasicMaterial({{ color: 0x38bdf8 }})
      );
      kfVisualGroup.add(pathLine);
    }}

    btnApplyKf.textContent = `Run Path (${{draftKeyframes.length}})`;
    btnApplyKf.disabled = draftKeyframes.length === 0;
    btnUndoKf.disabled = draftKeyframes.length === 0;
    btnClearKf.disabled = draftKeyframes.length === 0;
  }}

  function emitKeyframesIfAuto() {{
    if (autoRun && draftKeyframes.length > 0) {{
      setTriggerValue("keyframes", {{ points: draftKeyframes, nonce: Date.now() }});
    }}
  }}

  function syncPlaceUI() {{
    btnPlaceMode.textContent = placeMode ? "Place in 3D: On" : "Place in 3D: Off";
    btnPlaceMode.classList.toggle("place-on", placeMode);
    btnAutoRun.textContent = autoRun ? "Auto-Run: On" : "Auto-Run: Off";
    btnAutoRun.classList.toggle("active", autoRun);
    placePlaneGroup.visible = placeMode;
    kfHint.style.display = placeMode ? "block" : "none";
    if (!placeMode) cursorGroup.visible = false;
    savedState.placeMode = placeMode;
    savedState.autoRun = autoRun;
  }}

  syncPlaceUI();
  rebuildKeyframeVisuals();

  btnPlaceMode.addEventListener("click", () => {{
    placeMode = !placeMode;
    syncPlaceUI();
  }});

  btnAutoRun.addEventListener("click", () => {{
    autoRun = !autoRun;
    syncPlaceUI();
  }});

  placeZSlider.addEventListener("input", () => {{
    placeZ = parseFloat(placeZSlider.value);
    placeZVal.textContent = `${{placeZ.toFixed(2)}} m`;
    placePlaneGroup.position.y = placeZ;
    savedState.placeZ = placeZ;
  }});

  btnUndoKf.addEventListener("click", () => {{
    if (draftKeyframes.length > 0) {{
      draftKeyframes.pop();
      rebuildKeyframeVisuals();
      emitKeyframesIfAuto();
    }}
  }});

  btnClearKf.addEventListener("click", () => {{
    draftKeyframes = [];
    rebuildKeyframeVisuals();
  }});

  btnApplyKf.addEventListener("click", () => {{
    if (draftKeyframes.length > 0) {{
      setTriggerValue("keyframes", {{ points: draftKeyframes, nonce: Date.now() }});
    }}
  }});

  // Raycast hover + click-to-place (distinguishing clicks from orbit drags)
  const raycaster = new THREE.Raycaster();
  const pointerNdc = new THREE.Vector2();
  const dragPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -placeZ);
  let downX = 0;
  let downY = 0;
  let hoverKin = null;

  function updateHoverFromEvent(ev) {{
    if (!placeMode) return;
    const rect = renderer.domElement.getBoundingClientRect();
    pointerNdc.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    pointerNdc.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    dragPlane.constant = -placeZ;
    raycaster.setFromCamera(pointerNdc, camera);
    const hit = new THREE.Vector3();
    if (raycaster.ray.intersectPlane(dragPlane, hit)) {{
      const kin = threeToKin(hit);
      const ok = isKinPointReachable(kin[0], kin[1], kin[2]);
      hoverKin = [
        Math.round(kin[0] * 1000) / 1000,
        Math.round(kin[1] * 1000) / 1000,
        Math.round(kin[2] * 1000) / 1000,
      ];
      cursorGroup.position.copy(hit);
      cursorSphere.material.color.setHex(ok ? 0x22d3ee : 0xef4444);
      cursorSphere.material.emissive.setHex(ok ? 0x0e7490 : 0x7f1d1d);
      const posAttr = cursorStem.geometry.attributes.position;
      posAttr.setXYZ(1, 0, -hit.y, 0);
      posAttr.needsUpdate = true;
      cursorGroup.visible = true;
    }} else {{
      hoverKin = null;
      cursorGroup.visible = false;
    }}
  }}

  renderer.domElement.addEventListener("pointermove", updateHoverFromEvent);
  renderer.domElement.addEventListener("pointerdown", (ev) => {{
    downX = ev.clientX;
    downY = ev.clientY;
  }});
  renderer.domElement.addEventListener("pointerup", (ev) => {{
    if (!placeMode || ev.button !== 0) return;
    const dist = Math.hypot(ev.clientX - downX, ev.clientY - downY);
    if (dist < 5) {{
      updateHoverFromEvent(ev);
      if (hoverKin && isKinPointReachable(hoverKin[0], hoverKin[1], hoverKin[2])) {{
        draftKeyframes.push([...hoverKin]);
        rebuildKeyframeVisuals();
        emitKeyframesIfAuto();
      }}
    }}
  }});

  // ------------------------------------------------------------------
  // Helper: orient +Y bone from pA to pB
  // ------------------------------------------------------------------
  function alignBoneWorld(obj, pA, pB, yawAngle) {{
    const dir = new THREE.Vector3().subVectors(pB, pA);
    const len = dir.length();
    if (len < 1e-6) return len;
    dir.normalize();
    const yawNormal = new THREE.Vector3(Math.sin(yawAngle), 0, Math.cos(yawAngle));
    let xAxis = new THREE.Vector3().crossVectors(dir, yawNormal);
    if (xAxis.lengthSq() < 1e-6) xAxis.set(1, 0, 0);
    xAxis.normalize();
    const zAxis = new THREE.Vector3().crossVectors(xAxis, dir).normalize();
    const basis = new THREE.Matrix4().makeBasis(xAxis, dir, zAxis);
    const worldQ = new THREE.Quaternion().setFromRotationMatrix(basis);
    if (obj.parent) {{
      const parentQ = new THREE.Quaternion();
      obj.parent.getWorldQuaternion(parentQ);
      obj.quaternion.copy(parentQ).invert().multiply(worldQ);
    }} else {{
      obj.quaternion.copy(worldQ);
    }}
    return len;
  }}

  // ------------------------------------------------------------------
  // Arm Models: CAD Cylinders, Anatomical Arm, Humanoid Robot (GLB)
  // ------------------------------------------------------------------
  const cadGroup = new THREE.Group();
  const rLink = 0.032 * reach;
  const cadL1Geo = new THREE.CylinderGeometry(rLink, rLink, 1.0, 20);
  cadL1Geo.translate(0, 0.5, 0);
  const cadL2Geo = new THREE.CylinderGeometry(0.82 * rLink, 0.88 * rLink, 1.0, 20);
  cadL2Geo.translate(0, 0.5, 0);
  const cadLink1 = new THREE.Mesh(cadL1Geo, new THREE.MeshStandardMaterial({{ color: 0x4c78ff, metalness: 0.35, roughness: 0.35 }}));
  const cadLink2 = new THREE.Mesh(cadL2Geo, new THREE.MeshStandardMaterial({{ color: 0xff8a3d, metalness: 0.35, roughness: 0.35 }}));
  const jGeo = new THREE.SphereGeometry(1.25 * rLink, 18, 14);
  const jMat = new THREE.MeshStandardMaterial({{ color: 0xe5e7eb, metalness: 0.4, roughness: 0.3 }});
  const cadSh = new THREE.Mesh(jGeo, jMat);
  const cadEl = new THREE.Mesh(jGeo, jMat);
  const cadEe = new THREE.Mesh(new THREE.SphereGeometry(0.95 * rLink, 16, 12), new THREE.MeshStandardMaterial({{ color: 0x00cc96, emissive: 0x064e3b }}));
  cadLink1.castShadow = cadLink2.castShadow = true;
  cadGroup.add(cadLink1, cadLink2, cadSh, cadEl, cadEe);
  scene.add(cadGroup);

  const anatGroup = new THREE.Group();
  const metalMat = new THREE.MeshStandardMaterial({{ color: 0xd1d5db, metalness: 0.55, roughness: 0.32 }});
  const accentMat = new THREE.MeshStandardMaterial({{ color: 0x2563eb, metalness: 0.4, roughness: 0.35 }});
  const jointDarkMat = new THREE.MeshStandardMaterial({{ color: 0x334155, metalness: 0.6, roughness: 0.4 }});

  const torsoPivot = new THREE.Group();
  torsoPivot.position.set(0, baseH, 0);
  const chestMesh = new THREE.Mesh(new THREE.BoxGeometry(0.24 * reach, 0.30 * reach, 0.16 * reach), jointDarkMat);
  chestMesh.position.set(0, -0.05 * reach, 0);
  const collarMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.045 * reach, 0.055 * reach, 0.08 * reach, 16), metalMat);
  collarMesh.position.set(0, 0.14 * reach, 0);
  const headMesh = new THREE.Mesh(new THREE.SphereGeometry(0.085 * reach, 20, 16), metalMat);
  headMesh.position.set(0, 0.24 * reach, 0);
  const deltoidMesh = new THREE.Mesh(new THREE.SphereGeometry(0.065 * reach, 20, 16), accentMat);
  deltoidMesh.position.set(0, 0, DATA.shoulderOffset || 0.17 * reach);
  torsoPivot.add(chestMesh, collarMesh, headMesh, deltoidMesh);

  const anatStandH = Math.max(0.05, baseH - 0.10 * reach);
  const anatStand = new THREE.Mesh(
    new THREE.CylinderGeometry(0.042 * reach, 0.065 * reach, anatStandH, 20),
    jointDarkMat
  );
  anatStand.position.set(0, anatStandH * 0.5, 0);
  const anatBasePlate = new THREE.Mesh(
    new THREE.CylinderGeometry(0.11 * reach, 0.12 * reach, 0.02, 24),
    metalMat
  );
  anatBasePlate.position.set(0, 0.01, 0);
  anatGroup.add(anatStand, anatBasePlate);

  const upperGeo = new THREE.CylinderGeometry(0.042 * reach, 0.056 * reach, 1.0, 20);
  upperGeo.translate(0, 0.5, 0);
  const anatUpper = new THREE.Mesh(upperGeo, metalMat);
  anatUpper.castShadow = true;
  const anatElbowJoint = new THREE.Mesh(new THREE.SphereGeometry(0.046 * reach, 18, 14), jointDarkMat);

  const anatForeGroup = new THREE.Group();
  const foreGeo = new THREE.CylinderGeometry(0.028 * reach, 0.042 * reach, 0.78, 20);
  foreGeo.translate(0, 0.39, 0);
  const foreMesh = new THREE.Mesh(foreGeo, accentMat);
  foreMesh.castShadow = true;
  const wristMesh = new THREE.Mesh(new THREE.SphereGeometry(0.030 * reach, 14, 12), jointDarkMat);
  wristMesh.position.set(0, 0.78, 0);
  const palmMesh = new THREE.Mesh(new THREE.BoxGeometry(0.055 * reach, 0.12, 0.024 * reach), metalMat);
  palmMesh.position.set(0, 0.84, 0);
  anatForeGroup.add(foreMesh, wristMesh, palmMesh);
  for (let f = -1.5; f <= 1.5; f += 1.0) {{
    const finger = new THREE.Mesh(new THREE.CylinderGeometry(0.006 * reach, 0.008 * reach, 0.10, 10), jointDarkMat);
    finger.position.set(f * 0.014 * reach, 0.95, 0);
    anatForeGroup.add(finger);
  }}
  const thumb = new THREE.Mesh(new THREE.CylinderGeometry(0.007 * reach, 0.009 * reach, 0.08, 10), jointDarkMat);
  thumb.position.set(0.038 * reach, 0.86, 0.012 * reach);
  thumb.rotation.z = -0.5;
  anatForeGroup.add(thumb);
  anatGroup.add(torsoPivot, anatUpper, anatElbowJoint, anatForeGroup);
  scene.add(anatGroup);

  function parseB64Glb(b64Str, onDone) {{
    const binStr = atob(b64Str);
    const bytes = new Uint8Array(binStr.length);
    for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
    const loader = new THREE.GLTFLoader();
    loader.parse(bytes.buffer, "", onDone);
  }}

  // Reachy 2 Humanoid CAD assembly (TorsoHead + UpperArm + ForearmGripper)
  const reachyContainer = new THREE.Group();
  let reachyReady = false;
  let reachyTorsoPivot = null;
  let reachyUpper = null;
  let reachyFore = null;
  const reachyTorsoScale = Math.max(0.8, (DATA.l1 + DATA.l2) / 0.90);

  if (DATA.modelStyle === "Reachy 2 Humanoid (CAD)") {{
    parseB64Glb(REACHY_B64, function(gltf) {{
      const root = gltf.scene;
      root.traverse(function(obj) {{
        if (obj.isMesh) {{
          obj.castShadow = true;
          obj.receiveShadow = true;
        }}
      }});
      const torsoHead = root.getObjectByName("TorsoHead");
      const upperArm = root.getObjectByName("UpperArm");
      const foreGripper = root.getObjectByName("ForearmGripper");
      if (torsoHead && upperArm && foreGripper) {{
        reachyTorsoPivot = new THREE.Group();
        reachyTorsoPivot.position.set(0, baseH, 0);
        torsoHead.scale.setScalar(reachyTorsoScale);
        // Shift TorsoHead so its central spine axis sits at (0, baseH, 0) and right shoulder at +0.20*scale
        torsoHead.position.set(0, 0, 0.20 * reachyTorsoScale);
        reachyTorsoPivot.add(torsoHead);

        // Fixed torso pedestal column + base plate centered at (0, 0, 0) on floor
        const standH = Math.max(0.05, baseH - 0.14 * reachyTorsoScale);
        const standMesh = new THREE.Mesh(
          new THREE.CylinderGeometry(0.045 * reachyTorsoScale, 0.068 * reachyTorsoScale, standH, 24),
          new THREE.MeshStandardMaterial({{ color: 0x334155, metalness: 0.55, roughness: 0.4 }})
        );
        standMesh.position.set(0, standH * 0.5, 0);
        standMesh.castShadow = true;
        standMesh.receiveShadow = true;
        const basePlate = new THREE.Mesh(
          new THREE.CylinderGeometry(0.13 * reachyTorsoScale, 0.14 * reachyTorsoScale, 0.02, 28),
          new THREE.MeshStandardMaterial({{ color: 0x475569, metalness: 0.6, roughness: 0.35 }})
        );
        basePlate.position.set(0, 0.01, 0);
        basePlate.receiveShadow = true;

        reachyUpper = upperArm;
        reachyFore = foreGripper;
        reachyContainer.add(standMesh, basePlate, reachyTorsoPivot, reachyUpper, reachyFore);
        reachyReady = true;
      }}
    }});
  }}
  scene.add(reachyContainer);

  const glbContainer = new THREE.Group();
  let glbReady = false;
  let glbTorsoPivot = null;
  let glbUpperBone = null;
  let glbArmMesh = null;
  let glbLowerBone = null;
  let glbRestUpperLen = 0.5752;
  let glbRestForearmLen = 1.95;
  let glbBaseArmScaleX = 1.0;
  let glbBaseArmPosY = 0.00335;

  if (DATA.modelStyle === "Humanoid Robot (GLB)") {{
    parseB64Glb(EXPRESSIVE_B64, function(gltf) {{
      const model = gltf.scene;
      const hideNames = new Set(["Leg.L", "LowerLeg.L", "Foot.L", "Leg.R", "LowerLeg.R", "Foot.R"]);
      model.traverse(function(obj) {{
        if (obj.isMesh) {{
          obj.castShadow = true;
          obj.receiveShadow = true;
          if (hideNames.has(obj.name)) obj.visible = false;
        }}
      }});

      const bodyScale = (DATA.l1 + DATA.l2) / 2.2;
      model.scale.setScalar(bodyScale);
      model.rotation.y = -Math.PI / 2;
      model.updateMatrixWorld(true);

      const upperBone = model.getObjectByName("UpperArm.R");
      const lowerBone = model.getObjectByName("LowerArm.R");
      const armMesh = model.getObjectByName("Arm.R");
      const tipNode = model.getObjectByName("Middle2.R_end");

      if (upperBone && lowerBone && armMesh) {{
        const shPos = new THREE.Vector3();
        const elPos = new THREE.Vector3();
        const tipPos = new THREE.Vector3();
        upperBone.getWorldPosition(shPos);
        lowerBone.getWorldPosition(elPos);
        if (tipNode) tipNode.getWorldPosition(tipPos);
        else tipPos.copy(elPos).add(new THREE.Vector3(0, -1.6 * bodyScale, 0));

        glbRestUpperLen = Math.max(0.05, shPos.distanceTo(elPos));
        glbRestForearmLen = Math.max(0.05, elPos.distanceTo(tipPos));
        glbBaseArmScaleX = armMesh.scale.x;
        glbBaseArmPosY = armMesh.position.y;

        glbTorsoPivot = new THREE.Group();
        glbTorsoPivot.position.set(0, baseH, 0);
        // Align spine at x=0, z=0 and shoulder height at y=0 (world baseH)
        model.position.set(model.position.x - shPos.x, model.position.y - shPos.y, model.position.z);
        glbTorsoPivot.add(model);

        const glbStandH = Math.max(0.05, baseH - 0.10 * reach);
        const glbStand = new THREE.Mesh(
          new THREE.CylinderGeometry(0.045 * reach, 0.068 * reach, glbStandH, 24),
          jointDarkMat
        );
        glbStand.position.set(0, glbStandH * 0.5, 0);
        glbContainer.add(glbStand, glbTorsoPivot);

        glbUpperBone = upperBone;
        glbArmMesh = armMesh;
        glbLowerBone = lowerBone;
        glbReady = true;
      }}
    }});
  }}
  scene.add(glbContainer);

  // ------------------------------------------------------------------
  // Camera Modes (live during playback + persisted across Streamlit reruns)
  // ------------------------------------------------------------------
  let cameraMode = savedState.cameraMode || "iso";

  function applyCameraPreset(mode, currentEndPos) {{
    const center = new THREE.Vector3(0, baseH + 0.10 * reach, 0);
    if (mode === "iso") {{
      controls.target.copy(center);
      camera.position.set(1.55 * reach, baseH + 1.15 * reach, 1.55 * reach);
    }} else if (mode === "front") {{
      controls.target.copy(center);
      camera.position.set(2.2 * reach, baseH + 0.35 * reach, 0.01);
    }} else if (mode === "side") {{
      controls.target.copy(center);
      camera.position.set(0.01, baseH + 0.35 * reach, 2.2 * reach);
    }} else if (mode === "top") {{
      controls.target.set(0, baseH, 0);
      camera.position.set(0.01, baseH + 2.4 * reach, 0.01);
    }} else if (mode === "follow" && currentEndPos) {{
      controls.target.copy(currentEndPos);
      camera.position.set(currentEndPos.x + 0.95 * reach, currentEndPos.y + 0.65 * reach, currentEndPos.z + 0.95 * reach);
    }}
    controls.update();
  }}

  function setActiveCameraButton(mode) {{
    cameraMode = mode;
    savedState.cameraMode = mode;
    camButtons.forEach((b) => b.classList.toggle("active", b.dataset.cam === mode));
  }}

  camButtons.forEach((btn) => {{
    btn.addEventListener("click", () => {{
      const mode = btn.dataset.cam;
      setActiveCameraButton(mode);
      const idx = Math.min(nFrames - 1, Math.floor(playFrac * (nFrames - 1)));
      const curEnd = kinTo3D(DATA.end[0][idx], DATA.end[1][idx], DATA.end[2][idx]);
      applyCameraPreset(mode, curEnd);
    }});
  }});

  controls.addEventListener("start", () => {{
    if (cameraMode !== "free" && cameraMode !== "follow") {{
      setActiveCameraButton("free");
    }}
  }});

  if (savedState.camPos && savedState.camTarget && cameraMode === "free") {{
    camera.position.fromArray(savedState.camPos);
    controls.target.fromArray(savedState.camTarget);
    controls.update();
    setActiveCameraButton("free");
  }} else {{
    setActiveCameraButton(cameraMode);
    applyCameraPreset(cameraMode);
  }}

  // ------------------------------------------------------------------
  // Playback loop
  // ------------------------------------------------------------------
  let playing = true;
  let looping = savedState.looping ?? false;
  let playFrac = 0.0;
  let lastTs = performance.now();
  let disposed = false;
  let rafId = 0;

  btnLoop.textContent = looping ? "Loop: On" : "Loop: Off";
  btnLoop.classList.toggle("active", looping);

  btnPlayPause.addEventListener("click", () => {{
    if (!playing && playFrac >= 0.999) playFrac = 0.0;
    playing = !playing;
    btnPlayPause.textContent = playing ? "Pause" : "Play";
    btnPlayPause.classList.toggle("active", playing);
  }});
  btnReplay.addEventListener("click", () => {{
    playFrac = 0.0;
    playing = true;
    btnPlayPause.textContent = "Pause";
    btnPlayPause.classList.add("active");
  }});
  btnLoop.addEventListener("click", () => {{
    looping = !looping;
    savedState.looping = looping;
    btnLoop.textContent = looping ? "Loop: On" : "Loop: Off";
    btnLoop.classList.toggle("active", looping);
  }});
  scrubber.addEventListener("input", () => {{
    playFrac = parseFloat(scrubber.value);
    playing = false;
    btnPlayPause.textContent = "Play";
    btnPlayPause.classList.remove("active");
  }});

  btnCaptureHand.addEventListener("click", () => {{
    const s = sampleAtFrac(playFrac);
    const pt = [
      Math.round(s.rawEnd[0] * 1000) / 1000,
      Math.round(s.rawEnd[1] * 1000) / 1000,
      Math.round(s.rawEnd[2] * 1000) / 1000,
    ];
    draftKeyframes.push(pt);
    rebuildKeyframeVisuals();
    emitKeyframesIfAuto();
  }});

  function sampleAtFrac(frac) {{
    const fIdx = Math.max(0, Math.min(nFrames - 1, frac * (nFrames - 1)));
    const i0 = Math.floor(fIdx);
    const i1 = Math.min(nFrames - 1, i0 + 1);
    const alpha = fIdx - i0;
    const lerp = (arr) => arr[i0] + (arr[i1] - arr[i0]) * alpha;
    const th0 = lerp(DATA.theta0);
    const dSh = DATA.shoulderOffset || 0;
    const gTh0 = DATA.ghostTheta0 ? lerp(DATA.ghostTheta0) : 0;
    return {{
      i0,
      t: lerp(DATA.times),
      theta0: th0,
      pSh: new THREE.Vector3(dSh * Math.sin(th0), baseH, dSh * Math.cos(th0)),
      pEl: kinTo3D(lerp(DATA.elbow[0]), lerp(DATA.elbow[1]), lerp(DATA.elbow[2])),
      pEe: kinTo3D(lerp(DATA.end[0]), lerp(DATA.end[1]), lerp(DATA.end[2])),
      gSh: new THREE.Vector3(dSh * Math.sin(gTh0), baseH, dSh * Math.cos(gTh0)),
      gEl: DATA.ghostElbow ? kinTo3D(lerp(DATA.ghostElbow[0]), lerp(DATA.ghostElbow[1]), lerp(DATA.ghostElbow[2])) : null,
      gEe: DATA.ghostEnd ? kinTo3D(lerp(DATA.ghostEnd[0]), lerp(DATA.ghostEnd[1]), lerp(DATA.ghostEnd[2])) : null,
      rawEnd: [lerp(DATA.end[0]), lerp(DATA.end[1]), lerp(DATA.end[2])],
    }};
  }}

  function updateSceneAt(frac) {{
    const s = sampleAtFrac(frac);
    scrubber.value = frac.toFixed(4);
    timeReadout.textContent = `${{s.t.toFixed(2)}} s`;

    const posAttr = trailGeo.attributes.position;
    for (let i = 0; i <= s.i0; i++) {{
      const p = kinTo3D(DATA.end[0][i], DATA.end[1][i], DATA.end[2][i]);
      posAttr.setXYZ(i, p.x, p.y, p.z);
    }}
    posAttr.needsUpdate = true;
    trailGeo.setDrawRange(0, s.i0 + 1);

    if (ghostLine && ghostTrailGeo && s.gEl && s.gEe) {{
      const gAttr = ghostTrailGeo.attributes.position;
      for (let i = 0; i <= s.i0; i++) {{
        const gp = kinTo3D(DATA.ghostEnd[0][i], DATA.ghostEnd[1][i], DATA.ghostEnd[2][i]);
        gAttr.setXYZ(i, gp.x, gp.y, gp.z);
      }}
      gAttr.needsUpdate = true;
      ghostTrailGeo.setDrawRange(0, s.i0 + 1);

      const gArmAttr = ghostLine.geometry.attributes.position;
      gArmAttr.setXYZ(0, s.gSh.x, s.gSh.y, s.gSh.z);
      gArmAttr.setXYZ(1, s.gEl.x, s.gEl.y, s.gEl.z);
      gArmAttr.setXYZ(2, s.gEe.x, s.gEe.y, s.gEe.z);
      gArmAttr.needsUpdate = true;
    }}

    const style = DATA.modelStyle;
    const useReachy = style === "Reachy 2 Humanoid (CAD)" && reachyReady;
    const useGlb = style === "Humanoid Robot (GLB)" && glbReady;
    const useAnat =
      style === "Anatomical Arm" ||
      (style === "Reachy 2 Humanoid (CAD)" && !reachyReady) ||
      (style === "Humanoid Robot (GLB)" && !glbReady);
    cadGroup.visible = style === "CAD Cylinders";
    anatGroup.visible = useAnat;
    glbContainer.visible = useGlb;
    reachyContainer.visible = useReachy;
    pedMesh.visible = cadGroup.visible;

    if (reachyContainer.visible) {{
      reachyTorsoPivot.rotation.y = s.theta0;
      reachyUpper.position.copy(s.pSh);
      const l1Len = alignBoneWorld(reachyUpper, s.pSh, s.pEl, s.theta0);
      const thick1 = 0.28 * reachyTorsoScale;
      reachyUpper.scale.set(thick1, Math.max(1e-4, l1Len), thick1);

      reachyFore.position.copy(s.pEl);
      const l2Len = alignBoneWorld(reachyFore, s.pEl, s.pEe, s.theta0);
      const thick2 = 0.43 * reachyTorsoScale;
      reachyFore.scale.set(thick2, Math.max(1e-4, l2Len), thick2);
    }}

    if (cadGroup.visible) {{
      cadSh.position.copy(s.pSh);
      cadEl.position.copy(s.pEl);
      cadEe.position.copy(s.pEe);
      cadLink1.position.copy(s.pSh);
      const l1Len = alignBoneWorld(cadLink1, s.pSh, s.pEl, s.theta0);
      cadLink1.scale.set(1, Math.max(1e-4, l1Len), 1);
      cadLink2.position.copy(s.pEl);
      const l2Len = alignBoneWorld(cadLink2, s.pEl, s.pEe, s.theta0);
      cadLink2.scale.set(1, Math.max(1e-4, l2Len), 1);
    }}

    if (anatGroup.visible) {{
      torsoPivot.rotation.y = s.theta0;
      anatUpper.position.copy(s.pSh);
      const l1Len = alignBoneWorld(anatUpper, s.pSh, s.pEl, s.theta0);
      anatUpper.scale.set(1, Math.max(1e-4, l1Len), 1);
      anatElbowJoint.position.copy(s.pEl);
      anatForeGroup.position.copy(s.pEl);
      const l2Len = alignBoneWorld(anatForeGroup, s.pEl, s.pEe, s.theta0);
      anatForeGroup.scale.set(1, Math.max(1e-4, l2Len), 1);
    }}

    if (glbContainer.visible) {{
      glbTorsoPivot.rotation.y = s.theta0;
      glbTorsoPivot.updateMatrixWorld(true);

      const len1Scale = Math.max(0.1, DATA.l1 / glbRestUpperLen);
      glbUpperBone.scale.set(1, 1, 1);
      alignBoneWorld(glbUpperBone, s.pSh, s.pEl, s.theta0);
      glbArmMesh.scale.x = glbBaseArmScaleX * len1Scale;
      glbArmMesh.position.y = glbBaseArmPosY * len1Scale;
      glbLowerBone.position.set(0, 0.00575238 * len1Scale, 0);
      glbUpperBone.updateMatrixWorld(true);

      const len2Scale = Math.max(0.1, DATA.l2 / glbRestForearmLen);
      const thickScale = Math.min(1.3, Math.max(0.45, len2Scale * 1.15));
      glbLowerBone.scale.set(thickScale, len2Scale, thickScale);
      alignBoneWorld(glbLowerBone, s.pEl, s.pEe, s.theta0);
    }}

    if (cameraMode === "follow") {{
      const delta = new THREE.Vector3().subVectors(s.pEe, controls.target);
      controls.target.lerp(s.pEe, 0.2);
      camera.position.addScaledVector(delta, 0.2);
    }}

    savedState.camPos = camera.position.toArray();
    savedState.camTarget = controls.target.toArray();

    let hoverText = "";
    if (placeMode && hoverKin) {{
      const ok = isKinPointReachable(hoverKin[0], hoverKin[1], hoverKin[2]);
      hoverText = `<br>Cursor: (${{hoverKin[0].toFixed(2)}}, ${{hoverKin[1].toFixed(2)}}, ${{hoverKin[2].toFixed(2)}}) m [${{ok ? "Reachable" : "Out of reach"}}]`;
    }}
    hud.innerHTML =
      `Model: ${{style}} | Camera: ${{cameraMode.toUpperCase()}}<br>` +
      `End-Effector: (${{s.rawEnd[0].toFixed(2)}}, ${{s.rawEnd[1].toFixed(2)}}, ${{s.rawEnd[2].toFixed(2)}}) m` +
      hoverText;
  }}

  function animate(now) {{
    if (disposed) return;
    rafId = requestAnimationFrame(animate);
    const dtSec = Math.min(0.1, (now - lastTs) / 1000.0);
    lastTs = now;

    if (playing) {{
      const speed = parseFloat(speedSel.value) || 1.0;
      playFrac += (dtSec * speed) / Math.max(maxTime, 0.1);
      if (playFrac >= 1.0) {{
        if (looping) {{
          playFrac = playFrac % 1.0;
        }} else {{
          playFrac = 1.0;
          playing = false;
          btnPlayPause.textContent = "Play";
          btnPlayPause.classList.remove("active");
        }}
      }}
    }}

    updateSceneAt(playFrac);
    controls.update();
    renderer.render(scene, camera);
  }}

  const resizeObs = new ResizeObserver(() => {{
    const w = container.clientWidth;
    const h = container.clientHeight;
    if (w > 0 && h > 0) {{
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    }}
  }});
  resizeObs.observe(container);

  rafId = requestAnimationFrame(animate);

  return () => {{
    disposed = true;
    cancelAnimationFrame(rafId);
    resizeObs.disconnect();
    controls.dispose();
    renderer.dispose();
    if (renderer.domElement && renderer.domElement.parentNode === container) {{
      container.removeChild(renderer.domElement);
    }}
  }};
}}
"""


@st.cache_resource
def _get_threejs_v2_component():
    """Register the Three.js v2 component once per Streamlit server process."""
    return st.components.v2.component(
        "robo_pid_threejs_viewer",
        html=_COMPONENT_HTML,
        css=_COMPONENT_CSS,
        js=_build_v2_js(),
        isolate_styles=True,
    )


def build_threejs_payload(
    elbow_xyz: Tuple[np.ndarray, np.ndarray, np.ndarray],
    end_xyz: Tuple[np.ndarray, np.ndarray, np.ndarray],
    theta0: Sequence[float],
    times: np.ndarray,
    l1: float,
    l2: float,
    base_height: float,
    waypoints: np.ndarray,
    model_style: str = "Reachy 2 Humanoid (CAD)",
    shoulder_offset: float = 0.0,
    planned_path: Optional[np.ndarray] = None,
    ghost_elbow: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ghost_end: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ghost_theta0: Optional[Sequence[float]] = None,
    initial_keyframes: Optional[Sequence[Sequence[float]]] = None,
    enforce_floor: bool = True,
    is_2d: bool = False,
    height: int = 660,
) -> Dict[str, Any]:
    """Serialize simulation arrays and keyframe state into JSON-safe dict."""
    return {
        "l1": float(l1),
        "l2": float(l2),
        "baseHeight": float(base_height),
        "shoulderOffset": float(shoulder_offset),
        "modelStyle": model_style,
        "enforceFloor": bool(enforce_floor),
        "is2D": bool(is_2d),
        "height": int(height),
        "times": [round(float(v), 4) for v in times],
        "theta0": [round(float(v), 5) for v in theta0],
        "ghostTheta0": [round(float(v), 5) for v in ghost_theta0] if ghost_theta0 is not None else None,
        "elbow": [
            [round(float(c), 5) for c in elbow_xyz[0]],
            [round(float(c), 5) for c in elbow_xyz[1]],
            [round(float(c), 5) for c in elbow_xyz[2]],
        ],
        "end": [
            [round(float(c), 5) for c in end_xyz[0]],
            [round(float(c), 5) for c in end_xyz[1]],
            [round(float(c), 5) for c in end_xyz[2]],
        ],
        "waypoints": [[round(float(v), 4) for v in wp] for wp in waypoints],
        "initialKeyframes": (
            [[round(float(v), 4) for v in kp] for kp in initial_keyframes]
            if initial_keyframes is not None
            else []
        ),
        "planned": (
            [
                [round(float(c), 4) for c in planned_path[0]],
                [round(float(c), 4) for c in planned_path[1]],
                [round(float(c), 4) for c in planned_path[2]],
            ]
            if planned_path is not None and planned_path.shape[1] > 1
            else None
        ),
        "ghostElbow": (
            [
                [round(float(c), 4) for c in ghost_elbow[0]],
                [round(float(c), 4) for c in ghost_elbow[1]],
                [round(float(c), 4) for c in ghost_elbow[2]],
            ]
            if ghost_elbow is not None
            else None
        ),
        "ghostEnd": (
            [
                [round(float(c), 4) for c in ghost_end[0]],
                [round(float(c), 4) for c in ghost_end[1]],
                [round(float(c), 4) for c in ghost_end[2]],
            ]
            if ghost_end is not None
            else None
        ),
    }


def render_threejs_arm(
    elbow_xyz: Tuple[np.ndarray, np.ndarray, np.ndarray],
    end_xyz: Tuple[np.ndarray, np.ndarray, np.ndarray],
    theta0: Sequence[float],
    times: np.ndarray,
    l1: float,
    l2: float,
    base_height: float,
    waypoints: np.ndarray,
    model_style: str = "Reachy 2 Humanoid (CAD)",
    shoulder_offset: float = 0.0,
    planned_path: Optional[np.ndarray] = None,
    ghost_elbow: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ghost_end: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ghost_theta0: Optional[Sequence[float]] = None,
    initial_keyframes: Optional[Sequence[Sequence[float]]] = None,
    enforce_floor: bool = True,
    is_2d: bool = False,
    height: int = 660,
) -> Optional[Dict[str, Any]]:
    """Mount the Three.js v2 component and return any newly applied keyframes."""
    comp = _get_threejs_v2_component()
    payload = build_threejs_payload(
        elbow_xyz=elbow_xyz,
        end_xyz=end_xyz,
        theta0=theta0,
        times=times,
        l1=l1,
        l2=l2,
        base_height=base_height,
        waypoints=waypoints,
        model_style=model_style,
        shoulder_offset=shoulder_offset,
        planned_path=planned_path,
        ghost_elbow=ghost_elbow,
        ghost_end=ghost_end,
        ghost_theta0=ghost_theta0,
        initial_keyframes=initial_keyframes,
        enforce_floor=enforce_floor,
        is_2d=is_2d,
        height=height,
    )
    result = comp(key="threejs_arm_viewer", data=payload, on_keyframes_change=lambda: None)
    return getattr(result, "keyframes", None)
