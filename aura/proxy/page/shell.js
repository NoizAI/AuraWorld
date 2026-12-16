// Contract shell for the engine's proxy page (loaded by ./index.html).
//
// The Python side — `aura.proxy.threejs.Page` — drives exactly this surface:
//   proxy.init({layout, width, height, near, far}) -> int   build the static world once; mesh count
//   proxy.resize(width, height)
//   proxy.seek(state, additions)                            apply one frame state and render it
//   proxy.exportWorld() -> {entities, joints}               the harness world.json payload
//   window.proxyReady === true                              the module loaded and the shell is up
//
// `state` is exactly `world.geometry.state_at()` output:
//   {"camera": {"eye": [3], "target": [3], "up": [3], "horizontal_fov": deg},
//    "joints": {name: value},
//    "objects": {entity id: {"position": [3], "quaternion": [4], "exists": bool, "rgba": [4]}}}
// `additions` is the list of harness subject entities the case introduces at runtime, in the same
// shape as world.json entities (id, vertices, indices, position, quaternion, rgba, motion, ...).
//
// Determinism is a hard requirement: no clock, no Math.random, no order dependence between frames.
// The same state renders to the same pixels whatever order frames are asked for, which is what
// lets a proxy be re-rendered after a repair and compared.
//
// Geometry, materials and lighting live in the scene module's ./world.js (buildWorld(layout) ->
// THREE.Object3D with userData.meta and optional userData.joints). This file has no scene
// vocabulary of its own.
import * as THREE from './vendor/three.module.js';
import { buildWorld } from './world.js';

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

// A material is a scene's own choice; `rgba[3] < 1` is how the harness marks translucency, so the
// shell honours it for the entities it builds itself (the runtime additions).
const TRANSLUCENT = 0.999;

const shell = {
  version: 1,
  renderer: null, scene: null, camera: null, world: null, cfg: null,
  subjects: new Map(),          // entity id -> Mesh, for the objects the case introduces at runtime
  entities: new Map(),          // native mesh and its immutable authored world transform
  exported: null,
};

function requireWorld() {
  if (!shell.world) throw new Error('proxy page: init() has not run');
}

function init(cfg) {
  if (shell.world) throw new Error('proxy page: init() called twice');
  shell.cfg = cfg;
  const renderer = new THREE.WebGLRenderer({ antialias: cfg.quality !== 'fast', preserveDrawingBuffer: true });
  renderer.setSize(cfg.width, cfg.height);
  renderer.setPixelRatio(1);
  renderer.shadowMap.enabled = cfg.quality !== 'fast';
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  document.body.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(50, cfg.width / cfg.height, cfg.near, cfg.far);

  const world = buildWorld(cfg.layout);
  if (!world || !world.isObject3D) throw new Error('world.js buildWorld() must return a THREE object');
  if (!world.userData.meta) throw new Error('world.js must set userData.meta = {"<mesh name>": {scope, collision, motion}}');
  scene.add(world);

  // The scene's own look is the scene's business: `world.js` may set `userData.view` to declare how
  // its world is lit and framed, and the shell adds nothing on top of it. The default below is only
  // for a module that declares nothing, so that a world.js which merely describes geometry still
  // renders something a reviewer can read. It is deliberately a flat, neutral two-light setup: an
  // outdoor sun on an indoor scene is what the default must NOT be.
  const view = world.userData.view || {};
  scene.background = new THREE.Color(...(view.background || [0.78, 0.83, 0.87]));
  if (view.fog) scene.fog = new THREE.Fog(new THREE.Color(...view.fog.color), view.fog.near, view.fog.far);
  renderer.toneMapping = view.tone_mapping === false ? THREE.NoToneMapping : THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = view.exposure ?? 1.0;
  if (view.lights) {
    for (const light of view.lights) scene.add(makeLight(scene, light));
  } else if (view.lights !== false) {
    const key = new THREE.DirectionalLight('#ffffff', 1.8);
    key.position.set(-3, -4, 8);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    Object.assign(key.shadow.camera, { left: -12, right: 12, top: 12, bottom: -12, near: 0.1, far: 60 });
    key.shadow.bias = -0.0005;
    key.shadow.normalBias = 0.02;
    scene.add(key);
    scene.add(new THREE.AmbientLight('#ffffff', 0.9));
  }

  Object.assign(shell, { renderer, scene, camera, world });
  exportWorld(); // Capture the rest geometry before any seek changes a mesh.
  return Object.keys(world.userData.meta).length;
}

// One entry of `world.userData.view.lights`: a THREE light description, not a scene description, so
// the shell needs no vocabulary of its own to honour it. The one wrinkle is that THREE's light
// constructors do not agree on argument order (hemisphere takes its intensity last), which is why
// this builds each type explicitly rather than calling a shared constructor.
const LIGHT_TYPES = { directional: THREE.DirectionalLight, ambient: THREE.AmbientLight,
                      hemisphere: THREE.HemisphereLight, point: THREE.PointLight };

function makeLight(scene, spec) {
  const Type = LIGHT_TYPES[spec.type];
  if (!Type) throw new Error(`world.js view.lights: unknown light type ${spec.type}`);
  const color = new THREE.Color(...spec.color);
  const intensity = spec.intensity ?? 1.0;
  let light;
  if (spec.type === "hemisphere") {
    light = new Type(color, new THREE.Color(...(spec.ground_color || [0.1, 0.1, 0.1])), intensity);
  } else {
    light = new Type(color, intensity);
  }
  if (spec.position) light.position.fromArray(spec.position);
  if (spec.target) {
    light.target.position.fromArray(spec.target);
    scene.add(light.target);
  }
  if (spec.cast_shadow) {
    light.castShadow = true;
    light.shadow.mapSize.set(spec.shadow_map_size ?? 2048, spec.shadow_map_size ?? 2048);
    if (spec.shadow_camera) Object.assign(light.shadow.camera, spec.shadow_camera);
    light.shadow.bias = spec.shadow_bias ?? -0.0005;
    light.shadow.normalBias = spec.shadow_normal_bias ?? 0.02;
  }
  return light;
}

function resize(width, height) {
  requireWorld();
  if (shell.targets) {
    for (const target of shell.targets.values()) target.dispose();
    shell.targets.clear();
  }
  shell.renderer.setSize(width, height);
}

function subjectMesh(e) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(e.vertices.flat(), 3));
  geometry.setIndex(e.indices);
  geometry.computeVertexNormals();
  const [r, g, b, a] = e.rgba;
  const material = new THREE.MeshStandardMaterial({ roughness: 0.8, metalness: 0.0 });
  material.color.setRGB(r, g, b, THREE.SRGBColorSpace);
  if (a < TRANSLUCENT) {
    material.transparent = true;
    material.opacity = a;
    material.depthWrite = false;                            // same visibility rule as the alpha proxy
  }
  const mesh = new THREE.Mesh(geometry, material);
  mesh.castShadow = mesh.receiveShadow = true;
  mesh.name = e.id;
  shell.scene.add(mesh);
  shell.subjects.set(e.id, mesh);
}

function setCamera(c) {
  shell.camera.position.fromArray(c.eye);
  shell.camera.up.fromArray(c.up || [0, 0, 1]);
  shell.camera.lookAt(new THREE.Vector3(...c.target));
  // The harness states a horizontal field of view; a Three camera takes a vertical one.
  const canvas = shell.renderer.domElement;
  const aspect = canvas.width / canvas.height;
  shell.camera.aspect = aspect;
  shell.camera.fov = THREE.MathUtils.radToDeg(
    2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(c.horizontal_fov) / 2) / aspect));
  shell.camera.updateProjectionMatrix();
}

function seek(state, additions) {
  requireWorld();
  for (const e of additions || []) if (!shell.subjects.has(e.id)) subjectMesh(e);
  setCamera(state.camera);
  // state_at is the sole joint/track evaluator. Applying a joint node as well would
  // transform its children twice. Exported vertices already include authored rotations
  // and scale, so pose the original geometry by delta * authoredMatrixWorld.
  for (const [id, entry] of shell.entities) {
    if (state.delta && !Object.hasOwn(state.objects || {}, id)) continue;
    const { mesh, authored, center, material } = entry;
    const object = (state.objects || {})[id];
    mesh.visible = object ? !!object.exists : entry.visible;
    const delta = new THREE.Matrix4();
    if (object) {
      delta.compose(new THREE.Vector3(...object.position),
                    new THREE.Quaternion(...object.quaternion), new THREE.Vector3(1, 1, 1));
      delta.multiply(new THREE.Matrix4().makeTranslation(-center.x, -center.y, -center.z));
    }
    const desired = delta.multiply(authored);
    mesh.parent.updateWorldMatrix(true, false);
    mesh.matrix.copy(mesh.parent.matrixWorld).invert().multiply(desired);
    mesh.matrixAutoUpdate = false;
    mesh.updateMatrixWorld(true);
    mesh.material.color.copy(material.color);
    mesh.material.opacity = material.opacity;
    mesh.material.transparent = material.transparent;
    mesh.material.depthWrite = material.depthWrite;
    if (object && object.rgba) {
      const rgba = object.rgba;
      mesh.material.color.setRGB(rgba[0], rgba[1], rgba[2], THREE.SRGBColorSpace);
      mesh.material.opacity = rgba[3];
      mesh.material.transparent = rgba[3] < TRANSLUCENT;
      mesh.material.depthWrite = rgba[3] >= TRANSLUCENT;
    }
  }
  for (const [id, mesh] of shell.subjects) {
    if (state.delta && !Object.hasOwn(state.objects || {}, id)) continue;
    const object = (state.objects || {})[id];
    if (!object) { mesh.visible = false; continue; }
    mesh.visible = !!object.exists;
    mesh.position.fromArray(object.position);
    mesh.quaternion.fromArray(object.quaternion);
    if (object.rgba) {
      mesh.material.color.setRGB(object.rgba[0], object.rgba[1], object.rgba[2], THREE.SRGBColorSpace);
      const alpha = object.rgba[3];
      mesh.material.transparent = alpha < TRANSLUCENT;
      mesh.material.opacity = alpha;
      mesh.material.depthWrite = alpha >= TRANSLUCENT;
    }
  }
  shell.renderer.render(shell.scene, shell.camera);
  return true;
}

function resetRuntime() {
  requireWorld();
  for (const mesh of shell.subjects.values()) {
    if (shell.ids) shell.ids.delete(mesh);
    if (mesh.userData.idMaterials) for (const material of mesh.userData.idMaterials.values()) material.dispose();
    mesh.removeFromParent();
    mesh.geometry.dispose();
    mesh.material.dispose();
  }
  shell.subjects.clear();
  // A full seek with no overrides restores every native authored transform and material.
  seek({camera: {eye: [0,0,1], target: [0,1,1], horizontal_fov: 50}, joints: {}, objects: {}}, []);
}

function exportWorld() {
  requireWorld();
  if (shell.exported) return shell.exported;
  const world = shell.world;
  world.updateMatrixWorld(true);
  // Refuse mechanical faults before expanding and serializing millions of coordinates.
  // This is the same per-entity ABI limit the harness validates after export.
  const ids = new Set();
  const problems = [];
  world.traverse((mesh) => {
    if (!mesh.isMesh) return;
    if (ids.has(mesh.name)) problems.push(`Duplicate entity id: ${mesh.name}`);
    ids.add(mesh.name);
    if (mesh.isInstancedMesh) problems.push(`${mesh.name}: InstancedMesh export is unsupported; use low-poly Mesh geometry`);
    const geometry = mesh.geometry;
    const triangles = (geometry.index ? geometry.index.count : geometry.attributes.position.count) / 3;
    if (triangles > 30000) problems.push(`${mesh.name}: ${triangles} triangles in one entity; the renderer takes 30000`);
  });
  if (problems.length) throw new Error(problems.join('\n'));
  const entities = [];
  const meta = world.userData.meta || {};
  const point = new THREE.Vector3();
  world.traverse((mesh) => {
    if (!mesh.isMesh) return;
    const position = mesh.geometry.attributes.position;
    const index = mesh.geometry.index;
    const box = new THREE.Box3();
    for (let i = 0; i < position.count; i++) {
      box.expandByPoint(point.fromBufferAttribute(position, i).applyMatrix4(mesh.matrixWorld));
    }
    const center = box.getCenter(new THREE.Vector3());
    // Local vertices around the mesh's own centre and a world position: the same split the
    // program route uses, so the collision probe and every world.json check read it the same way.
    const vertices = new Array(position.count);
    for (let i = 0; i < position.count; i++) {
      point.fromBufferAttribute(position, i).applyMatrix4(mesh.matrixWorld).sub(center);
      vertices[i] = [+point.x.toFixed(4), +point.y.toFixed(4), +point.z.toFixed(4)];
    }
    // Isolate per-entity color changes when authored meshes share a material.
    mesh.material = mesh.material.clone();
    shell.entities.set(mesh.name, {mesh, authored: mesh.matrixWorld.clone(),
      center: new THREE.Vector3(...center.toArray().map(x => +x.toFixed(4))),
      material: {color: mesh.material.color.clone(), opacity: mesh.material.opacity,
        transparent: mesh.material.transparent, depthWrite: mesh.material.depthWrite},
      visible: mesh.visible});
    const color = mesh.material.color.clone().convertLinearToSRGB();
    const info = meta[mesh.name] || {};
    entities.push({
      ...info, // JSON metadata is retained; the actual mesh fields below cannot be overridden.
      id: mesh.name,
      vertices,
      indices: index ? Array.from(index.array) : [...Array(position.count).keys()],
      position: center.toArray().map((x) => +x.toFixed(4)),
      quaternion: [0, 0, 0, 1],
      rgba: [+color.r.toFixed(4), +color.g.toFixed(4), +color.b.toFixed(4), 1],
      motion: info.motion || 'fixed',
      parent: Object.hasOwn(info, 'parent') ? info.parent : mesh.name.split('/')[0],
      collision: info.collision !== false,
      scope: info.scope || 'observed',
    });
  });
  const joints = {};
  for (const [name, joint] of Object.entries(world.userData.joints || {})) {
    const { node, ...rest } = joint;                          // the THREE node is not part of the payload
    joints[name] = rest;
  }
  shell.exported = { entities, joints };
  return shell.exported;
}

// ------------------------------------------------------------------ check passes
//
// The program-decidable checks (`proxy/render.py`: holes, a lower frame edge that sees no ground,
// per-frame visibility, metric depth and semantic ids) need a depth buffer and a per-entity
// segmentation buffer. The pybullet route gets both as part of its frame; here they are extra
// offscreen renders, read back and decoded in Python. They never touch the RGB frame the reviewer
// sees, and only run when a check asks for them.
//
// Depth is the **raw OpenGL depth buffer** (float32, 1.0 = nothing hit), exactly what pybullet
// returns, so `conditions.metric_depth` and the `depth >= 0.99999` unfilled test are shared with no
// threshold of their own. Three's RGBADepthPacking would quantise to 8 bits per channel and lose
// most of the range at distance, which is why this is a float target and a two-line shader.

// Three's Color takes a hex number for a single argument: `new THREE.Color(1)` is 0x000001, not
// white. The depth pass clears to the far plane, which is where "no hit" reads as 1.0.
const UNFILLED = new THREE.Color(1, 1, 1);

function _base64(bytes) {
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function colorBuffer() {
  requireWorld();
  const gl = shell.renderer.getContext();
  const canvas = shell.renderer.domElement;
  const pixels = new Uint8Array(canvas.width * canvas.height * 4);
  gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
  return _base64(pixels);
}

// Every mesh of the scene plus the runtime subjects, in traversal order. The id pass and the id
// table are both built from this one function, so they cannot disagree.
function _allMeshes() {
  const meshes = [];
  shell.world.traverse((object) => { if (object.isMesh) meshes.push(object); });
  for (const mesh of shell.subjects.values()) meshes.push(mesh);
  return meshes;
}

// One offscreen pass: background and fog off (the checks read the world, not the backdrop), an
// optional material swap, and the raw buffer back. It restores everything it touched, including
// when the render throws.
function _pass(width, height, { material = null, clear, swap = null, restore = null,
                                type = THREE.UnsignedByteType } = {}) {
  requireWorld();
  const background = shell.scene.background;
  const fog = shell.scene.fog;
  const clearColor = new THREE.Color();
  const clearAlpha = shell.renderer.getClearAlpha();
  shell.renderer.getClearColor(clearColor);
  const swapped = swap ? swap() : null;      // swap(): materials out
  const reuse = shell.cfg.reuse_passes !== false;
  if (!shell.targets) shell.targets = new Map();
  const key = `${width}:${height}:${type}`;
  const target = (reuse && shell.targets.get(key)) || new THREE.WebGLRenderTarget(width, height,
    { format: THREE.RGBAFormat, type, samples: 0, depthBuffer: true });
  if (reuse) shell.targets.set(key, target);
  target.texture.colorSpace = THREE.NoColorSpace;      // raw buffer out, no output encoding
  try {
    shell.scene.background = null;
    shell.scene.fog = null;
    shell.scene.overrideMaterial = material;
    shell.renderer.setClearColor(clear, 1.0);
    shell.renderer.setRenderTarget(target);
    shell.renderer.render(shell.scene, shell.camera);
    const Buffer = type === THREE.FloatType ? Float32Array : Uint8Array;
    const bytes = new Buffer(width * height * 4);
    shell.renderer.readRenderTargetPixels(target, 0, 0, width, height, bytes);
    return bytes;
  } finally {
    if (swapped) restore(swapped);           // restore(saved): the same materials back
    shell.scene.overrideMaterial = null;
    shell.scene.background = background;
    shell.scene.fog = fog;
    shell.renderer.setClearColor(clearColor, clearAlpha);
    shell.renderer.setRenderTarget(null);
    if (!reuse) target.dispose();
    // Offscreen passes leave the preserved canvas unchanged. Legacy mode retains its repaint
    // for paired replay comparisons; the reused path keeps the existing color frame.
    if (!reuse) shell.renderer.render(shell.scene, shell.camera);
  }
}

// A float depth target the checks can read: R = the fragment's window-space depth. Rows come back
// bottom-up, like every WebGL readback; the Python side flips them.
function _sidedMaterials(original, cache, create) {
  const select = material => {
    const side = material.side;
    if (!cache.has(side)) cache.set(side, create(side));
    return cache.get(side);
  };
  return Array.isArray(original) ? original.map(select) : select(original);
}

function depthBuffer(width, height, camera) {
  if (camera) setCamera(camera);
  const reuse = shell.cfg.reuse_passes !== false;
  const materials = (reuse && shell.depthMaterials) || new Map();
  const create = side => new THREE.ShaderMaterial({
    side,
    vertexShader: 'void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    // A degenerate fragment can have undefined depth. Keep the valid surface behind it.
    fragmentShader: `void main() {
      if (isnan(gl_FragCoord.z)) discard;
      gl_FragColor = vec4(gl_FragCoord.z, 0.0, 0.0, 1.0);
    }`,
    fog: false, toneMapped: false,
  });
  if (reuse) shell.depthMaterials = materials;
  const swap = () => _allMeshes().map(mesh => {
    const original = mesh.material;
    mesh.material = _sidedMaterials(original, materials, create);
    return [mesh, original];
  });
  const restore = saved => { for (const [mesh, original] of saved) mesh.material = original; };
  try {
    const values = _pass(width, height, { swap, restore, clear: UNFILLED, type: THREE.FloatType });
    if (reuse) {
      const depth = new Float32Array(width * height);
      for (let i = 0; i < depth.length; i++) depth[i] = values[i * 4];
      return _base64(new Uint8Array(depth.buffer));
    }
    return _base64(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
  } finally {
    if (!reuse) for (const material of materials.values()) material.dispose();
  }
}

// A segmentation frame: each mesh painted with its own id, plus the id table to decode it with.
// Ids live in the low colour bytes; id n paints (r, g, b) = (n & 255, (n >> 8) & 255, (n >> 16) & 255).
function idBuffer(width, height) {
  if (!shell.ids) shell.ids = new Map();
  let next = 0;
  for (const index of shell.ids.values()) next = Math.max(next, index);
  for (const mesh of _allMeshes()) {
    if (shell.ids.has(mesh)) continue;
    next += 1;
    shell.ids.set(mesh, next);
    mesh.userData.idMaterials = new Map();
  }
  // Paint every mesh with its id for the pass and put the scene's own materials back afterwards.
  const swap = () => {
    const saved = [];
    for (const mesh of _allMeshes()) {
      saved.push([mesh, mesh.material]);
      const index = shell.ids.get(mesh);
      mesh.material = _sidedMaterials(mesh.material, mesh.userData.idMaterials, side => new THREE.ShaderMaterial({
        side,
        uniforms: { idColor: { value: new THREE.Vector3(index & 255, (index >> 8) & 255, (index >> 16) & 255) } },
        vertexShader: 'uniform vec3 idColor;\nvarying vec3 vId;\nvoid main() { vId = idColor;\n' +
                      '  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
        fragmentShader: `varying vec3 vId;
          void main() {
            if (isnan(gl_FragCoord.z)) discard;
            gl_FragColor = vec4(vId / 255.0, 1.0);
          }`,
        toneMapped: false, fog: false,
      }));
    }
    return saved;
  };
  const restore = (saved) => { for (const [mesh, previous] of saved) mesh.material = previous; };
  const bytes = _pass(width, height, { clear: new THREE.Color(0, 0, 0, 1), swap, restore });
  const table = {};
  for (const [mesh, index] of shell.ids) table[mesh.name] = index;
  if (shell.cfg.reuse_passes !== false && next < 65536) {
    const packed = new Uint8Array(width * height * 2);
    for (let i = 0; i < width * height; i++) {
      packed[i * 2] = bytes[i * 4];
      packed[i * 2 + 1] = bytes[i * 4 + 1];
    }
    return { packed: _base64(packed), format: 'uint16-le', ids: table };
  }
  return { packed: _base64(bytes), ids: table };
}

window.proxy = { init, resize, seek, resetRuntime, exportWorld, depthBuffer, idBuffer, colorBuffer };
window.proxyReady = true;
