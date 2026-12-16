import * as T from '/vendor/three.module.js';

const vec = (xyz) => new T.Vector3().fromArray(xyz);
const rad = T.MathUtils.degToRad;
const deg = T.MathUtils.radToDeg;

// Bake each entity's posed transform once. One draw call per opacity instead
// of one per entity matters on scenes with thousands of leaves and trim pieces.
function scenery(entities) {
  const root = new T.Group();
  const batches = new Map();
  for (const e of entities) {
    const alpha = e.rgba[3] ?? 1;
    if (!alpha || e.exists === false) continue;
    if (!batches.has(alpha)) batches.set(alpha, []);
    batches.get(alpha).push(e);
  }
  for (const [opacity, batch] of batches) {
    const length = batch.reduce((n, e) => n + e.vertices.length, 0);
    const xyz = new Float32Array(length * 3);
    const rgb = new Float32Array(length * 3);
    const indices = [];
    const v = new T.Vector3();
    let start = 0;
    for (const e of batch) {
      const q = new T.Quaternion().fromArray(e.quaternion ?? [0, 0, 0, 1]);
      const p = vec(e.position);
      const color = new T.Color().setRGB(...e.rgba.slice(0, 3), T.SRGBColorSpace);
      for (const index of e.indices) indices.push(start + index);
      for (const point of e.vertices) {
        v.fromArray(point).applyQuaternion(q).add(p).toArray(xyz, start * 3);
        color.toArray(rgb, start++ * 3);
      }
    }
    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position', new T.BufferAttribute(xyz, 3));
    geometry.setAttribute('color', new T.BufferAttribute(rgb, 3));
    geometry.setIndex(indices);
    const material = new T.MeshStandardMaterial({
      vertexColors: true, flatShading: true, side: T.DoubleSide,
      opacity, transparent: opacity < 1, depthWrite: opacity === 1,
    });
    const mesh = new T.Mesh(geometry, material);
    mesh.castShadow = mesh.receiveShadow = opacity === 1;
    root.add(mesh);
  }
  return root;
}

function partMesh(e) {
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute(e.vertices.flat(), 3));
  geometry.setIndex(e.indices);
  const mesh = new T.Mesh(geometry, new T.MeshStandardMaterial({flatShading:true, side:T.DoubleSide}));
  poseMesh(mesh, e, e.rgba);
  return mesh;
}

function poseMesh(mesh, pose, color) {
  mesh.visible = pose.exists !== false;
  mesh.position.fromArray(pose.position);
  mesh.quaternion.fromArray(pose.quaternion ?? [0,0,0,1]);
  const [r,g,b,a=1] = pose.rgba ?? color;
  mesh.material.color.setRGB(r,g,b,T.SRGBColorSpace);
  mesh.material.opacity = a;
  mesh.material.transparent = a < 1;
  mesh.material.depthWrite = a === 1;
}

// Saved parts are in world space. Keep their exact endpoint transforms at rest.
// The temporary swing during WASD never writes to the saved pose.
function actorMesh(subject, template) {
  const root = new T.Group();
  const height = subject.height;
  const limbs = new Map();
  if (subject.parts) {
    root.position.fromArray(subject.position);
    root.rotation.z = rad(subject.yaw_deg || 0);
  }
  for (const part of subject.parts ?? template) {
    const mesh = partMesh(part);
    const joint = /-(left|right)-(arm|leg|thigh|shin|foot)$/.exec(part.id);
    if (!joint) {
      root.attach(mesh);
      continue;
    }
    const arm = joint[2] === 'arm';
    const key = joint[1] + (arm ? '-arm' : '-leg');
    if (!limbs.has(key)) {
      const pivot = new T.Group();
      pivot.position.z = height * (arm ? .76 : .50);
      root.add(pivot);
      limbs.set(key, {pivot, sign:(joint[1] === 'left' ? -1 : 1) * (arm ? -.32 : .40)});
    }
    limbs.get(key).pivot.attach(mesh);
  }
  root.position.fromArray(subject.position);
  root.rotation.z = rad(subject.yaw_deg || 0);
  function pose(distance = 0, walking = false) {
    for (const {pivot, sign} of limbs.values()) {
      pivot.rotation.x = walking ? sign * Math.cos(distance * 4.8) : 0;
    }
  }
  return {root, pose, height};
}

export function createViewport(canvas, changed) {
  const renderer = new T.WebGLRenderer({canvas, antialias: true});
  const camera = new T.PerspectiveCamera(50, 1, .025, 500);
  const scene = new T.Scene();
  scene.background = new T.Color(0xc5d9e4);
  const sun = new T.DirectionalLight(0xfff2dd, 1.7);
  sun.position.set(-3, -4, 8);
  const sky = new T.HemisphereLight(0xecf4ff, 0xd6bda8, 1.46);
  sky.position.set(0, 0, 1);
  // Limit the overhead light to a neighbourhood below the ceiling. The
  // static scene shadow map is refreshed once, never on camera movement.
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.autoUpdate = false;
  renderer.shadowMap.type = T.PCFSoftShadowMap;
  const overhead = new T.DirectionalLight(0xfff8ee, 1.5);
  overhead.castShadow = true;
  overhead.shadow.mapSize.set(1536, 1536);
  overhead.shadow.bias = -.0003;
  overhead.shadow.normalBias = .018;
  Object.assign(overhead.shadow.camera, {left:-9, right:9, top:9, bottom:-9, near:.03, far:16});
  scene.add(sun, sky, overhead, overhead.target);
  let world, stage, person, id, yaw, pitch, focus, distance, walking;
  let mode = 'camera', drag = null;
  const actors = new Map();
  let draft;
  const labels = document.querySelector('#labels'), clock = document.querySelector('#time');
  const keys = new Set();
  const target = new T.Vector3();

  function draw() {
    if (!world) return;
    renderer.render(scene, draft?.camera ?? camera);
    if (draft) return;
    for (const [key, actor] of actors) {
      const point = actor.root.position.clone();
      point.z += (actor.seated ? .84 : 1.07) * actor.height;
      point.project(camera);
      actor.label.hidden = actors.size < 2 || Math.abs(point.x) > .90 || Math.abs(point.y) > .94 || Math.abs(point.z) > 1;
      actor.label.classList.toggle('selected', key === id);
      actor.label.style.left = (1 + point.x) * 50 + '%';
      actor.label.style.top = (1 - point.y) * 50 + '%';
    }
  }
  function size() {
    const {clientWidth: w, clientHeight: h} = canvas;
    if (!world || !w || !h) return;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, draft ? 800 / w : 1.5));
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    if (draft) return seekDraft(true);
    setLens(camera, world.camera.horizontal_fov);
    draw();
  }
  new ResizeObserver(size).observe(canvas);

  function setLens(cam, fov) {
    cam.fov = deg(2 * Math.atan(Math.tan(rad(fov / 2)) / cam.aspect));
    cam.updateProjectionMatrix();
    document.querySelector('#lens').textContent = fov.toFixed(1) + '°';
  }

  function setCamera() {
    const c = world.camera;
    camera.position.fromArray(c.eye);
    camera.up.fromArray(c.up ?? [0, 0, 1]);
    target.fromArray(c.target);
    camera.lookAt(target);
    const delta = target.clone().sub(camera.position);
    focus = delta.length();
    yaw = Math.atan2(-delta.x, delta.y);
    pitch = Math.asin(delta.z / focus);
  }

  function addPerson(subjectId, subject) {
    const seated = subject.posture === 'seated';
    const actor = actorMesh(subject, world.new_person);
    stage.add(actor.root);
    const label = document.createElement('span');
    label.textContent = subjectId;
    labels.append(label);
    actors.set(subjectId, {...actor, seated, label});
  }

  function select(subjectId) {
    keys.clear();
    person?.pose();
    walking = false;
    distance = 0;
    id = subjectId;
    person = actors.get(id);
    if (!person || person.seated) mode = 'camera';
    draw();
  }

  function dispose(group) {
    scene.remove(group);
    group.traverse(node => {
      node.geometry?.dispose();
      node.material?.dispose();
    });
  }

  // Keep the editable camera and cast intact while the unverified draft plays.
  function playDraft(data) {
    const root = scenery(data.fixed);
    const meshes = data.meshes.map(partMesh);
    for (const mesh of meshes) root.add(mesh);
    draft = {root, meshes, colors:data.meshes.map(e => e.rgba), camera:camera.clone(),
      frames:data.frames, duration:data.duration, start:performance.now(), clock:clock.textContent};
    scene.add(root);
    stage.visible = false;
    labels.hidden = true;
    size();
  }

  function seekDraft(resized = false) {
    const {frames, camera:cam, meshes, start, duration} = draft;
    const elapsed = (performance.now() - start) / 1000;
    const index = Math.min(frames.length - 1, Math.floor(elapsed / duration * frames.length));
    if (!resized && draft.index === index) return;
    draft.index = index;
    const {camera:c, poses} = frames[index];
    cam.aspect = camera.aspect;
    setLens(cam, c.horizontal_fov);
    clock.textContent = 'Draft · ' + (duration * index / (frames.length - 1)).toFixed(1) + 's';
    cam.position.fromArray(c.eye);
    cam.up.fromArray(c.up);
    cam.lookAt(...c.target);
    meshes.forEach((mesh, i) => poseMesh(mesh, poses[i], draft.colors[i]));
    draw();
  }

  function stopDraft() {
    if (!draft) return;
    clock.textContent = draft.clock;
    dispose(draft.root);
    draft = null;
    labels.hidden = false;
    stage.visible = true;
    size();
  }

  function load(data) {
    keys.clear();
    if (stage) dispose(stage);
    world = data;
    stage = scenery(data.entities);
    scene.add(stage);
    mode = 'camera';
    actors.clear();
    labels.replaceChildren();
    person = null;
    setCamera();
    overhead.position.copy(camera.position).add(new T.Vector3(-.45, -.25, .87));
    overhead.target.position.copy(camera.position).z -= 1.6;
    renderer.shadowMap.needsUpdate = true;
    for (const [key, value] of Object.entries(data.subjects ?? {})) {
      if (value.kind === 'person') addPerson(key, value);
    }
    select(actors.has(id) ? id : actors.size === 1 ? actors.keys().next().value : undefined);
    size();
  }

  function control(next) {
    keys.clear();
    if (next === 'person' && !person) {
      const ahead = camera.position.clone().add(new T.Vector3(-Math.sin(yaw), Math.cos(yaw), 0).multiplyScalar(2.5));
      ahead.z -= 1.5;
      let n = 1;
      while (world.reserved_ids.includes('person_' + String(n).padStart(2, '0'))) n++;
      const nextId = 'person_' + String(n).padStart(2, '0');
      addPerson(nextId, {position: world.actor_site || ahead.toArray(), height: world.person_height, yaw_deg: deg(yaw)});
      select(nextId);
    }
    mode = next;
    draw();
  }

  function resetPerson() {
    if (person.seated) return;
    const prior = world.subjects[id];
    person.root.position.fromArray(prior.position);
    person.root.rotation.z = rad(prior.yaw_deg || 0);
    person.pose();
    distance = 0;
    draw();
  }

  function sample(t) {
    const frame = {t, eye: camera.position.toArray(), target: target.toArray()};
    if (person && !person.seated) {
      frame.position = person.root.position.toArray();
      frame.yaw_deg = deg(person.root.rotation.z);
    }
    return frame;
  }

  function move(dt) {
    if (draft && !keys.size) return seekDraft();
    if (!keys.size) {
      if (walking) {
        person.pose();
        walking = false;
        draw();
      }
      return;
    }
    const input = (a, b) => Number(keys.has(a)) - Number(keys.has(b));
    const dir = new T.Vector3(input('d', 'a'), input('w', 's'), mode === 'camera' ? input('e', 'q') : 0);
    if (!dir.lengthSq()) return;
    changed(mode === 'person');
    dir.normalize().applyAxisAngle(new T.Vector3(0, 0, 1), yaw).multiplyScalar(dt * 1.3);
    if (mode === 'camera') {
      camera.position.add(dir);
      target.add(dir);
    } else {
      person.root.position.add(dir);
      person.root.rotation.z = Math.atan2(-dir.x, dir.y);
      distance += dir.length();
      walking = true;
      person.pose(distance, true);
    }
    draw();
  }

  canvas.onpointerdown = event => {
    if (!world || drag || event.button !== 0) return;
    canvas.focus();
    canvas.setPointerCapture(event.pointerId);
    drag = event;
  };
  canvas.onlostpointercapture = () => { drag = null; };
  canvas.onpointermove = event => {
    if (event.pointerId !== drag?.pointerId) return;
    changed();
    const scale = rad(world.camera.horizontal_fov) / canvas.clientWidth;
    yaw -= (event.clientX - drag.clientX) * scale;
    pitch = T.MathUtils.clamp(pitch - (event.clientY - drag.clientY) * scale, -1.52, 1.52);
    drag = event;
    target.set(-Math.sin(yaw) * Math.cos(pitch), Math.cos(yaw) * Math.cos(pitch), Math.sin(pitch))
      .multiplyScalar(focus).add(camera.position);
    camera.lookAt(target);
    draw();
  };
  return {load, playDraft, stopDraft, control, select, keys, sample, move, resetPerson,
    get mode() {return mode;},
    get subject() {return id;},
    get seated() {return person?.seated;},
    get hasPerson() {return Boolean(person);},
    get added() {return person && !Object.hasOwn(world.subjects, id);},
  };
}
