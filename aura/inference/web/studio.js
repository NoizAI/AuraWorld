import {createViewport} from './viewport.js';

const $ = selector => document.querySelector(selector);
const icons = {
  cube: 'M12 2 22 7v10l-10 5-10-5V7z M2 7l10 5 10-5M12 12v10',
  film: 'M2 4h20v16H2zM6 4v16M18 4v16M2 9h4m12 0h4M2 15h4m12 0h4',
  play: 'M6 3l15 9-15 9z',
  history: 'M3 4v6h6M3 10a9 9 0 1 1 2 8M12 7v6l3 2',
  down: 'M6 9l6 6 6-6',
  camera: 'M4 6h10q2 0 2 2v8q0 2-2 2H4q-2 0-2-2V8q0-2 2-2zM16 10l6-4v12l-6-4',
  user: 'M12 3a4 4 0 1 1 0 8 4 4 0 1 1 0-8M4 21a8 7 0 0 1 16 0',
  mouse: 'M5 9a7 7 0 1 1 14 0v6a7 7 0 1 1-14 0zM12 6v4',
  close: 'M6 6l12 12M6 18 18 6',
  branch: 'M6 3v12M6 21a3 3 0 1 1 0-6 3 3 0 1 1 0 6M18 9a3 3 0 1 1 0-6 3 3 0 1 1 0 6M18 9q0 7-9 8',
  download: 'M3 16v5h18v-5M12 3v12m-5-5 5 5 5-5',
  reset: 'M3 4v6h6M3 10a9 9 0 1 1 2 8',
  expand: 'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
  image: 'M20 13v7H3V4h10M3 17l5-5 4 4 3-3 5 5M19 2v8m-4-4h8M8 7v1',
  arrow: 'M3 12h17m-7-7 7 7-7 7',
};
for (const node of document.querySelectorAll('[data-icon]')) {
  node.outerHTML = `<svg aria-hidden="true" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none"><path d="${icons[node.dataset.icon]}"/></svg>`;
}

const canvas = $('canvas'), movie = $('video'), prompt = $('textarea');
let status, world, base, selected, view = 'live';
let loading = false, pending = false, noticeTimer;
let followJob = false, revision = 0;
let frames = [], started = null, lastTick = 0;

function message(text, ms = 5500) {
  clearTimeout(noticeTimer);
  $('#notice').hidden = !text;
  $('#notice').textContent = text;
  if (ms) noticeTimer = setTimeout(() => $('#notice').hidden = true, ms);
}
function edit() {
  viewport.stopDraft();
  followJob = false;
}
prompt.oninput = edit;
function onMove(personMoving) {
  // A persistent actor always starts at the previous take's endpoint.
  if (personMoving && !viewport.added && started === null) {
    $('#record').click();
    return;
  }
  edit();
  if (frames.length && started === null) {
    $('#clear').click();
    message('New position set. Record again to capture a path.', 2200);
  }
}
let viewport;
try {
  viewport = createViewport(canvas, onMove);
} catch (error) {
  message('WebGL could not start. Enable hardware acceleration and reload this page.', 0);
  throw error;
}

async function api(path, payload) {
  const response = await fetch('/api/' + path, payload && {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload),
  });
  const data = await response.json();
  if (!response.ok || data.error) throw new Error(data.error || response.statusText);
  return data;
}
const label = id => id === 'initial' ? 'Initial' : 'Take ' + id;
const duration = () => status.frames / status.fps;
const active = () => pending || (status?.job && !status.job.done);
const live = () => view === 'live' && world && !loading;

const inspector = $('#inspector');
$('#details').onclick = () => {
  const open = inspector.classList.toggle('open');
  $('#details').setAttribute('aria-expanded', open);
};

let inspected, recent;
function showState(id) {
  if (!id || id === inspected) return;
  inspected = id;
  const row = status.history.find(r => r.id === id);
  $('#lineage').textContent = row ? label(id) + ' from ' + label(row.parent) : 'Original scene';
  for (const key of ['stateTime', 'cast', 'timers']) $('#' + key).replaceChildren();
  api('state?step=' + encodeURIComponent(id)).then(state => {
    if (id !== inspected) return;
    $('#stateTime').textContent = state.seconds.toFixed(2) + ' s';
    for (const person of state.subjects) {
      const item = document.createElement('div'), dot = document.createElement('i');
      if (person.color) dot.style.background = 'rgb(' + person.color.map(v => Math.round(v * 255)).join(',') + ')';
      const info = document.createElement('small');
      info.textContent = person.posture + (person.reference ? ' · Reference attached' : ' · No reference');
      if (person.reference) info.title = 'Identity SHA-256  ' + person.reference;
      if (person.position) item.title = 'XYZ  ' + person.position.map(v => v.toFixed(2)).join(', ');
      item.append(dot, person.id, info);
      $('#cast').append(item);
    }
    for (const [name, timer] of Object.entries(state.processes)) {
      const item = document.createElement('div');
      item.textContent = name + (timer.active ? ' on' : ' off') + ' · ' + timer.accumulated_s.toFixed(1) + ' s total';
      $('#timers').append(item);
    }
  }).catch(error => {
    if (id === inspected) {
      inspected = null;
      $('#stateTime').textContent = error.message;
    }
  });
}

function stages(locked) {
  const id = view === 'live' ? base : selected.id;
  const job = status.job, busy = job && !job.done;
  const output = status.video;
  const building = busy && job.stage === 'proxy' && job.action !== 'adopt';
  const generating = busy && job.stage === 'video';
  $('#live small').textContent = label(base || status.head);
  $('#proxy small').textContent = building ? 'Building…' : selected?.proxy ? 'Play ' + selected.id : 'No take';
  $('#video small').textContent = generating ? (job.phase.startsWith('Waiting') ? 'Waiting' : 'Rendering…')
    : selected?.video ? 'Play ' + selected.id : !status.renderer ? 'No LoRA'
    : job?.error && job.step === selected?.id ? 'Failed' : output.error ? 'Setup needed'
    : building && job.action === 'step' ? 'Queued' : 'Not rendered';
  $('#proxy').classList.toggle('working', Boolean(building));
  $('#video').classList.toggle('working', Boolean(generating));
  $('#saved').textContent = id === status.head ? 'Current' : id === 'initial' ? 'Initial' :
    status.history.find(r => r.id === id)?.adopted ? 'Saved' : 'Preview';
  $('#adapter').textContent = output.lora?.name || 'Proxy only';
  $('#adapter').title = output.round || '';
  const epoch = output.epoch == null ? '' : 'Epoch ' + output.epoch + ' · ';
  $('#device').textContent = output.lora ? epoch + 'GPU ' + output.gpu + ' · ' + output.lora.sha256.slice(0,10) : '';
  const issue = output.error?.startsWith('Missing H3 weights') ? 'Missing H3 weights. Check video.model_dir.' : output.error;
  $('#setup').textContent = !status.renderer ? 'Bind a trained LoRA to enable video.' :
    issue || (generating ? job.phase : selected?.video ? 'Video saved' : 'Video follows a checked proxy.');
  $('#setup').title = output.error || '';
  $('#setup').classList.toggle('warning', Boolean(output.error));
  $('#video').title = $('#setup').textContent;
  $('#render').lastChild.textContent = job?.error && job.step === selected?.id ? 'Retry video' : 'Render video';
  showState(id);
  const latest = status.history.slice(-6);
  const key = [id, status.head, ...latest.map(r => r.video || r.id), locked].join('/');
  if (key === recent) return;
  recent = key;
  $('#strip').replaceChildren();
  for (const row of latest.reverse()) {
    const button = document.createElement('button'), img = new Image(), meta = document.createElement('span');
    img.src = '/media/' + row.id + '/poster.png';
    img.alt = '';
    meta.textContent = label(row.id) + (row.video ? ' · Video' : ' · Proxy');
    const caption = document.createElement('small');
    caption.textContent = row.prompt;
    meta.append(caption);
    button.append(img, meta);
    button.title = row.prompt;
    button.disabled = locked;
    button.setAttribute('aria-current', row.id === id);
    button.onclick = () => {
      edit();
      if (inspector.classList.contains('open')) $('#details').click();
      selected = row;
      switchView(row.video ? 'video' : 'proxy');
    };
    $('#strip').append(button);
  }
}

function controls() {
  const rec = started !== null;
  const locked = rec || loading || pending;
  document.body.classList.toggle('recording', rec);
  for (const name of ['live', 'proxy', 'video']) {
    $('#' + name).setAttribute('aria-pressed', view === name);
    $('#' + name).disabled = locked || (name !== 'live' && !selected?.[name]);
  }
  stages(locked);
  $('#take').textContent = view === 'live' ? base || status.head : selected.id;
  $('#history').disabled = locked;
  $('#modes').hidden = $('#transport').hidden = $('#reset').hidden = view !== 'live';
  $('#review').hidden = view === 'live';
  $('#adopt').hidden = selected?.id === status.head;
  $('#render').hidden = !status.renderer || Boolean(selected?.video);
  $('#branch').disabled = locked;
  $('#camera').setAttribute('aria-pressed', viewport.mode === 'camera');
  $('#person').setAttribute('aria-pressed', viewport.mode === 'person');
  $('#camera').disabled = !live();
  $('#actor').disabled = !live() || locked || Boolean(frames.length) || viewport.added;
  $('#person').disabled = !live() || ($('#actor').value === '' && $('#actor').options.length > 1) || viewport.seated || (rec && !viewport.hasPerson);
  $('input').disabled = Boolean(world && Object.hasOwn(world.subjects, viewport.subject)) || ($('#actor').value === '' && $('#actor').options.length > 1);
  $('#attach').title = $('input').disabled ? 'Choose + Add person to attach a new reference' : 'Attach reference image';
  $('#person span').textContent = viewport.seated ? 'Seated' : viewport.hasPerson ? 'Person' : 'Add person';
  $('#vertical').hidden = viewport.mode !== 'camera';
  $('#record').disabled = !live();
  $('#route').hidden = Boolean(frames.length);
  $('#hold').disabled = !live() || rec;
  $('#reset').disabled = !live() || rec;
  $('#record span:last-child').textContent = rec ? 'Stop' : frames.length ? 'Retake' : 'Record';
  $('#clear').hidden = rec || !frames.length;
  $('#run span').textContent = status.renderer ? 'Generate video' : 'Save proxy';
  for (const button of document.querySelectorAll('#preview,#run,#render,#adopt')) {
    button.disabled = !world || locked || Boolean(active());
  }
  $('#duration').textContent = frames.length && !rec
    ? frames.at(-1).t.toFixed(1) + 's captured' : duration().toFixed(1) + 's';
  const replay = view !== 'live';
  // Keep unsaved paths, images and new people tied to their original workspace.
  $('form').hidden = replay && (Boolean(frames.length) || viewport.added || !$('#attach img').hidden);
  $('#attach').hidden = replay;
  $('#hold').hidden = replay || Boolean(frames.length);
  prompt.placeholder = replay ? 'Continue from ' + label(selected.id) + ' · Enter to send' : 'Describe the next action · Enter to send';
  prompt.hidden = Boolean(frames.length);
  $('#path').hidden = !frames.length;
  $('#path').textContent = rec ? 'Recording movement…' : 'Using recorded movement. Clear the path to use a prompt.';
}

function switchView(name) {
  viewport.keys.clear();
  view = name;
  $('#guides').hidden = canvas.hidden = name !== 'live';
  movie.hidden = name === 'live';
  movie.pause();
  if (movie.hidden) {
    history.replaceState(null, '', base === status.head ? location.pathname : '?from=' + encodeURIComponent(base));
  } else {
    history.replaceState(null, '', '?take=' + encodeURIComponent(selected.id) + (name === 'video' ? '&view=video' : ''));
    movie.src = $('#download').href = selected[name];
    movie.play().catch(() => {}); // Native controls remain available.
  }
  controls();
}
movie.onerror = () => message('Clip unavailable in this browser. Use Download to open it locally.');

async function openWorld(id) {
  loading = true;
  controls();
  message('Loading scene…', 0);
  try {
    const data = await api('world?from=' + encodeURIComponent(id));
    $('#frame').style.setProperty('--ratio', (data.width || 16) / (data.height || 9));
    viewport.load(data);
    world = data;
    reference(null);
    actorOptions();
    base = id;
    clearPath();
    switchView('live');
    message('');
    return true;
  } catch (error) {
    message(error.message, 0);
  } finally {
    loading = false;
    controls();
  }
}

$('#history').onclick = () => {
  $('#list').replaceChildren();
  if (world) {
    const info = document.createElement('p');
    info.id = 'clock';
    const lines = [label(base) + ' · World time ' + world.world_time_s.toFixed(2) + 's'];
    for (const [name, timer] of Object.entries(world.processes)) {
      lines.push(name + ' · ' + (timer.active ? 'Active' : 'Off') + ' · ' +
        timer.accumulated_s.toFixed(2) + 's total');
    }
    info.textContent = lines.join('\n');
    $('#list').append(info);
  }
  for (const row of [...status.history].reverse().concat({id: 'initial'})) {
    const button = document.createElement('button');
    const detail = document.createElement('small');
    detail.textContent = label(row.id) + (row.parent ? '  ·  From ' + label(row.parent) : '') +
      (row.mode === 'agent' ? '  ·  Agent' : row.mode === 'direct' ? '  ·  Direct' : '') +
      (row.video ? '  ·  H3' : row.proxy ? '  ·  Proxy' : '') +
      (status.head === row.id ? '  ·  Current' : row.proxy && !row.adopted ? '  ·  Preview' : '');
    button.append(detail, row.prompt || (row.proxy ? 'Recorded motion' : 'Original scene'));
    button.onclick = () => {
      edit();
      $('dialog').close();
      if (row.proxy) {
        selected = row;
        switchView(row.video ? 'video' : 'proxy');
      } else openWorld(row.id);
    };
    $('#list').append(button);
  }
  $('dialog').showModal();
};
$('#close').onclick = () => $('dialog').close();
$('#branch').onclick = () => {edit(); openWorld(selected.id);};
for (const name of ['live','proxy','video']) $('#' + name).onclick = () => {edit(); switchView(name);};
function actorOptions() {
  const ids = Object.keys(world.subjects);
  const options = ids.map(id => new Option(id, id));
  if (viewport.added) options.push(new Option(viewport.subject, viewport.subject));
  if (ids.length > 1) options.unshift(new Option('Select person', ''));
  options.push(new Option('+ Add person', '+'));
  $('#actor').replaceChildren(...options);
  $('#actor').hidden = !ids.length && !viewport.added;
  $('#actor').value = viewport.subject || (ids.length ? '' : '+');
}

$('#actor').onchange = () => {
  edit();
  const key = $('#actor').value;
  if (key === '+') {
    viewport.select(undefined);
    viewport.control('person');
    actorOptions();
  } else {
    viewport.select(key || undefined);
  }
  controls();
  canvas.focus({preventScroll:true});
};

for (const name of ['camera','person']) {
  $('#' + name).onclick = () => {
    edit();
    if (name === 'person' && !viewport.hasPerson) clearPath();
    viewport.control(name);
    actorOptions();
    controls();
    canvas.focus({preventScroll:true});
  };
}
$('#expand').onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch {
    message('Fullscreen is unavailable in this browser.');
  }
};

function clearPath() {
  frames = [];
  $('#time').textContent = '00:00:00';
  controls();
}
$('#clear').onclick = () => {
  edit();
  if (viewport.hasPerson && !viewport.added) viewport.resetPerson();
  clearPath();
};
$('#reset').onclick = () => {
  edit();
  viewport.load(world);
  reference(null);
  actorOptions();
  clearPath();
};
function sample(elapsed, final = false) {
  const t = Math.max(0, Math.min(duration(), elapsed));
  const rate = Math.min(status.fps, 599 / duration());
  const delta = t - (frames.at(-1)?.t ?? -Infinity);
  if (delta > 0 && (final || t >= duration() || (frames.length < 599 && delta >= 1 / rate))) {
    frames.push(viewport.sample(t));
  }
  const pad = n => String(Math.floor(n)).padStart(2, '0');
  $('#time').textContent = [t / 60, t % 60, (t % 1) * status.fps].map(pad).join(':');
}
function stop() {
  started = null;
  viewport.keys.clear();
  controls();
}
$('#record').onclick = () => {
  if (started !== null) {
    sample((performance.now() - started) / 1000, true);
    stop();
  } else {
    frames = [];
    edit();
    if (viewport.hasPerson && !viewport.added) viewport.resetPerson();
    started = performance.now();
    sample(0);
    controls();
    canvas.focus({preventScroll:true});
  }
};
function tick(now) {
  if (live()) {
    viewport.move(Math.min(.1, (now - lastTick) / 1000));
    if (started !== null) {
      const elapsed = (now - started) / 1000;
      sample(elapsed);
      if (elapsed >= duration()) stop();
    }
  }
  lastTick = now;
  requestAnimationFrame(tick);
}
window.addEventListener('keydown', event => {
  if (!live() || event.target.matches('input,textarea,select') || $('dialog').open ||
      event.ctrlKey || event.altKey || event.metaKey || event.isComposing) return;
  const key = event.key.toLowerCase();
  if (key === 'r' && !event.repeat) $('#record').click();
  if (/^[wasdqe]$/.test(key)) viewport.keys.add(key);
});
window.addEventListener('keyup', event => viewport.keys.delete(event.key.toLowerCase()));
window.addEventListener('blur', () => viewport.keys.clear());
for (const button of document.querySelectorAll('[data-key]')) {
  button.onpointerdown = event => {
    button.setPointerCapture(event.pointerId);
    viewport.keys.add(button.dataset.key);
  };
  button.onlostpointercapture = () => viewport.keys.delete(button.dataset.key);
}

function reference(data) {
  edit();
  $('#attach svg').style.display = data ? 'none' : '';
  $('#remove').hidden = $('#attach img').hidden = !data;
  if (data) $('#attach img').src = data;
  else $('#attach img').removeAttribute('src');
  $('input').value = '';
}
$('#remove').onclick = () => reference(null);
$('input').onchange = () => {
  const file = $('input').files[0];
  if (!file) return;
  if (file.size > 11 * 1024 * 1024) {
    message('Choose an image smaller than 11 MiB.');
    return;
  }
  const reader = new FileReader();
  reader.onload = () => reference(reader.result);
  reader.onerror = () => message('Unable to read the reference image.');
  reader.readAsDataURL(file);
};

function instruction(action) {
  if (action === 'adopt' || action === 'render') return {action, step:selected.id};
  const first = frames[0] || viewport.sample(0);
  const data = {action, from:base, prompt:prompt.value.trim(), subject:viewport.subject};
  if (!frames.length && $('#route').value === 'agent') {
    if (!data.prompt) throw new Error('Enter a prompt to use the agent.');
    data.builder = true;
  }
  if (!data.prompt && !frames.length) data.prompt = 'hold';
  if (frames.length) {
    data.recording = frames;
    data.prompt = '';
  }
  if (viewport.added) Object.assign(data, {spawn:first.position, yaw_deg:first.yaw_deg});
  if (!$('#attach img').hidden) {
    if (frames.length && !viewport.hasPerson) {
      throw new Error('Add a person before recording with an identity reference, or remove the image.');
    }
    data.image = $('#attach img').src;
  }
  if (['eye','target'].some(k => first[k].some((v, i) => v !== world.camera[k][i]))) {
    data.camera_cut = true;
    data.camera = {eye:first.eye, target:first.target};
  }
  return data;
}

async function run(action) {
  if (active()) return;
  message('');
  revision++;
  pending = true;
  controls();
  try {
    if (view !== 'live' && (action === 'step' || action === 'proxy')) {
      if (!prompt.value.trim()) throw new Error('Describe the next action first.');
      if (!await openWorld(selected.id)) return;
    }
    const data = instruction(action);
    followJob = true;
    const {id} = await api('run', data);
    if (followJob) sessionStorage.setItem('pendingTake', id);
    await refresh(true);
  } catch (error) {
    message(error.message, 0);
  } finally {
    pending = false;
    controls();
  }
}
$('form').onsubmit = event => {event.preventDefault(); run('step');};
for (const action of ['preview','render','adopt']) {
  $('#' + action).onclick = () => run(action === 'preview' ? 'proxy' : action);
}
$('#hold').onclick = () => {edit(); prompt.value = 'hold'; prompt.focus();};
prompt.onkeydown = event => {
  if (event.key === 'Enter' && !event.isComposing && event.keyCode !== 229 && !event.shiftKey) {
    event.preventDefault();
    if (!event.repeat && prompt.value.trim()) $('#run').click();
  }
};

async function refresh(submitted = false) {
  // Ignore a poll that predates a new submission.
  const request = ++revision;
  const previous = status;
  const response = await api('status');
  if (request !== revision) return;
  status = response;
  const job = status.job;
  $('#job').hidden = !job || (job.done && !job.error);
  $('progress').hidden = Boolean(job?.done);
  $('#job').classList.toggle('failed', Boolean(job?.error));
  if (job?.error) {
    const result = job.step ? 'H3 failed. Proxy ' + job.step + ' is available.' : 'Last request failed. No new proxy.';
    const detail = job.error.startsWith('Missing H3 weights') ? 'Install the H3 weights, then retry video.' : job.error;
    $('#job span').textContent = result + ' ' + detail;
    $('#job span').title = job.error;
  }
  const resume = !previous && job?.id && job.id === sessionStorage.getItem('pendingTake');
  if (!previous) {
    $('#scene').textContent = status.scene;
    const params = new URLSearchParams(location.search);
    const clip = status.history.find(row => row.id === params.get('take') && row.proxy);
    const from = params.get('from');
    const saved = from === 'initial' || status.history.some(row => row.id === from);
    const id = resume && !job.done ? job.parent : clip?.id || (saved ? from : status.head);
    selected = status.history.find(row => row.id === id) || status.history.at(-1);
    await openWorld(id);
    if (clip) switchView(clip.video && params.get('view') === 'video' ? 'video' : 'proxy');
    followJob = Boolean(resume && !clip);
    document.body.inert = false;
    requestAnimationFrame(tick);
  }
  if (job && !job.done) {
    $('#job span').title = '';
    // A verified proxy is playable while the independent GPU worker runs.
    if (job.stage === 'video' && job.step && followJob && previous?.job?.step !== job.step) {
      const ready = status.history.find(row => row.id === job.step);
      if (ready) {
        viewport.stopDraft();
        selected = ready;
        switchView('proxy');
      }
    }
    if (job.draft && !previous?.job?.draft && followJob) {
      api('draft?step=' + job.draft).then(data => {
        if (followJob && status.job?.draft === job.draft && live() && !$('dialog').open) {
          viewport.playDraft(data);
        }
      }).catch(() => {
        if (followJob && status.job?.draft === job.draft) {
          viewport.stopDraft();
          message('Draft unavailable. Waiting for the verified clip.');
        }
      });
    }
    if (job.stage === 'video') $('progress').removeAttribute('value');
    else $('progress').value = job.progress;
    $('#job span').textContent = job.phase + (job.stage === 'video' ? '  ·  ' : '  ·  ' + Math.round(job.progress * 100) + '%  ·  ') +
      Math.round(job.elapsed_s) + 's elapsed' + (job.eta_s == null ? '  ·  Estimating…' : '  ·  ~' + Math.ceil(job.eta_s) + 's left');
  }
  if (job?.done && (submitted || resume || (previous?.job && !previous.job.done))) {
    sessionStorage.removeItem('pendingTake');
    viewport.stopDraft();
    const row = status.history.find(item => item.id === job.step);
    if (row) {
      if (selected?.id === row.id) selected = row;
      // Keep edits made while a previous shot was rendering.
      if (followJob && !loading && started === null && !$('dialog').open) {
        selected = row;
        prompt.value = '';
        if (row.id === status.head && base !== row.id) await openWorld(row.id);
        switchView(row.video ? 'video' : 'proxy');
      } else {
        if (view === 'live') selected = row;
        message('Proxy ' + row.id + ' ready. ' + (view === 'live' ? 'Select Play proxy.' : 'Open take history.'));
      }
    }
    followJob = false;
  }
  controls();
}
async function poll() {
  try {
    if (!pending && !loading) await refresh();
  } catch (error) {
    message(error.message + ' Retrying…');
  }
  setTimeout(poll, active() ? 800 : 3000);
}
poll();
