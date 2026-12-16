const frame = document.querySelector('iframe');
const navigation = document.getElementById('scene-navigation');
const search = document.getElementById('search');
const groups = [
  ['Scene assets', ['preview']],
  ['Proxy', ['proxy-trial', 'proxy-batch', 'proxy-test', 'testsets']],
  ['Video', ['video-trial', 'video-batch']],
  ['Training and evaluation', ['training', 'evaluation']],
  ['Production and diagnostics', ['production', 'diagnostics']],
];
let lastCatalog = '', catalog = {scenes: {}};
const collator = new Intl.Collator('en-GB', {numeric: true});
function pathFromHash() {
  try {
    const path = decodeURIComponent(location.hash.slice(1) || 'scenes.html');
    return /^(scenes\.html|(?:scenes|site)\/[A-Za-z0-9_./-]+\.html)$/.test(path) && !path.includes('..') ? path : 'scenes.html';
  } catch { return 'scenes.html'; }
}
function select(path, expand = false) {
  document.querySelectorAll('nav a').forEach(a => {
    const active = decodeURIComponent(a.hash.slice(1)) === path;
    if (active) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  });
  document.getElementById('open-page').href = path;
  const scene = Object.values(catalog.scenes).find(s => path.startsWith('scenes/' + s.id + '/'));
  const row = scene && Object.values(scene.entries).find(r => r.page === path);
  document.getElementById('current-page').textContent = scene ? scene.title + ' / ' + (row?.title || 'Scene overview') : 'All scenes';
  if (expand) navigation.querySelectorAll('details[data-scene]').forEach(d => { d.open = d.dataset.scene === scene?.id; });
}
function route() {
  const path = pathFromHash();
  // Following a link inside the report changes its location but leaves iframe.src unchanged.
  const current = frame.contentDocument?.location;
  if (current?.href !== new URL(path, document.baseURI).href) frame.src = path;
  select(path, true);
  document.body.classList.remove('nav-open');
  document.getElementById('toggle-nav').setAttribute('aria-expanded', 'false');
}
function link(title, path) {
  const a = document.createElement('a');
  a.textContent = title; a.title = title; a.href = '#' + encodeURIComponent(path);
  return a;
}

function filter() {
  const query = search.value.trim().toLocaleLowerCase();
  let visible = 0;
  navigation.querySelectorAll('details[data-scene]').forEach(d => {
    d.hidden = !d.textContent.toLocaleLowerCase().includes(query) && !d.dataset.scene.includes(query);
    if (!d.hidden) visible++;
    if (query && !d.hidden) d.open = true;
  });
  document.getElementById('search-empty').hidden = visible > 0;
}
async function refresh() {
  try {
    const response = await fetch('catalog.json', {cache: 'no-store'});
    if (!response.ok) throw Error('Could not load the scene catalog');
    const text = await response.text();
    document.getElementById('hub-error').hidden = true;
    if (text === lastCatalog) return;
    const opened = new Set([...navigation.querySelectorAll('details[open]')].map(d => d.dataset.scene));
    const initial = !lastCatalog;
    catalog = JSON.parse(text); lastCatalog = text;
    const fragment = document.createDocumentFragment();
    const scenes = Object.values(catalog.scenes).filter(s => !s.superseded_by || !catalog.scenes[s.superseded_by]).sort((a,b) => collator.compare(a.title,b.title));
    for (const scene of scenes) {
      const details = document.createElement('details'); details.dataset.scene = scene.id;
      details.open = opened.has(scene.id);
      const summary = document.createElement('summary');
      if (scene.reference) {
        const image = document.createElement('img'); image.src = scene.reference; image.alt = ''; image.loading = 'lazy'; summary.append(image);
      }
      const name = document.createElement('span'); name.textContent = scene.title; summary.append(name); details.append(summary);
      const contents = document.createElement('div'); contents.className = 'scene-links';
      contents.append(link('Scene overview', 'scenes/' + scene.id + '/index.html'));
      const rows = Object.values(scene.entries);
      const members = new Set(rows.flatMap(r => r.members || []));
      const active = rows.filter(r => !r.archived && !r.grouped_by && !members.has(r.stage + '/' + r.id));
      for (const [label, stages] of groups) {
        const entries = stages.flatMap(stage => active.filter(r => r.stage === stage).sort((a,b) => ((a.round_number ?? Infinity)-(b.round_number ?? Infinity)) || collator.compare(a.id,b.id)));
        if (!entries.length) continue;
        const section = document.createElement('section'); section.className = 'nav-stage';
        const heading = document.createElement('h3'); heading.textContent = label; section.append(heading);
        for (const row of entries) section.append(link(row.title, row.page));
        contents.append(section);
      }
      details.append(contents); fragment.append(details);
    }
    navigation.replaceChildren(fragment); filter(); select(pathFromHash(), initial);
    // Refresh directory pages only. Detail pages own their playback and live updates.
    const current = frame.contentDocument?.location;
    if (!initial && current && /^\/(scenes\.html|scenes\/[^/]+\/index\.html)$/.test(current.pathname)) {
      current.reload();
    }
  } catch (error) {
    const message = document.getElementById('hub-error'); message.hidden = false; message.textContent = error.message;
  }
}
window.addEventListener('hashchange', route);
search.addEventListener('input', filter);
document.getElementById('toggle-nav').onclick = () => {
  const open = document.body.classList.toggle('nav-open');
  document.getElementById('toggle-nav').setAttribute('aria-expanded', String(open));
};
frame.addEventListener('load', () => {
  try {
    const path = frame.contentWindow.location.pathname.slice(1);
    if (/^(scenes\.html|(?:scenes|site)\/.*\.html)$/.test(path)) {
      history.replaceState(null, '', '#' + encodeURIComponent(path)); select(path, true);
    }
  } catch {}
});
route(); refresh(); setInterval(refresh, 15000);
