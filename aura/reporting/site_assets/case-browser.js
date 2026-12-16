(() => {
  const cards = Array.from(document.querySelectorAll('[data-case-record]'));
  const search = document.querySelector('[data-case-search]');
  const count = document.querySelector('[data-case-count]');
  if (!search || !count) return;

  const filters = Array.from(document.querySelectorAll('[data-case-filter]'));
  const labels = {
    ...JSON.parse(search.closest('[data-case-labels]').dataset.caseLabels),
    viewpoint: {first_person: 'Scene camera', external: 'External camera'},
    gt_start: {true: 'Reference view', false: 'In scene'},
    speed: {stationary: 'Stationary', slow: 'Slow', medium: 'Medium', fast: 'Fast'}
  };
  const share = n => (n / Math.max(cards.length, 1) * 100).toFixed(1) + '%';
  const rows = cards.map(card => {
    const record = JSON.parse(card.dataset.caseRecord);
    const values = {};
    for (const select of filters) {
      const key = select.dataset.caseFilter;
      const value = record[key];
      const items = Array.isArray(value) ? value : [value ?? 'unknown'];
      values[key] = new Set(items.length ? items.map(String) : ['unknown']);
    }
    return {card, values, text: card.textContent.toLocaleLowerCase()};
  });

  for (const select of filters) {
    const key = select.dataset.caseFilter;
    const totals = new Map();
    for (const row of rows) {
      for (const value of row.values[key]) totals.set(value, (totals.get(value) || 0) + 1);
    }
    for (const [value, n] of [...totals].sort(([a], [b]) => a.localeCompare(b))) {
      const label = labels[key]?.[value] || (value === 'unknown' ? 'Unspecified' : value);
      select.add(new Option(`${label} · ${n} (${share(n)})`, value));
    }
  }

  function filter() {
    let shown = 0;
    const query = search.value.trim().toLocaleLowerCase();
    const active = filters.filter(s => s.value);
    for (const {card, text, values} of rows) {
      const visible = text.includes(query) && active.every(s => values[s.dataset.caseFilter].has(s.value));
      card.hidden = !visible;
      if (visible) shown++;
      else card.querySelectorAll('video').forEach(v => v.pause());
    }
    count.textContent = `Showing ${shown} of ${cards.length} ${cards.length === 1 ? 'shot' : 'shots'} (${share(shown)})`;
  }

  function reset() {
    search.value = '';
    filters.forEach(s => { s.value = ''; });
    filter();
  }

  function locate() {
    let id;
    try { id = decodeURIComponent(location.hash.slice(1)); } catch { return; }
    const card = document.getElementById(id)?.closest('[data-case-record]');
    if (card) {
      reset();
      card.scrollIntoView();
    }
  }

  filters.forEach(select => select.addEventListener('change', filter));
  search.addEventListener('input', filter);
  document.querySelector('[data-case-reset]').onclick = reset;
  filter();
  locate();
  window.addEventListener('hashchange', locate);
})();
