/* Internet traffic page. Names of sites and commands are only ever placed with textContent, never as HTML. */
(() => {
  let visible = false, timer = null, rows = [], asked = 0, regions = null;
  try { regions = new Intl.DisplayNames(undefined, {type:'region'}); } catch { /* codes are shown instead */ }

  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  };
  const size = n => n == null ? '—' : n < 1000 ? `${n} B` : n < 1e6 ? `${(n / 1e3).toFixed(1)} kB`
    : n < 1e9 ? `${(n / 1e6).toFixed(1)} MB` : `${(n / 1e9).toFixed(2)} GB`;
  const when = text => new Date(text).toLocaleString(undefined, {month:'short', day:'numeric', hour:'2-digit', minute:'2-digit', second:'2-digit'});
  const place = code => {
    if (code === 'local') return 'Your network';
    if (!code) return '—';
    try { return regions?.of(code) || code; } catch { return code; }
  };
  const since = () => {
    const days = $('net-range').value;
    if (days === 'all') return '';
    const start = new Date();
    start.setHours(0, 0, 0, 0);
    start.setDate(start.getDate() - Number(days));
    return start.toISOString().replace('Z', '+00:00');
  };

  function table(target, heads, lines, empty) {
    if (!lines.length) { target.replaceChildren(el('div', 'empty', empty)); return; }
    const node = el('table'), head = el('tr'), body = el('tbody');
    heads.forEach(text => head.append(el('th', '', text)));
    lines.forEach(cells => {
      const line = el('tr');
      cells.forEach(([main, under]) => {
        const cell = el('td', '', main);
        if (under) cell.append(el('div', 'sub', under));
        line.append(cell);
      });
      body.append(line);
    });
    const top = el('thead');
    top.append(head);
    node.append(top, body);
    target.replaceChildren(node);
  }

  function draw(data) {
    const m = data.monitor, t = data.totals;
    $('net-totals').innerHTML = metric(number(t.connections), 'Connections') + metric(number(t.hosts), 'Sites')
      + metric(size(t.sent), 'Sent') + metric(size(t.received), 'Received');
    const notes = [];
    if (!m.proxy && !m.watcher) notes.push('Nothing is being recorded right now.');
    else if (m.own_proxy) notes.push('This computer already uses a proxy, so amounts are not measured.');
    if (!m.locations) notes.push('Countries are not shown yet: they need an address list, ip-country.csv, in the data folder.');
    $('net-note').textContent = notes.join(' ');
    if (m.locations) {  // the list's license asks for this link
      const credit = el('a', '', 'IP Geolocation by DB-IP');
      credit.href = 'https://db-ip.com';
      credit.target = '_blank';
      credit.rel = 'noreferrer';
      $('net-note').append(notes.length ? ' ' : '', credit);
    }
    const kept = $('net-source').value;
    if ($('net-source').options.length === 1) data.sources.forEach(s => $('net-source').append(new Option(s, s)));
    $('net-source').value = kept;
    const found = Boolean($('net-search').value.trim() || kept);
    table($('net-hosts'), ['Site', 'Location', 'Connections', 'Sent', 'Received', 'Last used'],
      data.hosts.map(h => [[h.host, h.ip && h.ip !== h.host ? h.ip : ''], [place(h.location)], [number(h.connections)],
                           [size(h.sent)], [size(h.received)], [when(h.last)]]),
      found ? 'Nothing matches.' : 'No internet connections in this period.');
    table($('net-rows'), ['Time', 'Who', 'Program or command', 'Connected to', 'Sent', 'Received'],
      rows.map(r => [[when(r.started), r.ended ? '' : 'open now'], [r.source, r.title], [r.command || r.program || '—'],
                     [`${r.host}:${r.port}`, r.error ? `failed: ${r.error}` : r.url || place(r.location).replace('—', '')],
                     [size(r.sent)], [size(r.received)]]),
      found ? 'Nothing matches.' : 'Nothing here yet.');
    $('net-more').hidden = !data.more;
  }

  async function load(older = false) {
    clearTimeout(timer);
    const mine = ++asked;
    const query = new URLSearchParams({since:since(), q:$('net-search').value.trim(), source:$('net-source').value});
    if (older && rows.length) query.set('before', rows[rows.length - 1].id);
    try {
      const data = await api('/api/internet-traffic?' + query);
      if (mine !== asked) return;
      $('net-error').textContent = '';
      if (older) rows = rows.concat(data.connections);
      else if (rows.length > 200 && data.connections.length) {
        // keep the older pages that were opened
        const oldest = data.connections[data.connections.length - 1].id;
        rows = data.connections.concat(rows.filter(r => r.id < oldest));
        data.more = !$('net-more').hidden;
      } else rows = data.connections;
      draw(data);
    } catch (error) {
      if (mine === asked) $('net-error').textContent = error.message || String(error);
    }
    if (visible && mine === asked) timer = setTimeout(load, 3000);
  }
  const fresh = () => { rows = []; load(); };
  $('net-range').onchange = fresh;
  $('net-source').onchange = fresh;
  let typing = null;
  $('net-search').oninput = () => { clearTimeout(typing); typing = setTimeout(fresh, 250); };
  $('net-more').onclick = () => load(true);

  const original = showView;
  showView = view => {
    original(view);
    visible = view === 'traffic';
    clearTimeout(timer);
    if (!visible) return;
    $('page-title').textContent = 'Internet traffic';
    fresh();
  };
  if (location.hash.slice(1).split('/')[0] === 'traffic') showView('traffic');
})();
