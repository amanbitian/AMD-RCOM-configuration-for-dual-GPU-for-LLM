/* Coding agent tab. Model output and file contents are only ever placed with textContent, never as HTML. */
(() => {
  const base = '/api/coding-agent';
  const labels = {running:'Working', waiting_approval:'Waiting for you', cancel_requested:'Stopping', completed:'Completed',
                  incomplete:'Needs attention', failed:'Failed', cancelled:'Cancelled', interrupted:'Interrupted'};
  const planner = LoadPlanner.create({select:$('code-size'), input:$('code-size-custom'), panel:$('code-load-plan'), auto:true,
    query:() => ({model:$('code-model').value, lane:$('code-lane').value, coding:true, offload:true}),
    changed:() => { $('code-model-note').textContent = modelNote(); remember.write(); }});
  const reviewPlanner = LoadPlanner.create({select:$('code-review-size'), input:$('code-review-size-custom'), panel:$('code-review-plan'), auto:true,
    query:() => ({model:$('code-review-model').value, lane:$('code-review-lane').value, coding:true, offload:true, only:true}),
    changed:() => remember.write()});
  let plannedFor = '', reviewPlannedFor = '';
  let picked = {};  // model -> the harness chosen for it by hand
  let overview = null, session = null, selected = null, lastEvent = 0, timer = null, visible = false, loading = false;

  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  };
  const remember = {
    read() { try { return JSON.parse(localStorage.getItem('dgpu-coding-agent') || '{}'); } catch { return {}; } },
    write() {
      try {
        const mode = $('code-commands').value;
        const commands = mode === 'auto' ? remember.read().commands : mode;
        localStorage.setItem('dgpu-coding-agent', JSON.stringify({
          folder:$('code-folder').value, model:$('code-model').value, lane:$('code-lane').value,
          effort:$('code-effort').value, size:planner.value(), harnesses:picked, commands, verify:$('code-verify').checked, stages:$('code-stages').checked,
          reviewer:$('code-review-model').value, reviewLane:$('code-review-lane').value,
          reviewEffort:$('code-review-effort').value, reviewSize:reviewPlanner.value(), rounds:$('code-rounds').value}));
      } catch { /* private window: settings are simply not remembered */ }
    },
  };
  const fail = error => { $('code-error').textContent = error ? error.message || String(error) : ''; };
  const post = (path, body) => api(path, {method:'POST', body:JSON.stringify(body || {})});

  function options(select, items, wanted = select.value) {
    select.replaceChildren(...items.map(([value, label, disabled]) => {
      const option = new Option(label, value);
      option.disabled = Boolean(disabled);
      return option;
    }));
    if (items.some(([value, , disabled]) => value === wanted && !disabled)) select.value = wanted;
  }

  /* ---------------------------------------------------------------- setup form */
  function modelOptions(select, filter, lane, wanted) {
    const needle = filter.trim().toLowerCase();
    const loadedOn = id => overview.lanes.filter(l => l.model_id === id).map(l => l.key);
    const items = overview.models.filter(m => m.exists !== false || loadedOn(m.id).length)
      .filter(m => !needle || m.display_name.toLowerCase().includes(needle) || m.id === wanted)
      .map(m => {
        const on = loadedOn(m.id);
        const note = on.length ? ` — loaded on ${on.join(' + ')}` : m.size_gb ? ` · ${m.size_gb.toFixed(1)} GB` : '';
        return {id:m.id, label:m.display_name + note, on, disabled:!overview.auto_load && !on.length};
      })
      .sort((a, b) => b.on.length - a.on.length || a.label.localeCompare(b.label));
    const onLane = overview.lanes.find(l => l.key === lane)?.model_id;
    const fallback = onLane || items.find(i => i.on.length)?.id || items.find(i => !i.disabled)?.id || '';
    options(select, items.map(i => [i.id, i.label, i.disabled]), wanted || fallback);
    if (!select.value && fallback) select.value = fallback;
  }

  function effortOptions(select, modelId, wanted = select.value) {
    const model = overview.models.find(m => m.id === modelId);
    const name = level => level === 'default'
      ? `Model default${model?.default_thinking ? ` (${model.default_thinking})` : ''}`
      : level === 'off' ? 'Off (no thinking)' : level[0].toUpperCase() + level.slice(1);
    options(select, (model?.thinking || ['default']).map(level => [level, name(level)]), wanted);
  }

  function laneOptions(select, wanted = select.value) {
    options(select, [['', 'Automatic'], ...overview.lanes.map(l =>
      [l.key, `${l.display || l.key} · ${l.vram_gb} GB${l.leased ? ' (training)' : l.busy ? ' (busy)' : ''}`, l.leased])], wanted);
  }

  function harnessOptions() {
    const model = overview.models.find(m => m.id === $('code-model').value);
    const usual = model?.harness || 'studio';
    const there = id => overview.harnesses.find(h => h.id === id)?.installed;
    const wanted = there(picked[model?.id]) ? picked[model.id] : there(usual) ? usual : 'studio';
    options($('code-harness'), overview.harnesses.map(h => [h.id, h.name + (h.id === usual ? ' (default for this model)' : '')
      + (h.installed ? '' : ' — not installed'), !h.installed]), wanted);
    const missing = overview.harnesses.find(h => h.id === usual && !h.installed);
    $('code-harness-note').textContent = missing
      ? `${missing.name} is the default for this model but is not installed. To install it, run: ${missing.install}`
      : {studio:"Studio's own agent.", qwen:'Writes the code with Qwen Code. Studio still approves commands and reviews the work.',
         opencode:'Writes the code with OpenCode. Studio still approves commands and reviews the work.',
         claude:'Writes the code with Claude Code on your local model, without a Claude account. Experimental: Anthropic does not support other models.'}[$('code-harness').value];
  }

  function modelNote() {
    const id = $('code-model').value, lane = $('code-lane').value;
    const holder = overview.lanes.find(l => l.model_id === id && (!lane || l.key === lane));
    const size = planner.value();
    if (holder && size && size !== holder.context_window) {
      return `Loaded on ${holder.key} with ${number(holder.context_window)} tokens of context. It is loaded again with `
        + `${number(size)} when the agent starts.`;
    }
    if (holder) {
      const small = holder.context_window < 16384 ? ' A larger context (16K or more) works much better for coding.' : '';
      return `Loaded on ${holder.key} with ${number(holder.context_window)} tokens of context.${small}`;
    }
    const occupant = overview.lanes.find(l => l.key === lane && l.model);
    return occupant ? `Will be loaded on ${lane}; ${occupant.model} is unloaded first if it is idle.`
      : 'Will be loaded when the agent starts.';
  }

  function syncForm(saved = {}) {
    if (!overview) return;
    const auto = $('code-auto-option');
    auto.disabled = auto.hidden = !overview.command_modes?.includes('auto');
    laneOptions($('code-lane'), saved.lane ?? $('code-lane').value);
    modelOptions($('code-model'), $('code-filter').value, $('code-lane').value, saved.model || $('code-model').value);
    harnessOptions();
    effortOptions($('code-effort'), $('code-model').value, saved.effort || $('code-effort').value);
    const mine = $('code-lane').value || overview.lanes.find(l => l.model_id === $('code-model').value)?.key;
    const spare = overview.lanes.find(l => l.key !== mine) || overview.lanes[0];
    options($('code-review-lane'), overview.lanes.map(l => [l.key, `${l.display || l.key} · ${l.vram_gb} GB${l.leased ? ' (training)' : l.busy ? ' (busy)' : ''}`, l.leased]),
            saved.reviewLane || $('code-review-lane').value || spare?.key);
    // nothing chosen yet: suggest the model that is already loaded on the other GPU
    const other = overview.lanes.find(l => l.model_id && l.model_id !== $('code-model').value);
    const reviewer = saved.reviewer ?? ($('code-review-model').options.length ? $('code-review-model').value : other?.model_id || '');
    modelOptions($('code-review-model'), '', $('code-review-lane').value, reviewer);
    $('code-review-model').prepend(new Option('Same model as above', ''));
    $('code-review-model').value = reviewer;
    if ($('code-review-model').selectedIndex < 0) $('code-review-model').value = '';
    effortOptions($('code-review-effort'), $('code-review-model').value || $('code-model').value,
                  saved.reviewEffort ?? $('code-review-effort').value);
    reviewForm(mine, spare);
    $('code-model-note').textContent = modelNote();
    const ask = `${$('code-model').value}|${$('code-lane').value}`;
    if (visible && ask !== plannedFor) { plannedFor = ask; planner.refresh(0); }
    const folders = [...new Set(overview.sessions.map(s => s.workspace))];
    $('code-folders').replaceChildren(...folders.map(folder => new Option(folder, folder)));
  }

  function reviewForm(mine, spare) {
    const own = Boolean($('code-review-model').value), lane = $('code-review-lane').value;
    const name = key => overview.lanes.find(l => l.key === key)?.display || key;
    $('code-second-title').textContent = `Second model · ${name(own ? lane : spare?.key)}`;
    $('code-review-panel').hidden = !$('code-verify').checked;
    $('code-review-own').hidden = !own;
    $('code-review-note').textContent = !own
      ? `The first model checks its own work, in a fresh conversation.${spare && spare.key !== mine ? ` Choose a model here to use the ${name(spare.key)} for it instead.` : ''}`
      : lane === mine ? 'Both models use the same GPU, so they take turns and each review has to load a model first. Use the other GPU to keep both loaded.'
      : 'Checks the work while the first model stays loaded.';
    const ask = own ? `${$('code-review-model').value}|${lane}` : '';
    if (visible && ask && ask !== reviewPlannedFor) { reviewPlannedFor = ask; reviewPlanner.refresh(0); }
  }

  function settings() {
    const body = {model:$('code-model').value, lane:$('code-lane').value, reasoning_effort:$('code-effort').value,
                  context_window:planner.value(), harness:$('code-harness').value,
                  command_mode:$('code-commands').value, verify:$('code-verify').checked, reviewer:null,
                  review_rounds:Number($('code-rounds').value), stages:$('code-stages').checked};
    if ($('code-verify').checked && $('code-review-model').value) {
      body.reviewer = {model:$('code-review-model').value, lane:$('code-review-lane').value,
                       reasoning_effort:$('code-review-effort').value, context_window:reviewPlanner.value()};
    }
    if (!body.model) throw new Error('Choose a model.');
    return body;
  }

  /* ---------------------------------------------------------------- session list */
  function sessionList() {
    const root = $('code-sessions');
    root.replaceChildren();
    if (!overview.sessions.length) { root.textContent = 'No sessions yet.'; return; }
    for (const item of overview.sessions) {
      const button = el('button', `button${item.id === selected ? ' active' : ''}`);
      button.type = 'button';
      button.title = item.workspace;
      button.append(el('span', '', item.title), el('span', `code-state ${item.status}`, labels[item.status] || item.status));
      button.onclick = () => open(item.id);
      root.append(button);
    }
  }

  /* ---------------------------------------------------------------- transcript */
  function details(summaryText, body, className) {
    const node = el('details', className);
    node.append(el('summary', '', summaryText), el('pre', 'mono', body));
    return node;
  }

  function reviewNode(event) {
    const titles = {pass:'Passed', fail:'Not passed yet', unclear:'No clear verdict', error:'Could not run'};
    const node = el('div', `code-msg code-review ${event.verdict}`);
    node.append(el('div', 'code-who', `Review ${event.round} of ${event.rounds} · ${event.model}${event.same_model ? ' (same model)' : ''}`));
    node.append(el('strong', '', titles[event.verdict] || event.verdict));
    if (event.summary) node.append(el('div', 'code-text', event.summary));
    const list = (title, items) => {
      if (!items.length) return;
      node.append(el('div', 'code-note', title));
      const ul = el('ul');
      for (const item of items) ul.append(el('li', '', item));
      node.append(ul);
    };
    const name = issue => `${issue.file ? `${issue.file}: ` : ''}${issue.problem}`;
    const issues = event.issues || [], wanted = event.requirements || [];
    list('Not met', wanted.filter(r => !r.met).map(r => `${r.requirement}${r.evidence ? ` (${r.evidence})` : ''}`));
    list('Must fix', issues.filter(i => i.severity === 'must_fix').map(name));
    list('Suggestions', issues.filter(i => i.severity !== 'must_fix').map(name));
    const met = wanted.filter(r => r.met);
    if (met.length) node.append(details(`${met.length} of ${wanted.length} requirements met`,
      met.map(r => `✓ ${r.requirement}\n   ${r.evidence}`).join('\n'), ''));
    return node;
  }

  function eventNode(event) {
    if (event.kind === 'review') return reviewNode(event);
    if (event.kind === 'compaction') {
      const text = `Memory summarised to free up context: ${number(event.before)} → ${number(event.after)} tokens`;
      return event.notes ? details(text, event.notes, '') : el('div', 'code-note', text);
    }
    if (event.kind === 'user') {
      const node = el('div', 'code-msg you');
      node.append(el('div', 'code-who', 'You'), el('div', 'code-text', event.text));
      return node;
    }
    if (event.kind === 'note') return el('div', `code-note ${event.level}`, event.text);
    if (event.kind === 'tool') {
      const mark = {completed:'✓', failed:'✕', rejected:'–', timeout:'⚠', skipped:'↺', postponed:'↺'}[event.status] || '•';
      const what = event.path || event.command || event.pattern || '';
      const exit = event.exit_code != null ? ` (exit ${event.exit_code})` : '';
      const approval = event.command_mode === 'auto' ? ' · auto-approval' : '';
      return details(`${mark} ${event.name} ${what}${exit}${approval}`, event.output || '', `code-tool ${event.status}`);
    }
    const node = el('div', 'code-msg');
    const usage = event.usage || {}, timing = event.timing || {};
    const who = [event.role === 'reviewer' ? 'Reviewer' : event.harness || 'Agent', event.model, event.lane,
                 event.reasoning_effort !== 'default' ? `thinking: ${event.reasoning_effort}` : ''].filter(Boolean).join(' · ');
    const stats = `${number(usage.input_tokens)} in · ${number(usage.output_tokens)} out · ${number(timing.tokens_per_second)} tok/s`;
    const head = el('div', 'code-who', who);
    head.append(el('span', 'sub', stats));
    node.append(head);
    if (event.reasoning) node.append(details('Thinking', event.reasoning, 'code-thinking'));
    if (event.content) node.append(el('div', 'code-text', event.content));
    if (event.finish_reason === 'length') node.append(el('div', 'code-note warn', 'The reply hit the output limit.'));
    if (event.finish_reason === 'repetition') node.append(el('div', 'code-note warn', 'Stopped: the reply was repeating itself.'));
    return node;
  }

  function renderLive() {
    const root = $('code-live');
    const live = session?.live;
    root.hidden = !live;
    if (!live) return;
    const seconds = live.since ? Math.max(0, Math.round((Date.now() - Date.parse(live.since)) / 1000)) : 0;
    const stage = live.stage && live.stage !== 'building' ? `${live.stage} · ` : '';
    $('code-phase').textContent = `${stage}${live.phase}… ${seconds}s`;
    const text = live.content || live.tool || live.reasoning || '';
    $('code-stream').textContent = text.slice(-1500);
    $('code-stream').hidden = !text;
  }

  function renderResult() {
    const root = $('code-result');
    root.replaceChildren();
    const result = session.result;
    if (!result || session.active) return;
    const checks = result.checks || [];
    if (checks.length) {
      const broken = checks.filter(c => !c.ok);
      root.append(el('div', `code-note ${broken.length ? 'error' : 'ok'}`, broken.length
        ? `Syntax check: ${broken.map(c => `${c.path}: ${c.error}`).join('\n')}`
        : `Syntax check: ${checks.length} file(s) parse. This does not prove they behave correctly.`));
    }
    if (result.unfinished) {
      root.append(el('div', 'code-note warn', {pass:'The run stopped early, but the reviewer found nothing missing. Press Continue to finish.',
        fail:'The run stopped early. The review above lists what is left; press Continue to go on.'}[result.verdict]
        || 'The run stopped early, and the work so far could not be reviewed. Press Continue to go on.'));
    } else if (result.verdict) {
      const times = result.rounds > 1 ? ` after ${result.rounds} reviews` : '';
      const text = {pass:`The reviewer passed the work${times}.`, fail:`The reviewer still reports problems${times}; read its report above.`,
                    unclear:'The reviewer gave no clear verdict, so the work is not confirmed.',
                    error:'The review could not run, so the work is not confirmed.'}[result.verdict];
      root.append(el('div', `code-note ${result.verdict === 'pass' ? 'ok' : 'warn'}`, text));
    }
  }

  function renderChanges() {
    const root = $('code-changes');
    root.replaceChildren();
    const latest = new Map();
    for (const change of session.changes) if (change.op !== 'mkdir') latest.set(change.path, change);
    for (const [path, change] of latest) {
      const first = session.changes.find(c => c.path === path);
      const button = el('button', 'button');
      button.type = 'button';
      const state = change.undone_at ? 'undone' : change.op === 'delete' ? 'deleted' : first.op === 'create' ? 'new' : 'edited';
      button.append(el('span', 'mono', path), el('span', 'sub', state));
      button.onclick = () => showFile(path);
      root.append(button);
    }
    if (!latest.size) root.textContent = 'No files changed yet.';
    $('code-undo').disabled = session.active || !session.changes.some(c => !c.undone_at);
  }

  function renderContext() {
    const context = session.context;
    $('code-context').hidden = !context?.window;
    if (!context?.window) return;
    const {used, window:size} = context, parts = context.parts || {messages:used};
    const share = Math.min(100, Math.round(100 * used / size));
    const left = Math.max(0, size - used);
    const reserve = context.compacts_at ? Math.min(left, size - context.compacts_at) : 0;
    const rows = [['messages', 'Messages', parts.messages], ['results', 'Files and command output', parts.results],
                  ['tools', 'Tools', parts.tools], ['system', 'System prompt', parts.system],
                  ['reserve', 'Kept free for the reply', reserve], ['free', 'Free space', left - reserve]]
      .filter(([key, , tokens]) => tokens > 0 || key === 'free');
    const short = tokens => tokens >= 1000 ? `${(tokens / 1000).toFixed(1).replace(/\.0$/, '')}k` : number(tokens);
    $('code-context-share').textContent = `${share}% used${context.role === 'reviewer' ? ' · reviewer' : ''}`;
    $('code-context-text').textContent = `${short(used)} of ${short(size)} tokens`;
    $('code-context-bar').setAttribute('aria-label', `${share}% of the context window is used`);
    $('code-context-bar').replaceChildren(...rows.filter(([key]) => key !== 'free').map(([key, , tokens]) => {
      const piece = el('span', `ctx-${key}`);
      piece.style.width = `${100 * tokens / size}%`;
      return piece;
    }));
    $('code-context-parts').replaceChildren(...rows.map(([key, label, tokens]) => {
      const row = el('li');
      row.append(el('i', `ctx-${key}`), el('span', '', label), el('span', '', short(tokens)),
                 el('span', '', `${(100 * tokens / size).toFixed(1)}%`));
      return row;
    }));
  }

  function renderPlan() {
    const plan = session.plan || [];
    $('code-plan').hidden = !plan.length;
    $('code-plan-title').textContent = `Task list: ${plan.filter(i => i.status === 'done').length} of ${plan.length} done`;
    $('code-plan-items').replaceChildren(...plan.map(item =>
      el('li', item.status, `${{done:'✓', in_progress:'▸', pending:'○'}[item.status]}  ${item.step}`)));
  }

  /* Whether this session's commands wait for approval. A Studio from before sessions could change this answers without
     `command_mode`; this page then answers the prompts itself, for as long as it is open. */
  const pageMode = {
    key:() => `dgpu-coding-commands-${selected}`,
    get() { try { return sessionStorage.getItem(pageMode.key()); } catch { return null; } },
    set(mode) { try { sessionStorage.setItem(pageMode.key(), mode); } catch { /* private window */ } },
  };
  const commandMode = () => session.command_mode || pageMode.get() || session.request?.command_mode || 'ask';
  let settingCommands = false;

  async function answerForUser() {
    const mode = commandMode();
    if (session.command_mode || !session.approval || mode === 'ask') return;
    const id = selected, approval_id = session.approval.id;
    session.approval = null;
    try { await post(`${base}/sessions/${id}/approve`, {approval_id, approve:mode === 'auto'}); }
    catch { /* already answered; if not, the next look tries again */ }
  }

  async function setCommands(mode) {
    if (!selected || !session || settingCommands) return;
    fail();
    settingCommands = true;
    try {
      if (session.command_mode) {
        const id = selected;
        const answer = await post(`${base}/sessions/${id}/commands`, {command_mode:mode});
        if (id === selected) session.command_mode = answer.command_mode;
      } else {
        pageMode.set(mode);
        await answerForUser();
      }
    } catch (error) { fail(error); }
    finally { settingCommands = false; }
    renderSession();
    await poll();
  }

  function renderCommands() {
    const mode = commandMode(), here = !session.command_mode && mode !== (session.request?.command_mode || 'ask');
    if (!settingCommands && $('code-session-commands').value !== mode) $('code-session-commands').value = mode;
    const what = {auto:'Commands run without asking, with your account\'s permissions. Undo covers file edits only.',
                  ask:'', off:'Commands are rejected without asking.'}[mode];
    $('code-session-note').textContent = what + (here && session.active && mode !== 'ask' ? ' Keep this page open: it answers for you.' : '');
    $('code-auto-active').hidden = !session.active || mode !== 'auto';
  }

  function renderSession() {
    const empty = !session;
    $('code-empty').hidden = !empty;
    $('code-session').hidden = empty;
    $('code-files-card').hidden = empty;
    if (empty) return;
    $('code-title').textContent = session.title;
    $('code-path').textContent = session.workspace;
    $('code-status').textContent = labels[session.status] || session.status;
    $('code-status').className = `code-state ${session.status}`;
    renderCommands();
    $('code-cancel').hidden = !session.active;
    $('code-send').disabled = session.active;
    $('code-continue').hidden = session.active || !['interrupted', 'failed', 'incomplete', 'cancelled'].includes(session.status);
    $('code-warning').hidden = !session.warning;
    if ($('code-warning').textContent !== (session.warning || '')) $('code-warning').textContent = session.warning || '';
    const approval = session.approval;
    $('code-approval').hidden = !approval;
    if (approval) {
      $('code-command').textContent = approval.command;
      $('code-reason').textContent = approval.reason || '';
      $('code-approval').dataset.id = approval.id;
    }
    renderContext();
    renderPlan();
    renderLive();
    renderResult();
    renderChanges();
  }

  function append(events) {
    const log = $('code-log');
    const follow = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
    for (const event of events) {
      if (event.id <= lastEvent) continue;
      lastEvent = event.id;
      log.append(eventNode(event));
    }
    if (follow) log.scrollTop = log.scrollHeight;
  }

  function schedule() {
    clearTimeout(timer);
    if (visible && session?.active) timer = setTimeout(poll, 1000);
  }

  async function poll() {
    if (!selected || loading) return schedule();
    loading = true;
    const id = selected;
    try {
      const data = await api(`${base}/sessions/${id}?after=${lastEvent}`);
      if (id !== selected) return;
      const wasActive = session?.active;
      session = data;
      await answerForUser();
      if (id !== selected) return;
      append(data.events);
      renderSession();
      if (wasActive && !data.active) await refresh(false);
      else if (data.events.length === 500) { loading = false; return poll(); }
    } catch (error) { fail(error); }
    finally { loading = false; schedule(); }
  }

  async function open(id) {
    selected = id;
    session = null;
    lastEvent = 0;
    loading = false;
    $('code-log').replaceChildren();
    $('code-viewer').hidden = true;
    fail();
    if (overview) sessionList();
    renderSession();
    await poll();
  }

  async function showFile(path) {
    try {
      const data = path == null ? await api(`${base}/sessions/${selected}/tree`)
        : await api(`${base}/sessions/${selected}/file?path=${encodeURIComponent(path)}`);
      $('code-viewer-name').textContent = path == null ? data.workspace : path;
      $('code-viewer-body').textContent = path == null ? data.listing : data.content;
      $('code-viewer').hidden = false;
    } catch (error) { fail(error); }
  }

  async function refresh(reopen = true) {
    try {
      overview = await api(base);
      if (!overview.enabled) {
        $('code-start').disabled = true;
        fail(new Error('The coding agent is turned off in the configuration (project.coding_agent_enabled).'));
      }
      syncForm();
      sessionList();
      // after a reload, go straight back to a session that is still working or waiting for an answer
      const busy = !selected && overview.sessions.find(s => ['running', 'waiting_approval'].includes(s.status));
      if (busy) await open(busy.id);
      else if (reopen && selected) await poll();
    } catch (error) { fail(error); }
  }

  /* ---------------------------------------------------------------- wiring */
  const saved = remember.read();
  if (saved.folder) $('code-folder').value = saved.folder;
  if (saved.commands === 'off') $('code-commands').value = 'off';
  if (saved.verify === false) $('code-verify').checked = false;
  if (saved.stages === false) $('code-stages').checked = false;
  if (saved.rounds) $('code-rounds').value = saved.rounds;
  if (saved.size) $('code-size-custom').value = saved.size;
  if (saved.reviewSize) $('code-review-size-custom').value = saved.reviewSize;
  if (saved.harnesses && typeof saved.harnesses === 'object') picked = saved.harnesses;
  let restored = false;

  $('code-lane').onchange = () => {
    const onLane = overview.lanes.find(l => l.key === $('code-lane').value)?.model_id;
    if (onLane) $('code-model').value = onLane;
    const other = overview.lanes.find(l => l.key !== $('code-lane').value);
    if (other && $('code-review-lane').value === $('code-lane').value) $('code-review-lane').value = other.key;
    syncForm();
    remember.write();
  };
  $('code-model').onchange = () => { effortOptions($('code-effort'), $('code-model').value); syncForm(); remember.write(); };
  $('code-harness').onchange = () => { picked[$('code-model').value] = $('code-harness').value; harnessOptions(); remember.write(); };
  $('code-filter').oninput = () => syncForm();
  for (const id of ['code-review-model', 'code-review-lane', 'code-review-effort', 'code-rounds', 'code-verify']) {
    $(id).addEventListener('change', () => { syncForm(); remember.write(); });
  }
  $('code-commands').onchange = () => {
    $('code-auto-note').hidden = $('code-commands').value !== 'auto';
    remember.write();
  };
  for (const id of ['code-effort', 'code-folder', 'code-stages']) $(id).addEventListener('change', remember.write);
  $('code-refresh').onclick = () => refresh();
  $('code-tree').onclick = () => showFile(null);

  $('code-form').onsubmit = async event => {
    event.preventDefault();
    fail();
    $('code-start').disabled = true;
    try {
      const body = {...settings(), workspace:$('code-folder').value.trim(), create_folder:$('code-create').checked,
                    task:$('code-task').value.trim(), project_id:$('project-scope')?.value || ''};
      const held = overview.lanes.some(l => l.model_id === body.model && l.context_window === body.context_window);
      if (body.context_window && !held && !await planner.confirmLoad()) return;
      const second = body.reviewer;
      const there = second && overview.lanes.some(l => l.key === second.lane && l.model_id === second.model && (!second.context_window || l.context_window === second.context_window));
      if (second && !there && !await reviewPlanner.confirmLoad()) return;
      remember.write();
      const started = await post(`${base}/sessions`, body);
      $('code-task').value = '';
      await open(started.id);
      await refresh(false);
    } catch (error) { fail(error); }
    finally { $('code-start').disabled = false; }
  };

  $('code-follow').onsubmit = async event => {
    event.preventDefault();
    fail();
    const message = $('code-message').value.trim();
    if (!message || !selected) return;
    try {
      await post(`${base}/sessions/${selected}/messages`, {...settings(), command_mode:commandMode(), message});
      $('code-message').value = '';
      session.active = true;
      await poll();
    } catch (error) { fail(error); }
  };

  $('code-continue').onclick = async () => {
    fail();
    const id = selected;
    $('code-continue').disabled = true;
    try {
      await post(`${base}/sessions/${id}/messages`, {command_mode:commandMode(), message:
        'Continue the task from where it stopped. The last run may have been cut off in the middle of an edit, so first check '
        + 'the state of the files and run the tests. Keep what works, then finish everything that is still missing.'});
      if (id !== selected) return;
      session.active = true;
      await poll();
      await refresh(false);
    } catch (error) { fail(error); }
    finally { $('code-continue').disabled = false; }
  };

  async function act(action, body) {
    fail();
    try {
      await post(`${base}/sessions/${selected}/${action}`, body);
      await poll();
    } catch (error) { fail(error); }
  }
  $('code-cancel').onclick = () => act('cancel');
  $('code-approve').onclick = () => act('approve', {approval_id:$('code-approval').dataset.id, approve:true});
  $('code-approve-all').onclick = () => setCommands('auto');
  $('code-session-commands').onchange = () => setCommands($('code-session-commands').value);
  $('code-reject').onclick = () => act('approve', {approval_id:$('code-approval').dataset.id, approve:false});
  $('code-undo').onclick = async () => {
    if (!confirm('Undo the file changes this session made? Files you edited afterwards are left as they are. '
                 + 'Anything a command created or changed is not undone.')) return;
    await act('undo');
  };

  const original = showView;
  showView = view => {
    original(view);
    visible = view === 'coding';
    clearTimeout(timer);
    if (!visible) return;
    $('page-title').textContent = 'Coding agent';
    refresh().then(() => {
      if (!restored && overview) { restored = true; syncForm(saved); }
    });
  };
  if (location.hash.slice(1).split('/')[0] === 'coding') showView('coding');
})();
