/* Context window picker: choose a size before a model loads, and see what it does to each GPU's memory.
   The numbers come from GET /api/load-plan; nothing is loaded to work them out. */
const LoadPlanner = (() => {
  const CUSTOM = 'custom';
  const TIGHT = 1;  // GB: closer to full than this is called tight
  const size = tokens => tokens >= 1048576 && tokens % 1048576 === 0 ? `${tokens / 1048576}M`
    : tokens % 1024 === 0 ? `${tokens / 1024}K` : number(tokens);
  const gb = value => `${value.toFixed(1)} GB`;

  /* What a size means for the chosen GPU, in a few words, for the dropdown. */
  function verdict(step, spare) {
    if (step.blocked) return step.over_gb >= .05 ? `${gb(step.over_gb)} too big` : 'too big';
    const ram = step.over_gb + step.offload_gb;
    if (ram >= .05) return `${gb(ram)} goes to system RAM`;
    return step.tokens > (spare || 0) ? 'fits, tight' : 'fits';
  }

  function card(target, plan, dimmed) {
    const over = target.over_gb >= .05, moved = target.offload_gb >= .05;
    const state = target.blocked ? 'bad' : over || moved ? 'warn' : target.free_gb < TIGHT ? 'tight' : 'ok';
    const scale = Math.max(target.total_gb, target.other_gb + target.need_gb + target.offload_gb);
    const wide = value => `${(value / scale * 100).toFixed(2)}%`;
    // The part past the end of the GPU's memory comes off the working memory first, then the context, then the model.
    let spill = target.over_gb;
    const kept = [['working', target.working_gb], ['context', target.context_gb], ['model', target.model_gb]].map(([name, value]) => {
      const cut = Math.min(spill, value);
      spill -= cut;
      return [name, value - cut];
    }).reverse();
    const bar = [['other', target.other_gb], ...kept, ['over', target.over_gb + target.offload_gb]]
      .filter(([, value]) => value > 0.005).map(([name, value]) => `<span class="lp-${name}" style="width:${wide(value)}"></span>`).join('');
    const ram = plan.ram_free_gb == null ? 'system RAM' : `system RAM (${gb(plan.ram_free_gb)} free)`;
    let line;
    const noRam = /system RAM/.test(target.blocked || '');
    if (over && target.blocked && !noRam) line = `<b>${gb(target.over_gb)} too big.</b> That part would have to go to ${ram}, which is slow, so Studio won't load it here.`;
    else if (target.blocked) line = `<b>Studio won't load this here.</b> ${esc(target.blocked)}`;
    else if (over && plan.ram_free_gb != null && target.over_gb > plan.ram_free_gb) line = `<b>${gb(target.over_gb)} too big</b>, and only ${gb(plan.ram_free_gb)} of system RAM is free. It will probably fail to load.`;
    else if (over) line = `<b>${gb(target.over_gb)} won't fit and goes to ${ram}.</b> Replies get slower, more so the more spills over.`;
    else if (moved) line = `<b>${gb(target.offload_gb)} goes to ${ram}.</b> The rest fits on the GPU. Replies are slower than with all of it there.`;
    else if (state === 'tight') line = `Fits, with only ${gb(target.free_gb)} to spare. Another app using this GPU could push some of it into system RAM.`;
    else line = `Fits, with ${gb(target.free_gb)} to spare.`;
    if (!plan.context_known) line += ' This model file does not say how much memory its context needs, so that is not counted.';
    const most = target.largest
      ? target.largest === plan.context_window ? '' : `Largest that fits comfortably: <button type="button" class="lp-link" data-tokens="${target.largest}">${size(target.largest)}</button>`
      : moved || noRam ? '' : 'This model is too big for this GPU at any size.';
    return `<div class="lp-gpu ${state}${dimmed ? ' dimmed' : ''}"><div class="lp-head"><strong>${esc(target.display)}</strong><span>${gb(target.other_gb + target.need_gb)} of ${gb(target.total_gb)}</span></div>
      <div class="lp-bar" role="img" aria-label="${esc(target.display)}: ${gb(target.other_gb + target.need_gb)} needed of ${gb(target.total_gb)}">${bar}<i style="left:${wide(target.total_gb)}"></i></div>
      <div class="lp-line">${line}</div>${most ? `<div class="sub">${most}</div>` : ''}</div>`;
  }

  function panelHtml(plan, lane, only) {
    const chosen = plan.multi ? plan.targets : plan.targets.filter(t => !lane || t.lane === lane);
    const rest = only ? [] : plan.targets.filter(t => !chosen.includes(t));
    const key = [['model', 'Model'], ['context', 'Context'], ['working', 'Working memory'], ['other', 'Other apps']];
    if ([...chosen, ...rest].some(t => t.over_gb + t.offload_gb >= .05)) key.push(['over', 'Goes to system RAM']);
    const note = plan.host_gb >= .5 ? `<div class="sub">Another ${gb(plan.host_gb)} of this model always stays in system RAM.</div>` : '';
    return chosen.map(t => card(t, plan)).join('')
      + (rest.length ? `<div class="eyebrow lp-rest">On the other GPU instead</div>${rest.map(t => card(t, plan, true)).join('')}` : '')
      + (plan.multi && chosen.some(t => t.over_gb >= .05) && chosen.some(t => t.free_gb >= TIGHT)
        ? '<div class="sub">The other GPU still has room. Set Tensor split below to put more of the model there.</div>' : '')
      + note + `<div class="lp-key">${key.map(([name, label]) => `<span><i class="lp-${name}"></i>${label}</span>`).join('')}</div><div class="sub">Estimates, for loading with nothing else of Studio's on the GPU.</div>`;
  }

  /* select: the size list. input: the number box, shown for a custom size. panel: where the GPU bars go.
     query(): {model, lane, multi, tensor_split, coding, offload, only}; offload: what the GPU has no room for may go to system RAM. only: leave out the GPU that was not chosen. auto: offer "Automatic" (value 0). changed(): optional. */
  function create({select, input, panel, query, auto = false, changed}) {
    let turn = 0, timer = null, plan = null, custom = false;
    const value = () => Math.max(0, Math.round(Number(input.value) || 0));

    function fill() {
      const {lane} = query();
      const target = plan.targets.find(t => t.lane === lane) || plan.targets.find(t => !t.blocked) || plan.targets[0];
      const wanted = value();
      const items = target.steps.map(step => [String(step.tokens), `${size(step.tokens)} — ${verdict(step, target.largest)}`]);
      if (auto) items.unshift(['0', plan.automatic ? `Automatic (${size(plan.automatic)})` : 'Automatic']);
      items.push([CUSTOM, 'Custom size…']);
      select.replaceChildren(...items.map(([id, label]) => new Option(label, id)));
      if (!custom && !items.some(([id]) => id === String(wanted))) custom = true;
      select.value = custom ? CUSTOM : String(wanted);
      input.hidden = !custom;
    }

    async function load() {
      const mine = ++turn, ask = query();
      if (!ask.model) { panel.innerHTML = ''; return null; }
      const params = new URLSearchParams({model:ask.model, context:value()});
      for (const key of ['lane', 'tensor_split']) if (ask[key]) params.set(key, ask[key]);
      for (const key of ['multi', 'coding', 'offload']) if (ask[key]) params.set(key, '1');
      try {
        const answer = await api('/api/load-plan?' + params);
        if (mine !== turn) return null;
        const limit = answer.trained_context;
        if (limit && value() > limit) { input.value = limit; custom = false; return load(); }
        answer.automatic = auto && !value() ? answer.context_window : plan?.model === answer.model ? plan.automatic : null;
        plan = answer;
        if (select) fill();
        panel.innerHTML = panelHtml(plan, ask.lane, ask.only);
        panel.querySelectorAll('[data-tokens]').forEach(button => button.onclick = () => set(Number(button.dataset.tokens)));
        return plan;
      } catch (error) {
        if (mine === turn) panel.innerHTML = `<div class="sub">Memory estimate unavailable: ${esc(error.message)}</div>`;
        return null;
      }
    }

    function refresh(delay = 150) {
      clearTimeout(timer);
      if (!panel.innerHTML) panel.innerHTML = '<div class="sub">Checking GPU memory…</div>';
      timer = setTimeout(load, delay);
    }

    function set(tokens) {
      custom = false;
      input.value = tokens;
      refresh(0);
      changed?.();
    }

    if (select) select.onchange = () => {
      if (select.value === CUSTOM) { custom = true; input.hidden = false; if (!value()) input.value = plan?.context_window || 32768; input.focus(); changed?.(); return; }
      set(Number(select.value));
    };
    input.addEventListener('input', () => { refresh(400); changed?.(); });

    /* Called right before loading. Throws when the load would be refused, so nothing already loaded is stopped for it;
       asks first when part of the model would land in system RAM. Returns false when the person says no. */
    async function confirmLoad() {
      clearTimeout(timer);
      const fresh = await load();
      if (!fresh) return true;  // no estimate: let the server decide
      const {lane} = query();
      const targets = fresh.multi ? fresh.targets : fresh.targets.filter(t => t.lane === lane);
      const stuck = targets.find(t => t.blocked);
      if (stuck) throw new Error(stuck.over_gb >= .05 && !/system RAM/.test(stuck.blocked)
        ? `${size(fresh.context_window)} of context is ${gb(stuck.over_gb)} too big for ${stuck.display}. ${stuck.largest ? `The largest that fits comfortably is ${size(stuck.largest)}.` : 'Choose another GPU or a smaller model.'}`
        : stuck.blocked);
      const spill = targets.reduce((sum, t) => sum + t.over_gb + t.offload_gb, 0);
      return spill < .05 || confirm(`${gb(spill)} will not fit in GPU memory and goes to system RAM. Replies get slower, more so the more spills over. Load it anyway?`);
    }
    return {refresh, load, value, set, confirmLoad};
  }
  return {create, size};
})();
