(() => {
  const benchPath = '/api/harness-benchmarks';
  const creatorPath = '/api/agent-jobs';
  const labels = {coding:'Coding', threejs:'Three.js', relevancy:'Relevancy scoring', agentic:'Agentic tasks', repo:'Repo work'};
  const active = job => ['running', 'cancel_requested'].includes(job?.status);
  const desk = {
    benchmarks: {prefix:'bench', path:benchPath, title:'Benchmarks', models:[], selected:null},
    creator: {prefix:'creator', path:creatorPath, title:'Three.js Creator', models:[], selected:null},
  };
  let current = null;
  let preview = null;
  let previewSequence = 0;

  function selectOptions(id, items, preferred = $(id).value) {
    const control = $(id);
    control.replaceChildren(...items.map(([value, label, disabled]) => {
      const option = new Option(label, value);
      option.disabled = Boolean(disabled);
      return option;
    }));
    if (items.some(([value, , disabled]) => value === preferred && !disabled)) control.value = preferred;
  }

  function modelsFor(state) {
    const options = state.models.map(({lane, model, busy}) => [lane, `${lane} · ${model}${busy ? ' (busy)' : ''}`, busy]);
    if (!options.length) options.push(['', 'Load a single-GPU model first', true]);
    selectOptions(`${state.prefix}-model`, options);
  }

  function chooseModel(state, control = `${state.prefix}-model`) {
    const match = state.models.find(model => model.lane === $(control).value);
    return match && !match.busy ? {lane:match.lane, model:match.model, context_window:match.context_window} : null;
  }

  function enableSubmit(state) {
    const canRun = state.prefix === 'bench' ? state.canRun : Boolean(chooseModel(state));
    $(`${state.prefix}-submit`).disabled = !state.ready || !canRun || active(state.selected);
  }

  function benchCases() {
    const state = desk.benchmarks;
    if (!state.catalog) return;
    const category = $('bench-category').value;
    const cases = state.catalog.cases.filter(item => item.category === category);
    selectOptions('bench-case', cases.map(item => [item.id, `${item.id} · ${item.name}`]));
    const modes = state.catalog.harnesses.filter(h => h.id !== 'studio' || category === 'threejs')
      .filter(h => h.id !== 'direct-api-baseline' || category !== 'repo');
    selectOptions('bench-harness', modes.map(h => [h.id, h.name + (h.available ? '' : ' (unavailable)'), !h.available]));
    const needsCode = ['coding','repo'].includes(category);
    const harness = modes.find(h => h.id === $('bench-harness').value);
    const model = chooseModel(state);
    $('bench-note').textContent = needsCode && !state.catalog.code_grader_ready
      ? `Python grading requires Docker with ${state.catalog.code_grader_image} available locally.`
      : harness?.id === 'opencode' ? 'OpenCode uses file tools in a temporary workspace.' : '';
    state.canRun = Boolean(model && cases.length && harness?.available && (!needsCode || state.catalog.code_grader_ready));
    enableSubmit(state);
  }

  function creatorModels() {
    const state = desk.creator;
    const selected = $('creator-model').value;
    selectOptions('creator-reviewer', [['', 'No reviewer'], ...state.models.filter(m => m.lane !== selected)
      .map(m => [m.lane, `${m.lane} · ${m.model}${m.busy ? ' (busy)' : ''}`, m.busy])]);
    enableSubmit(state);
  }

  function historyList(state, rows) {
    const root = $(`${state.prefix}-runs`);
    root.replaceChildren();
    if (!rows.length) { root.textContent = 'No saved runs yet.'; return; }
    for (const job of rows) {
      const button = document.createElement('button');
      button.className = 'button';
      button.type = 'button';
      const title = document.createElement('span');
      const status = document.createElement('span');
      title.textContent = state.prefix === 'bench'
        ? `${job.request.case} · ${job.request.harness} · ${job.request.lane}`
        : job.result?.scene?.name || job.request.task;
      status.textContent = job.result?.grade ? `${job.result.grade.assertions_passed}/${job.result.grade.assertions_total}` : job.status.replaceAll('_',' ');
      button.append(title, status);
      button.onclick = async () => {
        try { showRun(state, await api(`${state.path}/${encodeURIComponent(job.id)}`)); }
        catch (error) { $(`${state.prefix}-error`).textContent = error.message; }
      };
      root.append(button);
    }
  }

  async function refresh(state, includeModels = true) {
    const errorBox = $(`${state.prefix}-error`);
    try {
      const [catalog, compatibility] = await Promise.all([
        api(state.path), includeModels ? api('/api/model-harness-compatibility') : Promise.resolve(null),
      ]);
      if (current !== state) return;
      state.ready = true;
      if (compatibility) { state.models = compatibility.loaded_models; modelsFor(state); }
      errorBox.textContent = '';
      if (state.prefix === 'bench') {
        state.catalog = catalog;
        selectOptions('bench-category', catalog.categories.map(id => [id, labels[id] || id]));
        benchCases();
      } else creatorModels();
      const jobs = state.prefix === 'bench' ? catalog.runs : catalog.jobs;
      historyList(state, jobs);
      if (!state.selected && jobs.length) showRun(state, jobs[0]);
    } catch (error) {
      if (current !== state) return;
      if (includeModels) state.ready = false;
      enableSubmit(state);
      errorBox.textContent = error.message;
    }
  }

  function putDetails(area, lines, items = [], itemTitle = 'Details') {
    area.replaceChildren();
    for (const text of lines.filter(Boolean)) {
      const line = document.createElement('div');
      line.textContent = text;
      area.append(line);
    }
    if (!items.length) return;
    const details = document.createElement('details');
    const label = document.createElement('summary');
    const list = document.createElement('ul');
    label.textContent = itemTitle;
    items.forEach(text => { const item = document.createElement('li'); item.textContent = text; list.append(item); });
    details.append(label, list);
    area.append(details);
  }

  function showRun(state, job, refreshList = false) {
    if (current !== state) return;
    clearTimeout(state.timer);
    state.selected = job;
    $(`${state.prefix}-cancel`).style.display = job.status === 'running' ? '' : 'none';
    $(`${state.prefix}-cancel`).hidden = job.status !== 'running';
    enableSubmit(state);
    const result = job.result;
    const timing = result?.elapsed_seconds == null ? '' : `${Number(result.elapsed_seconds).toFixed(1)} s`;
    const summary = [job.status.replaceAll('_',' '), timing].filter(Boolean).join(' · ');
    if (state.prefix === 'bench') {
      const grade = result?.grade;
      putDetails($('bench-result'), [summary, `${job.request.harness} · ${job.request.model} · ${job.request.lane}`,
        grade && `${grade.passed ? 'Passed' : 'Failed'} ${grade.assertions_passed}/${grade.assertions_total} checks`,
        result?.harness_exit_code ? `Harness exit code ${result.harness_exit_code}` : '', job.error],
        grade ? Object.entries(grade.assertions).map(([name, passed]) => `${passed ? 'Pass' : 'Fail'} · ${name}${grade.issues[name] ? ' · '+grade.issues[name] : ''}`) : [], 'Scored checks');
    } else {
      const geometry = result?.geometry;
      putDetails($('creator-result'), [summary, job.error, result?.scene?.name,
        geometry && `${geometry.part_count} parts · ${geometry.dimensions.map(n => Number(n.toFixed(3))).join(' × ')}`,
        result?.review && `Review · ${result.review.verdict}`], result?.review?.notes || [], 'Reviewer notes');
      const link = $('creator-download');
      const url = result?.artifact_url;
      link.style.display = url ? '' : 'none';
      if (url) { link.href = url; renderPreview(url); }
      else stopPreview(active(job) ? 'Generating your scene…' : 'No asset is available for this job.');
    }
    if (active(job)) {
      state.timer = setTimeout(async () => {
        try {
          const next = await api(`${state.path}/${job.id}`);
          if (state.selected?.id === job.id) showRun(state, next, !active(next));
        } catch (error) {
          if (current === state) $(`${state.prefix}-error`).textContent = error.message;
        }
      }, 1000);
    }
    if (refreshList) refresh(state, true);
  }

  async function submit(state, payload) {
    const button = $(`${state.prefix}-submit`);
    const errorBox = $(`${state.prefix}-error`);
    errorBox.textContent = '';
    button.disabled = true;
    try { showRun(state, await api(state.path, {method:'POST', body:JSON.stringify(payload)})); }
    catch (error) { errorBox.textContent = error.message; }
    finally { enableSubmit(state); }
  }

  function stopPreview(message = 'Your generated asset will appear here.') {
    previewSequence++;
    preview?.dispose?.();
    preview = null;
    $('creator-empty').textContent = message;
    $('creator-empty').hidden = false;
  }

  async function renderPreview(url) {
    if (preview?.url === url) return;
    stopPreview('Opening preview…');
    const sequence = previewSequence;
    preview = {url};
    try {
      const [THREE, response] = await Promise.all([import('/static/three/three.module.min.js'), fetch(url)]);
      if (!response.ok) throw new Error('The asset could not be loaded.');
      const moduleUrl = URL.createObjectURL(new Blob([await response.text()], {type:'text/javascript'}));
      let module;
      try { module = await import(moduleUrl); }
      finally { URL.revokeObjectURL(moduleUrl); }
      if (previewSequence !== sequence) return;
      const root = $('creator-viewport');
      const renderer = new THREE.WebGLRenderer({antialias:true});
      renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x10151e);
      const asset = module.createAsset(THREE);
      scene.add(asset);
      const box = new THREE.Box3().setFromObject(asset);
      const center = box.getCenter(new THREE.Vector3());
      const size = box.getSize(new THREE.Vector3());
      const radius = Math.max(size.length(), 0.01);
      const ambient = new THREE.HemisphereLight(0xeaf4ff, 0x56617a, 2.0);
      const light = new THREE.DirectionalLight(0xffecd4, 3.5);
      light.position.set(4,7,5);
      scene.add(ambient,light);
      const grid = new THREE.GridHelper(radius*2.3, 12, 0x496075, 0x2b3947);
      grid.position.set(center.x, box.min.y - radius*0.02, center.z);
      scene.add(grid);
      const camera = new THREE.PerspectiveCamera(38,1,radius/1000,radius*100);
      const canvas = renderer.domElement;
      canvas.tabIndex = 0;
      canvas.setAttribute('aria-label','Scene preview. Drag or use the arrow keys to rotate. Scroll to zoom.');
      let yaw = 0.65, pitch = 0.45, zoom = 1.55;
      function draw() {
        const width = root.clientWidth, height = root.clientHeight;
        if (!width || !height) return;
        camera.aspect = width / height;
        camera.updateProjectionMatrix();
        const distance = radius * zoom * Math.max(1, 1 / camera.aspect);
        camera.position.set(center.x+distance*Math.sin(yaw)*Math.cos(pitch), center.y+distance*Math.sin(pitch), center.z+distance*Math.cos(yaw)*Math.cos(pitch));
        camera.lookAt(center);
        renderer.setSize(width,height,false);
        renderer.render(scene,camera);
      }
      function rotate(x,y) { yaw += x; pitch = Math.max(-1.35, Math.min(1.35, pitch+y)); draw(); }
      let pointer = null;
      canvas.addEventListener('pointerdown', event => { pointer = [event.clientX,event.clientY]; canvas.setPointerCapture(event.pointerId); });
      canvas.addEventListener('pointermove', event => {
        if (!pointer) return;
        rotate((pointer[0]-event.clientX)*0.009, (event.clientY-pointer[1])*0.009);
        pointer = [event.clientX,event.clientY];
      });
      ['pointerup','pointercancel','lostpointercapture'].forEach(kind => canvas.addEventListener(kind, () => { pointer = null; }));
      canvas.addEventListener('wheel', event => { event.preventDefault(); zoom = Math.min(8,Math.max(0.55,zoom*Math.exp(event.deltaY*0.001))); draw(); }, {passive:false});
      canvas.addEventListener('keydown', event => {
        const move = {ArrowLeft:[0.15,0],ArrowRight:[-0.15,0],ArrowUp:[0,0.15],ArrowDown:[0,-0.15]}[event.key];
        if (move) { event.preventDefault(); rotate(...move); }
      });
      const observer = new ResizeObserver(draw);
      observer.observe(root);
      $('creator-empty').hidden = true;
      root.append(canvas);
      preview = {url, dispose() {
        observer.disconnect();
        scene.traverse(child => { child.geometry?.dispose(); child.material?.dispose(); });
        renderer.dispose();
        canvas.remove();
      }};
      draw();
    } catch (error) {
      if (previewSequence === sequence) stopPreview(`Preview unavailable. ${error.message}`);
    }
  }

  $('bench-category').onchange = benchCases;
  $('bench-harness').onchange = benchCases;
  $('bench-model').onchange = benchCases;
  $('creator-model').onchange = creatorModels;
  $('bench-form').onsubmit = event => {
    event.preventDefault();
    submit(desk.benchmarks, {case:$('bench-case').value, harness:$('bench-harness').value, ...chooseModel(desk.benchmarks),
                            max_runtime_minutes:Number($('bench-time').value)});
  };
  $('creator-form').onsubmit = event => {
    event.preventDefault();
    const brief = $('creator-task').value.trim();
    const dimensions = ['x','y','z'].map(axis => $(`creator-${axis}`).value);
    if (!brief || dimensions.some(Boolean) && !dimensions.every(Boolean)) {
      $('creator-error').textContent = !brief ? 'Enter an asset brief.' : 'Enter all three dimensions or leave them empty.';
      return;
    }
    const payload = {harness:'studio', skill:'threejs-asset', task:brief, ...chooseModel(desk.creator), local_only:true};
    const reviewer = chooseModel(desk.creator, 'creator-reviewer');
    if (reviewer) payload.reviewer = reviewer;
    if (dimensions.every(Boolean)) payload.max_dimensions = dimensions.map(Number);
    submit(desk.creator, payload);
  };
  Object.values(desk).forEach(state => {
    $(`${state.prefix}-refresh`).onclick = () => refresh(state);
    $(`${state.prefix}-cancel`).onclick = async () => {
      if (!state.selected) return;
      try { showRun(state, await api(`${state.path}/${state.selected.id}/cancel`, {method:'POST',body:'{}'})); }
      catch (error) { $(`${state.prefix}-error`).textContent = error.message; }
    };
  });
  const original = showView;
  showView = view => {
    if (current) clearTimeout(current.timer);
    if (current === desk.creator && view !== 'creator') stopPreview();
    original(view);
    current = desk[view] || null;
    if (current) {
      $('page-title').textContent = current.title;
      refresh(current);
      if (current.selected) showRun(current,current.selected);
    }
  };
  const deepLink = location.hash.slice(1).split('/')[0];
  if (desk[deepLink]) showView(deepLink);
})();
