'use strict';

// The Compute page and the wording of the desktop app. On a server this script changes nothing.
const Compute = (() => {
  const PLACES = {local:'this computer', server:'your compute server', colab:'Google Colab'};
  const WORDS = [
    ['Starting upload…', 'Reading the files…'], ['Upload complete. Inspecting', 'Files copied. Inspecting'],
    ['Upload complete. Queueing CPU crop…', 'Files copied. Starting the crop…'],
    ['Upload and inspection complete.', 'Inspection complete.'], ['Uploading ', 'Copying '],
    ['Loading model catalog. Worker checks can take a few minutes…', 'Loading the model list…'],
    ['Worker status unavailable', 'Status unavailable']];
  let desktop = false, state = null, seen = null, visible = false, busy = false, last = 0, usageFor = null, api = {};
  const $ = id => document.getElementById(id);

  function say(text) {
    if (!desktop) return text;
    const found = WORDS.find(([from]) => text.startsWith(from));
    return found ? found[1] + text.slice(found[0].length) : text;
  }
  function retention(hours) {
    const time = hours % 24 || hours < 48 ? hours + ' hours' : hours / 24 + ' days';
    return hours >= 24 * 365 * 10 ? 'Studies and results stay in this app until you delete them.' :
      'Image copies and results are deleted after ' + time + '. Your original files stay.';
  }
  function gigabytes(value) { return Number.isFinite(value) ? (value < 10 ? value.toFixed(1) : Math.round(value)) + ' GB' : 'Not known'; }
  function facts(hardware) {
    const gpu = hardware.gpu || {}, memory = gpu.kind === 'cuda' && gpu.memory_mb ? ', ' + gigabytes(gpu.memory_mb / 1024) : '';
    const system = {macos:'macOS', windows:'Windows', linux:'Linux'}[hardware.os] || hardware.os;
    return [['Graphics', gpu.kind ? (gpu.name || 'Graphics card') + memory : 'No supported graphics card'],
      ['Memory', gigabytes(hardware.ram_gb)], ['Free disk space', gigabytes(hardware.disk_free_gb)],
      ['System', [system, hardware.arch].filter(Boolean).join(', ') || 'Not known']];
  }
  function runtimeView({hardware, runtime}) {
    const size = Number.isFinite(runtime.size_bytes) ? ' They use ' + gigabytes(runtime.size_bytes / 1024 ** 3) + ' of disk space.' : '';
    const verdict = hardware.capable ? 'This computer can run the models.' : 'This computer cannot run the models. ' + (hardware.reason || '');
    const view = {
      absent:{label:'Not set up', level:'', action:'Set up local models',
        text:runtime.detail || 'The setup downloads the software that runs the models into the folder of this app. It needs an internet connection and several gigabytes of free disk space.'},
      installing:{label:'Setting up', level:'processing', text:runtime.detail || 'Setting up the local models.'},
      ready:{label:'Ready', level:'good', text:['The local models are set up.', runtime.detail].filter(Boolean).join(' ') + size, remove:true},
      failed:{label:'Setup failed', level:'failed', action:'Try the setup again', text:'The local models could not be set up.', remove:true},
      outdated:{label:'Update needed', level:'warning', action:'Update local models', remove:true,
        text:runtime.detail || 'This version of the app needs newer local models. Update them to run jobs on this computer.'}
    }[runtime.state] || {label:'Not known', level:'warning', text:runtime.detail || ''};
    if (hardware.installable === false && !view.remove) Object.assign(view, {action:undefined, text:'Connect a compute server or Google Colab to run the models.'});
    // A computer below the requirements can still be tried, but the page does not suggest it.
    return {...view, verdict, primary:hardware.capable, action:view.action && !hardware.capable && runtime.state === 'absent' ? 'Set up anyway' : view.action,
      error:runtime.error || '', // An update can fail while the earlier models still work.
      progress:runtime.state === 'installing' ? runtime.progress ?? null : undefined};
  }
  function serverView({server}) {
    return !server.connected ? {label:'Not connected', level:''} : server.checking ? {label:'Checking…', level:''} :
      server.problem ? {label:'Not available', level:'warning'} : {label:'Connected', level:'good'};
  }
  function serverFacts({server}) {
    const {gpu, queue} = server, jobs = queue ? queue.running + queue.waiting : 0;
    return [['Address', server.url], ['Graphics', server.version && (gpu ? gpu.name + (gpu.memory_mb ? ', ' + gigabytes(gpu.memory_mb / 1024) : '') : 'No supported graphics card')],
      ['Version', server.version], ['Queue', queue && !server.problem && (jobs ? jobs + (jobs === 1 ? ' job' : ' jobs') : 'Empty')]].filter(([, value]) => value);
  }
  function colabView({account, consent}) {
    return !consent.accepted ? {label:'Not set up', level:''} : !account.connected ? {label:'Not connected', level:'warning'} : {label:'Connected', level:'good'};
  }
  function accountText({account, consent}) {
    return account.connected ? 'Connected' + (account.email ? ' as ' + account.email : '') + '.' :
      consent.accepted ? [account.detail, 'Jobs use the GPU of your own Google account.'].filter(Boolean).join(' ') : 'Accept the conditions first.';
  }
  function unitsText(usage) {
    return Number.isFinite(usage?.balance) ? 'Compute units left: ' + Number(usage.balance.toFixed(1)) : 'Google did not report the compute units left.';
  }
  function placeText(job) { return desktop && PLACES[job.execution_backend] ? 'This job runs on ' + PLACES[job.execution_backend] + '.' : ''; }

  function error(id, message) { $(id).textContent = message || ''; $(id).hidden = !message; }
  function text(id, value) { if ($(id).textContent !== value) $(id).textContent = value; }
  function pill(id, view) { text(id, view.label); $(id).className = 'pill ' + view.level; }
  function list(id, rows) {
    $(id).replaceChildren(...rows.flatMap(([name, value]) => {
      const dt = document.createElement('dt'), dd = document.createElement('dd');
      dt.textContent = name; dd.textContent = value;
      return [dt, dd];
    }));
  }
  function render() {
    const focused = document.activeElement;
    paint();
    if (focused?.closest('#computePage .panel')) keepFocus(focused);
  }
  // A button that is no longer offered passes the focus to the heading of its panel.
  function keepFocus(button) {
    (button.getClientRects().length && !button.disabled ? button : button.closest('.panel').querySelector('h2')).focus({preventScroll:true});
  }
  function paint() {
    const view = runtimeView(state), account = state.account, accepted = state.consent.accepted;
    for (const input of document.querySelectorAll('[name=computeBackend]')) input.checked = input.value === state.settings.backend;
    text('computeEffect', state.effective.text);
    $('computeEffect').classList.toggle('is-ready', Boolean(state.effective.backend));

    pill('localState', view);
    text('localVerdict', view.verdict);
    $('localVerdict').className = state.hardware.capable ? '' : 'notice';
    list('localFacts', facts(state.hardware));
    text('runtimeText', view.text);
    $('runtimeBar').hidden = view.progress === undefined;
    if (Number.isFinite(view.progress)) $('runtimeBar').value = view.progress; else $('runtimeBar').removeAttribute('value');
    text('runtimeError', view.error); $('runtimeError').hidden = !view.error;
    text('runtimeInstall', view.action || ''); $('runtimeInstall').hidden = !view.action;
    $('runtimeInstall').classList.toggle('primary', view.primary);
    $('runtimeCancel').hidden = state.runtime.state !== 'installing';
    $('runtimeCancel').disabled = state.runtime.detail === 'Cancelling';
    $('runtimeRemove').hidden = !view.remove;

    const server = state.server;
    pill('serverState', serverView(state));
    $('serverGuide').href = server.guide;
    text('serverProblem', !server.checking && server.problem || ''); $('serverProblem').hidden = !$('serverProblem').textContent;
    list('serverFacts', serverFacts(state)); $('serverFacts').hidden = !server.connected;
    $('serverPlain').hidden = !server.connected || server.encrypted;
    $('serverForm').hidden = server.connected; $('serverDisconnect').hidden = !server.connected;

    pill('colabState', colabView(state));
    if ($('consentPoints').children.length !== state.consent.points.length)
      $('consentPoints').replaceChildren(...state.consent.points.map(point => Object.assign(document.createElement('li'), {textContent:point})));
    $('consentForm').hidden = accepted; $('consentGiven').hidden = !accepted;
    if (accepted) text('consentDate', 'You accepted these conditions on ' + new Date(state.consent.accepted_at).toLocaleDateString() + '.');
    if ($('consentDetails').dataset.accepted !== String(accepted)) {
      $('consentDetails').dataset.accepted = String(accepted);
      $('consentDetails').open = !accepted;
    }
    text('accountText', accountText(state));
    $('accountConnect').hidden = account.connected || !$('signIn').hidden;
    $('accountConnect').disabled = !accepted;
    $('accountDisconnect').hidden = !account.connected;
    if (account.connected) $('signIn').hidden = true;
    const gpu = $('colabGpu');
    if (gpu.options.length !== state.gpus.length) gpu.replaceChildren(...state.gpus.map(name => new Option(name, name)));
    gpu.value = state.settings.gpu;
    $('colabUnits').hidden = !account.connected;
    if (account.connected && visible && usageFor !== (account.email || '')) loadUnits(); // Google can leave the address out.
    if (!account.connected) usageFor = null;
  }
  async function loadUnits() {
    usageFor = state.account.email || '';
    text('colabUnits', 'Reading the compute units…');
    try { text('colabUnits', unitsText((await api.request('/api/v1/compute/colab/usage')).usage)); }
    catch (problem) { text('colabUnits', 'The compute units could not be read. ' + problem.message); }
  }
  function apply(next) {
    state = next;
    last = Date.now();
    render();
    const ready = Boolean(state.effective.backend), sent = {colab:' The images are uploaded to Google', server:' The images are sent'}[state.effective.backend];
    $('computeSetup').hidden = ready || state.server.checking;
    text('computeSetupText', state.effective.text);
    text('reviewCompute', state.effective.text + (sent ? sent + ' without the attributes that identify the patient.' : ''));
    $('reviewCompute').hidden = !ready;
    // Another place can offer other models.
    const key = JSON.stringify([state.effective, state.runtime.state, state.account.connected, state.consent.accepted, state.server.connected, state.server.problem]);
    if (seen !== null && seen !== key) api.changed();
    seen = key;
  }
  async function refresh() {
    if (busy) return;
    busy = true;
    try { apply(await api.request('/api/v1/compute')); error('statusError', ''); }
    catch (problem) { error('statusError', 'The status could not be read. ' + problem.message); }
    finally { busy = false; }
  }
  // Buttons are disabled while their request runs, and an answer replaces the whole state.
  // A refusal is shown beside the control that caused it.
  async function send(button, method, path, body, place = 'accountError') {
    for (const id of ['choiceError', 'localError', 'serverError', 'consentError', 'accountError']) error(id, '');
    const focused = button && document.activeElement === button;
    if (button) button.disabled = true;
    try {
      const options = {method};
      if (body) Object.assign(options, {headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
      const result = await api.request('/api/v1/compute' + path, options);
      if (result.settings) apply(result);
      return result;
    } catch (problem) {
      error(place, problem.message);
      return null;
    } finally {
      if (button) button.disabled = false;
      if (state) paint();
      if (focused && (document.activeElement === button || document.activeElement === document.body)) keepFocus(button);
    }
  }
  function signingIn(open) {
    $('signIn').hidden = !open;
    if (!open) { $('signInCode').value = ''; $('signInLink').removeAttribute('href'); }
    if (state) render();
  }
  function wire() {
    for (const input of document.querySelectorAll('[name=computeBackend]')) input.onchange = () => send(null, 'PUT', '', {backend:input.value}, 'choiceError');
    $('colabGpu').onchange = event => send(null, 'PUT', '', {gpu:event.target.value});
    $('runtimeInstall').onclick = event => send(event.target, 'POST', '/runtime', null, 'localError').then(ok => { if (ok) $('runtimeCancel').focus(); });
    $('runtimeCancel').onclick = event => send(event.target, 'POST', '/runtime/cancel', null, 'localError');
    $('runtimeRemove').onclick = () => $('removeDialog').showModal();
    $('confirmRemove').onclick = async event => {
      $('removeDialog').close();
      text('runtimeText', 'Removing the local models…');
      if (await send($('runtimeRemove'), 'DELETE', '/runtime', null, 'localError')) $('runtimeInstall').focus();
    };
    $('serverForm').onsubmit = async event => {
      event.preventDefault();
      const url = $('serverUrl').value.trim(), key = $('serverKey').value.trim();
      if (!await send($('serverConnect'), 'PUT', '/server', {url, key}, 'serverError')) return;
      $('serverUrl').value = $('serverKey').value = '';
      $('serverDisconnect').focus();
    };
    $('serverDisconnect').onclick = event => send(event.target, 'DELETE', '/server', null, 'serverError').then(ok => { if (ok) $('serverUrl').focus(); });
    $('consentRead').onchange = event => { $('consentAccept').disabled = !event.target.checked; };
    $('consentForm').onsubmit = async event => {
      event.preventDefault();
      if (!$('consentRead').checked) return;
      if (await send($('consentAccept'), 'POST', '/colab/consent', {accepted:true, version:state.consent.version}, 'consentError')) {
        (state.account.connected ? $('consentWithdraw') : $('accountConnect')).focus();
      }
      $('consentRead').checked = false;
      $('consentAccept').disabled = true;
    };
    $('consentWithdraw').onclick = event => send(event.target, 'POST', '/colab/consent', {accepted:false}, 'consentError').then(ok => { if (ok) $('consentRead').focus(); });
    $('accountConnect').onclick = async event => {
      const result = await send(event.target, 'POST', '/colab/sign-in');
      if (!result) return;
      $('signInLink').href = result.url;
      signingIn(true);
      $('signInLink').focus();
    };
    $('signInCancel').onclick = () => { signingIn(false); $('accountConnect').focus(); };
    $('signIn').onsubmit = async event => {
      event.preventDefault();
      const code = $('signInCode').value.trim();
      if (!code) { $('signInCode').focus(); return; }
      if (await send($('signInFinish'), 'POST', '/colab/sign-in/complete', {code})) { signingIn(false); $('accountDisconnect').focus(); }
      else $('signInCode').select();
    };
    $('accountDisconnect').onclick = event => send(event.target, 'POST', '/colab/sign-out').then(ok => { if (ok) $('accountConnect').focus(); });
  }
  function init(config, hooks) {
    api = hooks;
    if (config.worker_mode !== 'desktop') {
      if (location.hash === '#compute') location.hash = 'new';
      return;
    }
    if (!desktop) {
      desktop = true;
      document.title = 'RTsegmentator';
      for (const el of document.querySelectorAll('[data-desktop]')) el.textContent = el.dataset.desktop;
      for (const el of document.querySelectorAll('[data-desktop-only]')) el.hidden = false;
      wire();
      // The setup changes every few seconds. Otherwise a slow check notices what other windows and the server changed.
      setInterval(() => { if (Date.now() - last > (state?.runtime.state === 'installing' || state?.server.checking ? 1500 : 10000)) refresh(); }, 1000);
    }
    if (Number.isFinite(config.max_upload_bytes)) $('uploadLimit').textContent = 'Largest study: ' + formatBytes(config.max_upload_bytes) + '.';
    if (Number.isFinite(config.retention_hours)) $('retention').textContent = retention(config.retention_hours);
    refresh();
  }
  function show(open) {
    visible = open;
    if (open && desktop) { usageFor = null; refresh(); }
  }
  // A refusal links to the page that resolves it.
  function explain(el, problem) {
    el.textContent = problem?.message || '';
    el.hidden = !problem;
    if (problem?.code !== 'compute') return false;
    el.append(' ', Object.assign(document.createElement('a'), {href:'#compute', textContent:'Open Compute'}));
    return true;
  }
  return {init, show, say, explain, retention, facts, runtimeView, serverView, serverFacts, colabView, accountText, unitsText, placeText};
})();
if (typeof module !== 'undefined' && module.exports) module.exports = {Compute};
