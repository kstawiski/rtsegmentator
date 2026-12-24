// Native dialogs, downloads and links. Only the desktop app adds this file to the page (desktop/guard.py).
(() => {
  'use strict';
  const base = '/api/v1/desktop';

  // The app writes page errors to its log, because nobody sees a console.
  const send = body => fetch(base + '/page', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body)}).catch(() => {});
  const early = [];
  let loaded = false, reported = 0;
  function pageError(text) {
    if (reported++ >= 50) return;
    if (loaded) send({errors: [String(text)]}); else early.push(String(text));
  }
  window.addEventListener('error', e => { if (e.message) pageError(`${e.message} (${e.filename}:${e.lineno})`); });
  window.addEventListener('unhandledrejection', e => pageError(`Unhandled rejection: ${e.reason?.stack || e.reason}`));
  window.addEventListener('load', () => { loaded = true; send({ready: true, errors: early}); });

  async function call(path, options) {
    const response = await fetch(base + path, options), text = await response.text();
    let body = {};
    try { body = text ? JSON.parse(text) : {}; } catch (_) { body = {detail: text}; }
    if (!response.ok) throw Error(typeof body.detail === 'string' ? body.detail : `HTTP ${response.status}`);
    return body;
  }
  const json = body => ({method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  // Native dialogs stay open for minutes, longer than a web view lets one request wait.
  async function finished({id}, progress = () => {}) {
    for (;;) {
      const state = await call('/operations/' + id);
      if (state.state === 'failed') throw Error(state.error);
      if (state.state === 'done') return state;
      progress(state);
      await new Promise(resolve => setTimeout(resolve, 200));
    }
  }

  let toast, hide;
  function tell(text, failed) {
    if (!toast) {
      toast = document.createElement('p');
      toast.id = 'desktopMessage';
      toast.style.cssText = 'position:fixed;right:20px;bottom:20px;z-index:1000;max-width:420px;margin:0;padding:12px 16px;' +
        'border-radius:8px;color:#fff;box-shadow:0 4px 18px #0004;overflow-wrap:anywhere';
      document.body.append(toast);
    }
    toast.setAttribute('role', failed ? 'alert' : 'status');
    toast.style.background = failed ? '#8c1d18' : '#00525c';
    toast.textContent = text;
    toast.hidden = false;
    clearTimeout(hide);
    hide = setTimeout(() => { toast.hidden = true; }, failed ? 15000 : 6000);
  }

  async function save(url, name) {
    try {
      let started;
      if (url.protocol === 'blob:' || url.protocol === 'data:') {
        // Read the content first: the page revokes its blob address soon after the click.
        const content = await (await fetch(url.href)).blob();
        started = await call('/save-content?name=' + encodeURIComponent(name), {method: 'POST', body: content});
      } else started = await call('/save', json({path: url.pathname + url.search, name}));
      const saved = await finished(started);
      if (!saved.cancelled) tell(`Saved ${saved.name} in ${saved.folder}.`);
    } catch (error) { tell(error.message, true); }
  }
  const open = url => call('/open', json({url})).catch(error => tell(error.message, true));

  const isDownload = (link, url) => link.hasAttribute('download') || /\/(result|download)$/.test(url.pathname);
  // True when the app takes over this link.
  function follow(link, event) {
    if (!link.href) return false;
    const url = new URL(link.href, location.href);
    if (url.protocol === 'blob:' || url.protocol === 'data:' || url.origin === location.origin && isDownload(link, url)) {
      save(url, link.download || url.pathname.split('/').pop());
      return true;
    }
    if (!/^https?:$/.test(url.protocol)) return false;
    if (url.origin !== location.origin || link.target === '_blank' ||
        event && (event.ctrlKey || event.metaKey || event.shiftKey || event.button === 1)) {
      open(url.href);
      return true;
    }
    return false;
  }
  for (const type of ['click', 'auxclick']) document.addEventListener(type, event => {
    const link = event.button < 2 && event.target.closest?.('a[href]');
    if (link && follow(link, event)) event.preventDefault();
  }, true);
  // The page saves generated text by clicking a link that is not part of the document.
  const click = HTMLAnchorElement.prototype.click;
  HTMLAnchorElement.prototype.click = function () { if (this.isConnected || !follow(this)) click.call(this); };
  window.open = url => { if (url) open(new URL(url, location.href).href); return null; };

  const areas = {
    chooseFolder: {area: 'seg', other: 'chooseFiles', progress: 'uploadProgress', bar: 'uploadBar', text: 'uploadText', error: 'uploadError'},
    chooseCropFolder: {area: 'crop', other: 'chooseCropFiles', progress: 'cropProgress', bar: 'cropBar', text: 'cropText', error: 'cropError'},
  };
  const $ = id => document.getElementById(id);
  async function chooseFolder(button, ui) {
    const busy = value => { button.disabled = $(ui.other).disabled = value; };
    const problem = text => { $(ui.error).textContent = text; $(ui.error).hidden = !text; };
    busy(true);
    problem('');
    try {
      const chosen = await finished(await call('/folder', {method: 'POST'}), state => {
        if (state.total == null) return;
        $(ui.progress).hidden = false;
        $(ui.bar).value = state.total ? Math.floor(100 * state.copied / state.total) : 0;
        $(ui.text).textContent = 'Copying the folder…';
      });
      busy(false);
      if (chosen.cancelled) return;
      const files = chosen.files.map(file => ({...file, slice() { throw Error('Choose the folder again.'); }}));
      window.dispatchEvent(new CustomEvent('desktop-folder', {detail: {area: ui.area, files, session: {
        base: '/api/v1/upload-sessions/' + encodeURIComponent(chosen.session_id), limit: chosen.max_request_bytes,
        max: chosen.max_total_bytes, offsets: files.map(file => file.size), uploaded: true}}}));
    } catch (error) { problem(error.message); }
    finally { busy(false); }
  }
  document.addEventListener('click', event => {
    const button = event.target.closest?.('#chooseFolder, #chooseCropFolder');
    if (!button || button.disabled) return;
    event.preventDefault();
    event.stopPropagation();
    chooseFolder(button, areas[button.id]);
  }, true);
})();
