'use strict';

// Pixel coordinates refer to pixel centres, including the top-left pixel (0, 0).
// The same affine transform is used for the PNG and every contour path.
const DicomUI = (() => {
  const escape = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const identity = () => ({a:1, b:0, c:0, d:1});
  function displayOrientation(series, standard = true) {
    if (!standard) return identity();
    const column = series?.column_direction, row = series?.row_direction;
    // Only signed patient-axis permutations qualify. An axial plane can still
    // have oblique in-plane edges; do not snap those to a different orientation.
    const axis = v => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite)
      && v.every(n => Math.abs(n - Math.round(n)) <= 1e-4)
      && v.reduce((sum,n) => sum + Math.abs(Math.round(n)), 0) === 1;
    if (!axis(column) || !axis(row)) return identity();
    const c = column.map(Math.round), r = row.map(Math.round);
    const dot = (u,v) => u.reduce((sum,n,i) => sum + n*v[i], 0);
    if (dot(c,r) !== 0) return identity();
    const normalAxis = [0,1,2].find(i => !c[i] && !r[i]);
    // DICOM LPS: screen right/down = L/P (axial), L/F (coronal), P/F (sagittal).
    const right = normalAxis === 0 ? [0,1,0] : [1,0,0];
    const down = normalAxis === 2 ? [0,1,0] : [0,0,-1];
    return {a:dot(c,right), b:dot(c,down), c:dot(r,right), d:dot(r,down)};
  }
  function directionLabel(vector) {
    if (!Array.isArray(vector) || vector.length !== 3 || !vector.every(Number.isFinite)) return '?';
    const length = Math.hypot(...vector); if (!length) return '?';
    return vector.map((v,i) => ({magnitude:Math.abs(v)/length, letter:(v < 0 ? ['R','A','F'] : ['L','P','H'])[i]}))
      .sort((a,b) => b.magnitude-a.magnitude).filter((v,i) => i === 0 || v.magnitude >= .3 - 1e-12)
      .slice(0,2).map(v => v.letter).join('');
  }
  function orientationMarkers(series, display = identity()) {
    const column = series?.column_direction, row = series?.row_direction;
    if (!Array.isArray(column) || !Array.isArray(row)) return {left:'?',right:'?',top:'?',bottom:'?'};
    const right = column.map((v,i) => v*display.a + row[i]*display.c);
    const down = column.map((v,i) => v*display.b + row[i]*display.d);
    return {left:directionLabel(right.map(v => -v)), right:directionLabel(right),
      top:directionLabel(down.map(v => -v)), bottom:directionLabel(down)};
  }
  // Pixel edges on the display, relative to the shorter edge. DICOM gives the row spacing first.
  function pixelShape(display, spacing) {
    const [row, column] = spacing?.length === 2 && spacing.every(v => Number.isFinite(v) && v > 0) ? spacing : [1,1];
    const shorter = Math.min(row, column), {a,b,c,d} = display;
    return {a:a*column/shorter, b:b*column/shorter, c:c*row/shorter, d:d*row/shorter};
  }
  function displaySize(columns, rows, display, spacing) {
    const {a,b,c,d} = pixelShape(display, spacing);
    return [Math.abs(a)*columns + Math.abs(c)*rows, Math.abs(b)*columns + Math.abs(d)*rows];
  }
  function imageTransform(columns, rows, width, height, view = {zoom:1, x:0, y:0}, display = identity(), spacing = null) {
    const {a,b,c,d} = pixelShape(display, spacing);
    const [displayWidth, displayHeight] = displaySize(columns, rows, display, spacing);
    const scale = Math.min(width / displayWidth, height / displayHeight) * view.zoom;
    const minX = Math.min(0,a*(columns-1)) + Math.min(0,c*(rows-1));
    const minY = Math.min(0,b*(columns-1)) + Math.min(0,d*(rows-1));
    return {scale, a:a*scale, b:b*scale, c:c*scale, d:d*scale,
      x:(width - displayWidth*scale)/2 + view.x + (Math.abs(a)+Math.abs(c))*scale/2 - minX*scale,
      y:(height - displayHeight*scale)/2 + view.y + (Math.abs(b)+Math.abs(d))*scale/2 - minY*scale};
  }
  function pixelToScreen(point, transform) {
    const {a,b,c,d,x,y} = transform;
    return [point[0]*a + point[1]*c + x, point[0]*b + point[1]*d + y];
  }
  function screenToPixel(point, transform) {
    const {a,b,c,d,x,y} = transform, determinant = a*d-b*c;
    return [(d*(point[0]-x)-c*(point[1]-y))/determinant, (-b*(point[0]-x)+a*(point[1]-y))/determinant];
  }
  function zoomAt(view, factor, anchor, geometry) {
    const {columns, rows, width, height, display, pixel_spacing} = geometry;
    const pixel = screenToPixel(anchor, imageTransform(columns, rows, width, height, view, display, pixel_spacing));
    const next = {...view, zoom:Math.max(.5, Math.min(8, view.zoom * factor))};
    const moved = pixelToScreen(pixel, imageTransform(columns, rows, width, height, next, display, pixel_spacing));
    next.x += anchor[0] - moved[0]; next.y += anchor[1] - moved[1];
    return next;
  }
  function visibility(keys, previous = null) {
    return new Set(keys.filter(key => !previous || previous.has(key)));
  }
  function setVisible(previous, keys, show) {
    const next = new Set(previous);
    keys.forEach(key => show ? next.add(key) : next.delete(key));
    return next;
  }
  const middleSlice = roi => roi.slices?.length ? roi.slices[Math.floor(roi.slices.length / 2)] : null;
  const color = value => /^#[0-9a-f]{6}$/i.test(value) ? value : '#ffd166';
  async function json(url, signal) {
    const response = await fetch(url, {signal});
    const data = await response.json();
    if (!response.ok) throw Error(typeof data.detail === 'string' ? data.detail : `HTTP ${response.status}`);
    return data;
  }
  class LRU {
    constructor(budget, limit = 256) { this.budget = budget; this.limit = limit; this.bytes = 0; this.items = new Map(); }
    has(key) { return this.items.has(key); }
    get(key) {
      const entry = this.items.get(key); if (!entry) return undefined;
      this.items.delete(key); this.items.set(key, entry); return entry.value;
    }
    set(key, value, bytes) {
      const previous = this.items.get(key); if (previous) { this.bytes -= previous.bytes; this.items.delete(key); }
      if (bytes > this.budget) return;
      this.items.set(key, {value, bytes}); this.bytes += bytes;
      while (this.bytes > this.budget || this.items.size > this.limit) {
        const oldest = this.items.keys().next().value;
        this.bytes -= this.items.get(oldest).bytes; this.items.delete(oldest);
      }
    }
    clear() { this.items.clear(); this.bytes = 0; }
  }
  function prefetchIndices(index, count, direction = 1) {
    const result = [index];
    for (let distance = 1; distance <= 16; distance++) {
      for (const offset of distance <= 6 ? [distance * direction, -distance * direction] : [distance * direction]) {
        const next = index + offset; if (next >= 0 && next < count) result.push(next);
      }
    }
    return result;
  }
  function roiLabel(roi) {
    const ml = roi.small?.volume_ml, small = roi.small && (ml < 0.001 ? 'under 0.001' : ml.toFixed(3)) + ' mL, check';
    return [roi.name, roi.dicom_type, roi.partial && 'partial', small, roi.exchanged && 'left and right look exchanged'].filter(Boolean).join(' · ');
  }
  class Viewer {
    constructor(host, {overlays = false, onMetadata = null, modelTitle = name => name} = {}) {
      this.host = host; this.overlays = overlays; this.view = {zoom:1, x:0, y:0};
      this.onMetadata = onMetadata; this.modelTitle = modelTitle;
      this.standard = true;
      this.visible = new Set(); this.image = null; this.paths = []; this.token = 0;
      // Decoded RGBA estimate plus compressed transfer bytes; nothing is persisted.
      this.images = new LRU(96 * 1024 * 1024); this.contours = new LRU(16 * 1024 * 1024);
      this.active = new Map(); this.retryAt = new Map(); this.prefetched = new Set(); this.direction = 1; this.rois = [];
      host.innerHTML = `<div class="dicom-viewer">
        <div class="viewer-toolbar"><label>Window<select data-v="window" disabled></select></label>
        <label class="viewer-orientation-option"><input type="checkbox" data-v="standard" checked> Standard orientation</label>
        <div class="button-row"><button type="button" data-v="out" aria-label="Zoom out">−</button><button type="button" data-v="in" aria-label="Zoom in">+</button><button type="button" data-v="reset">Reset view</button></div></div>
        <div class="viewer-stage" data-v="stage" tabindex="0" role="group" aria-label="DICOM image. Arrow keys or wheel: slices. Shift and arrow keys or drag: pan. Plus or minus: zoom. Zero: reset. One: soft tissue, two: lung, three: bone, four: brain.">
          <canvas data-v="canvas" role="img" aria-label="DICOM slice"></canvas><span class="viewer-message" data-v="message" role="status">Choose a series to preview.</span>
          <span class="viewer-loading" data-v="loading" role="status" hidden></span>
          <span class="orientation-marker" data-v="top" hidden></span><span class="orientation-marker" data-v="bottom" hidden></span>
          <span class="orientation-marker" data-v="left" hidden></span><span class="orientation-marker" data-v="right" hidden></span>
        </div>
        <div class="slice-controls"><button type="button" data-v="previous" aria-label="Previous slice" disabled>←</button><label>Slice <span data-v="index">—</span><input data-v="slice" type="range" min="0" max="0" value="0" disabled></label><button type="button" data-v="next" aria-label="Next slice" disabled>→</button></div>
        <p class="viewer-readout" data-v="readout"></p><p class="viewer-help">Scroll or ↑ ↓: slices · Drag or Shift + arrows: pan · + / −: zoom · 0: reset · Windows: 1 soft tissue, 2 lung, 3 bone, 4 brain. Focus the image to use shortcuts.</p>
        <p class="error" data-v="error" role="alert" hidden></p><button type="button" data-v="retry" hidden>Retry viewer</button>
        <section class="overlay-controls" data-v="overlays" aria-label="Contour overlays" hidden>
          <div class="section-heading"><h3>Contour overlays <span class="small muted" data-v="count"></span></h3><div class="button-row"><button type="button" data-v="show">Show all</button><button type="button" data-v="hide">Hide all</button></div></div>
          <div class="overlay-options"><label>Find a structure<input type="search" data-v="search" placeholder="ROI or model"></label><label>Opacity <output data-v="opacityValue">80%</output><input data-v="opacity" type="range" min="0" max="100" value="80"></label><label>Display<select data-v="mode"><option value="outline">Outline</option><option value="filled">Filled</option></select></label></div>
          <p class="small muted" data-v="empty"></p><div class="roi-groups" data-v="groups"></div>
        </section></div>`;
      this.el = name => host.querySelector(`[data-v="${name}"]`);
      this.ctx = this.el('canvas').getContext('2d');
      this.el('slice').oninput = () => this.setSlice(Number(this.el('slice').value));
      this.el('previous').onclick = () => this.setSlice(this.index - 1);
      this.el('next').onclick = () => this.setSlice(this.index + 1);
      this.el('window').onchange = () => { this.window = this.el('window').value; this.schedule(); };
      this.el('standard').onchange = () => {
        const g = this.geometry(), anchor = [g.width/2,g.height/2];
        const pixel = this.info ? screenToPixel(anchor, imageTransform(g.columns,g.rows,g.width,g.height,this.view,g.display,g.pixel_spacing)) : null;
        this.standard = this.el('standard').checked;
        if (pixel) {
          const moved = pixelToScreen(pixel, imageTransform(g.columns,g.rows,g.width,g.height,this.view,displayOrientation(this.info.series,this.standard),g.pixel_spacing));
          this.view.x += anchor[0]-moved[0]; this.view.y += anchor[1]-moved[1];
        }
        this.draw();
      };
      this.el('reset').onclick = () => { this.view = {zoom:1, x:0, y:0}; this.draw(); };
      this.el('in').onclick = () => this.zoom(1.25); this.el('out').onclick = () => this.zoom(.8);
      this.el('retry').onclick = () => this.load(this.base, true);
      const stage = this.el('stage');
      let turned = 0, turnedAt = -Infinity, way = 0;
      stage.addEventListener('wheel', e => {
        if (!this.info || !e.deltaY) return;
        e.preventDefault();
        // A trackpad sends many small steps for one swipe: 40 px of them move one slice.
        const sign = Math.sign(e.deltaY), first = e.timeStamp - turnedAt > 200 || sign !== way;
        turned += Math.abs(e.deltaY); turnedAt = e.timeStamp; way = sign;
        if (!first && !e.deltaMode && turned < 40) return;
        turned = 0; this.setSlice(this.index + sign);
      }, {passive:false});
      stage.addEventListener('keydown', e => {
        if (!this.info || e.altKey || e.ctrlKey || e.metaKey) return;
        if (e.shiftKey && ['ArrowUp','ArrowLeft','ArrowDown','ArrowRight'].includes(e.key)) {
          this.view.x += e.key === 'ArrowLeft' ? -20 : e.key === 'ArrowRight' ? 20 : 0;
          this.view.y += e.key === 'ArrowUp' ? -20 : e.key === 'ArrowDown' ? 20 : 0; this.draw();
        }
        else if (['ArrowUp','ArrowLeft','ArrowDown','ArrowRight'].includes(e.key)) this.setSlice(this.index + (['ArrowUp','ArrowLeft'].includes(e.key) ? -1 : 1));
        else if (['+','=','-'].includes(e.key)) this.zoom(e.key === '-' ? .8 : 1.25);
        else if (e.key === '0') this.el('reset').click();
        else if (['1','2','3','4'].includes(e.key)) {
          const preset = ['soft-tissue','lung','bone','brain'][Number(e.key)-1];
          if (this.info.series.window_presets.some(p => p.id === preset)) { this.window = preset; this.el('window').value = preset; this.schedule(); }
        } else return;
        e.preventDefault();
      });
      stage.addEventListener('pointerdown', e => { if (e.button !== 0 || !this.info) return; stage.focus(); stage.setPointerCapture(e.pointerId); this.drag = {x:e.clientX, y:e.clientY, view:{...this.view}}; });
      stage.addEventListener('pointermove', e => { if (!this.drag) return; this.view.x = this.drag.view.x + e.clientX - this.drag.x; this.view.y = this.drag.view.y + e.clientY - this.drag.y; this.draw(); });
      stage.addEventListener('lostpointercapture', () => { this.drag = null; });
      this.el('search').oninput = () => this.filterROIs();
      for (const [name, show] of [['show',true],['hide',false]]) this.el(name).onclick = () => {
        this.visible = setVisible(this.visible, this.rois.map(r => r.key), show); this.syncROIs(); this.draw();
      };
      this.el('opacity').oninput = () => { this.el('opacityValue').textContent = this.el('opacity').value + '%'; this.draw(); };
      this.el('mode').onchange = () => this.draw();
      this.el('groups').addEventListener('change', e => {
        if (!e.target.matches('[data-roi]')) return;
        this.visible = setVisible(this.visible, [e.target.dataset.roi], e.target.checked); this.syncROIs(); this.draw();
      });
      this.el('groups').addEventListener('click', e => {
        const key = e.target.closest('[data-jump]')?.dataset.jump, roi = this.rois?.find(r => r.key === key);
        if (!roi || middleSlice(roi) === null) return;
        this.visible = setVisible(this.visible, [roi.key], true); this.syncROIs(); this.setSlice(middleSlice(roi)); this.el('stage').focus();
      });
      this.resize = new ResizeObserver(() => this.draw()); this.resize.observe(stage);
    }
    error(message) { this.el('error').textContent = message; this.el('error').hidden = !message; this.el('retry').hidden = !message; }
    clearRequests() {
      clearTimeout(this.timer); clearTimeout(this.retryTimer); this.controller?.abort();
      for (const task of this.active.values()) task.controller.abort();
      this.active.clear(); this.retryAt.clear(); this.prefetched.clear(); this.images.clear(); this.contours.clear(); this.settled = false;
    }
    async load(base, retry = false, buildId = null) {
      this.pendingBuild = buildId;
      if (buildId) this.el('search').value = '';
      this.clearRequests(); const token = ++this.token;
      this.controller = new AbortController(); this.base = base; this.info = null; this.image = null; this.paths = [];
      this.displayed = null; this.shownContourKey = null; this.contourState = 'ready'; this.rois = []; this.visible.clear(); this.direction = 1; this.metadataRetry = 0;
      this.el('loading').hidden = true;
      this.view = {zoom:1,x:0,y:0}; this.error(''); this.el('message').hidden = false; this.el('message').textContent = 'Loading series…';
      this.el('overlays').hidden = true; this.el('readout').textContent = ''; this.el('index').textContent = '—';
      ['slice','window','previous','next'].forEach(key => { this.el(key).disabled = true; }); this.draw();
      try {
        const info = await json(retry ? `${base}?retry_contours=true` : base, this.controller.signal); if (token !== this.token) return;
        this.info = info; this.index = Math.floor(info.series.slices / 2); this.window = info.series.default_window;
        this.el('window').innerHTML = info.series.window_presets.map(p => `<option value="${escape(p.id)}">${escape(p.label)}</option>`).join('');
        this.el('window').value = this.window; this.el('window').disabled = false;
        this.el('slice').max = info.series.slices - 1; this.el('slice').disabled = false;
        this.updateMetadata(info);
        this.setSlice(this.index);
        return info;
      } catch (e) { if (token === this.token && e.name !== 'AbortError') { this.el('message').textContent = 'Viewer unavailable'; this.error(e.message); } }
    }
    setSlice(index) {
      if (!this.info) return;
      if (index !== this.index) this.direction = index > this.index ? 1 : -1;
      this.index = Math.max(0, Math.min(this.info.series.slices - 1, index));
      this.el('slice').value = this.index;
      this.el('previous').disabled = this.index === 0; this.el('next').disabled = this.index === this.info.series.slices - 1;
      this.schedule();
    }
    schedule() {
      if (!this.info) return;
      clearTimeout(this.timer); clearTimeout(this.retryTimer); this.settled = false;
      this.error(this.info.contours_state === 'failed' ? `Contours: ${this.info.contours_error || 'index failed'}` : '');
      this.wanted = prefetchIndices(this.index, this.info.series.slices, this.direction);
      const wanted = new Set(this.wanted);
      for (const task of this.active.values()) {
        if ((task.type === 'image' && task.window !== this.window) || task.indices?.some(i => !wanted.has(i))) task.controller.abort();
      }
      const keys = new Set(this.wanted.flatMap(i => [this.imageKey(i), this.contourKey(i)]));
      for (const key of this.retryAt.keys()) if (!keys.has(key) || this.retryAt.get(key) === Infinity) this.retryAt.delete(key);
      for (const key of this.prefetched) if (!keys.has(key)) this.prefetched.delete(key);
      const cached = this.images.get(this.imageKey(this.index));
      if (cached) this.showImage(cached, this.index, this.window);
      this.updateStatus();
      this.timer = setTimeout(() => { this.settled = true; this.fetchSlice(); }, 60);
    }
    imageKey(index, window = this.window) { return JSON.stringify([this.base, window, index]); }
    contourKey(index) { return JSON.stringify([this.base, index]); }
    contoursBuilding() { return this.overlays && this.info?.contours_ready === false &&
      ['building', 'pending', undefined].includes(this.info.contours_state); }
    needsContours() { return this.overlays && this.info?.contours_state !== 'failed' && (this.info?.contours_ready === false || this.rois.length > 0); }
    updateMetadata(info) {
      const previous = new Set(this.rois.map(r => r.key)); this.info = info;
      this.rois = info.structure_sets.flatMap(s => s.rois.map(r => ({...r, model:s.model})));
      this.visible = new Set(this.rois.filter(r => !previous.has(r.key) || this.visible.has(r.key)).map(r => r.key));
      this.renderROIs();
      if (info.contours_state === 'failed') { this.contourState = 'failed'; this.error(`Contours: ${info.contours_error}`); }
      this.onMetadata?.(info);
    }
    showImage(image, index, window) {
      this.image = image; this.displayed = {index, window};
      const key = this.contourKey(index), cached = this.contours.get(key);
      this.paths = cached || (this.shownContourKey === key ? this.paths : []);
      this.shownContourKey = (cached || this.shownContourKey === key) ? key : null;
      this.contourState = this.info.contours_state === 'failed' || this.retryAt.get(key) === Infinity ? 'failed' :
        this.needsContours() && (this.shownContourKey !== key || this.info.contours_ready === false) ? 'loading' : 'ready';
      this.updateStatus(); this.draw();
    }
    updateStatus() {
      if (!this.info) return;
      const pending = !this.displayed || this.displayed.index !== this.index || this.displayed.window !== this.window;
      const failed = this.retryAt.get(this.imageKey(this.index)) === Infinity;
      this.el('index').textContent = this.displayed ? `${this.displayed.index + 1} / ${this.info.series.slices} (index ${this.displayed.index})${pending ? ` · ${failed ? 'unavailable' : 'loading'} ${this.index + 1}…` : ''}` : `— / ${this.info.series.slices} · loading ${this.index + 1}…`;
      this.el('message').hidden = !!this.image;
      if (!this.image) this.el('message').textContent = failed ? 'Image unavailable' : 'Loading slice…';
      const status = [this.image && pending ? `${failed ? 'Slice unavailable' : 'Loading slice'} ${this.index + 1}…` : '',
        this.image && this.contourState === 'loading' ? 'Contours loading…' : this.image && this.contourState === 'failed' ? 'Contours unavailable' : ''].filter(Boolean).join(' · ');
      this.el('loading').textContent = status; this.el('loading').hidden = !status;
    }
    showContours() {
      if (!this.displayed) return;
      const key = this.contourKey(this.displayed.index), paths = this.contours.get(key);
      if (this.info.contours_state === 'failed' || this.retryAt.get(key) === Infinity) { this.paths = []; this.shownContourKey = null; this.contourState = 'failed'; }
      else if (paths) { this.paths = paths; this.shownContourKey = key; this.contourState = this.info.contours_ready === false ? 'loading' : 'ready'; }
      else if (this.shownContourKey === key) this.contourState = this.info.contours_ready === false ? 'loading' : 'ready';
      else if (!this.needsContours()) { this.paths = []; this.contourState = this.info.contours_state === 'failed' ? 'failed' : 'ready'; }
      this.updateStatus(); this.draw();
    }
    nextTask() {
      const now = Date.now(), available = key => !this.active.has(key) && (this.retryAt.get(key) || 0) <= now;
      const image = index => { const key = this.imageKey(index);
        if (this.displayed?.index === index && this.displayed.window === this.window) return null;
        return !this.images.has(key) && (!this.prefetched.has(key) || index === this.index) && available(key) ? {key,type:'image',index,indices:[index],window:this.window} : null; };
      const covered = new Set([...this.active.values()].filter(t => t.type === 'contours').flatMap(t => t.indices));
      const missing = index => { const key = this.contourKey(index); return !this.contours.has(key) && !covered.has(index)
        && (!this.prefetched.has(key) || index === this.index && this.shownContourKey !== key) && (this.retryAt.get(key) || 0) <= now; };
      const current = image(this.index); if (current) return current;
      if (this.needsContours() && missing(this.index)) return {key:`contour:${this.index}`,type:'contours',indices:[this.index],single:true};
      if (this.contoursBuilding() && this.metadataRetry <= now && !this.active.has('metadata')) return {key:'metadata',type:'metadata'};
      if (this.needsContours()) {
        const missingIndices = this.wanted.filter(missing).sort((a,b) => a-b);
        if (missingIndices.length) {
          const indices = [missingIndices[0]];
          for (const i of missingIndices.slice(1)) { if (i !== indices.at(-1) + 1 || indices.length === 32) break; indices.push(i); }
          return {key:`range:${indices[0]}:${indices.length}`,type:'contours',indices};
        }
      }
      for (const i of this.wanted) { const task = image(i); if (task) return task; }
      return null;
    }
    fetchSlice() {
      if (!this.info || !this.settled) return;
      const priority = this.nextTask();
      if (this.active.size === 4 && ((priority?.type === 'image' && priority.index === this.index) || priority?.single)) {
        const background = [...this.active.values()].find(t => t.indices && !t.indices.includes(this.index) && !t.controller.signal.aborted);
        background?.controller.abort();
      }
      while (this.active.size < 4) {
        const task = this.nextTask(); if (!task) break;
        task.controller = new AbortController(); this.active.set(task.key, task); this.runTask(task);
      }
      clearTimeout(this.retryTimer);
      const dates = [...this.retryAt.values(), this.contoursBuilding() ? this.metadataRetry : Infinity].filter(t => Number.isFinite(t) && t > Date.now());
      if (dates.length) this.retryTimer = setTimeout(() => this.fetchSlice(), Math.max(10, Math.min(...dates) - Date.now()));
    }
    async runTask(task) {
      const token = this.token, base = this.base, signal = task.controller.signal;
      const keys = task.type === 'image' ? [task.key] : (task.indices || []).map(i => this.contourKey(i));
      try {
        const url = task.type === 'image' ? `${base}/slices/${task.index}.png?window=${encodeURIComponent(task.window)}` : task.type === 'metadata' ? base :
          task.single ? `${base}/contours/${task.indices[0]}` : `${base}/contours?start=${task.indices[0]}&count=${task.indices.length}`;
        const response = await fetch(url, {signal});
        if (response.status === 202) {
          if (token !== this.token || signal.aborted) return;
          const delay = Math.max(250, Math.min(10000, (Number(response.headers.get('Retry-After')) || 1) * 1000));
          keys.forEach(key => this.retryAt.set(key, Date.now() + delay)); return;
        }
        if (!response.ok) { const data = await response.json(); throw Error(data.detail || `HTTP ${response.status}`); }
        if (task.type === 'image') {
          const blob = await response.blob(), url = URL.createObjectURL(blob);
          let img;
          try { img = new Image(); img.src = url; await img.decode(); } finally { URL.revokeObjectURL(url); }
          if (token !== this.token || signal.aborted) return;
          this.images.set(task.key, img, img.naturalWidth * img.naturalHeight * 4 + blob.size);
          this.prefetched.add(task.key);
          if (task.index === this.index && task.window === this.window) this.showImage(img, task.index, task.window);
        } else {
          const data = await response.json(); if (token !== this.token || signal.aborted) return;
          if (task.type === 'metadata') { this.metadataRetry = Date.now() + 1000; this.updateMetadata(data); }
          else {
            if ((task.single && data.index !== task.indices[0]) || (!task.single && data.start !== task.indices[0])) throw Error('Contour slice mismatch');
            for (const index of task.indices) {
              const rois = task.single ? data.rois : data.slices?.[index];
              if (!Array.isArray(rois)) throw Error('Missing contour slice');
              const key = this.contourKey(index);
              this.contours.set(key, rois, JSON.stringify(rois).length * 8); this.prefetched.add(key);
              if (this.displayed?.index === index) { this.paths = rois; this.shownContourKey = key; }
            }
          }
          this.showContours();
        }
      } catch (e) {
        if (token !== this.token || signal.aborted || e.name === 'AbortError') return;
        keys.forEach(key => this.retryAt.set(key, Infinity));
        if (task.type === 'metadata') this.metadataRetry = Date.now() + 2000;
        if (task.type === 'metadata' || task.indices?.includes(this.index)) this.error(`${task.type === 'image' ? 'Image' : 'Contours'}: ${e.message}`);
        if (task.type === 'contours' && task.indices.includes(this.displayed?.index)) this.contourState = 'failed';
        this.updateStatus();
      } finally {
        if (token === this.token && this.active.get(task.key) === task) { this.active.delete(task.key); this.fetchSlice(); }
      }
    }
    geometry() { const r = this.el('stage').getBoundingClientRect(); return {...this.info?.series, width:r.width, height:r.height,
      display:displayOrientation(this.info?.series,this.standard)}; }
    zoom(factor) {
      if (!this.info) return; const g = this.geometry(); if (!g.width || !g.height) return;
      this.view = zoomAt(this.view, factor, [g.width / 2, g.height / 2], g); this.draw();
    }
    draw() {
      const canvas = this.el('canvas'), g = this.geometry(); if (!g.width || !g.height) return;
      const ratio = window.devicePixelRatio || 1; canvas.width = Math.round(g.width * ratio); canvas.height = Math.round(g.height * ratio);
      for (const edge of ['top','bottom','left','right']) this.el(edge).hidden = !this.info;
      if (!this.info) return;
      const displayedWindow = this.displayed?.window || this.window;
      const p = this.info.series.window_presets.find(p => p.id === displayedWindow);
      this.el('readout').textContent = `${this.info.series.modality} · ${this.info.series.orientation} · ${g.columns} × ${g.rows} · ${p?.label || this.window} · C ${p?.center ?? '—'} / W ${p?.width ?? '—'} · Zoom ${Math.round(this.view.zoom * 100)}%`;
      const t = imageTransform(g.columns, g.rows, g.width, g.height, this.view, g.display, g.pixel_spacing), ctx = this.ctx;
      const markers = orientationMarkers(this.info.series,g.display);
      const corners = [[-.5,-.5],[g.columns-.5,-.5],[-.5,g.rows-.5],[g.columns-.5,g.rows-.5]].map(p => pixelToScreen(p,t));
      const xs = corners.map(p => p[0]), ys = corners.map(p => p[1]);
      const left = Math.min(...xs), right = Math.max(...xs), top = Math.min(...ys), bottom = Math.max(...ys);
      const positions = {top:[(left+right)/2,top+14],bottom:[(left+right)/2,bottom-14],left:[left+14,(top+bottom)/2],right:[right-14,(top+bottom)/2]};
      for (const [edge,label] of Object.entries(markers)) {
        const el = this.el(edge); el.textContent = label; el.setAttribute('aria-label', `${edge}: ${label}`);
        el.style.left = `${Math.max(18,Math.min(g.width-18,positions[edge][0]))}px`;
        el.style.top = `${Math.max(14,Math.min(g.height-14,positions[edge][1]))}px`;
      }
      if (!this.image) return;
      const place = () => ctx.setTransform(t.a * ratio, t.b * ratio, t.c * ratio, t.d * ratio, t.x * ratio, t.y * ratio);
      const uneven = Math.hypot(t.a, t.b) !== Math.hypot(t.c, t.d);
      place();
      ctx.drawImage(this.image, -.5, -.5, g.columns, g.rows);
      // Image and contour pixel centres share this signed affine, including clipping.
      ctx.beginPath(); ctx.rect(-.5, -.5, g.columns, g.rows); ctx.clip();
      ctx.lineWidth = uneven ? 1.6 : 1.6 / t.scale; ctx.lineJoin = 'round';
      ctx.globalAlpha = Number(this.el('opacity').value) / 100;
      for (const roi of this.paths) {
        if (!this.visible.has(roi.key)) continue;
        const metadata = this.rois.find(r => r.key === roi.key); ctx.strokeStyle = ctx.fillStyle = color(metadata?.color);
        ctx.beginPath();
        for (const path of roi.paths) { path.forEach(([x,y], i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y)); ctx.closePath(); }
        if (this.el('mode').value === 'filled') ctx.fill('evenodd');
        // A line drawn under an uneven transform would be thicker in one direction.
        if (uneven) ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
        ctx.stroke();
        if (uneven) place();
      }
      const displayedIndex = this.displayed?.index ?? this.index;
      canvas.setAttribute('data-slice-index', String(displayedIndex));
      canvas.setAttribute('aria-label', `DICOM ${this.info.series.modality}, slice ${displayedIndex + 1} of ${g.slices}, ${p?.label || displayedWindow} window`);
    }
    renderROIs() {
      this.el('overlays').hidden = !this.overlays;
      this.el('empty').textContent = this.info.contours_state === 'failed' ? `Contours unavailable: ${this.info.contours_error || 'index failed'}. Use Retry viewer to try again.` :
        this.contoursBuilding() ? 'Contours loading…' : this.rois.length ? '' : 'No RTSTRUCT structures are available for this job.';
      this.el('groups').replaceChildren(...this.info.structure_sets.map(set => {
        const group = document.createElement('details');
        group.open = true;
        group.dataset.build = set.build_id || '';
        const summary = document.createElement('summary');
        const title = set.build_id ? set.label : [this.modelTitle(set.model), set.label].filter(Boolean).join(' · ');
        if (!set.build_id) summary.title = set.model;
        if (set.overlay_status === 'failed') {
          summary.textContent = title + ' · Overlay failed';
          summary.dataset.search = [title, set.model].join(' ').toLowerCase();
          summary.className = 'target-warning';
        } else {
          summary.textContent = title + ' · ' + set.rois.length + (set.rois.length === 1 ? ' ROI' : ' ROIs');
        }
        group.append(summary);
        for (const roi of set.rois) {
          const row = document.createElement('div');
          row.className = 'roi-row';
          row.dataset.search = [title, set.model, roi.name].join(' ').toLowerCase();
          const label = document.createElement('label');
          const check = document.createElement('input');
          check.type = 'checkbox';
          check.dataset.roi = roi.key;
          const swatch = document.createElement('span');
          swatch.className = 'swatch';
          swatch.style.background = color(roi.color);
          swatch.setAttribute('aria-hidden','true');
          const name = document.createElement('span');
          name.textContent = roiLabel(roi);
          if (roi.partial || roi.small || roi.exchanged) name.className = 'target-warning';
          if (roi.small) name.title = 'Very small structure. Check on the images whether it is ' +
            (roi.small.at_scan_end ? 'false or the cut end of a larger organ.' : 'false or real.');
          label.append(check, swatch, name);
          const jump = document.createElement('button');
          jump.type = 'button';
          jump.dataset.jump = roi.key;
          jump.textContent = 'Jump to';
          jump.setAttribute('aria-label', 'Jump to middle slice of ' + roiLabel(roi));
          jump.disabled = middleSlice(roi) === null;
          if (jump.disabled) jump.title = 'No matching source slices';
          row.append(label, jump);
          group.append(row);
        }
        return group;
      }));
      this.syncROIs(); this.filterROIs();
      if (this.pendingBuild) {
        const group = [...this.el('groups').children].find(item => item.dataset.build === this.pendingBuild);
        if (group) {
          this.pendingBuild = null;
          group.querySelector('summary').focus();
        }
      }
    }
    syncROIs() {
      this.el('groups').querySelectorAll('[data-roi]').forEach(el => { el.checked = this.visible.has(el.dataset.roi); });
      this.el('count').textContent = `${this.visible.size} / ${this.rois.length} shown`;
    }
    filterROIs() {
      const query = this.el('search').value.trim().toLowerCase();
      this.el('groups').querySelectorAll('details').forEach(group => {
        const rows = [...group.querySelectorAll('[data-search]')]; rows.forEach(row => { row.hidden = !row.dataset.search.includes(query); });
        group.hidden = rows.every(row => row.hidden); if (query) group.open = true;
      });
    }
    destroy() { ++this.token; this.clearRequests(); this.info = null; this.image = null; this.displayed = null; this.paths = []; this.rois = []; this.resize.disconnect(); this.host.replaceChildren(); }
  }
  return {Viewer, roiLabel, LRU, prefetchIndices, displayOrientation, directionLabel, orientationMarkers, displaySize, imageTransform, pixelToScreen, screenToPixel, zoomAt, visibility, setVisible, middleSlice};
})();
if (typeof module !== 'undefined' && module.exports) module.exports = DicomUI;
