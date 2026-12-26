'use strict';
// Report drafts from findings the reader enters. Findings and drafts exist only in this page.
const ReportDraft = (() => {
  const NOTICE = 'A language model wrote this draft from the supplied findings, not from the images. A radiologist must review and sign it.';
  const sections = {technique:'Technique', findings:'Findings', impression:'Impression'};
  // Every reason that clinical_llm/writing.py gives for a rejected sentence.
  const reasons = {
    'missing or unknown citation':'It cites none of the items supplied for this section.',
    'uncited structure':'It names a structure that the findings it cites do not mention.',
    'unsupported wording':'It uses a word of judgement, such as “complete” or “safe”, that the findings it cites do not use.',
    'unsupported qualifier':'It adds a limit, an estimate or an obligation, such as “at least”, “about” or “should”, that the findings it cites do not state.',
    'unsupported laterality':'It names a side that the findings it cites do not state.',
    'unsupported direction':'It names a direction that the findings it cites do not state.',
    'unsupported build state':'It uses a word such as “included”, “excluded” or “drawn” that the findings it cites do not use.',
    'unsupported code':'It contains a code or stage that the findings it cites do not contain.',
    'unit without a number':'It gives a unit without a number.',
    'number written as a word':'It writes a number as a word that the findings it cites do not use.',
    'unsupported measurement':'It gives a measurement that the findings it cites do not contain.',
    'unsupported number':'It gives a number that the findings it cites do not contain.',
    'measurement of the other side':'It gives a measurement that the findings it cites state for the other side.',
    'unsupported dimensions':'It gives dimensions that no single finding it cites contains.',
    'lost negation':'The items it cites only say what is absent, but the sentence does not.',
    'added negation':'It denies something that the items it cites state.'
  };
  const reasonText = code => Object.hasOwn(reasons, code) ? reasons[code] : code;

  function node(tag, text, style) {
    const el = document.createElement(tag);
    if (text != null) el.textContent = text;
    if (style) el.className = style;
    return el;
  }
  function button(text, action, style) {
    const el = node('button', text, style);
    el.type = 'button';
    el.onclick = action;
    return el;
  }
  function field(parent, title, control, required=false) {
    const label = node('label', control.type === 'checkbox' ? null : title, control.type === 'checkbox' ? 'check-label' : null);
    label.append(control);
    if (control.type === 'checkbox') label.append(node('span', title));
    control.required = required;
    parent.append(label);
    return control;
  }
  function input(type, value='') {
    const el = node('input');
    el.type = type;
    el.value = String(value);
    return el;
  }
  function select(options) {
    const el = node('select');
    el.append(...options.map(([value, text]) => Object.assign(node('option', text), {value})));
    return el;
  }

  const label = id => id === 'examination' ? 'Examination' : 'Finding ' + id.slice(1);
  const measurementText = m => [m.laterality, m.structure, m.name, m.value, m.unit].filter(v => v != null).join(' ');
  const findingText = f => [f.text, ...(f.measurements || []).map(measurementText)].join(' · ');
  const examinationText = e => [e.modality, e.body_region, e.technique].join(' · ');
  const sourceText = (id, data) => label(id) + ': ' +
    (id === 'examination' ? examinationText(data.examination) : findingText(data.findings.find(f => f.id === id)));

  const newWords = sentence => sentence.not_in_findings ?
    'Not in the cited findings: ' + sentence.not_in_findings.join(', ') + '.' : sentence.not_in_examination ?
    'Not in the examination entered: ' + sentence.not_in_examination.join(', ') + '.' : '';

  function plainText(draft) {
    return ['DRAFT. ' + NOTICE, ...Object.entries(sections).filter(([key]) => draft.sections[key].length)
      .map(([key, title]) => [title, ...draft.sections[key].map(s => s.text)].join('\n'))].join('\n\n') + '\n';
  }
  function markdown(draft, data) {
    const safe = text => text.trim().replace(/\s+/g, ' ').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/([\\*_`[\]#!|])/g, '\\$1');
    const list = (title, items) => items.length ? ['', '## ' + title, '', ...items.map(text => '- ' + text)] : [];
    return ['# Report draft', '', NOTICE, '', 'Model ' + safe(draft.model) + ' · Template ' + draft.template_version,
      ...Object.entries(sections).flatMap(([key, title]) =>
        list(title, draft.sections[key].map(s => safe(s.text) + ' [' + s.ids.map(label).join(', ') + ']' +
          (newWords(s) && '\n  - ' + safe(newWords(s)))))),
      ...list('Rejected sentences', draft.rejected.map(s => sections[s.section] + ': ' + safe(s.text) + ' (' + reasonText(s.reason) + ')')),
      ...list('Findings not used in the draft', draft.unused.map(id => safe(sourceText(id, data)))),
      ...list('Supplied items', [sourceText('examination', data),
        ...(data.clinical_question ? ['Clinical question: ' + data.clinical_question] : []),
        ...data.findings.map(f => sourceText(f.id, data))].map(safe)),
      '', '## Limits of the checks', '', draft.limits].join('\n') + '\n';
  }

  async function copy(text) {
    // Browsers offer the clipboard interface only on https and localhost.
    if (navigator.clipboard) return navigator.clipboard.writeText(text);
    const box = node('textarea');
    box.value = text;
    document.body.append(box);
    box.select();
    const done = document.execCommand('copy');
    box.remove();
    if (!done) throw Error('The browser refused to copy.');
  }
  function save(text, name) {
    const url = URL.createObjectURL(new Blob([text], {type:'text/markdown;charset=utf-8'}));
    Object.assign(node('a'), {href:url, download:name}).click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function render(parent, draft, data, name) {
    parent.replaceChildren(node('h3', 'Report draft'), node('p', NOTICE, 'target-notice'));
    for (const [key, title] of Object.entries(sections)) {
      parent.append(node('h4', title));
      if (!draft.sections[key].length) parent.append(node('p', 'No sentence.', 'muted'));
      for (const sentence of draft.sections[key]) {
        const item = node('div', null, 'report-sentence');
        item.append(node('p', sentence.text), ...[...new Set(sentence.ids)].map(id => node('p', 'Based on ' + sourceText(id, data), 'small muted')));
        if (newWords(sentence)) item.append(node('p', newWords(sentence), 'target-warning small'));
        parent.append(item);
      }
    }
    if (draft.rejected.length) {
      parent.append(node('h4', 'Rejected sentences'), node('p', 'These sentences failed the automatic checks and are not part of the draft.'));
      for (const sentence of draft.rejected) {
        const item = node('div', null, 'report-sentence');
        item.append(node('p', sentence.text), node('p', sections[sentence.section] + '. ' + reasonText(sentence.reason), 'target-warning small'));
        parent.append(item);
      }
    }
    if (draft.unused.length)
      parent.append(node('h4', 'Findings not used in the draft'), ...draft.unused.map(id => node('p', sourceText(id, data), 'target-warning')));
    const limits = node('details'), row = node('div', null, 'button-row'), status = node('p');
    limits.append(node('summary', 'Limits of the checks'), node('p', draft.limits, 'small'));
    status.setAttribute('role', 'status');
    const copyButton = button('Copy draft', async () => {
      try { await copy(plainText(draft)); status.textContent = 'Copied without the rejected sentences.'; }
      catch (error) { status.textContent = error.message; }
    });
    copyButton.disabled = !Object.values(draft.sections).some(list => list.length);
    row.append(copyButton, button('Download Markdown', () => save(markdown(draft, data), name)));
    parent.append(node('p', 'Model: ' + draft.model + '.', 'small muted'), limits, row, status);
  }

  // One finding with its measurements. Rows are redrawn from the lists that hold them.
  function editor(changed, remove, volumes) {
    const box = node('fieldset'), legend = node('legend'), rows = node('div'), actions = node('div', null, 'button-row');
    const status = node('p', null, 'small');
    status.setAttribute('role', 'status');
    let measurements = [];
    box.append(legend);
    const text = field(box, 'Finding', node('textarea'), true);
    text.rows = 2;
    const redraw = () => { rows.replaceChildren(...measurements.map(m => m.row)); changed(); };
    function add(values={}) {
      const row = node('div', null, 'report-measurement');
      const value = input('number', values.value);
      value.step = 'any';
      const item = {row, controls:{
        name:field(row, 'Measurement', input('text', values.name), true),
        value:field(row, 'Value', value, true),
        unit:field(row, 'Unit', input('text', values.unit), true),
        laterality:field(row, 'Side', select([['', 'Not stated'], ...['left', 'right', 'bilateral'].map(v => [v, v])])),
        structure:field(row, 'Structure (optional)', input('text', values.structure))
      }};
      row.append(button('Remove measurement', () => { measurements = measurements.filter(m => m !== item); redraw(); }));
      measurements.push(item);
      redraw();
    }
    const pick = button('Add a structure volume', async () => {
      pick.disabled = true;
      status.textContent = 'Measuring the structures of this job…';
      try {
        const found = await volumes();
        status.textContent = found.length ? '' : 'This job has no structure with a measurable volume.';
        if (!found.length) return;
        const choice = field(actions, 'Add a structure volume', select([['', 'Choose a structure']]));
        for (const model of new Set(found.map(s => s.model))) {
          const group = node('optgroup');
          group.label = model;
          group.append(...found.flatMap((s, i) => s.model === model ?
            [Object.assign(node('option', s.name.replaceAll('_', ' ') + ' · ' + s.volume_ml + ' mL' +
              (s.exchanged ? ' · left and right look exchanged' : s.small ? ' · very small, check' : '')),
              {value:String(i), disabled:Boolean(s.exchanged)})] : []));
          choice.append(group);
        }
        choice.onchange = () => {
          const s = found[choice.value];
          choice.value = '';
          if (s) add({name:'volume', value:s.volume_ml, unit:'mL', structure:s.name.replaceAll('_', ' ')});
        };
        pick.hidden = true;
        choice.focus();
      } catch (error) {
        status.textContent = error.message;
      } finally {
        pick.disabled = false;
      }
    });
    actions.append(button('Add measurement', () => add()), button('Remove finding', () => remove(item)), pick);
    box.append(rows, actions, status);
    const item = {box, legend, controls:() => [text, ...measurements.flatMap(m => Object.values(m.controls))], read:id => ({id, text:text.value,
      ...(measurements.length && {measurements:measurements.map(({controls}) => Object.fromEntries(Object.entries(controls)
        .filter(([, control]) => control.value !== '')
        .map(([key, control]) => [key, key === 'value' ? Number(control.value) : control.value])))})})};
    return item;
  }

  function mount(job, request) {
    const root = node('section', null, 'report-draft'), body = node('div');
    root.append(node('h2', 'Draft a report from your findings'),
      node('p', 'A language model writes this draft from the findings you enter here, not from the images. A radiologist must review and sign it. It is separate from the AI image report.'), body);
    let measured;
    // Measured once for the job, when the reader first asks for a volume.
    const volumes = () => measured ??= (async () => {
      for (;;) {
        const reply = await request('/api/v1/jobs/' + encodeURIComponent(job.id) + '/volumes');
        if (reply.structures) return reply.structures;
        await new Promise(resolve => setTimeout(resolve, 1000));
      }
    })().catch(error => { measured = null; throw error; });
    async function load() {
      body.replaceChildren(node('p', 'Loading…'));
      try {
        const llm = await request('/api/v1/llm/status');
        if (llm.configured) form(llm);
        else body.replaceChildren(node('p', 'No language model is configured. ' + (llm.own_settings ? 'Set one' : 'The administrator can set one') + ' on the Admin page.', 'notice'), button('Check again', load));
      } catch (error) {
        body.replaceChildren(node('p', error.message, 'target-warning'), button('Try again', load));
      }
    }
    function form(llm) {
      const el = node('form'), list = node('div'), status = node('p'), stale = node('p', null, 'target-warning'), result = node('div');
      el.autocomplete = 'off';
      status.setAttribute('role', 'status');
      stale.setAttribute('role', 'status');
      result.tabIndex = -1;
      let findings = [], revision = 0;
      const changed = () => {
        revision += 1;
        if (result.childElementCount) stale.textContent = 'The findings changed after this draft. Draft the report again.';
      };
      el.oninput = el.onchange = changed;
      const who = llm.own_settings ? 'You' : 'The administrator';
      el.append(node('p', 'Model: ' + (llm.model || 'configured by the administrator') + '. ' + (llm.patient_data_approved ?
        who + ' approved this model for patient data.' :
        who + (llm.own_settings ? ' have' : ' has') + ' not approved this model for patient data. Enter only invented findings.'), llm.patient_data_approved ? '' : 'target-warning'),
      node('p', 'The portal sends only what you enter here. It does not store or log findings or drafts. Reloading the page clears them.', 'small muted'));
      const examination = node('fieldset');
      examination.append(node('legend', 'Examination'));
      const modality = field(examination, 'Modality', input('text', job.series?.modality), true);
      const region = field(examination, 'Body region', input('text'), true);
      const technique = field(examination, 'Technique', input('text'), true);
      const clinical = field(examination, 'Clinical question (optional)', input('text'));
      const redraw = () => {
        findings.forEach((f, i) => { f.legend.textContent = 'Finding ' + (i + 1); });
        list.replaceChildren(...findings.map(f => f.box));
        changed();
      };
      const add = () => {
        findings.push(editor(changed, item => {
          findings = findings.filter(f => f !== item);
          if (findings.length) redraw(); else add();
        }, volumes));
        redraw();
      };
      add();
      const invented = llm.patient_data_approved ? null : input('checkbox');
      const submit = node('button', 'Draft report', 'primary');
      submit.type = 'submit';
      const row = node('div', null, 'button-row');
      row.append(button('Add finding', add), submit);
      el.append(examination, list);
      if (invented) field(el, 'The findings are invented and contain no patient data', invented, true);
      el.append(row);
      el.onsubmit = async event => {
        event.preventDefault();
        for (const control of [modality, region, technique, clinical, ...findings.flatMap(f => f.controls())])
          if (control.value.trim() !== control.value) control.value = control.value.trim();
        if (!el.reportValidity()) return;
        const sent = revision, data = {schema:'rtsegmentator.report-findings', schema_version:'1.0',
          examination:{modality:modality.value, body_region:region.value, technique:technique.value},
          ...(clinical.value && {clinical_question:clinical.value}), findings:findings.map((f, i) => f.read('F' + (i + 1)))};
        submit.disabled = true;
        status.textContent = 'Writing the draft…';
        try {
          const draft = await request('/api/v1/llm/draft-report?synthetic=' + !!invented?.checked,
            {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)});
          render(result, draft, data, job.id + '-draft.md');
          stale.textContent = status.textContent = '';
          if (sent === revision) result.focus(); else changed();
        } catch (error) {
          status.textContent = error.message;
        } finally {
          submit.disabled = false;
        }
      };
      body.replaceChildren(el, status, stale, result);
    }
    load();
    return root;
  }

  // Each job keeps its own form while the page is open.
  const roots = new Map();
  function show(host, job, request) {
    host.hidden = job.status !== 'complete' || !!job.tool;
    if (host.hidden) return;
    if (!roots.has(job.id)) roots.set(job.id, mount(job, request));
    if (host.firstChild !== roots.get(job.id)) host.replaceChildren(roots.get(job.id));
  }
  return {show, mount, markdown, plainText};
})();
if (typeof module !== 'undefined' && module.exports) module.exports = ReportDraft;
