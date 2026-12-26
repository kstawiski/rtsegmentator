'use strict';

// Presentation never grants availability. The live catalog and selected series do.
const GROUPS = [
  ['nodal', 'Lymph-node regions'],
  ['whole', 'Whole-body organs'], ['oar', 'Organs at risk by site'],
  ['tumour', 'Tumours and lymph nodes'], ['ctv', 'Target volumes (CTV)'],
  ['brain', 'Brain and head'], ['spine', 'Spine'],
  ['interactive', 'Interactive (needs your clicks)'], ['report', 'AI draft reports'],
  ['other', 'Other anatomy and research models']
];
const TERMINAL = new Set(['complete', 'failed', 'cancelled']);
const PROMPT_HELP = {
  pam_prompted: 'PAM: one seed slice; points become disks and a box becomes a filled rectangle. Negatives are ignored. Mask/scribble input and the published Box2Mask workflow are not implemented.',
  sat3d_prompted: 'SAT3D, for CT only: at least one positive point is required. Negative points exclude adjacent structures within the prompt-centred 128-voxel region. Place the positive points close together, because the job stops if one lies outside this region. One click often gives a wrong or incomplete contour.',
  sam_med2d_prompted: 'SAM-Med2D: prompt every intended slice. It does not propagate to unprompted slices.',
  medsam_vit_b_box_2d: 'MedSAM ViT-B: draw a tight box on one slice. Only that slice is segmented.',
  medical_sam3_3d_prompted: 'Medical-SAM3: a box and a medical concept in Target description are required. Output covers the publisher’s eight-slice window.',
  sam_med3d_turbo_prompted: 'SAM-Med3D Turbo: a positive point selects one local object. Points take precedence over a box. The box centre is used only when no positive or negative points are given; a box is not a spatial boundary. The crop is 128³ at 1.5 mm.',
  medsam2_ct_lesion_prompted: 'MedSAM2: points or a tight box on one axial lesion slice; a box overrides points. The contour of this slice is propagated in both directions. All parts of the result are kept, so check for contours elsewhere.',
  medical_sam2_prompted_ct: 'Medical-SAM2 (ImprintLab): place a box around one organ on one axial slice. One click often selects the wrong region. Results in tumours and lymph nodes were poor. This is a distinct model from MedSAM2.',
  nninteractive_v2_prompted: 'nnInteractive v2: place a positive point or an axial box. Negative points can exclude adjacent structures. In a large organ a single point can select only a vessel or a small part: add a second point or use a box. If the first prompt selects the wrong object, use a box instead of negative points.',
  nninteractive_v1_prompted: 'nnInteractive v1: the earlier version. Place a positive point or an axial box. Negative points can exclude adjacent structures.',
  vista3d_prompted_ct: 'VISTA3D: at least one positive point is required. Negative points can exclude adjacent structures.',
  segvol_prompted_ct: 'SegVol: use text, points or a 3D box. Text and spatial prompts can be combined; edit a 3D box in the JSON panel.',
  biomedparse_prompted: 'BiomedParse v2: enter one documented target for this modality (for example spleen on CT or whole-body lesion on PET). Unsupported text is rejected. CT uses the target-specific README window; optional ct_window in JSON: soft_tissue, lung, brain or bone.',
  voxtell_v1_1_text_prompted: 'VoxTell: enter one structure, tumour, lesion or clinical description (up to 512 printable characters). Points and boxes are ignored.'
};
// Small files travel together. A large file, or one that is already partly on the server, goes alone in slices.
function uploadUnits(sizes, offsets, batchFiles, batchBytes) {
  const units = [];
  let together = null, bytes = 0;
  sizes.forEach((size, i) => {
    if (size && offsets[i] === size) return;
    if (!batchFiles || offsets[i] || size > batchBytes) { units.push([i]); return; }
    if (!together || together.length === batchFiles || bytes + size > batchBytes) { units.push(together = []); bytes = 0; }
    together.push(i); bytes += size;
  });
  return units;
}
function humanize(name) {
  const words = {ct:'CT',mr:'MR',mri:'MRI',pt:'PET',pet:'PET',petct:'PET/CT',ctv:'CTV',gtv:'GTV',oar:'OAR',oars:'OARs',cbct:'CBCT',fdg:'FDG',psma:'PSMA',t1:'T1',t2:'T2',t1c:'T1 contrast',t1ce:'T1 contrast',dkt:'DKT',sct:'SCT',cads:'CADS',moose:'MOOSE',monai:'MONAI',bamf:'BAMF',pycad:'PYCAD',nv:'NV',ctmr:'CT/MR',nnunetv1:'nnU-Net v1',resenc:'ResEnc',swinunetr:'Swin UNETR',unet:'U-Net',isrt:'ISRT',lnsegfm:'LN-Seg-FM',hn:'head and neck',han:'head and neck',hnlnl:'head and neck nodal levels',lnq:'LNQ',siam:'SIAM',rano2:'RANO2',uwlair:'UWLAIR',hntsmrg:'HNTS-MRG',gbm:'glioblastoma',fgt:'fibroglandular tissue',pdac:'pancreatic cancer',coala:'COALA',crlm:'colorectal liver metastases',2:'2',auto:'automatic',staging:'preparing images'};
  const text = String(name || 'Unnamed model').split('_').map(w => words[w.toLowerCase()] || w).join(' ');
  return text.charAt(0).toUpperCase() + text.slice(1);
}
function presentation(task, metadata = {overrides:{}}) {
  const override = metadata.overrides?.[task.name] || {};
  let group = override.group;
  // Prompt and report contracts take precedence over the naming fallback.
  if (task.output === 'report') group = 'report';
  else if (task.prompt) group = 'interactive';
  if (!group) {
    const name = task.name.toLowerCase();
    if (/^isrt_|\bctv\b/.test(name.replaceAll('_', ' ')) || name.startsWith('isrt_')) group = 'ctv';
    else if (/^(sct_|totalspineseg)|spine|spinal|vertebr/.test(name)) group = 'spine';
    else if (/tumou?r|lesion|lymph|gtv|^lnsegfm|^lnq_|^rano|^uwlair|^stunet|^hecktor|^hd_glio|^hd_bm|brats|^pam_|^sat3d|^coala|^compai|^dbdmp|^wcode|hnlnl|^choi_tmli/.test(name)) group = 'tumour';
    else if (/brain|head|hipp|cereb|skull|dental|^siam|^gouhfi|^fastsurfer|^antspynet|^synthseg|^hd_(ct)?bet|face|oculomotor/.test(name)) group = 'brain';
    else if (/^(total(_v\d+|_mr)?|mrsegmentator|mrisegmentator|vibesegmentator)$|whole.?body|^nv_segment.*body|^nv_segment_ct_auto|^universal_model|^multitalent/.test(name)) group = 'whole';
    else if (/organ|vessel|muscle|bone|lung|liver|kidney|prostate|pelvi|pancrea|heart|cardiac|aort|breast|tissue|body|spleen|adrenal|abdomen|rib|bowel|airway|oar|segthor|btcv|gland|cavit|thigh|shoulder|appendicular/.test(name)) group = 'oar';
    else group = 'other'; // Explicit fallback for future worker-discovered tasks.
  }
  const purpose = override.purpose || task.description || 'Task-specific anatomy; inspect the output details.';
  const nodalRegions = (metadata.nodal?.regions || []).filter(r => r.sections.some(s => s.models.includes(task.name))).map(r => r.id);
  return { ...override, group, title: override.title || humanize(task.name), purpose, nodalRegions };
}
function nodalSections(catalog, regionId, metadata) {
  const region = metadata.nodal?.regions.find(r => r.id === regionId);
  return (region?.sections || []).map(section => ({...section,
    tasks: section.models.map(name => catalog.find(t => t.name === name)).filter(Boolean)}));
}
function regionPreset(catalog, regionId, metadata, series, selected = new Set(), allSeries = series) {
  const region = metadata.nodal?.regions.find(r => r.id === regionId), added = [], skipped = [];
  for (const name of region?.preset || []) {
    const task = catalog.find(t => t.name === name);
    const reason = task ? batchBlockedReason(task, series, allSeries) : 'Not in the live catalogue';
    if (reason) skipped.push({name, reason}); else added.push(name);
  }
  // An unavailable preset must not erase a usable existing selection.
  const next = added.length ? new Set([...selected].filter(name => catalog.find(t => t.name === name)?.output === 'report')) : new Set(selected);
  added.forEach(name => next.add(name));
  return {selected:next, added, skipped};
}
function promptSuggestions(catalog, selected, regionId, metadata, series, allSeries = series) {
  return (metadata.nodal?.chips[regionId] || []).filter(chip => {
    const task = catalog.find(t => t.name === chip.model);
    return selected.has(chip.model) && task?.prompt && !batchBlockedReason(task, series, allSeries);
  });
}
function insertPromptSuggestion(prompt, chip) { return {...prompt, text:chip.text}; }
function supports(task, series) { return !!series && (task.modalities || [task.modality]).includes(series.modality); }
function matchingCTSeries(series, allSeries = []) {
  if (!series?.study_uid || !series?.frame_uid) return [];
  return allSeries.filter(s => s.modality === 'CT' && !s.unavailable_reason && s.study_uid === series.study_uid && s.frame_uid === series.frame_uid);
}
function pairedCT(series, allSeries) {
  return matchingCTSeries(series, allSeries)[0];
}
function validateGtrcOptions(selected, seriesList, allSeries = seriesList, values = {}) {
  const sel = selected instanceof Set ? selected : new Set(selected || []);
  const rows = Array.isArray(seriesList) ? seriesList : [seriesList].filter(Boolean);
  const petSeries = rows.filter(s => s?.modality === 'PT');
  const hasFdg = sel.has('gtrc_fdg_petct_ttb') && petSeries.length > 0;
  const hasPsma = sel.has('gtrc_psma_petct_ttb') && petSeries.length > 0;
  if (!hasFdg && !hasPsma) return { error: '', taskOptions: {} };
  const taskOptions = {};
  if (hasFdg) {
    const rawFdg = values.fdgThreshold === undefined || values.fdgThreshold === null ? '' : String(values.fdgThreshold).trim();
    if (!rawFdg) {
      return { error: 'gtrc_fdg_petct_ttb requires a patient-specific FDG SUVbw threshold (g/mL); there is no fixed default.', taskOptions: {} };
    }
    const fdg = Number(rawFdg);
    if (!Number.isFinite(fdg) || fdg < 0.1 || fdg > 100.0) {
      return { error: 'FDG SUVbw threshold must be a finite number between 0.1 and 100.0 g/mL.', taskOptions: {} };
    }
    taskOptions.gtrc_fdg_petct_ttb = { suv_threshold: fdg, source: 'user-entered' };
  }
  if (hasPsma) {
    const rawPsma = values.psmaThreshold === undefined || values.psmaThreshold === null ? '' : String(values.psmaThreshold).trim();
    if (!rawPsma) {
      taskOptions.gtrc_psma_petct_ttb = { suv_threshold: 3.0, source: 'published-default' };
    } else {
      const psma = Number(rawPsma);
      if (!Number.isFinite(psma) || psma < 0.1 || psma > 100.0) {
        return { error: 'PSMA SUVbw threshold must be a finite number between 0.1 and 100.0 g/mL.', taskOptions: {} };
      }
      const source = psma === 3.0 && !values.psmaEdited ? 'published-default' : 'user-entered';
      taskOptions.gtrc_psma_petct_ttb = { suv_threshold: psma, source };
    }
  }
  for (const s of petSeries) {
    const candidates = matchingCTSeries(s, allSeries);
    if (candidates.length > 1) {
      const chosenCt = String(values.ctSeriesKey || '').trim();
      if (!chosenCt || !candidates.some(c => c.key === chosenCt)) {
        return { error: 'Multiple CT series match the PET Study and Frame of Reference. Select the companion CT series or upload only the matching CT.', taskOptions: {} };
      }
      for (const name of ['gtrc_fdg_petct_ttb', 'gtrc_psma_petct_ttb']) {
        if (taskOptions[name]) taskOptions[name].ct_series_key = chosenCt;
      }
    } else if (candidates.length === 1 && values.ctSeriesKey && candidates[0].key === values.ctSeriesKey) {
      for (const name of ['gtrc_fdg_petct_ttb', 'gtrc_psma_petct_ttb']) {
        if (taskOptions[name]) taskOptions[name].ct_series_key = candidates[0].key;
      }
    }
  }
  return { error: '', taskOptions };
}
// Images that are not one volume cannot be segmented. MR images can still hold the diffusion volume of another series.
function seriesProblem(series) { return series?.unavailable_reason || series?.volume_problem || ''; }
function roleCandidates(primary, allSeries, role) {
  const options=[];
  for(const s of allSeries){
    if(s.key===primary.key||!primary.study_uid||s.study_uid!==primary.study_uid||s.modality!==(role.modality||'MR')||s.metadata_consistent===false||(role.role==='hbv'?s.unavailable_reason:seriesProblem(s)))continue;
    if(role.role==='hbv'){
      for(const volume of s.hbv_options||[])options.push({series:s,choice:{series_key:s.key,b_value:volume.b_value},score:volume.b_value,volume});
    }else{
      const score=role.role==='adc'?(s.is_adc?2:/\badc\b|apparent diffusion/i.test([s.description,s.protocol_name].join(' '))?1:0):0;
      options.push({series:s,choice:{series_key:s.key},score});
    }
  }
  return options.sort((a,b)=>b.score-a.score||a.series.key.localeCompare(b.series.key));
}
function reviewedRole(primary, allSeries, role, choices={}) {
  const options=roleCandidates(primary,allSeries,role),explicit=Object.hasOwn(choices,role.role);
  let choice=choices[role.role];
  if(typeof choice==='string')choice={series_key:choice};
  const ambiguous=!explicit&&options.length>1&&options[0].score===options[1].score&&options[0].score>0;
  const automatic=options[0]?.score>0&&(role.role!=='adc'||options[0].series.is_adc);
  if(!explicit)choice=automatic&&!ambiguous?options[0].choice:null;
  const selected=options.find(o=>o.choice.series_key===choice?.series_key&&(role.role!=='hbv'||o.choice.b_value===choice?.b_value));
  const rejected=seriesProblem(allSeries.find(s=>s.key===choice?.series_key));
  const evidence=role.role==='adc'&&!explicit&&options[0]?.score===1?'ADC requires ImageType ADC evidence or an explicit user choice':'';
  const reason=selected||role.required===false?'':rejected||evidence||`${ambiguous?'Ambiguous':'Missing'} ${role.label||role.role}; select a series`;
  return {options,choice:selected?.choice||null,selected,reason};
}
function roleChoicesForSubmit(roles, choices={}) {
  return Object.fromEntries(roles.filter(r=>Object.hasOwn(choices,r.role)).map(r=>[r.role,choices[r.role]]));
}
function taskRoleReason(task, primary, allSeries, choices={}) {
  return (task.input_roles||[]).filter(r=>r.role!==task.reference_role).map(r=>reviewedRole(primary,allSeries,r,choices).reason).filter(Boolean).join(' · ');
}
function roleOptionLabel(option, primary) {
  const s=option.series,dimensions=option.volume?.dimensions||s.dimensions||[s.columns,s.rows,s.slices];
  const diffusion=option.volume?`b=${option.volume.b_value} s/mm² · ${option.volume.b_value_source}`:
    s.b_values?.length?`b=${s.b_values.join(', ')} s/mm² · ${(s.b_value_sources||[]).join(', ')}`:'b-value not supplied';
  return `${s.description||'No series description'} · ${diffusion} · ${dimensions.join(' × ')}${s.acquisition_time?' · '+s.acquisition_time:''}${s.frame_uid!==primary.frame_uid?' · Frame of Reference differs':''}`;
}
function blockedReason(task, series, allSeries, reportTask = 'nv_reason_ct_report') {
  const reasons = [];
  if (seriesProblem(series)) reasons.push(seriesProblem(series));
  if (task.enabled === false) {
    reasons.push(task.status_note || humanize(task.status || 'unavailable'));
    if (task.missing?.length) reasons.push(`Missing: ${Array.isArray(task.missing) ? task.missing.join('; ') : task.missing}`);
    if (task.remote_preflight_error) reasons.push(task.remote_preflight_error);
  }
  if (!supports(task, series)) reasons.push(`Requires ${(task.modalities || [task.modality]).map(modalityName).join(' / ')} images`);
  if ((task.name === reportTask || task.output === 'report') && series?.cbct) reasons.push(`CBCT is not supported for AI reports: ${series.cbct_reason || 'CBCT detected'}`);
  if (task.requires_ct && series && !pairedCT(series, allSeries)) reasons.push('Requires a CT series in the same Study and Frame of Reference');
  return reasons.join(' · ');
}
const DEFAULT_MODELS = {CT:['total_v3','nv_segment_ctmr_ct_body'], MR:['total_mr','nv_segment_ctmr_mri_body']};
const offered = (catalog, name) => catalog.some(t => t.name === name && t.enabled !== false);
// A server without the newer whole-body CT model starts with the earlier one.
function defaultModels(catalog, modality) {
  return (DEFAULT_MODELS[modality] || []).map(name => name === 'total_v3' && !offered(catalog, name) && offered(catalog, 'total') ? 'total' : name);
}
// What to add when Targets names a model to run.
function modelToRunNote(catalog, name) {
  const task = catalog.find(t => t.name === name);
  if (task?.status === 'server_installation_required') return task.status_note;
  return name === 'total_v3' && !offered(catalog, name) && offered(catalog, 'total') ?
    'This server offers only the earlier version, which works too.' : '';
}
function preselectSeries(series) {
  series=series.filter(s=>!seriesProblem(s));
  if(series.length===1)return [series[0].key];
  return series.filter(s=>['CT','MR'].includes(s.modality)&&s.slices>=20&&
    !/locali[sz]er|scout|surview|topogram/i.test([s.description,...(s.image_type||[])].join(' '))).map(s=>s.key);
}
function defaultSelection(catalog, series, selected = new Set(), edited = false) {
  if(edited)return new Set(selected);
  const names=new Set(series.flatMap(s=>defaultModels(catalog,s.modality)));
  return new Set(catalog.filter(t=>names.has(t.name)&&t.enabled!==false&&series.some(s=>supports(t,s))).map(t=>t.name));
}
function batchBlockedReason(task, series, allSeries, reportName = 'nv_reason_ct_report') {
  if(task.prompt&&series.length!==1)return 'Select a single series to use interactive models';
  if(series.some(s=>!blockedReason(task,s,allSeries,reportName)))return '';
  return [...new Set(series.map(s=>blockedReason(task,s,allSeries,reportName)))].join(' · ')||'Select an image series';
}
function seriesPlan(series, selected, catalog, allSeries = series, reportName = 'nv_reason_ct_report', roles = {}) {
  const tasks=catalog.filter(t=>selected.has(t.name)).sort((a,b)=>Number(a.output==='report'||a.name===reportName)-Number(b.output==='report'||b.name===reportName));
  return series.map(s=>{
    const compatible=tasks.filter(t=>supports(t,s)&&!((t.output==='report'||t.name===reportName)&&s.cbct));
    const skipped=compatible.filter(t=>taskRoleReason(t,s,allSeries,roles[s.key]||{})).map(t=>({name:t.name,reason:taskRoleReason(t,s,allSeries,roles[s.key]||{})}));
    const models=compatible.filter(t=>!batchBlockedReason(t,series,allSeries,reportName)&&!blockedReason(t,s,allSeries,reportName)&&!skipped.some(x=>x.name===t.name));
    const errors=compatible.map(t=>batchBlockedReason(t,series,allSeries,reportName)||blockedReason(t,s,allSeries,reportName)).filter(Boolean);
    return {series:s,models,skipped,reason:errors.length?[...new Set(errors)].join(' · '):models.length?'':skipped.length?skipped.map(x=>`${x.name}: ${x.reason}`).join(' · '):
      s.cbct&&tasks.some(t=>t.name===reportName)?'No compatible segmentation model selected; AI reports exclude CBCT':'No compatible model selected. Deselect this series or add a compatible model.'};
  });
}
function primarySelection(selected, action, checked, catalog, series, allSeries = [], reportName = 'nv_reason_ct_report') {
  const next=new Set(selected), rows=Array.isArray(series)?series:[series].filter(Boolean);
  const isReport=t=>t.output==='report'||t.name===reportName;
  if(!checked){
    for(const name of next){
      const task=catalog.find(t=>t.name===name);
      if(action==='report'?name===reportName:name!==reportName&&(!task||!isReport(task)))next.delete(name);
    }
    return next;
  }
  if(action==='segment'){
    if(catalog.some(t=>!isReport(t)&&next.has(t.name)))return next;
    defaultSelection(catalog,rows).forEach(name=>next.add(name));
  }else{
    const task=catalog.find(t=>t.name===reportName);
    if(task&&!batchBlockedReason(task,rows,allSeries,reportName))next.add(reportName);
  }
  return next;
}
function jobTitle(job, reportName = 'nv_reason_ct_report', detail = false) {
  if(job.series?.modality)return `${job.series.description||'Image series'} · ${modalityName(job.series.modality)}`;
  const models=job.models||[];
  return job.tool?'Prostate SBRT crop':models.length===1&&models[0]===reportName?'AI draft report':
    models.includes(reportName)?'Segmentation and AI draft report':detail?'Segmentation results':`${counted(models.length,'model')} · segmentation job`;
}
function groupBatchJobs(jobs) {
  const groups=new Map();
  for(const job of jobs){const key=job.batch_id||job.id;if(!groups.has(key))groups.set(key,[]);groups.get(key).push(job);}
  return [...groups.values()].sort((a,b)=>Math.max(...b.map(j=>j.created||0))-Math.max(...a.map(j=>j.created||0)))
    .flatMap(group=>group.sort((a,b)=>(a.batch_index||0)-(b.batch_index||0)));
}
// Only the desktop app writes compute_note. A server that uses Colab calls it the worker.
function ownRemote(job) { return job.compute_note===undefined?'':{server:'your compute server',colab:'Google Colab'}[job.execution_backend]||''; }
function hasResults(job) { return job.status === 'complete' || (['cancelled', 'failed'].includes(job.status) && Boolean(job.partial_results)); }
function canRetry(job) { return ['failed', 'cancelled'].includes(job.status); }
function cancelling(job) { return Boolean(job.cancel_requested) && !TERMINAL.has(job.status); }
function canDeleteJob(job) { return !!job && TERMINAL.has(job.status); }
// Catalog flags describe separate licence requirements; descriptive text is not a flag.
function licenceBadges(task) {
  return [task.licensed ? 'Licence key required' : '', task.noncommercial ? 'Non-commercial weights' : '',
    task.weights_license_unresolved ? 'Checkpoint licence unresolved' : '', task.code_noncommercial ? 'Non-commercial code' : '',
    task.research_only ? 'Research use only' : ''].filter(Boolean);
}
function counted(count, noun, plural = noun + 's') { return `${count} ${Number(count) === 1 ? noun : plural}`; }
function reportStatusText(job, reportName = 'nv_reason_ct_report') {
  if (!job.report_status) return '';
  const models = job.models || [], reportIndex = models.indexOf(reportName);
  if (job.status === 'failed' && ['failed', 'pending'].includes(job.report_status) && reportIndex > 0) {
    const completed = job.completed_models;
    // Report execution follows every segmentation task. A report may fail before its
    // first progress heartbeat, so completed_models takes precedence over an old index.
    const reachedReport = completed?.includes(reportName) || job.remote_task_active === reportName || job.model_index >= reportIndex + 1;
    const earlierIncomplete = Array.isArray(completed)
      ? models.slice(0, reportIndex).some(name => !completed.includes(name))
      : Number.isInteger(job.model_index) && job.model_index >= 0 && job.model_index < reportIndex + 1;
    if (!reachedReport && earlierIncomplete) return 'AI report: not run (an earlier step failed)';
  }
  return `AI report: ${humanize(job.report_status)}${job.report_reason ? ' · ' + job.report_reason : ''}`;
}
function isReportSection(finding) {
  // Empty anatomical labels emitted by the report parser are navigation, not findings.
  const name = String(finding.heading || '').trim().replace(/:$/, '').replace(/\s+/g, ' ');
  return !String(finding.text || '').trim() && (!finding.organ_status || finding.organ_status === 'unmapped') &&
    /^(?:chest|thorax|abdomen|upper abdomen|pelvis|abdomen(?: and |[ /-])pelvis|chest(?:, | and |[ /-])abdomen(?: and |[ /-])pelvis)$/i.test(name);
}
function findingStatus(status) { return status === 'unmapped' ? 'not checked against segmentation' : status || 'Not checked'; }
function reportSectionNames(region) {
  return new Set((region.sections?.findings || []).filter(isReportSection).map(f => f.heading));
}
function reportMarkdown(report) {
  const lines = ['# NV-Reason-CT draft report', '', '**Research draft. Requires radiologist review.**', '',
    `Status: ${report.status || 'Not supplied'}`, report.reason || '', '', 'Segmentation can be wrong. Coverage checks do not verify diagnostic findings or image quality.'];
  lines.push('', 'Regions covered: ' + (report.covered_regions || (report.regions || []).map(r => r.region)).join(', '));
  for (const region of report.regions || []) {
    lines.push('', `## ${region.region}`, '', '### Technique', ...(region.sections?.technique || []), '', '### Findings');
    for (const f of region.sections?.findings || []) lines.push(isReportSection(f) ? `#### ${f.heading}` : `${f.heading} [${findingStatus(f.organ_status)}]: ${f.text}`);
    lines.push('', '### Impression', ...(region.sections?.impression || []), '', '### Abnormality labels', ...(region.sections?.labels || []));
    if (region.flags?.length) lines.push('', '### Flags', ...region.flags.map(f => JSON.stringify(f)));
    const unchecked = (region.unchecked_headings || []).filter(name => !reportSectionNames(region).has(name));
    if (unchecked.length) lines.push('', 'Not checked against segmentation: ' + unchecked.join('; '));
  }
  for (const [title, key] of [['Anatomical coverage','coverage'], ['Segmentation summary','segmentation_summary']]) {
    lines.push('', '## ' + title, '', '```json', JSON.stringify(report[key] || {}, null, 2), '```');
  }
  if (report.coverage_slice_convention) lines.push('', 'Coverage slice convention: ' + report.coverage_slice_convention);
  if (report.flags?.length) lines.push('', '## All report flags', ...report.flags.map(f => JSON.stringify(f)));
  if (report.model || report.revision) lines.push('', 'Model: ' + (report.model || 'Not supplied'), 'Revision: ' + (report.revision || 'Not supplied'));
  // Preserve every additional field, numeric value and citation in the JSON download.
  lines.push('', 'Generated from the report JSON by the portal. The JSON and original files in the result ZIP retain all provenance and raw output.');
  return lines.join('\n') + '\n';
}
function reportMarkup(report) {
  const paragraphs = values => (values || []).map(v => `<p>${esc(v)}</p>`).join('');
  const isSectionFlag = (flag, region) => flag.section === 'findings' && flag.status === 'unmapped' && reportSectionNames(region).has(flag.heading);
  const regionFlags = region => (region.flags || []).filter(flag => !isSectionFlag(flag, region));
  const allFlags = (report.flags || []).filter(flag => !(report.regions || []).some(region => flag.region === region.region && isSectionFlag(flag, region)));
  const flags = values => `<ul class="report-flags">${values.map(f => `<li><strong>${esc(f.status === 'unmapped' ? findingStatus(f.status) : humanize(f.status || (f.absent_organs ? 'Absent anatomy flag' : 'Report flag')))}</strong>${f.region ? ' · '+esc(f.region) : ''}${f.heading ? ': '+esc(f.heading) : ''}${f.section ? ' · '+esc(f.section) : ''}${Number.isInteger(f.index) ? ' (index '+esc(f.index)+')' : ''}${f.absent_organs?.length ? ': '+esc(f.absent_organs.join(', ')) : ''}${f.reason ? ' · '+esc(f.reason) : ''}</li>`).join('')}</ul>`;
  return `<div class="notice report-banner"><strong>Research AI draft · requires radiologist review</strong><p>Coverage checks do not verify diagnostic findings or image quality.</p></div>
    <p><strong>Status: ${esc(humanize(report.status || 'Not supplied'))}</strong>${report.reason ? `<br>${esc(report.reason)}` : ''}</p>
    <p><strong>Regions covered:</strong> ${(report.covered_regions || (report.regions || []).map(r => r.region)).map(r => esc(humanize(r))).join(', ') || 'No region report generated'}</p>
    ${(report.regions || []).map(r => `<section class="region-report"><h3>${esc(humanize(r.region))}</h3><h4>Technique</h4>${paragraphs(r.sections?.technique)}<h4>Findings</h4>
      ${(r.sections?.findings || []).map(f => isReportSection(f) ? `<h5 class="report-section-heading">${esc(f.heading)}</h5>` : `<div class="finding"><strong>${esc(f.heading)}</strong> <span class="badge ${f.organ_status === 'present' ? '' : 'license'}">${esc(f.organ_status === 'absent' ? 'Withheld · absent anatomy' : f.organ_status === 'partial' ? 'Partial coverage' : findingStatus(f.organ_status))}</span><p>${esc(f.text)}</p></div>`).join('')}
      <h4>Impression</h4>${paragraphs(r.sections?.impression)}<h4>Abnormality labels</h4>${paragraphs(r.sections?.labels)}
      ${regionFlags(r).length ? `<h4>Flags</h4>${flags(regionFlags(r))}` : ''}
      ${r.unchecked_headings?.some(name => !reportSectionNames(r).has(name)) ? `<p class="notice">Not checked against segmentation: ${esc(r.unchecked_headings.filter(name => !reportSectionNames(r).has(name)).join('; '))}.</p>` : ''}</section>`).join('')}
    ${allFlags.length ? `<details><summary>All report flags</summary>${flags(allFlags)}</details>` : ''}
    <details class="coverage-details"><summary>Anatomical coverage measurements</summary><p class="small muted">${esc(report.coverage_slice_convention || 'Zero-based indices in the report coverage grid; these can differ from the viewer series.')}</p><div class="table-scroll"><table><thead><tr><th>Organ</th><th>mL</th><th>Slices (index)</th><th>Truncated</th></tr></thead><tbody>${Object.entries(report.coverage || {}).map(([name,r]) => `<tr><td>${esc(name)}</td><td>${esc(r.volume_ml)}</td><td>${esc(r.slice_range?.join('–') || '—')}</td><td>${r.touches_first_slice || r.touches_last_slice ? 'Yes' : 'No'}</td></tr>`).join('')}</tbody></table></div></details>
    ${report.model || report.revision ? `<p class="small muted">Model: ${esc(report.model || 'Not supplied')} · Revision: ${esc(report.revision || 'Not supplied')}</p>` : ''}`;
}
function executesRemotely(task, config, health) {
  return task.execution_backend === 'ssh' || (config?.worker_mode || health?.worker_mode) === 'ssh' ||
    [...(config?.remote_gpu_tasks || []), ...(health?.remote_gpu_tasks || [])].includes(task.name);
}
function cropSupported(series, selected, catalog, config, health) {
  const mode = config?.worker_mode || health?.worker_mode;
  const remote = [...(config?.remote_gpu_tasks || []), ...(health?.remote_gpu_tasks || [])];
  // As on the server, the crop uses the newer whole-body CT model when both are selected.
  const model = ['total_v3', 'total'].find(name => selected.has(name));
  return series?.modality === 'CT' && model !== undefined && ['local', 'desktop'].includes(mode) &&
    catalog.find(t => t.name === model)?.execution_backend !== 'ssh' && !remote.includes(model);
}
function validatePrompt(value, tasks, series) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return 'Prompt JSON must be an object.';
  const positives = value.positive_points === undefined ? [] : value.positive_points;
  const negatives = value.negative_points === undefined ? [] : value.negative_points, box = value.box;
  if (!Array.isArray(positives) || !Array.isArray(negatives)) return 'Positive and negative points must be lists.';
  if (box != null && (!Array.isArray(box) || box.length !== 2)) return 'A box needs exactly two [column, row, slice] corners.';
  const coords = [...positives, ...negatives, ...(box || [])], names = tasks.map(t => t.name);
  for (const p of coords) {
    if (!Array.isArray(p) || p.length !== 3 || p.some(v => typeof v !== 'number' || !Number.isFinite(v))) return 'Every coordinate must contain three finite numbers: [column, row, slice].';
    if (p.some((v, i) => v < 0 || v >= [series.columns, series.rows, series.slices][i])) return `Coordinate [${p.join(', ')}] is outside this series.`;
  }
  const has = (...n) => n.some(x => names.includes(x)), text = typeof value.text === 'string' ? value.text.trim() : '';
  if (!coords.length && !text) return 'Add a point, box or target description for the selected model.';
  if (has('pam_prompted', 'nninteractive_v1_prompted', 'nninteractive_v2_prompted', 'sam_med3d_turbo_prompted') && !positives.length && !box) return 'This model requires a positive point or a box.';
  if (has('sat3d_prompted', 'vista3d_prompted_ct') && !positives.length) return 'SAT3D and VISTA3D require at least one positive point.';
  if (has('sam_med2d_prompted', 'medsam2_ct_lesion_prompted', 'medical_sam2_prompted_ct') && !coords.length) return 'The selected model requires points or a box.';
  if (has('medsam_vit_b_box_2d', 'medical_sam3_3d_prompted') && !box) return 'MedSAM ViT-B and Medical-SAM3 require a two-corner box.';
  if (has('medical_sam3_3d_prompted', 'voxtell_v1_1_text_prompted', 'biomedparse_prompted') && !text) return 'Enter the required medical concept in Target description.';
  if (has('voxtell_v1_1_text_prompted') && (value.text.length > 512 || /[\x00-\x1f\x7f]/.test(value.text))) return 'VoxTell text must be at most 512 printable characters.';
  if (box && box[0][2] !== box[1][2] && tasks.some(t => t.name !== 'segvol_prompted_ct')) return 'Both box corners must be on the same slice for these models.';
  return '';
}
function structureInfo(task) {
  const names = task.structure_names || [];
  const note = task.structure_note || '';
  const scanNote = 'Only structures found in the scan are written to the RTSTRUCT.';
  switch (task.structure_kind) {
    case 'fixed':
      return {label:`${counted(task.structure_count,'structure')} · details`, text:names.join(', '),
        note:scanNote, extraNote:note && note!==scanNote ? note : ''};
    case 'variable':
      return {label:`Variable count${note ? ' · ' + note : ''}`, text:names.join(', ')};
    case 'prompted':
      return {label:'One structure per prompt', text:names.join(', '), note};
    case 'report':
      return {label:'Report formats and model details', text:task.structures || 'JSON, Markdown and HTML; no RTSTRUCT'};
    default:
      return {label:`Structure list unavailable: ${note || 'Exporter metadata has not been generated.'}`, text:task.structures || ''};
  }
}
function modalityName(m) { return m === 'PT' ? 'PET' : m; }
function esc(v) { return String(v ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
function formatBytes(n) { if (!Number.isFinite(n)) return '—'; const units = ['B','KiB','MiB','GiB']; let i=0; while(n>=1024 && i<3){n/=1024;i++;} return `${n.toFixed(i?1:0)} ${units[i]}`; }
// The portal writes task names into its messages. The page shows the title of the job's own models.
function titledDetail(job, title) {
  const names=(job.models||[]).join('|');
  return names?(job.detail||'').replace(new RegExp(`\\b(?:${names})\\b`,'g'),title):job.detail||'';
}
function jobProgress(job, now = Date.now()/1000, title = name => name) {
  const active=!TERMINAL.has(job.status),end=active?now:(job.finished||job.completed||job.updated||job.created||now);
  const task=job.current_task||'',stage=job.stage||'';
  const timing=(job.task_timings||{})[task];
  const runningStage=active&&job.status==='processing'&&Boolean(task)&&(!timing||timing.status==='running');
  const known=runningStage&&Number.isFinite(job.stage_done)&&Number.isFinite(job.stage_total)&&job.stage_total>0;
  const counts=known?` · ${job.stage_done}/${job.stage_total}${['rtstruct_contours','rtstruct_validation'].includes(job.stage_key)?' structures':''}`:'';
  const activity=job.task_remote?job.last_activity:Math.max(job.last_activity||0,job.last_cpu_activity||0);
  const age=activity?Math.max(0,Math.floor(end-activity)):null;
  const text=runningStage?[title(task),stage].filter(Boolean).join(': ')+counts:titledDetail(job,title)||stage;
  const elapsed=`${active?'Elapsed':'Duration'} ${duration(end-(job.created||end))}`;
  const stageTime=runningStage&&job.stage_started?`stage ${duration(end-job.stage_started)}`:'';
  const last=runningStage&&age!==null?`last activity ${age} s ago`:'';
  const warning=runningStage&&(job.stall_warning||(age!==null&&age>=(job.stall_threshold||1200)))?
    ownRemote(job)?`No answer from ${ownRemote(job)} for ${duration(age||0)}. The app keeps trying to reach it.`:
    `The model has shown no activity for ${duration(age||0)}. The portal will restart or stop it on its own.`:'';
  return {text,elapsed,stageTime,last,warning,activeStage:runningStage,
    percent:known?Math.max(0,Math.min(100,100*job.stage_done/job.stage_total)):
      (Number.isFinite(job.progress)?Math.max(0,Math.min(100,job.progress)):null)};
}
function modelChecklist(job, now = Date.now()/1000, title = name => name) {
  return (job.models||[]).map(name=>{
    const timing=(job.task_timings||{})[name]||{},done=(job.completed_models||[]).includes(name)||(job.no_structures_found||[]).includes(name)||(timing.status==='done'&&!['cancelled','failed'].includes(job.status));
    const running=job.status==='processing'&&job.current_task===name;
    const failed=timing.status==='failed'||(job.status==='failed'&&job.current_task===name);
    const status=done?'done':running?'running':failed?'failed':['cancelled','failed'].includes(job.status)?'not finished':'waiting';
    const place=(job.task_backends||{})[name],where={local:'this computer',server:'your compute server',colab:'Google Colab'}[place];
    const seconds=done?timing.duration:running&&timing.started?now-timing.started:null;
    return {name,status,text:`${done?'✓ ':''}${title(name)} · ${status}${Number.isFinite(seconds)?' · '+duration(seconds):''}${where?' · '+where:''}`};
  });
}
function transferText(job) {
  if(!job.total_bytes)return '';
  const sent=job.transferred_bytes||0,to=ownRemote(job)||'the worker';
  return sent<job.total_bytes?`${formatBytes(sent)} of ${formatBytes(job.total_bytes)} sent to ${to}`:`${formatBytes(job.total_bytes)} sent to ${to}`;
}
function jobCount(jobs) {
  const active=jobs.filter(j=>j.status&&!TERMINAL.has(j.status)).length;
  return {text:active?`${jobs.length} · ${active} active`:String(jobs.length),label:`${counted(jobs.length,'job')}, ${active} active`};
}
// Green: the worker answers. Amber: something is limited. Red: no worker.
function workerStatus(h) {
  if(h.worker_mode==='desktop')return {text:[h.worker,h.catalog_error&&'Model list could not be refreshed'].filter(Boolean).join(' · '),level:h.status==='ok'?'good':'warning'};
  const known=h.gpu_total_mb>0,colab=h.worker_mode==='colab',gib=mb=>(mb/1024).toFixed(1),pieces=[];
  if(known)pieces.push(`${h.worker_mode==='ssh'?'Worker reachable · GPU memory':'GPU available ·'} ${gib(h.gpu_free_mb)} / ${gib(h.gpu_total_mb)} GiB free`);
  else if(h.worker_mode==='local')pieces.push('GPU unavailable / memory not reported');
  else pieces.push(!h.worker_reachable?'Worker unreachable':colab?'Worker reachable':'Worker reachable · GPU memory not reported');
  if(h.remote_gpu_tasks?.length)pieces.push('Remote GPU worker '+(h.remote_worker_reachable===true?'reachable':h.remote_worker_reachable===false?'unreachable':'status unknown'));
  if(h.catalog_error)pieces.push('Model list could not be refreshed');
  const level=!h.worker_reachable&&!known?'bad':h.status==='ok'&&(known||colab)?'good':'warning';
  return {text:pieces.join(' · '),level};
}

function duration(seconds) { const n=Math.max(0,Math.floor(seconds)); return n<60?`${n}s`:n<3600?`${Math.floor(n/60)}m ${n%60}s`:`${Math.floor(n/3600)}h ${Math.floor(n%3600/60)}m`; }
function studyDate(value) { return /^\d{8}$/.test(value || '') ? `${value.slice(0,4)}-${value.slice(4,6)}-${value.slice(6,8)}` : value || 'Date not supplied'; }
function safeReference(value) { try { const u=new URL(value); return ['https:','http:'].includes(u.protocol) ? u.href : ''; } catch (_) { return ''; } }
const sleep = ms => new Promise(resolve => setTimeout(resolve,ms));
async function request(url, options={}) {
  const response=await fetch(url,options), text=await response.text(); let body;
  try { body=JSON.parse(text); } catch (_) { body={detail:text || `HTTP ${response.status}`}; }
  if(!response.ok){const error=new Error(typeof body.detail==='string'?body.detail:JSON.stringify(body.detail || body));error.status=response.status;error.detail=body.detail;error.code=body.code;throw error;}
  return body;
}

// Administrator settings for the language-model endpoint. The key is write-only.
const AdminSettings = (() => {
  function el(tag, text, style) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (style) node.className = style;
    return node;
  }
  function labelled(parent, title, control, hint) {
    const box = control.type === 'checkbox';
    const label = el('label', box ? null : title, box ? 'check-label' : null);
    label.append(control);
    if (box) label.append(el('span', title));
    parent.append(label);
    if (hint) parent.append(el('p', hint, 'small muted'));
    return control;
  }
  function input(type, value) {
    const control = el('input');
    control.type = type;
    if (value != null) control.value = String(value);
    return control;
  }
  function command(text) {
    const block = el('pre', text, 'command');
    block.tabIndex = 0;
    return block;
  }
  const json = (method, body) => ({method, headers:{'Content-Type':'application/json'}, body:JSON.stringify(body ?? {})});
  const testText = result => result.ok
    ? 'Connected. ' + result.model + ' answered in ' + result.seconds + ' s: ' +
      Object.entries(result.statuses).map(([state, n]) => n + ' ' + state.replaceAll('_', ' ')).join(', ') + '.'
    : 'The test failed: ' + result.message;
  async function mount(host) {
    host.replaceChildren(el('p', 'Loading…'));
    let session;
    try { session = await request('/api/v1/admin/session'); }
    catch (error) { host.replaceChildren(el('p', error.message, 'error')); return; }
    if (session.own_settings) return settings(host, '', false, true);
    if (!session.password_set) {
      host.replaceChildren(el('h2', 'No administrator password'),
        el('p', 'Set the first password on the portal server. Sign in there with the account that runs the portal, go to the portal program folder and run this command with the Python that runs the portal:'),
        command('python portal_llm.py set-admin-password --data /data'),
        el('p', 'Replace /data with the data folder of the portal (its PORTAL_DATA setting). If the portal runs with PORTAL_CONFIG_DIR, give that folder with --config-dir instead of --data.'),
        el('p', 'If the portal runs with the Docker Compose file of this project, run this in the folder of that file:'),
        command('docker compose exec rtsegmentator /opt/rtsegmentator/venv/bin/python portal_llm.py set-admin-password'),
        el('p', 'The command asks for the password twice. It needs at least 12 characters. Then reload this page and sign in.'));
      return;
    }
    return session.signed_in ? settings(host) : signIn(host);
  }
  // With `status`, the session ended during a step: the form behind it stays and reports there.
  function signIn(host, status = null) {
    const kept = status && [...host.children];
    const form = el('form'), message = el('p', kept && 'The session has ended. Sign in again. Your entries are kept.', 'error');
    message.setAttribute('role', 'alert');
    const password = labelled(form, 'Administrator password', input('password'));
    password.autocomplete = 'current-password';
    password.required = true;
    const submit = el('button', 'Sign in', 'primary');
    submit.type = 'submit';
    form.append(submit, message);
    form.onsubmit = async event => {
      event.preventDefault();
      submit.disabled = true;
      message.textContent = '';
      try {
        await request('/api/v1/admin/login', json('POST', {password:password.value}));
        password.value = '';
        if (!kept) return await settings(host, '', true);
        host.replaceChildren(...kept);
        status.textContent = 'Signed in. Repeat the last step.';
        focus(status);
      } catch (error) {
        message.textContent = error.message;
      } finally {
        submit.disabled = false;
      }
    };
    host.replaceChildren(el('h2', 'Sign in'), form);
  }
  function focus(item) {
    item.tabIndex = -1;
    item.focus();
  }
  // `own`: the desktop app. Its only user needs no password, so there is nothing to sign out of.
  async function settings(host, notice = '', opened = false, own = false) {
    let current;
    try { current = await request('/api/v1/admin/llm'); }
    catch (error) { if (error.status === 401) return signIn(host); host.replaceChildren(el('p', error.message, 'error')); return; }
    const form = el('form'), status = el('p', notice);
    status.setAttribute('role', 'status');
    form.autocomplete = 'off';
    for (const warning of current.warnings || []) form.append(el('p', warning, 'notice'));
    if (current.source === 'environment')
      form.append(el('p', (own ? 'The app now uses the settings of its environment.' : 'The portal now uses the server environment settings.') + ' Saving here replaces them.', 'small muted'));
    const base = labelled(form, 'Endpoint address', input('url', current.base_url),
      'An OpenAI-compatible address including its API prefix. For OpenAI, enter api.openai.com/v1 with https in front. Plain http is accepted only for a model on this ' + (own ? 'computer.' : 'server.'));
    const model = labelled(form, 'Model', input('text', current.model), 'The model name exactly as the endpoint lists it.');
    const list = el('button', 'List models'), found = el('div'), listed = el('p', null, 'small');
    list.type = 'button';
    listed.setAttribute('role', 'status');
    form.append(list, listed, found);
    const key = labelled(form, 'API key', input('password'),
      current.api_key_set ? 'A key is saved (' + current.api_key_hint + '). Leave this blank to keep it.' : 'No key is saved.');
    key.autocomplete = 'new-password';
    const clear = labelled(form, 'Remove the saved key', input('checkbox'));
    clear.disabled = !current.api_key_set;
    const timeout = labelled(form, 'Timeout (seconds)', input('number', current.timeout_seconds));
    Object.assign(timeout, {min:1, max:3600, required:true});
    const tokens = labelled(form, 'Maximum output tokens (optional)', input('number', current.max_output_tokens ?? ''),
      'Leave blank to use the endpoint default. Reasoning models need room for their reasoning.');
    tokens.min = 1;
    const chars = labelled(form, 'Maximum input length (characters)', input('number', current.max_input_chars));
    Object.assign(chars, {min:1, required:true});
    const approved = labelled(form, 'This endpoint is approved for patient data', input('checkbox'),
      'Tick only if your institution approved this endpoint for identifiable patient data. Otherwise the ' + (own ? 'app sends only text that you mark' : 'portal sends only text the user marks') + ' as invented.');
    approved.checked = current.patient_data_approved;
    const withdrawn = el('p', null, 'small');
    withdrawn.setAttribute('role', 'status');
    form.append(withdrawn);
    // The approval covers one endpoint and model. The server enforces this too.
    const moved = () => base.value.trim().replace(/\/+$/, '') !== current.base_url || model.value.trim() !== current.model;
    // Every change clears the box, also after it was ticked again.
    const address = () => base.value.trim().replace(/\/+$/, '') + ' ' + model.value.trim();
    let named = address();
    base.oninput = model.oninput = () => {
      if (address() === named) return;
      named = address();
      if (!approved.checked) return;
      approved.checked = false;
      withdrawn.textContent = 'The endpoint or the model changed. Tick the box again only if the approval covers the new one.';
    };
    list.onclick = async () => {
      const body = {base_url:base.value};
      if (key.value.trim()) body.api_key = key.value;
      list.disabled = true;
      found.replaceChildren();
      listed.textContent = 'Asking the endpoint…';
      try {
        const result = await request('/api/v1/admin/llm/models', json('POST', body));
        if (!result.models.length) {
          listed.textContent = (result.ok ? 'The endpoint lists no models.' : result.message.replace(/\.?$/, '.')) + ' Type the model name.';
          return;
        }
        listed.textContent = 'The endpoint lists ' + counted(result.models.length, 'model') + '.';
        const choice = labelled(found, 'Choose a model', el('select'));
        for (const name of ['', ...result.models]) {
          const option = el('option', name || 'Keep the name above');
          option.value = name;
          choice.append(option);
        }
        choice.onchange = () => {
          if (!choice.value) return;
          model.value = choice.value;
          model.oninput();
        };
      } catch (error) {
        if (error.status === 401) return signIn(host, listed);
        listed.textContent = error.message;
      } finally {
        list.disabled = false;
      }
    };
    const save = el('button', 'Save', 'primary'), test = el('button', 'Test connection'), out = el('button', 'Sign out');
    save.type = 'submit';
    test.type = out.type = 'button';
    const row = el('div', null, 'button-row');
    row.append(save, test, ...(own ? [] : [out]));
    form.append(row, status);
    if (current.updated) form.append(el('p', 'Last saved ' + current.updated + '.', 'small muted'));
    form.onsubmit = async event => {
      event.preventDefault();
      const body = {base_url:base.value, model:model.value, clear_api_key:clear.checked === true,
        timeout_seconds:Number(timeout.value), max_output_tokens:tokens.value === '' ? null : Number(tokens.value),
        max_input_chars:Number(chars.value), patient_data_approved:approved.checked === true};
      if (key.value.trim()) body.api_key = key.value;
      if (approved.checked && moved()) body.patient_data_confirmed = true;
      save.disabled = true;
      status.textContent = 'Saving…';
      try {
        const saved = await request('/api/v1/admin/llm', json('PUT', body));
        key.value = '';
        await settings(host, ['Saved.', ...(saved.notices || [])].join(' '), false, own);
      } catch (error) {
        if (error.status === 401) return signIn(host, status);
        status.textContent = error.message;
      } finally {
        save.disabled = false;
      }
    };
    test.onclick = async () => {
      test.disabled = true;
      status.textContent = 'Sending an invented note to the saved endpoint…';
      try { status.textContent = testText(await request('/api/v1/admin/llm/test', json('POST'))); }
      catch (error) {
        if (error.status === 401) return signIn(host, status);
        status.textContent = error.message;
      } finally { test.disabled = false; }
    };
    out.onclick = async () => {
      try { await request('/api/v1/admin/logout', json('POST')); } catch (_) { /* the session ends anyway */ }
      signIn(host);
    };
    const title = el('h2', 'Language model');
    host.replaceChildren(title, form, ...(own ? [] : [el('h2', 'Administrator password'), passwordForm(host)]));
    if (notice || opened) focus(notice ? status : title);
  }
  function passwordForm(host) {
    const form = el('form'), status = el('p');
    status.setAttribute('role', 'status');
    const [old, fresh, again] = [['Current password', 'current-password'],
      ['New password (at least 12 characters)', 'new-password'], ['New password again', 'new-password']].map(([title, purpose]) => {
      const control = labelled(form, title, input('password'));
      control.autocomplete = purpose;
      control.required = true;
      return control;
    });
    const change = el('button', 'Change password');
    change.type = 'submit';
    const row = el('div', null, 'button-row');
    row.append(change);
    form.append(row, el('p', 'Changing the password signs out every other session.', 'small muted'), status);
    form.onsubmit = async event => {
      event.preventDefault();
      if (fresh.value !== again.value) { status.textContent = 'The two new passwords differ.'; return; }
      change.disabled = true;
      status.textContent = 'Saving…';
      try {
        await request('/api/v1/admin/password', json('PUT', {current_password:old.value, new_password:fresh.value}));
        old.value = fresh.value = again.value = '';
        status.textContent = 'Password changed. Every other session has ended.';
      } catch (error) {
        if (error.status === 401) return signIn(host, status);
        status.textContent = error.message;
      } finally {
        change.disabled = false;
      }
    };
    return form;
  }
  return {mount, testText};
})();

// Guideline answers exist only in the controls for the active job and guideline.
const GuidelineTargets = (() => {
  function node(tag, text, style) {
    const el = document.createElement(tag);
    if (text != null) el.textContent = text;
    if (style) el.className = style;
    return el;
  }
  function line(parent, text, warn=false) {
    if (text) parent.append(node('p', text, warn ? 'target-warning' : ''));
  }
  function button(text, action, style) {
    const el = node('button', text, style);
    el.type = 'button';
    el.onclick = action;
    return el;
  }
  function field(parent, title, control) {
    const label = node('label', title);
    label.append(control);
    parent.append(label);
    return control;
  }
  function group(parent, title) {
    const box = node('fieldset');
    box.append(node('legend', title));
    parent.append(box);
    return box;
  }
  function details(parent, title) {
    const box = node('details');
    box.append(node('summary', title));
    parent.append(box);
    return box;
  }
  function cite(parent, refs, open=false) {
    if (!refs?.length) return;
    const box = details(parent, 'Citations');
    box.open = open;
    // Several passages of one rule can share a place. It appears once.
    const places = new Map();
    for (const ref of refs) {
      const place = [ref.source_id, ref.rule_id, ref.place || ref.locator].filter(Boolean).join(' · ');
      places.set(place, [...(places.get(place) || []), ...(ref.quote ? [ref.quote] : [])]);
    }
    for (const [place, quotes] of places) {
      line(box, place);
      for (const quote of new Set(quotes)) box.append(node('blockquote', quote));
    }
  }
  const words = value => String(value).replaceAll('_', ' ');
  const qualifier = value => ({approximate:'about ', optional:'optional ', minimum:'at least ', maximum:'at most '})[value] || '';
  const documentName = source => [(source.title || '').replace(/\.$/, ''), source.issuing_body, source.year, words(source.document_type || '')].filter(Boolean).join(' · ');
  const reasons = {
    no_supplied_contours:'This plan uses no supplied contour.',
    unsupported_transfer_syntax:'Unsupported transfer syntax. Use Implicit VR Little Endian or Explicit VR Little Endian.',
    empty_roi:'No voxel of this ROI lies in the image.',
    timeout:'The build timed out.', interrupted:'The portal restarted during the build.',
    not_saved:'The portal could not save the build. Check the free space of its data drive, then build again.',
    input_failed:'An input could not be read.', no_series:'No retained series is available.',
    multiple_series:'More than one series is present.',
    ineligible:'The job is no longer available.', builder_failed:'Construction or export failed.',
    invalid_rtstruct:'The file is not a valid RT Structure Set.', invalid_roi:'Check the ROI names and contour geometry.',
    frame_mismatch:'The frame of reference differs.', series_mismatch:'The image series differs.',
    image_mismatch:'The file references an image outside the retained series.',
    no_retained_series:'A unique retained image series is unavailable.', too_large:'The upload exceeds the size limit.',
    missing_file:'The model file is missing.', missing_roi:'The required ROI is missing.',
    protocol_partial:'The guideline requires manual completion.', truncated_inputs:'An input reaches the image boundary.',
    omitted_inputs:'Optional inputs were omitted.', target_part_missing:'A companion structure is missing.',
    empty_result:'The result was empty.', unsupported_grid:'The image grid does not support this operation.',
    missing_required_input:'A required input is missing.', missing_reference_input:'A reference input is missing.',
    reference_excluded:'The reference was excluded.', invalid_step:'A construction step failed.'
  };
  const reason = code => Object.hasOwn(reasons, code) ? reasons[code] : words(code);

  const verification = {
    verified:'Quotations checked against the source text.',
    stale:'The protocol or its sources changed after the quotations were checked.',
    absent:'Quotations not yet checked against the source text.',
    foreign:'The quotation check belongs to another file.',
    invalid:'The quotation check is invalid. Protocol not verified.'
  };
  const attention = {
    clock_before_last_check:'The planning date precedes the last check.',
    screening_incomplete:'Screening does not cover the last check.',
    unreviewed_corrections:'A correction or retraction awaits review.',
    document_check_stale:'A web document has no recent confirmed check.',
    replacement_withdrawn:'A replacement was withdrawn.',
    document_changed:'A document change awaits review.',
    report_not_ingested:'The latest report differs from the one on file.',
    report_incomplete:'The check report is incomplete or outdated.',
    strategies_changed:'The saved searches changed.',
    index_pages_changed:'The watched pages changed.'
  };
  const conflictPrompt = 'Two passages of the guideline differ here. Choose the one your department follows.';
  const readingLabel = (fact, value) => fact?.readings?.[value]?.label || fact?.labels?.[value] || words(value);
  const fieldLabel = field => ({margin_mm:'margin', offset_mm:'offset', offset:'offset', thickness_mm:'wall thickness'})[field] ||
    (String(field || '').endsWith('_mm') ? words(String(field).slice(0, -3)) + ' margin' : words(field || ''));
  function parameterName(plan, protocol, key) {
    if (!key) return '';
    const listed = (protocol?.parameters || []).find(entry => entry.name === key) || {};
    const entry = plan?.parameters?.[key] || {};
    return [entry.label, listed.label, entry.question, listed.question, entry.description, listed.description]
      .find(value => value) || '';
  }
  const distanceName = (plan, protocol, d) => parameterName(plan, protocol, d.parameter) || fieldLabel(d.field);
  function noticeText(d, plan, protocol) {
    let text = d.notice || '';
    if (!d.parameter) return text;
    const label = parameterName(plan, protocol, d.parameter);
    for (const form of new Set([d.parameter, words(d.parameter)])) {
      if (text.startsWith(form + ' ')) text = text.slice(form.length + 1);
      else if (text.includes(form)) text = text.replaceAll(form, label || '');
    }
    return text.trim();
  }
  let modelTitle = name => name, modelNote = () => '';
  // The build takes the first source that has the contour. The plan cannot know which one that is.
  function copyText(model, organ) {
    const supplied = source => source?.kind === 'supplied_rtstruct';
    const first = supplied(organ.source) ? 'supplied contour' : 'model';
    const other = (organ.alternatives || []).some(s => supplied(s) !== supplied(organ.source)) &&
      (first === 'model' ? 'supplied contour' : 'model');
    return 'Copied from the ' + first +
      (first === 'model' && model.toLowerCase() !== organ.name.toLowerCase() ? "'s " + words(model) : '') +
      (other ? ', or from the ' + other + ' if the ' + first + ' has none' : '') + '.';
  }

  const newerList = (parent, items) =>
    details(parent, items.length === 1 ? '1 newer document on this topic' : items.length + ' newer documents on this topic');

  function catalogEntry(parent, p) {
    const entry = node('article', null, 'target-card');
    parent.append(entry);
    entry.append(node('h3', p.title));
    line(entry, [p.site, p.setting].filter(Boolean).join(' · '));
    line(entry, documentName(p.source));
    line(entry, p.encoder_notes);
    for (const source of [p.source, ...(p.additional_sources || [])]) {
      if (source.status === 'superseded') {
        const names = source.superseded_by.map(id => p.replacements?.[id] || id);
        line(entry, (source.title || source.id) + ' · Source superseded' +
          (names.length ? ' by ' + names.join(', ') : ''), true);
      }
      for (const correction of source.corrections || []) {
        line(entry, [source.title || source.id, correction.reviewed ? 'Correction reviewed' : 'Correction not reviewed',
          correction.citation || correction.pmid, correction.review_note].filter(Boolean).join(' · '), !correction.reviewed);
      }
    }
    const c = p.currency;
    if (!c.last_checked) line(entry, 'Topic never checked.', true);
    else {
      line(entry, 'Topic last checked for new guidelines on ' + c.last_checked + '.');
      if (c.stale && !c.attention?.includes('clock_before_last_check')) line(entry, 'This check is older than the review interval. Newer guidelines may exist.', true);
    }
    if (c.unscreened_candidates) line(entry, c.unscreened_candidates + ' newly found documents on this topic have not been read yet.', true);
    for (const code of c.attention || []) {
      if (!['never_checked','check_stale','unscreened_candidates'].includes(code))
        line(entry, attention[code] || words(code), true);
    }
    const newer = c.newer_current_sources;
    if (newer.length) {
      const list = newerList(entry, newer);
      newer.forEach(s => line(list, documentName(s)));
    } else line(entry, 'No newer document on this topic.');
    const status = p.evidence_verification.status;
    line(entry, verification[status], status !== 'verified');
    line(entry, p.evidence_verification.notice);
    if (['stale','foreign'].includes(status)) line(entry, p.evidence_verification.warning, true);
    entry.append(node('h4', 'Inputs'));
    const role = s => (s.alternative ? 'alternative for ' : '') + (s.required ? 'required input' : 'optional input');
    for (const s of p.model_sources) {
      const available = s.status === 'available';
      line(entry, humanize(s.roi) + ' (' + role(s) + ') · ' + (s.status === null ? 'Contours not checked. Model to run · ' + modelTitle(s.task) :
        !s.status ? 'Checking the contours of this job…' :
        available ? 'Available from ' + modelTitle(s.task) :
        [humanize(s.status) + '. ' + reason(s.reason) + ' Model to run · ' + modelTitle(s.task), modelNote(s.task)].filter(Boolean).join('. ')), s.status && !available);
    }
    for (const s of p.supplied_sources) {
      line(entry, 'Supplied ROI ' + s.roi + ' (' + role(s) + ')');
      line(entry, s.definition_note);
    }
    if (!p.model_sources.length && !p.supplied_sources.length) line(entry, 'No contour inputs listed.');
    return entry;
  }

  function select(parent, label, values, blank) {
    const control = field(parent, label, node('select'));
    for (const [value, text] of [['', blank], ...values]) {
      const option = node('option', text);
      option.value = value;
      control.append(option);
    }
    return control;
  }
  // An ordinary word such as “complete” can also be a stored value. It stays as the question has it.
  function questionText(fact) {
    return fact.question.replace(/\b\w+_\w+\b/g, token =>
      fact.values?.includes(token) ? readingLabel(fact, token) : token);
  }
  function question(parent, fact) {
    const box = group(parent, questionText(fact));
    line(box, {clinical:'Clinical finding', policy:'Department policy choice',
      source_conflict:conflictPrompt}[fact.kind]);
    line(box, fact.note);
    cite(box, fact.rule_refs);
    for (const [value, reading] of Object.entries(fact.readings || {})) {
      line(box, readingLabel(fact, value));
      cite(box, reading.rule_refs, true);
    }
    if (fact.type === 'enum_set') {
      const check = label => {
        const el = node('input');
        el.type = 'checkbox';
        return field(box, label, el);
      };
      const unknown = check('Unknown');
      unknown.checked = true;
      line(box, 'To answer "none of these", untick Unknown and leave every box empty.');
      const checks = fact.values.map(value => {
        const choice = check(readingLabel(fact, value));
        choice.onchange = () => { if (choice.checked) unknown.checked = false; };
        return choice;
      });
      unknown.onchange = () => { if (unknown.checked) checks.forEach(c => { c.checked = false; }); };
      const get = () => unknown.checked ? undefined : fact.values.filter((_, i) => checks[i].checked);
      get.set = value => {
        unknown.checked = false;
        checks.forEach((c, i) => { c.checked = value.includes(fact.values[i]); });
      };
      return get;
    }
    const boolean = fact.type === 'boolean';
    const choice = select(box, 'Answer', boolean ? [['yes','Yes'],['no','No']] : fact.values.map(v => [v,readingLabel(fact,v)]), 'Unknown');
    const get = () => !choice.value ? undefined : boolean ? choice.value === 'yes' : choice.value;
    get.set = value => { choice.value = boolean ? (value ? 'yes' : 'no') : value; };
    return get;
  }
  // Set answers compare without regard to order.
  const sameAnswer = (a, b) => JSON.stringify(Array.isArray(a) ? [...a].sort() : a) ===
    JSON.stringify(Array.isArray(b) ? [...b].sort() : b);
  function proposalValue(fact, value) {
    if (fact.type === 'boolean') return value ? 'Yes' : 'No';
    if (Array.isArray(value)) return value.length ? value.map(v => readingLabel(fact, v)).join(', ') : 'None of these';
    return readingLabel(fact, value);
  }
  // A proposal changes no answer until the clinician chooses “Use this answer”.
  function renderProposal(parent, proposal, facts, use) {
    parent.replaceChildren();
    line(parent, proposal.semantic_limit);
    const missing = [];
    let shown = 0;
    for (const fact of facts) {
      const row = proposal.facts?.[fact.key];
      if (!row) continue;
      if (row.status !== 'proposed') {
        if (row.status === 'not_found' || row.status === 'dropped') missing.push(questionText(fact));
        continue;
      }
      shown += 1;
      const card = node('article', null, 'target-card');
      card.append(node('h4', questionText(fact)));
      line(card, 'Proposed answer: ' + proposalValue(fact, row.value));
      for (const excerpt of row.excerpts) {
        if (!excerpt.places.length) card.append(node('blockquote', excerpt.text));
        // The sentences around it show whom the words are about and whether they are denied.
        for (const place of excerpt.places) {
          const context = [...place.context], start = place.start - place.context_start, end = place.end - place.context_start;
          const quote = node('blockquote');
          quote.append(node('span', context.slice(0, start).join('')), node('mark', context.slice(start, end).join('')),
            node('span', context.slice(end).join('')));
          card.append(quote);
        }
      }
      const apply = button('Use this answer', () => {
        use(fact.key, row.value);
        apply.disabled = true;
        apply.textContent = 'Answer set';
      });
      card.append(apply);
      parent.append(card);
    }
    if (!shown) line(parent, 'The model proposed no answer with a supporting excerpt.', true);
    if (missing.length) line(parent, 'Not found in the note or without a usable excerpt: ' + missing.join(' · '));
    line(parent, 'Choose “Use this answer” for each answer you accept, then review the plan.');
    return shown;
  }
  function parameter(parent, param) {
    const box = group(parent, param.label ? param.label[0].toUpperCase() + param.label.slice(1) : humanize(param.name));
    const prefix = qualifier(param.qualifier);
    let choice;
    if (param.range) {
      const {min, max} = param.range;
      choice = field(box, prefix + min + ' to ' + max + ' ' + param.unit, node('input'));
      Object.assign(choice, {type:'number', step:'any'});
      if (param.qualifier !== 'maximum') choice.min = min;
      if (param.qualifier !== 'minimum') choice.max = max;
    } else {
      choice = select(box, 'Distance', param.options.map(v => [v, prefix + v + ' ' + param.unit]), 'Not answered');
    }
    cite(box, param.rule_refs);
    return () => choice.value === '' ? undefined : Number(choice.value);
  }
  function answers(id, questions, parameters) {
    const read = pairs => Object.fromEntries(pairs.map(([key, get]) => [key, get()]).filter(([,v]) => v !== undefined));
    return {schema:'rtsegmentator.clinical-facts', schema_version:'1.0', protocol_id:id,
      facts:read(questions), parameter_selections:read(parameters)};
  }
  const answerText = (fact, value) => typeof value === 'boolean' ? value ? 'Yes' : 'No' : readingLabel(fact, value);
  // The same condition without the parts that the rest of its group already settles.
  // `settled` lists conditions known from the enclosing groups, each with whether it holds.
  function simplify(c, settled = []) {
    const text = v => JSON.stringify(v, ['all','any','not','equals','includes','known','always','fact','value']);
    const known = settled.find(([other]) => text(other) === text(c));
    if (known) return {always:known[1]};
    if (c.equals && settled.some(([other, holds]) => holds && other.equals?.fact === c.equals.fact)) return {always:false};
    if (c.not) {
      const inner = simplify(c.not, settled);
      if ('always' in inner) return {always:!inner.always};
      if (typeof inner.equals?.value === 'boolean') return {equals:{...inner.equals, value:!inner.equals.value}};
      return inner.not || {not:inner};
    }
    const op = c.all ? 'all' : c.any ? 'any' : '';
    if (!op) return c;
    // An item matters only while the others hold in “all”, or fail in “any”.
    const holds = op === 'all';
    const items = c[op].flatMap(v => v[op] || [v]);
    for (let i = 0; i < items.length;) {
      const others = items.filter((_, j) => j !== i).map(v => v.not ? [v.not, !holds] : [v, holds]);
      const item = simplify(items[i], [...settled, ...others]);
      if (item.always === !holds) return item;
      const kept = 'always' in item ? [] : item[op] || [item];
      items.splice(i, 1, ...kept);
      i += kept.length;
    }
    return items.length > 1 ? {[op]:items} : items[0] || {always:holds};
  }
  // A statement is a text. A group is {all, negated, items}.
  function outline(c, labels, facts, negated = false) {
    if (c.not) return outline(c.not, labels, facts, !negated);
    if ('always' in c) return c.always === negated ? 'Never' : 'Always';
    if (c.known) return (negated ? 'No answer for “' : 'Answer known for “') + labels[c.known] + '”';
    const statement = (fact, values, verb) => '“' + labels[fact] + '” ' + verb + values.map(v => answerText(facts[fact], v)).join(' or ');
    const answered = negated ? 'answered other than ' : 'answered ';
    if (c.includes) return statement(c.includes.fact, [c.includes.value], negated ? 'does not include ' : 'includes ');
    if (c.equals) return typeof c.equals.value === 'boolean' ? statement(c.equals.fact, [c.equals.value !== negated], 'answered ') :
      statement(c.equals.fact, [c.equals.value], answered);
    if (c.all) return {all:true, negated, items:c.all.map(v => outline(v, labels, facts))};
    // Several answers to one question name the question once.
    const parts = new Map();
    c.any.forEach((v, i) => {
      const key = v.equals ? v.equals.fact : i;
      parts.set(key, [...(parts.get(key) || []), v.equals ? v.equals.value : v]);
    });
    const merged = ([key, values], verb) => typeof key === 'string' ? statement(key, values, verb) : outline(values[0], labels, facts);
    const [first, ...rest] = parts;
    if (!rest.length && typeof first[0] === 'string') return {items:[merged(first, answered)]};
    return {negated, items:[...parts].map(part => merged(part, 'answered '))};
  }
  const inline = o => typeof o === 'string' ? o :
    (o.negated ? 'Not (' : '(') + o.items.map(inline).join(o.all ? ' and ' : ' or ') + ')';
  function showOutline(parent, o, before = '') {
    if (o.items?.length === 1) o = o.items[0];
    if (typeof o === 'string') return line(parent, before + o);
    const title = before + (o.negated ? o.all ? 'not all of these are true:' : 'none of these is true:' :
      o.all ? 'all of these are true:' : 'any of these is true:');
    line(parent, title[0].toUpperCase() + title.slice(1));
    const list = node('ul', null, 'target-condition');
    for (const item of o.items) {
      const row = node('li');
      showOutline(row, item);
      list.append(row);
    }
    parent.append(list);
  }
  function showCondition(parent, when, labels, facts) {
    const text = inline(outline(when, labels, facts)).replace(/^\((.*)\)$/, '$1');
    if (text.length <= 200) line(parent, 'Included when · ' + text);
    else showOutline(parent, outline(simplify(when), labels, facts), 'Included when ');
  }
  function companions(parent, group, plan, protocol) {
    if (!group) return;
    const incomplete = group.warnings.includes('target_part_missing');
    line(parent, 'Part of ' + group.name + (incomplete ? ' · incomplete' : ''), incomplete);
    for (const peer of group.companions) {
      const states = Object.entries(peer.outcomes || {}).map(([name, state]) => name + ' ' + words(state));
      const volume = plan?.volumes.find(v => v.name === peer.name);
      const description = volume ? stateText(volume, plan, protocol).replace(' Instructions below.', '') : humanize(peer.status);
      const absent = incomplete && !states.length && peer.status !== 'excluded' && !peer.outputs.length;
      line(parent, [peer.name, description, ...states, ...(absent && !description.startsWith('To be drawn manually') ?
        ['no output planned'] : [])].join(' · '));
    }
  }
  function manual(parent, items, name) {
    if (!items?.length) return;
    parent.append(node('h4', 'Manual work'));
    for (const item of items) {
      line(parent, [item.organ && name(item.organ), item.reason].filter(Boolean).join(' · '));
      cite(parent, item.rule_refs);
    }
  }
  const declaredAs = {outside_field_of_view:'outside the field of view', anatomically_absent:'anatomically absent'};
  // What a declaration changes for an included structure, and whether the build can still attempt it.
  function declared(item, plan) {
    const declarations = plan?.declarations || {}, organs = plan?.organs_at_risk || {};
    const used = Object.keys(item.inputs_used || {});
    const keys = used.length ? used : Object.keys(organs).filter(key => organs[key] === item);
    const missing = keys.filter(key => declarations[key]);
    if (item.status !== 'included' || !(item.outputs?.length || item.executed_steps?.length) || !missing.length) return null;
    const name = inputNames(plan), state = key => declaredAs[declarations[key].status] || words(declarations[key].status);
    return missing.length === keys.length ?
      {built:false, text:'Will not be ' + (item.outputs?.length ? 'built' : 'copied') + ': ' +
        missing.map(key => name(key) + ' was declared ' + state(key)).join(' and ') + '.'} :
      {built:true, text:'Will be built without ' +
        missing.map(key => name(key) + ' (declared ' + state(key) + ')').join(' and ') + ', or not at all.'};
  }
  function stateText(item, plan, protocol) {
    const state = item.state || item.status;
    const missing = declared(item, plan);
    if (missing) return missing.text;
    const instructions = (item.rules_not_executed || item.common_manual_rules || []).length ? ' Instructions below.' : '';
    if (state === 'value to choose') {
      const names = (item.unresolved_parameters || [])
        .map(key => parameterName(plan, protocol, key)).filter(Boolean);
      return 'A value is still to be chosen' + (names.length ? ': ' + names.join(', ') : '') + '.';
    }
    if (state === 'included') {
      if (!item.outputs?.length && !item.executed_steps?.length)
        return 'To be drawn manually.' + instructions;
      if ((item.rules_not_executed || []).length) return 'Will be built in part. Manual work remains.';
      if (item.definition_match === 'approximation')
        return 'Will be built from an approximate model structure. Check the note below.';
      const partial = item.effective_constructibility === 'partial' || item.constructibility === 'partial';
      return partial ? 'Will be built in part.' : 'Will be built by rule.';
    }
    return ({
      'to be drawn manually':'To be drawn manually.' + instructions,
      'not indicated by the answers given':'Not indicated by the answers given.',
      'excluded by rule':'Excluded by a rule of the guideline.',
      unresolved:'Not decided yet.',
      'no rule of the protocol applies':'No rule of the guideline applies to these answers.',
      no_applicable_rule:'No rule of the guideline applies to these answers.',
      blocked:'Construction is blocked.',
      excluded:item.role === 'organ_at_risk' ? 'Not indicated by the answers given.' : 'Excluded.'
    })[state] || humanize(state);
  }
  function showState(parent, item, plan, protocol) {
    const text = stateText(item, plan, protocol);
    line(parent, text, !['Will be built by rule.', 'Not indicated by the answers given.'].includes(text));
  }
  function advice(parent, items) {
    if (!items?.length) return;
    parent.append(node('h4', 'Advice from the guideline'));
    for (const item of items) {
      line(parent, item.text);
      cite(parent, item.rule_refs);
    }
  }
  function inputNames(plan) {
    const names = new Map();
    for (const volume of plan.volumes || []) names.set(volume.name, volume.name);
    for (const [key, item] of Object.entries({...plan.anatomy, ...plan.organs_at_risk})) {
      const roi = item.source?.roi;
      const display = item.name || item.display_name || (roi && humanize(roi)) || words(key);
      names.set(key, display);
      if (item.name) names.set(item.name, item.name);
      if (roi && roi !== key) names.set(roi, item.name || item.display_name || humanize(roi));
    }
    return (key, fallback) => names.get(key) || fallback || words(key);
  }
  function executedText(text, name, item) {
    const copy = /^Copy (\S+) to (\S+)\.$/.exec(text);
    if (copy && item && copy[2] === item.name)
      return copyText(copy[1], item);
    return text.replace(/\b\w+\b/g, token => name(token))
      .replace(/([\d.]+ mm)( toward [a-z]+)? \((minimum|maximum|approximate|optional)\)/g,
        (_, distance, direction, kind) => qualifier(kind) + distance + (direction || ''));
  }
  function stepText(step, output, sequence, name) {
    const operands = step.inputs.map(key => {
      const index = sequence.findIndex(s => s.id === key);
      return index < 0 ? name(key) : 'result of step ' + (index + 1);
    });
    const parts = ['Step ' + (sequence.indexOf(step) + 1), humanize(step.op) + ' ' + operands.join(', ') + ' for ' + output];
    if (step.border) parts.push(step.border + ' border');
    if (step.landmark) parts.push(words(step.landmark));
    if (step.direction) parts.push('keep ' + step.direction);
    if (step.mode || step.side) parts.push(words(step.mode || step.side));
    for (const [key, value] of Object.entries(step)) {
      if (key.endsWith('_mm')) parts.push(words(key.slice(0,-3)) + ' ' + value + ' mm');
    }
    return parts.join(' · ');
  }
  function decision(parent, item, plan, steps, labels, facts, name, protocol) {
    const card = node('article', null, 'target-card');
    parent.append(card);
    card.append(node('h4', item.name + ' · ' + (item.dicom_type || 'ORGAN')));
    showState(card, item, plan, protocol);
    cite(card, item.restriction_refs, true);
    if (item.status === 'excluded') {
      cite(card, item.rule_refs);
      return;
    }
    if (plan.enumeration?.limit_reached.includes(item.name))
      line(card, 'Too many open questions to check every combination. Answer more questions to decide this structure.', true);
    for (const key of item.unknown_facts || []) line(card, 'Waits for · ' + (labels[key] || plan.unknown_facts[key]?.question), true);
    if (plan.exclusivity_unproven?.includes(item.name)) line(card, 'More than one variant may apply. Check which one fits.', true);
    if (item.reason) line(card, reason(item.reason), true);
    const when = item.condition || item.include_when;
    if (when && !when.always && item.status !== 'included') showCondition(card, when, labels, facts);
    for (const [key, title] of [['blocked_by','Waits for'],['unresolved_parameters','Choose a value for'],['dropped_operands','Inputs left out']]) {
      const values = (item[key] || []).map(value => key === 'unresolved_parameters' ?
        parameterName(plan, protocol, value) : name(value, 'Intermediate result')).filter(Boolean);
      if (values.length) line(card, title + ' · ' + values.join(', '), true);
    }
    const outputs = declared(item, plan)?.built === false ? [] :
      item.outputs || (item.executed_steps?.length || steps[item.name] ? [item] : []);
    line(card, item.definition);
    line(card, item.definition_note);
    for (const [key, input] of Object.entries(item.inputs_used || {})) {
      const approximate = input.definition_match === 'approximation';
      if (input.definition_note || approximate)
        line(card, [name(key), approximate && 'approximation', input.definition_note].filter(Boolean).join(' · '), approximate);
    }
    companions(card, item.part_of_target, plan, protocol);
    cite(card, item.rule_refs);
    for (const output of outputs) {
      if (output.alternative_of) {
        line(card, 'Alternative · ' + output.name);
        for (const [key, value] of Object.entries(output.parameters || {})) {
          line(card, [parameterName(plan, protocol, key), value + ' ' + (plan.parameters?.[key]?.unit || '')].filter(Boolean).join(' · '));
        }
      }
      const sequence = steps[output.name] || [];
      if (output.executed_steps?.length) {
        output.executed_steps.forEach((text, i) => {
          line(card, executedText(text, name, output === item ? item : null));
          cite(card, sequence[i]?.rule_refs);
        });
      } else {
        for (const step of sequence) {
          line(card, stepText(step, output.name, sequence, name));
          cite(card, step.rule_refs);
        }
      }
    }
    const pending = item.status === 'unresolved';
    if (pending && (item.common_manual_rules?.length || item.advice?.length))
      card.append(node('h4', 'Holds under every answer'));
    manual(card, pending ? item.common_manual_rules : item.rules_not_executed, name);
    advice(card, item.advice);
    const operation = id => {
      const step = outputs.flatMap(o => steps[o.name] || []).find(s => s.id === id);
      return step ? humanize(step.op) + ' · ' + item.name : item.name;
    };
    for (const d of item.qualified_distances || []) {
      const printedValue = Array.isArray(d.value) ? d.value.join(plan.parameters?.[d.parameter]?.range ? ' to ' : ' or ') : d.value;
      const printed = printedValue + ' ' + d.unit;
      const selected = plan.parameter_selections?.[d.parameter];
      const shown = qualifier(d.qualifier) + (selected != null ? selected + ' ' + d.unit : printed) +
        (d.toward ? ' toward ' + d.toward : '');
      const note = d.notice ? noticeText(d, plan, protocol) : '';
      line(card, 'Check ' + operation(d.step) + ' · ' +
        [distanceName(plan, protocol, d), shown].filter(Boolean).join(' ') +
        (selected != null ? ' (chosen; the guideline gives ' + printed + (note ? '; ' + note : '') + ')'
          : note ? ' · ' + note : ''), true);
    }
    for (const d of item.zero_distances || []) {
      line(card, 'Check ' + operation(d.step) + ' · ' + fieldLabel(d.field) + (d.zero === 'not_stated' ? ' · 0 mm, because the cited passage gives no distance' : ' · 0 mm, as the guideline states'), true);
      cite(card, d.rule_refs);
    }
    // One check can cover several directions of the same margin.
    const checks = new Map();
    for (const d of plan.manual_evidence.filter(x => x.volume === item.name)) {
      const key = JSON.stringify([d.step, d.note, d.what_to_check]);
      if (!checks.has(key)) checks.set(key, {...d, names:new Set()});
      checks.get(key).names.add(distanceName(plan, protocol, d));
    }
    for (const d of checks.values()) {
      line(card, ['Check against the source', operation(d.step), [...d.names].filter(Boolean).join(', '), d.note].filter(Boolean).join(' · '), true);
      for (const sentence of d.what_to_check || []) line(card, sentence, true);
    }
    for (const d of plan.clip_borders.filter(x => x.volume === item.name)) {
      const offset = d.offset && [
        d.offset.parameter ? parameterName(plan, protocol, d.offset.parameter)
          : qualifier(d.offset.qualifier) + d.offset.value + ' ' + d.offset.unit,
        d.offset.toward && 'toward ' + d.offset.toward].filter(Boolean).join(' ');
      line(card, ['Check this border against the source', operation(d.step), d.border + ' border', words(d.landmark),
        offset].filter(Boolean).join(' · '), true);
      cite(card, d.offset?.rule_refs);
    }
  }
  function renderPlan(parent, {plan, steps={}}, protocol, catalog=[], openProtocol) {
    const facts = Object.fromEntries(protocol.facts.map(f => [f.key, f]));
    const labels = Object.fromEntries(protocol.facts.map(f => [f.key, questionText(f)]));
    const questionNames = new Map(protocol.facts.map(f => [f.question, labels[f.key]]));
    const prompt = text => questionNames.get(text) || text;
    parent.replaceChildren(node('h3', 'Plan · ' + plan.title));
    if (plan.encoder_notes) {
      parent.append(node('h3', 'Notes from the encoding'));
      line(parent, plan.encoder_notes);
    }
    for (const warning of plan.warnings) {
      if (warning.code === 'enumeration_limit') continue;
      const status = plan.evidence_verification?.status;
      const message = warning.code?.startsWith('evidence_verification_') ? verification[status] :
        warning.code === 'topic_check_stale' ? 'This check is older than the review interval. Newer guidelines may exist.' :
        warning.code === 'topic_never_checked' ? 'Topic never checked.' : warning.message;
      line(parent, message, true);
      const newer = warning.detail?.newer_sources || [];
      const list = newer.length && newerList(parent, newer);
      for (const doc of newer) {
        const match = protocol.currency.newer_current_sources.find(s => s.id === doc.id);
        line(list, doc.title || match?.title || doc.id);
      }
      for (const id of warning.detail?.superseded_by || [])
        line(parent, 'Superseded by · ' + (protocol?.replacements?.[id] || id));
      for (const id of warning.detail?.current_replacements || [])
        line(parent, 'Current replacement · ' + (protocol?.replacements?.[id] || id));
      for (const correction of warning.detail?.corrections || [])
        line(parent, ['Correction', correction.reviewed ? 'reviewed' : 'not reviewed',
          correction.citation || correction.pmid, correction.review_note].filter(Boolean).join(' · '));
      if (warning.code?.startsWith('evidence_verification_') && plan.evidence_verification?.warning)
        line(parent, plan.evidence_verification.warning);
    }
    line(parent, plan.evidence_verification?.notice);
    for (const conflict of Object.values(plan.source_conflicts)) {
      line(parent, conflictPrompt + ' ' + prompt(conflict.question), true);
      line(parent, conflict.note);
      line(parent, conflict.value === 'unknown' ? 'No reading chosen yet.' : 'Reading · ' + readingLabel(conflict, conflict.value));
      cite(parent, conflict.rule_refs);
      for (const [value, reading] of Object.entries(conflict.readings)) {
        const box = details(parent, readingLabel(conflict, value));
        cite(box, reading.rule_refs, true);
      }
    }
    if (plan.answered_questions?.length) parent.append(node('h3', 'Your answers'));
    for (const answer of plan.answered_questions || []) line(parent, prompt(answer.question) + ' · ' + answer.label);
    const organs = Object.values(plan.organs_at_risk);
    const name = inputNames(plan);
    if (Object.keys(plan.unknown_facts).length) parent.append(node('h3', 'Unanswered questions'));
    for (const [key, fact] of Object.entries(plan.unknown_facts)) {
      const blocked = [...plan.volumes, ...organs].filter(v => v.unknown_facts?.includes(key)).map(v => v.name);
      line(parent, prompt(fact.question));
      line(parent, fact.note);
      line(parent, blocked.length ? 'Needed for · ' + blocked.join(', ') : 'No structure waits for this answer.');
    }
    const unused = Object.values(plan.unanswered_not_needed || {});
    if (unused.length) parent.append(node('h3', 'These questions cannot change the plan'));
    for (const fact of unused) {
      line(parent, prompt(fact.question));
      line(parent, fact.note);
    }
    if (plan.visual_references?.length) {
      parent.append(node('h3','Figures and landmarks to consult'));
      line(parent, 'Find these on the images yourself. The program has no contour of them or only an approximate one.');
    }
    for (const key of plan.visual_references || []) {
      const data = plan.anatomy?.[key] || {};
      line(parent, (name(key) + ': ' + (data.definition_note || '')).replace(/: $/, ''));
      cite(parent, data.rule_refs);
    }
    for (const ref of plan.organ_protocols || []) {
      const linked = catalog.find(p => p.id === ref.id);
      if (linked) parent.append(button('Organs at risk for this region: ' + linked.title, () => openProtocol(linked.id)));
    }
    line(parent, plan.clinical_decision);
    const all = [...plan.volumes, ...organs];
    if (all.length) {
      const list = node('ul', null, 'target-states');
      for (const item of all) {
        const row = node('li');
        row.append(node('strong', item.name));
        showState(row, item, plan, protocol);
        cite(row, item.restriction_refs, true);
        list.append(row);
      }
      parent.append(list);
    }
    for (const [title, items] of [['Target structures', plan.volumes], ['Organs at risk', organs]]) {
      if (items.length) parent.append(node('h3', title));
      items.forEach(item => decision(parent, item, plan, steps, labels, facts, name, protocol));
    }
  }
  const nothingBuilt = 'Nothing was built. See the manual work in the plan.';
  function buildSummary(record) {
    if (record.state !== 'complete') return humanize(record.state);
    const c = record.counts;
    if (!c) return 'Build finished';
    const counts = [c.complete + ' built in full', c.partial + ' partial',
      c.not_constructed + ' not built', c.manual_only + ' manual only'].join(' · ');
    return c.complete || c.partial ? counts : nothingBuilt + ' ' + counts;
  }
  function buildWarnings(record) {
    const plan = record.plan;
    const legacyInvalid = plan?.warnings?.some(w => w.code === 'evidence_verification_invalid');
    const status = record.verification_status || (legacyInvalid ? 'invalid' : plan?.evidence_verification?.status);
    const superseded = record.superseded || [plan?.source, ...(plan?.additional_sources || [])]
      .some(s => s?.status === 'superseded');
    return [status && status !== 'verified' && 'Protocol not verified (' + status + ')',
      superseded && 'Source superseded'].filter(Boolean);
  }
  function renderBuild(parent, record) {
    parent.replaceChildren(node('h3', record.title));
    for (const warning of buildWarnings(record)) line(parent, warning, true);
    if (record.created) line(parent, new Date(record.created * 1000).toLocaleString());
    line(parent, buildSummary(record));
    if (record.queue_position) line(parent, 'Queue position · ' + record.queue_position);
    if (record.state === 'failed') line(parent, [reason(record.reason), record.task && modelTitle(record.task)].filter(Boolean).join(' · '), true);
    if (record.state !== 'complete') return false;
    const name = inputNames(record.plan || {volumes:[]});
    const built = record.structures.some(s => s.outcome !== 'not_constructed');
    if (!built && !record.counts) line(parent, nothingBuilt, true);
    for (const item of [...(record.plan?.volumes || []), ...Object.values(record.plan?.organs_at_risk || {})]) {
      const manualOnly = item.state === 'to be drawn manually' ||
        (item.status === 'included' && (item.outputs?.length === 0 || item.definition_match === 'unavailable'));
      if (!manualOnly) continue;
      const card = node('article', null, 'target-card');
      parent.append(card);
      card.append(node('h4', item.name + ' · ' + (item.dicom_type || 'ORGAN')));
      line(card, stateText(item, record.plan), true);
      manual(card, item.rules_not_executed, name);
      advice(card, item.advice);
      cite(card, item.rule_refs);
    }
    for (const source of record.supplied_rtstruct?.sources || []) {
      line(parent, 'Supplied ROI ' + source.roi + (source.found ? ' found' : ' missing'), !source.found);
    }
    for (const s of record.structures) {
      const card = node('article', null, 'target-card');
      parent.append(card);
      card.append(node('h4', s.name + ' · ' + s.dicom_type));
      const absent = s.outcome === 'not_constructed';
      line(card, (absent ? 'Not built' : humanize(s.outcome)) + (s.partial ? ' · partial' : ''), absent || s.partial);
      if (s.reason) line(card, reason(s.reason), true);
      if (!absent && s.volume_cm3 != null) line(card, (Math.round(Number(s.volume_cm3) * 10) / 10) + ' cm³');
      for (const cause of s.partial_causes) line(card, reason(cause), true);
      companions(card, s.part_of_target, record.plan);
      for (const [key, input] of Object.entries(s.inputs)) {
        const source = {model_rtstruct:'Model RTSTRUCT', supplied_rtstruct:'Supplied RTSTRUCT', nifti_mask:'NIfTI mask'}[input.source_kind];
        line(card, [name(key), source, input.source?.task && modelTitle(input.source.task), input.source?.roi && (input.source_kind === 'model_rtstruct' ? humanize(input.source.roi) : input.source.roi),
          input.status !== 'segmented' && words(input.status)].filter(Boolean).join(' · '));
      }
      for (const [key, status] of Object.entries(s.omissions)) line(card, 'Omitted ' + name(key) + ' · ' + words(status), true);
      if (s.truncated_inputs.length) line(card, 'Cut at the image boundary · ' + s.truncated_inputs.map(key => name(key)).join(', '), true);
      if (s.missing_required.length) line(card, 'Missing required inputs · ' + s.missing_required.map(key => name(key)).join(', '), true);
      manual(card, s.rules_not_executed, name);
    }
    return built;
  }

  // A revision also identifies a pending preview. A late response cannot re-enable a build.
  function planGate() {
    let revision = 0, accepted = null;
    return {
      invalidate() { accepted = null; return ++revision; },
      current(token) { return token === revision; },
      accept(token) { if (token === revision) accepted = token; },
      ready() { return accepted === revision; },
      token() { return accepted === revision ? accepted : null; }
    };
  }
  function mount(host, jobId, reloadViewer, titleOf, noteOf) {
    if (titleOf) modelTitle = titleOf;
    if (noteOf) modelNote = noteOf;
    const base = '/api/v1/jobs/' + encodeURIComponent(jobId) + '/targets';
    const controller = new AbortController();
    const {signal} = controller;
    const api = (path, options) => request(base + path, {...options, signal});
    const form = node('form'), catalog = node('div'), controls = node('div'), preview = node('section');
    const history = node('section'), result = node('section'), notice = node('p'), buildStatus = node('p');
    form.autocomplete = 'off';
    form.onsubmit = e => e.preventDefault();
    for (const el of [notice, buildStatus]) {
      el.setAttribute('role','status');
      el.setAttribute('aria-live','polite');
    }
    const gate = planGate();
    let read, protocol, file, poll, selected, picker, items, historyRequest = 0, building = false, llm = null, accepted = {}, offerNote = () => {};
    const planButton = button('Review plan', review);
    const buildButton = button('Start build', build, 'primary');
    planButton.disabled = buildButton.disabled = true;
    form.append(catalog, controls, planButton);
    history.className = 'target-history';
    result.className = 'target-detail';
    host.replaceChildren(form, notice, preview, buildButton, buildStatus, result, history);
    function invalidate() {
      buildButton.disabled = true;
      if (preview.childElementCount || notice.textContent) {
        preview.replaceChildren();
        notice.textContent = 'The answers changed. Review the plan again.';
      }
      return gate.invalidate();
    }
    form.oninput = form.onchange = invalidate;

    async function load() {
      catalog.textContent = 'Loading guidelines…';
      controls.replaceChildren();
      protocol = read = null;
      planButton.disabled = true;
      request('/api/v1/llm/status', {signal}).then(value => { llm = value; offerNote(); }, () => { llm = null; });
      // Checking the contours of a job can take many seconds. The guidelines appear before that.
      const checked = api('/protocols');
      const listed = request('/api/v1/guidelines/protocols', {signal}).catch(() => checked);
      try {
        items = await Promise.race([checked, listed]);
        catalog.replaceChildren();
        if (!items.length) return line(catalog, 'No guidelines available.');
        picker = select(catalog, 'Guideline', items.map(p => [p.id, p.title]), 'Choose a guideline');
        const cards = node('div'), contours = node('div');
        const showCards = () => {
          cards.replaceChildren();
          for (const p of protocol ? [protocol] : items) catalogEntry(cards, p);
        };
        // The guideline and its answers stay when the contours cannot be checked.
        const check = async pending => {
          contours.replaceChildren();
          try {
            const complete = await pending;
            for (const p of items) p.model_sources = complete.find(other => other.id === p.id)?.model_sources || p.model_sources;
          } catch (error) {
            if (signal.aborted) return;
            for (const p of items) for (const s of p.model_sources) s.status ??= null;
            contours.append(node('p', error.message, 'target-warning'), button('Check the contours again', () => {
              for (const p of items) for (const s of p.model_sources) s.status ??= undefined;
              check(api('/protocols'));
              showCards();
            }));
          }
          showCards();
        };
        catalog.append(contours, cards);
        showCards();
        picker.onchange = () => {
          protocol = items.find(p => p.id === picker.value);
          showCards();
          controls.replaceChildren();
          file = read = null;
          planButton.disabled = !protocol;
          if (!protocol) return;
          if (protocol.supplied_sources.length) {
            file = field(controls, 'Supply contours in one DICOM RTSTRUCT', node('input'));
            file.type = 'file';
            controls.append(button('Clear file', () => { file.value = ''; invalidate(); }));
          }
          accepted = {};
          const current = protocol, note = node('div');
          controls.append(note);
          controls.append(node('h3', 'Questions'));
          const questions = protocol.facts.map(f => [f.key, question(controls, f)]);
          const parameters = protocol.parameters.map(p => [p.name, parameter(controls, p)]);
          read = () => {
            const record = answers(protocol.id, questions, parameters);
            const basis = Object.fromEntries(Object.entries(accepted)
              .filter(([key, item]) => sameAnswer(record.facts[key], item.value))
              .map(([key, item]) => [key, 'note-proposal:' + item.digest.slice(0, 16)]));
            if (Object.keys(basis).length) record.basis = basis;
            return record;
          };
          offerNote = () => {
            if (llm?.configured && current.facts.length && !note.childElementCount)
              proposals(details(note, 'Propose answers from a clinical note'), current, questions);
          };
          offerNote();
        };
        await check(checked);
      } catch (error) {
        catalog.replaceChildren(node('p', error.message, 'target-warning'), button('Retry guidelines', load));
      }
    }
    const post = body => ({method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
    function proposals(box, current, questions) {
      const who = llm.own_settings ? 'You' : 'The administrator';
      line(box, 'Model: ' + (llm.model || 'configured by the administrator') + '.');
      line(box, llm.patient_data_approved ? who + ' approved this model for patient data.' :
        who + (llm.own_settings ? ' have' : ' has') + ' not approved this model for patient data. Paste only an invented note.', !llm.patient_data_approved);
      const text = field(box, 'Clinical note', node('textarea'));
      text.rows = 6;
      let invented = null;
      if (!llm.patient_data_approved) {
        invented = node('input');
        invented.type = 'checkbox';
        field(box, 'The note is invented and contains no patient data', invented);
      }
      // The note is not an answer: typing it leaves the reviewed plan valid.
      for (const control of [text, invented].filter(Boolean)) control.oninput = control.onchange = e => e.stopPropagation();
      const status = node('p'), results = node('div');
      status.setAttribute('role', 'status');
      const ask = button('Propose answers', async () => {
        if (!text.value.trim()) { status.textContent = 'Paste the clinical note first.'; return; }
        if (invented && !invented.checked) { status.textContent = 'Confirm that the note is invented.'; return; }
        ask.disabled = true;
        status.textContent = 'Reading the note…';
        results.replaceChildren();
        try {
          const proposal = await request('/api/v1/guidelines/protocols/' + encodeURIComponent(current.id) + '/propose-facts',
            {...post({text:text.value, synthetic:!!invented?.checked}), signal});
          if (protocol !== current) return;
          status.textContent = 'Answer from ' + proposal.model + '.';
          renderProposal(results, proposal, current.facts, (key, value) => {
            questions.find(([name]) => name === key)?.[1].set(value);
            accepted[key] = {value, digest:proposal.proposal_sha256};
            invalidate();
          });
        } catch (error) {
          if (error.name !== 'AbortError') status.textContent = error.message;
        } finally {
          ask.disabled = false;
        }
      });
      box.append(ask, status, results);
    }
    let previewDigest;
    async function review() {
      if (!read || !form.reportValidity()) return;
      const token = invalidate();
      notice.textContent = 'Preparing plan…';
      try {
        const response = await api('/plan?steps=true', post(read()));
        if (!gate.current(token)) return;
        renderPlan(preview, response, protocol, items, id => {
          invalidate();
          picker.value = id;
          picker.onchange();
          picker.focus();
        });
        previewDigest = response.plan.plan_sha256;
        gate.accept(token);
        buildButton.disabled = building;
        notice.textContent = 'Plan ready.' + (file ? ' The uploaded file is checked when the build starts.' : '');
        preview.tabIndex = -1;
        preview.focus();
      } catch (error) {
        if (gate.current(token)) notice.textContent = error.message;
      }
    }
    async function build() {
      if (!gate.ready() || building || !form.reportValidity()) return;
      const token = gate.token();
      building = buildButton.disabled = true;
      buildStatus.textContent = 'Submitting build…';
      try {
        const payload = post({...read(), expected_plan_sha256:previewDigest});
        if (file?.files.length) {
          const body = new FormData();
          body.append('facts', payload.body);
          body.append('rtstruct', file.files[0], 'input.dcm');
          delete payload.headers;
          payload.body = body;
        }
        const created = await api('', payload);
        show(created.id);
        list();
      } catch (error) {
        const detail = error.detail;
        if (error.status === 409 && gate.token() === token) {
          // The portal plan no longer matches this preview. Drop it until a new preview succeeds.
          gate.invalidate();
          preview.replaceChildren();
          notice.textContent = '';
          previewDigest = null;
        }
        buildStatus.textContent = detail?.reason ?
          [reason(detail.reason), detail.roi || detail.task && modelTitle(detail.task)].filter(Boolean).join(' · ') : reason(error.message);
      } finally {
        building = false;
        buildButton.disabled = !gate.ready();
      }
    }
    async function list() {
      const token = ++historyRequest;
      try {
        const records = await api('');
        if (token !== historyRequest) return;
        history.replaceChildren(node('h3','Build history'), button('Refresh builds', list));
        if (!records.length) line(history, 'No builds yet.');
        for (const r of records) {
          history.append(button([r.title, buildSummary(r), ...buildWarnings(r), new Date(r.created*1000).toLocaleString()].filter(Boolean).join(' · '), () => show(r.id)));
        }
      } catch (error) {
        if (token === historyRequest) history.replaceChildren(node('p',error.message), button('Retry builds', list));
      }
    }
    async function show(id) {
      clearTimeout(poll);
      const token = selected = {};
      const path = '/' + encodeURIComponent(id);
      try {
        const record = await api(path);
        if (selected !== token || signal.aborted) return;
        const built = renderBuild(result, record);
        buildStatus.textContent = record.state === 'complete' ? '' : 'Build ' + record.state + (record.queue_position ? ' · Queue position ' + record.queue_position : '');
        if (['queued','running'].includes(record.state)) {
          poll = setTimeout(() => show(id), 1500);
          return;
        }
        list();
        const actions = node('div', null, 'button-row');
        if (built) actions.append(button('Show in viewer', () => reloadViewer(id)));
        if (record.state === 'complete') {
          const link = node('a', 'Download ZIP', 'button');
          link.href = base + path + '/download';
          link.download = 'targets.zip';
          actions.append(link);
        }
        actions.append(button('Delete build', async () => {
          if (!confirm('Delete this build, its supplied file and its results?')) return;
          try {
            await api(path, {method:'DELETE'});
            if (signal.aborted) return;
            if (selected === token) {
              result.replaceChildren();
              buildStatus.textContent = 'Build deleted.';
            }
            list();
            reloadViewer();
          } catch (error) { buildStatus.textContent = error.message; }
        }, 'danger'));
        result.append(actions);
      } catch (error) {
        if (selected === token) {
          buildStatus.textContent = error.message;
          result.replaceChildren(button('Retry build status', () => show(id)));
        }
      }
    }
    load();
    list();
    return () => { clearTimeout(poll); controller.abort(); host.replaceChildren(); };
  }
  return {mount, answers, question, parameter, planGate, catalogEntry, renderPlan, renderBuild, buildSummary, renderProposal, simplify};
})();

if (typeof document !== 'undefined') {
  const $ = id => document.getElementById(id);
  const state = {step:0,upload:null,series:null,seriesKeys:[],roles:{},modelsEdited:false,catalog:[],metadata:{overrides:{}},nodalRegion:'head_neck',nodalContext:false,presetNotice:'',selected:new Set(),config:null,health:null,catalogReady:false,starting:false};
  let seriesViewer=null, jobViewer=null, detailId=null, detailToken=0, detailLoaded=false, detailInfo=null, detailReport=null, detailLoading=false;
  const stepPanels=[$('uploadStep'),$('seriesStep'),$('modelsStep'),$('reviewStep')];
  const stepTitles=[$('uploadTitle'),$('seriesTitle'),$('modelsTitle'),$('reviewTitle')];
  const selectionTray = document.querySelector('.selection-tray');
  function reserveSelectionSpace() {
    const height = selectionTray.getBoundingClientRect().height;
    document.documentElement.style.setProperty('--selection-tray-space', height ? `${Math.ceil(height) + 28}px` : '0px');
  }
  new ResizeObserver(reserveSelectionSpace).observe(selectionTray);
  window.addEventListener('resize', reserveSelectionSpace);

  const uploads={
    seg:{files:[],session:null,busy:false,selection:$('selection'),drop:$('dropZone'),filesInput:$('files'),folderInput:$('folder'),buttons:[$('chooseFiles'),$('chooseFolder')],progress:$('uploadProgress'),bar:$('uploadBar'),text:$('uploadText'),error:$('uploadError')},
    crop:{files:[],session:null,busy:false,selection:$('cropSelection'),drop:$('cropDropZone'),filesInput:$('cropFiles'),folderInput:$('cropFolder'),buttons:[$('chooseCropFiles'),$('chooseCropFolder')],progress:$('cropProgress'),bar:$('cropBar'),text:$('cropText'),error:$('cropError')}
  };
  let prompt={positive_points:[],negative_points:[],box:null,text:''}, boxCorner=null, previewToken=0;
  let promptSeries=null, promptSeriesKey=null, promptTransform=null;
  const reportTask=()=>state.config?.report_task || 'nv_reason_ct_report';
  const chosen=()=>[...state.selected].map(name=>state.catalog.find(t=>t.name===name)||{name,enabled:false,modalities:[],status:'Model no longer available in catalogue'});
  const prompted=()=>chosen().filter(t=>t.prompt);
  const meta=t=>presentation(t,state.metadata);
  const modelTitle=name=>meta(state.catalog.find(t=>t.name===name)||{name}).title;
  const isRemote=t=>executesRemotely(t,state.config,state.health);
  const selectedSeries=()=>state.upload?.series.filter(s=>state.seriesKeys.includes(s.key))||[];
  const reason=t=>batchBlockedReason(t,selectedSeries(),state.upload?.series||[],reportTask());
  const plan=()=>seriesPlan(selectedSeries(),state.selected,state.catalog,state.upload?.series||[],reportTask(),state.roles);
  const cropAvailable=()=>selectedSeries().some(s=>cropSupported(s,state.selected,state.catalog,state.config,state.health));
  function applyDefaults(){state.selected=defaultSelection(state.catalog,selectedSeries(),state.selected,state.modelsEdited);}
  function updateText(el,text){if(el.textContent!==text)el.textContent=text;}
  function updateLinks(el,html){
    const next=document.createElement('template');next.innerHTML=html;
    if(next.innerHTML===el.innerHTML)return;
    const focused=el.contains(document.activeElement)&&document.activeElement.getAttribute('href');
    el.replaceChildren(next.content);
    if(focused)[...el.querySelectorAll('a')].find(a=>a.getAttribute('href')===focused)?.focus({preventScroll:true});
  }
  function showError(el,message){updateText(el,message);el.hidden=!message;}
  function setArea(area, focus=false){
    const match = /^jobs\/([A-Za-z0-9-]+)$/.exec(area);
    const id = match?.[1] || null;
    if(match) area='detail';
    if(!['new','jobs','tools','detail','admin','compute'].includes(area)) area='new';
    if(detailId !== id){
      hideTargets();
      detailId=id; ++detailToken; detailLoaded=false; detailLoading=false; detailInfo=null; detailReport=null;
      jobViewer?.destroy();jobViewer=null;$('jobResults').hidden=true;showError($('jobDetailError'),'');
      $('batchSiblings').replaceChildren();$('batchSiblings').hidden=true;
      $('deleteJob').disabled=true;$('jobDetailTitle').textContent='Job details';$('jobDetailMeta').textContent=id||'';
      $('jobDetailModels').replaceChildren();$('jobDetailLog').textContent='';$('jobDetailStall').hidden=true;$('jobDetailLiveLog').hidden=true;$('jobDetailStatus').textContent='Loading…';$('jobDetailProgress').textContent='';$('jobDetailReportStatus').textContent='';$('jobDetailErrors').hidden=true;$('retryDetail').hidden=true;showError($('retryDetailError'),'');$('cancelJob').hidden=true;$('jobDetailCompute').hidden=true;$('jobDetailBar').removeAttribute('value');
      selectResultTab('report');
    }
    $('newPage').hidden=area!=='new';$('jobsPage').hidden=area!=='jobs';$('toolsPage').hidden=area!=='tools';$('adminPage').hidden=area!=='admin';$('computePage').hidden=area!=='compute';$('jobDetailPage').hidden=area!=='detail';
    $('moreTools').open=false;
    document.querySelectorAll('[data-area]').forEach(a=>{if(a.dataset.area===(area==='detail'?'jobs':area))a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');});
    if(area==='detail')refreshDetail();
    if(area==='admin')AdminSettings.mount($('adminContent'));
    Compute.show(area==='compute');
    if(focus) (area==='new'?$ ('newTitle'):area==='jobs'?$('jobsTitle'):area==='detail'?$('jobDetailTitle'):area==='admin'?$('adminTitle'):area==='compute'?$('computeTitle'):$('toolsTitle')).focus();
  }
  window.addEventListener('hashchange',()=>setArea(location.hash.slice(1),true));
  function steps(){
    $('uploadSummary').textContent=state.upload?`${state.upload.series.length} series · ${counted(state.upload.series.reduce((n,s)=>n+s.slices,0),'image')}`:'Files, folder or ZIP';
    $('seriesSummary').textContent=state.seriesKeys.length?counted(state.seriesKeys.length,'series','series'):'Choose image series';
    $('reviewSummary').textContent=state.seriesKeys.length?counted(state.seriesKeys.length,'job')+' · '+counted(state.selected.size,'model'):'Confirm the plan';
    $('modelsSummary').textContent=state.selected.size?`${counted(state.selected.size,'model')} selected`:'Choose the outputs';
    document.querySelectorAll('[data-step]').forEach(b=>{const n=Number(b.dataset.step);b.disabled=state.starting || (n===1&&!state.upload)||(n===2&&!state.seriesKeys.length)||(n===3&&(!state.seriesKeys.length||!state.selected.size));b.classList.toggle('done',n<state.step);if(n===state.step)b.setAttribute('aria-current','step');else b.removeAttribute('aria-current');});
  }
  function goStep(n,focus=true){
    if((n>0&&!state.upload)||(n>1&&!state.seriesKeys.length)||(n>2&&!state.selected.size)||state.starting)return;
    state.step=n;stepPanels.forEach((p,i)=>p.hidden=i!==n);steps();
    if(n===1&&state.series)loadSeriesViewer();if(n===2)renderCatalog();if(n===3)renderReview();
    if(focus){stepTitles[n].focus({preventScroll:true});window.scrollTo({top:0,behavior:'instant'});}
  }
  document.querySelectorAll('[data-step]').forEach(b=>b.addEventListener('click',()=>goStep(Number(b.dataset.step))));
  document.querySelectorAll('[data-back]').forEach(b=>b.addEventListener('click',()=>goStep(Number(b.dataset.back))));
  $('toSeries').onclick=()=>goStep(1);
  $('toModels').onclick=()=>{if(!state.seriesKeys.length){showError($('seriesError'),'Select at least one image series.');return;}goStep(2);};
  $('toReview').onclick=()=>{if(!state.selected.size){showError($('modelError'),'Choose segmentation, an AI draft report, or both.');return;}goStep(3);};
  function uploadStatus(c,text){c.progress.hidden=false;c.text.textContent=Compute.say(text);}
  function uploadBusy(c,busy){c.busy=busy;c.buttons.forEach(b=>b.disabled=busy);c.filesInput.disabled=busy;c.folderInput.disabled=busy;c.drop.setAttribute('aria-busy',String(busy));}
  async function entryFiles(entry){
    if(!entry)return[];
    if(entry.isFile)return new Promise((resolve,reject)=>entry.file(f=>resolve([f]),reject));
    if(entry.isDirectory){const reader=entry.createReader(),files=[];for(;;){const batch=await new Promise((resolve,reject)=>reader.readEntries(resolve,reject));if(!batch.length)break;for(const item of batch)files.push(...await entryFiles(item));}return files;}
    return[];
  }
  async function setFiles(c,files,session=null){
    if(c.busy||!files.length)return;c.files=files;c.session=session;
    c.selection.textContent=`${counted(files.length,'file')} · ${formatBytes(files.reduce((n,f)=>n+f.size,0))}`;
    showError(c.error,'');c.progress.hidden=true;
    if(c===uploads.seg){state.upload=null;state.series=null;state.seriesKeys=[];state.roles={};state.modelsEdited=false;state.selected.clear();seriesViewer?.destroy();seriesViewer=null;$('assessment').textContent='';$('toSeries').hidden=true;resetPrompt();goStep(0,false);await inspect();}
  }
  Object.values(uploads).forEach(c=>{
    c.buttons[0].onclick=()=>c.filesInput.click();c.buttons[1].onclick=()=>c.folderInput.click();
    [c.filesInput,c.folderInput].forEach(input=>input.addEventListener('change',()=>{const files=[...input.files];input.value='';setFiles(c,files);}));
    c.drop.addEventListener('dragover',e=>{e.preventDefault();if(!c.busy)c.drop.classList.add('dragging');});
    c.drop.addEventListener('dragleave',()=>c.drop.classList.remove('dragging'));
    c.drop.addEventListener('drop',async e=>{e.preventDefault();c.drop.classList.remove('dragging');if(c.busy)return;const items=[...(e.dataTransfer.items||[])],plain=[...e.dataTransfer.files],entries=items.map(i=>i.webkitGetAsEntry?.()).filter(Boolean);try{let files=[];for(const entry of entries)files.push(...await entryFiles(entry));await setFiles(c,files.length?files:plain);}catch(error){showError(c.error,`Could not read the dropped folder: ${error.message}`);}});
  });
  ['dragover','drop'].forEach(event=>window.addEventListener(event,e=>e.preventDefault()));
  // The desktop app copies a chosen folder into an upload session itself.
  window.addEventListener('desktop-folder',e=>setFiles(uploads[e.detail.area],e.detail.files,e.detail.session));
  async function uploadRequest(url,options={},keepGoing=()=>true){
    for(let attempt=0;;attempt++){
      if(!keepGoing())throw Error('Upload stopped');let res,body;
      try{res=await fetch(url,options);const text=await res.text();try{body=JSON.parse(text);}catch(_){body={detail:text||`HTTP ${res.status}`};}}
      catch(error){if(attempt>=5)throw Error('The connection was lost during the upload. Check the network, then try again. The upload continues where it stopped.');await sleep(1000*2**attempt);continue;}
      if(res.status===409&&Number.isInteger(body.expected_offset))return{status:409,body};
      if(res.ok)return{status:res.status,body};
      if([408,429,500,501,502,503,504,520,521,522,523,524].includes(res.status)&&attempt<5){await sleep(1000*2**attempt);continue;}
      const error=new Error(typeof body.detail==='string'?body.detail:JSON.stringify(body.detail||body));error.status=res.status;throw error;
    }
  }
  const uploadFault=what=>Error(`The server gave an unexpected answer to the upload (${what}). Reload the page and send the files again.`);
  async function uploadSession(c){
    const files=c.files,total=files.reduce((n,f)=>n+f.size,0),start=Date.now();
    if(state.config?.max_upload_bytes && total>state.config.max_upload_bytes)throw Error(`Selected files exceed the ${formatBytes(state.config.max_upload_bytes)} upload limit.`);
    if(!c.session){uploadStatus(c,'Starting upload…');const created=(await uploadRequest('/api/v1/upload-sessions',{method:'POST'})).body;
      if(!Number.isSafeInteger(created.max_request_bytes)||created.max_request_bytes<=0)throw uploadFault('chunk limit');
      c.session={base:'/api/v1/upload-sessions/'+encodeURIComponent(created.session_id),limit:created.max_request_bytes,max:created.max_total_bytes,batch:created.max_batch_files||0,offsets:files.map(()=>0),uploaded:false};}
    const session=c.session;
    if(session.max&&total>session.max)throw Error(`Selected files exceed the ${formatBytes(session.max)} upload limit.`);
    if(session.uploaded)return session.base;
    let next=0,stopped=false;const initial=session.offsets.reduce((a,b)=>a+b,0),units=uploadUnits(files.map(f=>f.size),session.offsets,session.batch,Math.min(8*1024**2,session.limit/2));
    function progress(){const loaded=session.offsets.reduce((a,b)=>a+b,0),pct=total?Math.floor(100*loaded/total):100,rate=(loaded-initial)/Math.max((Date.now()-start)/1000,.001);c.bar.value=pct;uploadStatus(c,`Uploading ${formatBytes(loaded)} of ${formatBytes(total)} (${pct}%)${rate>0?' · '+formatBytes(rate)+'/s':''}`);}
    async function sendTogether(unit){
      const head=JSON.stringify(unit.map(i=>({index:i,name:files[i].name,size:files[i].size})));
      await uploadRequest(`${session.base}/files`,{method:'PUT',body:new Blob([head,'\n',...unit.map(i=>files[i])])},()=>!stopped);
      unit.forEach(i=>{session.offsets[i]=files[i].size;});if(!stopped)progress();
    }
    async function worker(){try{while(!stopped&&next<units.length){const unit=units[next++];if(unit.length>1){await sendTogether(unit);continue;}const i=unit[0],f=files[i];let offset=session.offsets[i],resumes=0;do{
      const end=Math.min(f.size,offset+session.limit),r=await uploadRequest(`${session.base}/files/${i}?name=${encodeURIComponent(f.name)}&offset=${offset}&size=${f.size}`,{method:'PUT',body:f.slice(offset,end)},()=>!stopped),n=r.status===409?r.body.expected_offset:r.body.received;
      if(!Number.isSafeInteger(n)||n<0||n>f.size)throw uploadFault('offset');
      if(r.status===409){if(++resumes>5)throw uploadFault('repeated offset');}else{if(n!==end)throw uploadFault('received size');resumes=0;}
      offset=n;session.offsets[i]=n;if(!stopped)progress();
    }while(!stopped&&offset<f.size);}}catch(error){stopped=true;throw error;}}
    // Wait for all in-flight requests to settle before allowing a retry.
    progress();const results=await Promise.allSettled(Array.from({length:Math.min(session.batch?2:4,units.length)},()=>worker()));
    const failure=results.find(r=>r.status==='rejected');if(failure)throw failure.reason;
    session.uploaded=true;c.bar.value=100;return session.base;
  }
  async function inspect(){
    const c=uploads.seg;if(c.busy)return;uploadBusy(c,true);$('resumeUpload').hidden=true;showError(c.error,'');
    try{
      const base=await uploadSession(c);uploadStatus(c,'Upload complete. Inspecting DICOM series…');
      await uploadRequest(base+'/assess',{method:'POST'});
      let result;for(;;){const data=(await uploadRequest(base)).body;if(data.status==='ready'){result=data.result;break;}if(data.status==='failed'){c.session=null;throw Error(data.error||'Inspection failed');}await sleep(1000);}
      if(!result?.series?.length)throw Error('No valid CT, MR or PET image series found.');
      state.upload=result;state.roles={};state.series=null;state.seriesKeys=preselectSeries(result.series);state.modelsEdited=false;state.selected.clear();applyDefaults();
      const valid=result.series.reduce((n,s)=>n+s.slices,0);
      $('assessment').textContent=`${counted(valid,'valid image file')} in ${result.series.length} series · ${counted(result.ignored || 0,'ignored file')}`;
      uploadStatus(c,'Upload and inspection complete.');$('toSeries').hidden=false;
      selectSeries(result.series.find(s=>state.seriesKeys.includes(s.key))||result.series[0]);
      renderSeries();steps();if(location.hash===''||location.hash==='#new')goStep(1);
    }catch(error){if(error.status===404)c.session=null;showError(c.error,error.message);$('resumeUpload').hidden=false;}
    finally{uploadBusy(c,false);}
  }
  $('resumeUpload').onclick=inspect;
  function previewURL(s,index){return `/api/uploads/${encodeURIComponent(state.upload.upload_id)}/preview?series_key=${encodeURIComponent(s.key)}&index=${index}`;}
  function seriesWarning(s){
    if(seriesProblem(s))return seriesProblem(s).replace(/\.?$/,'.')+(!s.unavailable_reason&&s.hbv_options?.length?' You can still choose its diffusion images for a model that runs on another series.':'');
    const ct=s.modality==='PT'&&pairedCT(s,state.upload.series),notes=[s.spacing_warning,ct?.spacing_warning&&`Paired CT: ${ct.spacing_warning}`];
    if(s.cbct)notes.push(`AI draft report unavailable for CBCT: ${s.cbct_reason||'CBCT detected'}.`);
    else if(s.modality==='PT')notes.push(ct?`Paired CT found: ${ct.description||'CT series'} (${counted(ct.slices,'image')}). Matching Study and Frame of Reference does not establish registration.`:
      'No matching CT in this upload. Paired PET models require a CT in the same Study and Frame of Reference; PET-only models remain available.');
    return notes.filter(Boolean).join(' ');
  }
  function renderSeries(){
    const focused=document.activeElement,focusKey=focused?.name==='series_keys'?focused.value:null,focusPreview=focused?.dataset.preview;
    $('seriesCount').textContent=`${state.seriesKeys.length} of ${state.upload.series.length} series selected`;
    $('series').innerHTML=state.upload.series.map((s,i)=>`<article class="series-card ${state.series?.key===s.key?'is-previewed':''}" data-series-index="${i}"><input type="checkbox" name="series_keys" value="${esc(s.key)}" aria-label="Select ${esc(s.description||s.modality+' series')}" ${state.seriesKeys.includes(s.key)?'checked':''} ${seriesProblem(s)?'disabled':''}><div class="series-info"><span class="pill">${esc(modalityName(s.modality))}</span>${s.cbct?' <span class="badge license">CBCT detected</span>':''}<strong>${esc(s.description||'No series description')}</strong><span>${counted(s.slices,'image')} · ${s.rows} × ${s.columns}</span><br><small class="muted">Study date ${esc(studyDate(s.study_date))}</small>${seriesWarning(s)?`<p class="small series-warning">${esc(seriesWarning(s))}</p>`:''}<button type="button" data-preview="${i}" aria-pressed="${state.series?.key===s.key}">${state.series?.key===s.key?'Previewing':'Preview'}</button></div></article>`).join('');
    $('series').querySelectorAll('input').forEach(input=>input.onchange=()=>{
      state.seriesKeys=state.upload.series.filter(s=>s.key===input.value?input.checked:state.seriesKeys.includes(s.key)).map(s=>s.key);
      selectionChanged();
    });
    $('series').querySelectorAll('.series-card').forEach(card=>card.onclick=e=>{
      if(e.target.closest('input'))return;
      selectSeries(state.upload.series[Number(card.dataset.seriesIndex)]);renderSeries();
    });
    if(focusKey)[...$('series').querySelectorAll('input')].find(input=>input.value===focusKey)?.focus({preventScroll:true});
    else if(focusPreview!==undefined)$('series').querySelector(`[data-preview="${focusPreview}"]`)?.focus({preventScroll:true});
    loadSeriesViewer();
  }
  function selectionChanged(){
    if(state.seriesKeys.length===1)selectSeries(selectedSeries()[0]);
    applyDefaults();$('prostatePostprocess').checked=false;resetPrompt();
    showError($('seriesError'),'');renderSeries();renderSelection();
  }
  $('selectAllSeries').onclick=()=>{state.seriesKeys=state.upload.series.filter(s=>['CT','MR'].includes(s.modality)&&!seriesProblem(s)).map(s=>s.key);selectionChanged();};
  $('clearSeries').onclick=()=>{state.seriesKeys=[];selectionChanged();};
  function loadSeriesViewer(){
    if(!state.series||!state.upload)return;
    if(!seriesViewer)seriesViewer=new DicomUI.Viewer($('seriesViewer'));
    const base=`/api/v1/uploads/${encodeURIComponent(state.upload.upload_id)}/series/${encodeURIComponent(state.series.key)}/viewer`;
    if(seriesViewer.base!==base)seriesViewer.load(base);
  }
  function selectSeries(s){
    if(state.series?.key!==s.key){state.series=s;$('promptSlice').max=s.slices-1;$('promptSlice').value=Math.floor(s.slices/2);$('promptColumn').max=s.columns-1;$('promptRow').max=s.rows-1;}
    loadSeriesViewer();
  }
  function badges(t){
    const result=licenceBadges(t).map(text=>[text,'license']);if(t.prompt)result.push(['Interactive prompt needed','prompt']);if(t.output==='report')result.push(['Research AI draft','ai']);if(isRemote(t))result.push(['Runs on remote GPU','remote']);
    if(t.requires_ct)result.push(['Paired CT required','']);
    if(Object.keys(DEFAULT_MODELS).some(mod=>defaultModels(state.catalog,mod).includes(t.name)))result.push(['Default','default']);
    return result.map(([text,cls])=>`<span class="badge ${cls}">${text}</span>`).join('');
  }
  function availabilityNote(t, blocked){
    if(!blocked)return '';
    if(t.missing?.length || t.remote_preflight_error)return `<details class="reason-details"><summary>Unavailable: ${esc(humanize(t.status || 'unavailable'))} · details</summary><p class="reason">${esc(blocked)}</p></details>`;
    return `<p class="reason">Unavailable: ${esc(blocked)}</p>`;
  }
  function modelRow(t){
    const m=meta(t),blocked=reason(t),structures=structureInfo(t),reference=safeReference(t.reference);
    const applies=selectedSeries().filter(s=>supports(t,s)&&!((t.output==='report'||t.name===reportTask())&&s.cbct));
    const scope=new Set(selectedSeries().map(s=>s.modality)).size>1?[...new Set(applies.map(s=>s.modality))].map(mod=>`${applies.filter(s=>s.modality===mod).length} ${modalityName(mod)} series`).join(' · '):'';
    return `<article class="model-row ${blocked?'is-unavailable':''}"><input type="checkbox" name="models" value="${esc(t.name)}" aria-label="Select ${esc(m.title)}" ${state.selected.has(t.name)?'checked':''} ${blocked?'disabled':''}><div><label class="model-title" data-toggle-model="${esc(t.name)}">${esc(m.title)}</label><p class="model-purpose">${esc(m.purpose)}</p><div class="badges">${badges(t)}${scope?`<span class="badge">${esc(scope)}</span>`:''}</div>${availabilityNote(t,blocked)}<details class="model-details"><summary>${esc(structures.label)}</summary><div class="detail-body"><p><strong>Output:</strong> <span class="structures">${esc(structures.text)}</span></p>${structures.note?`<p class="structure-note">${esc(structures.note)}</p>`:''}${structures.extraNote?`<p>${esc(structures.extraNote)}</p>`:''}<p>${esc(t.description || '')}</p>${t.limitations?`<p><strong>Limitations:</strong> ${esc(t.limitations)}</p>`:''}${t.code_license?`<p><strong>Code licence:</strong> ${esc(t.code_license)}</p><p><strong>Checkpoint licence:</strong> ${esc(t.weights_license)}</p>`:''}${t.evidence_note?`<p><strong>Evidence:</strong> ${esc(t.evidence_note)}</p>`:''}${!t.code_license&&(t.license||t.license_note)?`<p><strong>Licence:</strong> ${esc([t.license,t.license_note].filter(Boolean).join(' · '))}</p>`:''}<p><strong>Task:</strong> <code>${esc(t.name)}</code> · <strong>Catalog status:</strong> ${esc(t.status||'available')}</p>${t.clinical_tags?.length?`<p><strong>Clinical tags:</strong> ${esc(t.clinical_tags.map(x=>x.label).join(', '))}</p>`:''}${reference?`<a href="${esc(reference)}" target="_blank" rel="noopener noreferrer">Model reference (external)</a>`:''}</div></details></div></article>`;
  }
  function nodalMarkup(catalog){
    const data=state.metadata.nodal,region=data?.regions.find(r=>r.id===state.nodalRegion);
    if(!region)return '';
    const sections=nodalSections(catalog,region.id,state.metadata);
    return `<div class="nodal-picker"><div class="nodal-regions button-row" role="group" aria-label="Lymph-node region">${data.regions.map(r=>`<button type="button" data-nodal-region="${esc(r.id)}" aria-pressed="${r.id===region.id}">${esc(r.title)}</button>`).join('')}</div>
      <div class="nodal-intro"><h3>${esc(region.title)}</h3><p>${esc(region.note)}</p><button type="button" data-nodal-preset="${esc(region.id)}">Select ${esc(region.title.toLowerCase())} defaults</button><p class="small">${esc(data.preset_basis)}</p><p class="small muted">${esc(data.preset_action)}</p><p class="small muted">All modalities and unavailable models remain visible here; selection follows the chosen series.</p><p class="preset-notice" role="status">${esc(state.presetNotice)}</p></div>
      ${sections.map(section=>`<section class="nodal-section" data-nodal-section="${esc(section.id)}"><h4>${esc(section.title)}</h4>${section.note?`<p class="nodal-note">${esc(section.note)}</p>`:''}${section.id==='interactive'?`<p class="nodal-note">${esc(region.prompt_note)}</p><p class="nodal-note">${esc(data.guidance.nninteractive_v2_prompted)}</p><p class="nodal-note">${esc(data.guidance.segvol_prompted_ct)}</p>`:''}${section.tasks.map(modelRow).join('')}${!section.tasks.length&&!section.note?'<p class="nodal-note">No models match the current filters.</p>':''}</section>`).join('')}</div>`;
  }
  function renderCatalog(){
    if(!state.seriesKeys.length)return;
    $('modalityLabel').textContent=counted(state.seriesKeys.length,'series','series');
    $('modelNote').textContent='Defaults are selected for CT and MR. Review the models for each series before starting.';
    const site=$('clinicalFilter').value,q=$('modelSearch').value.trim().toLowerCase(),show=$('showUnavailable').checked;
    const compatible=state.catalog.filter(t=>selectedSeries().some(s=>supports(t,s))),available=compatible.filter(t=>!reason(t));
    const visible=compatible.filter(t=>(show||t.enabled!==false)&&(!site||(t.clinical_tags||[]).some(x=>x.id===site))&&(!q||[t.name,meta(t).title,meta(t).purpose,t.description,t.structures,...(t.structure_names||[]),...(t.clinical_tags||[]).map(x=>x.label)].join(' ').toLowerCase().includes(q)));
    const closed=new Set([...$('modelGroups').querySelectorAll('details[data-group]:not([open])')].map(el=>el.dataset.group));
    const nodalCatalog=state.catalog.filter(t=>meta(t).nodalRegions.length&&(!site||(t.clinical_tags||[]).some(x=>x.id===site))&&(!q||[t.name,meta(t).title,meta(t).purpose,t.description,...(t.structure_names||[])].join(' ').toLowerCase().includes(q)));
    // The desktop app has no nodal model of its own, so this long group waits behind Show unavailable models.
    if(!show&&state.config?.worker_mode==='desktop'&&nodalCatalog.every(t=>t.enabled===false))nodalCatalog.length=0;
    const regionalTasks=nodalCatalog.filter(t=>meta(t).nodalRegions.includes(state.nodalRegion));
    const groups=GROUPS.map(([id,title])=>({id,title,tasks:id==='nodal'?regionalTasks:visible.filter(t=>meta(t).group===id)})).filter(g=>g.tasks.length||(g.id==='nodal'&&nodalCatalog.length));
    $('modelResults').textContent=state.catalogReady?`${counted(new Set([...visible,...regionalTasks].map(t=>t.name)).size,'model')} shown · ${available.length} available for selected series · ${compatible.length-available.length} unavailable`:'';
    $('modelGroups').innerHTML=groups.map((g,i)=>`<details class="model-group" data-group="${g.id}" ${q||site||!closed.has(g.id)?'open':''}><summary>${g.title}<span class="group-count">${counted(g.tasks.length,'model')}</span></summary>${g.id==='nodal'?nodalMarkup(g.tasks):g.tasks.map(modelRow).join('')}</details>`).join('')||(state.catalogReady?'<p class="empty">No models match these filters. Change the search or show unavailable models.</p>':'');
    renderSelection();
  }
  function toggleModel(name){const task=state.catalog.find(t=>t.name===name);if(!task||reason(task))return;state.modelsEdited=true;if(state.selected.has(name))state.selected.delete(name);else state.selected.add(name);showError($('modelError'),'');syncModelInputs();renderSelection();}
  function syncModelInputs(){document.querySelectorAll('[name=models]').forEach(i=>i.checked=state.selected.has(i.value));}
  $('modelGroups').addEventListener('change',e=>{if(e.target.name==='models')toggleModel(e.target.value);});
  $('modelGroups').addEventListener('click',e=>{
    if(e.target.closest('.nodal-picker'))state.nodalContext=true;
    const region=e.target.closest('[data-nodal-region]');
    if(region){state.nodalRegion=region.dataset.nodalRegion;state.presetNotice='';renderCatalog();$('modelGroups').querySelector(`[data-nodal-region="${state.nodalRegion}"]`)?.focus({preventScroll:true});return;}
    const preset=e.target.closest('[data-nodal-preset]');
    if(preset){
      const result=regionPreset(state.catalog,preset.dataset.nodalPreset,state.metadata,selectedSeries(),state.selected,state.upload?.series||[]);
      state.selected=result.selected;state.modelsEdited=true;
      state.presetNotice=(result.added.length?`Selected ${result.added.map(name=>meta(state.catalog.find(t=>t.name===name)).title).join(' and ')}.`:'No regional defaults are available for the selected series. Selection kept.')+(result.skipped.length?' Skipped: '+result.skipped.map(t=>`${t.name}: ${t.reason}`).join(' · '):'');
      showError($('modelError'),'');renderCatalog();$('modelGroups').querySelector('[data-nodal-preset]')?.focus({preventScroll:true});return;
    }
    const label=e.target.closest('[data-toggle-model]');if(label)toggleModel(label.dataset.toggleModel);
  });
  $('selectedChips').addEventListener('click',e=>{const b=e.target.closest('[data-remove]');if(b){state.modelsEdited=true;state.selected.delete(b.dataset.remove);syncModelInputs();renderSelection();}});
  $('clearModels').onclick=()=>{state.modelsEdited=true;state.selected.clear();syncModelInputs();renderSelection();};
  $('modelSearch').oninput=renderCatalog;$('clinicalFilter').onchange=renderCatalog;$('showUnavailable').onchange=renderCatalog;
  function renderActions(){
    const report=state.catalog.find(t=>t.name===reportTask());
    const segments=chosen().filter(t=>t.output!=='report'&&t.name!==reportTask());
    const defaults=[...defaultSelection(state.catalog,selectedSeries())];
    const segmentReason=segments.length||defaults.length?'':state.catalogReady?'Choose an available segmentation model from the catalogue.':'Loading model catalog…';
    $('segmentAction').checked=segments.length>0;$('segmentAction').disabled=!!segmentReason;
    $('segmentCard').classList.toggle('selected',segments.length>0);
    const defaultLabels={total_v3:'total_v3',total:'total',total_mr:'total_mr',nv_segment_ctmr_ct_body:'NV-Segment-CTMR CT body',nv_segment_ctmr_mri_body:'NV-Segment-CTMR MRI body'};
    $('segmentDefault').textContent=[...new Set(selectedSeries().map(s=>s.modality))].map(mod=>{
      const names=defaultModels(state.catalog,mod).filter(name=>defaults.includes(name));
      return names.length?`${modalityName(mod)}: ${names.map(name=>defaultLabels[name]).join(' + ')}`:
        mod==='PT'?'PET: choose models below':`${modalityName(mod)}: no default models available`;
    }).join(' · ');
    $('segmentBadges').innerHTML='';
    $('segmentSelection').textContent=segments.length?segments.map(t=>meta(t).title).join(' · '):'Choose models below or restore defaults.';
    showError($('segmentReason'),segmentReason);
    $('reportAction').checked=state.selected.has(reportTask());
    $('reportCard').classList.toggle('selected',state.selected.has(reportTask()));
    const blocked=report?reason(report):state.catalogReady?'NV-Reason-CT is not supplied by the model catalog.':'Loading model catalog…';
    $('reportAction').disabled=!!blocked;showError($('reportReason'),blocked);
    $('reportBadges').innerHTML=report?badges(report):'';
    const reference=report?safeReference(report.reference):'';
    $('reportDetails').hidden=!report;
    $('reportModelDetails').innerHTML=report?`<p>${esc(report.description||'')}</p><p>${esc(report.limitations||'')}</p><p>${esc([report.license,report.license_note].filter(Boolean).join(' · '))}</p>${reference?`<a href="${esc(reference)}" target="_blank" rel="noopener noreferrer">Model reference (external)</a>`:''}`:'';
  }
  for(const [id,action] of [['segmentAction','segment'],['reportAction','report']])$(id).onchange=()=>{
    state.modelsEdited=true;state.selected=primarySelection(state.selected,action,$(id).checked,state.catalog,selectedSeries(),state.upload?.series||[],reportTask());
    showError($('modelError'),'');syncModelInputs();renderSelection();
  };
  $('restoreDefaults').onclick=()=>{state.modelsEdited=false;applyDefaults();showError($('modelError'),'');syncModelInputs();renderSelection();};
  function renderSelection(){
    renderActions();
    $('selectionCount').textContent=`${counted(state.selected.size,'model')} selected`;
    $('selectedChips').innerHTML=chosen().map(t=>`<button type="button" class="chip" data-remove="${esc(t.name)}" aria-label="Remove ${esc(meta(t).title)}">${esc(meta(t).title)} <span aria-hidden="true">×</span></button>`).join('')||'<span class="small muted">Select models to build the plan.</span>';
    steps();
  }
  async function loadCatalog(){
    $('catalogStatus').textContent=Compute.say('Loading model catalog. Worker checks can take a few minutes…');$('reloadCatalog').hidden=true;
    try{const data=await request('/api/v1/models');state.catalog=data.tasks;state.catalogReady=true;
      const previous=$('clinicalFilter').value;$('clinicalFilter').innerHTML='<option value="">All tumour sites</option>'+(data.clinical_tags||[]).map(t=>`<option value="${esc(t.id)}">${esc(t.label)}</option>`).join('');$('clinicalFilter').value=previous;
      applyDefaults();
      $('catalogStatus').textContent='';renderCatalog();if(state.step===3)renderReview();
    }catch(error){$('catalogStatus').textContent='Model catalog could not be loaded: '+error.message;$('reloadCatalog').hidden=false;}
  }
  $('reloadCatalog').onclick=loadCatalog;
  function companionRoles(series){
    const roles=new Map();
    for(const task of chosen().filter(t=>supports(t,series)))for(const role of task.input_roles||[]){
      if(role.role!==task.reference_role)roles.set(role.role,role);
    }
    return [...roles.values()];
  }
  function reviewedChoices(){
    const result={};
    for(const series of selectedSeries()){
      const roles=companionRoles(series);
      if(roles.length)result[series.key]=roleChoicesForSubmit(roles,state.roles[series.key]||{});
    }
    return result;
  }
  function renderRoles(series){
    const roles=companionRoles(series);
    if(!roles.length)return '';
    return `<fieldset class="sequence-roles"><legend>MRI inputs</legend><p class="small">Reference: ${esc(series.description||'Selected primary series')}. Choose companion volumes from this examination.</p>${roles.map(role=>{
      const review=reviewedRole(series,state.upload.series,role,state.roles[series.key]||{}),id=`role-${state.upload.series.indexOf(series)}-${role.role}`;
      const difference=review.selected&&review.selected.series.frame_uid!==series.frame_uid;
      const spacing=review.selected&&(review.selected.volume||review.selected.series).spacing_warning;
      const unavailable=state.upload.series.filter(s=>s.modality==='MR'&&s.key!==series.key&&s.study_uid===series.study_uid&&(role.role==='hbv'?s.unavailable_reason||(!review.options.length&&s.hbv_unavailable_reason):seriesProblem(s))).map(s=>`${s.description}: ${s.unavailable_reason||(role.role==='hbv'?s.hbv_unavailable_reason:s.volume_problem)}`).join(' · ');
      return `<label for="${esc(id)}">${esc(role.label||role.role)}${role.required===false?' (optional)':''}</label><select id="${esc(id)}" data-role="${esc(role.role)}" data-primary="${esc(series.key)}"><option value="" ${!review.selected?'selected':''}>${esc(review.reason||'No companion selected')}</option>${review.options.map((o,i)=>`<option value="${i}" ${o===review.selected?'selected':''}>${esc(roleOptionLabel(o,series))}</option>`).join('')}</select>${review.selected?`<p class="small muted">${esc(roleOptionLabel(review.selected,series))}</p>`:''}${spacing?`<p class="series-warning">${esc(spacing)}</p>`:''}${difference?'<p class="series-warning">Frame of Reference differs. Check the source images for alignment.</p>':''}${unavailable?`<p class="small">${esc(unavailable)}</p>`:''}`;
    }).join('')}</fieldset>`;
  }
  function spacingWarnings(p){
    const ct=p.models.some(t=>t.requires_ct)&&pairedCT(p.series,state.upload.series);
    return [p.series.spacing_warning,ct&&ct.spacing_warning&&`Paired CT: ${ct.spacing_warning}`].filter(Boolean);
  }
  let promptOwner=null;
  function renderReview(){
    if(state.seriesKeys.length===1)selectSeries(selectedSeries()[0]);
    if(promptOwner!==state.series?.key){promptOwner=state.series?.key;resetPrompt();}
    const tasks=chosen().sort((a,b)=>Number(a.output==='report')-Number(b.output==='report')),plans=plan();
    const invalid=tasks.filter(t=>reason(t));
    $('reviewContent').innerHTML=plans.map(p=>`<article class="review-card" data-plan-series="${esc(p.series.key)}"><h3>${esc(p.series.description||'No series description')}</h3><p><span class="pill">${esc(modalityName(p.series.modality))}</span> · ${counted(p.series.slices,'image')}</p>${spacingWarnings(p).map(warning=>`<p class="series-warning">${esc(warning)}</p>`).join('')}<ul>${p.models.map(t=>`<li><strong>${esc(meta(t).title)}</strong><span class="small muted">${t.output==='report'?'AI draft report · JSON, Markdown and HTML':`RTSTRUCT contours · ${esc(t.structure_kind==='fixed'?counted(t.structure_count,'structure'):structureInfo(t).label)}`}${isRemote(t)?' · remote GPU':''}${t.requires_ct?' · paired CT included':''}</span><div class="badges">${badges(t)}</div></li>`).join('')}</ul>${renderRoles(p.series)}${p.skipped.map(x=>`<p class="series-warning">${esc(meta(state.catalog.find(t=>t.name===x.name)).title)} will not run: ${esc(x.reason)}</p>`).join('')}${p.reason?`<p class="error">${esc(p.reason)}</p>`:''}<button type="button" data-edit-series>Edit series selection</button></article>`).join('');
    $('reviewContent').querySelectorAll('[data-edit-series]').forEach(b=>b.onclick=()=>goStep(1));
    $('reviewContent').querySelectorAll('[data-role]').forEach(select=>select.onchange=()=>{
      const series=state.upload.series.find(s=>s.key===select.dataset.primary),role=companionRoles(series).find(r=>r.role===select.dataset.role);
      const options=roleCandidates(series,state.upload.series,role);
      (state.roles[series.key]||={})[role.role]=select.value===''?null:options[Number(select.value)].choice;
      const id=select.id;renderReview();$(id)?.focus({preventScroll:true});
    });
    showError($('startError'),invalid.map(t=>`${meta(t).title}: ${reason(t)}`).join(' · '));
    const crop=cropAvailable();$('postprocessPanel').hidden=!crop;if(!crop)$('prostatePostprocess').checked=false;
    const petSelected=selectedSeries().filter(s=>s.modality==='PT');
    const hasFdg=state.selected.has('gtrc_fdg_petct_ttb')&&petSelected.length>0;
    const hasPsma=state.selected.has('gtrc_psma_petct_ttb')&&petSelected.length>0;
    const hasGtrc=hasFdg||hasPsma;
    $('gtrcOptionsPanel').hidden=!hasGtrc;
    $('gtrcFdgThresholdRow').hidden=!hasFdg;
    $('gtrcPsmaThresholdRow').hidden=!hasPsma;
    const ambiguousCts=petSelected.flatMap(s=>{const m=matchingCTSeries(s,state.upload?.series||[]);return m.length>1?m:[];});
    const ctCandidates=[...new Map(ambiguousCts.map(c=>[c.key,c])).values()];
    $('gtrcCtCompanionRow').hidden=!hasGtrc||ctCandidates.length<=1;
    if(hasGtrc&&ctCandidates.length>1){
      const prevCt=$('gtrcCtCompanion').value;
      $('gtrcCtCompanion').innerHTML='<option value="">Select matching CT series</option>'+ctCandidates.map(c=>`<option value="${esc(c.key)}">${esc(c.description||'CT series')} (${counted(c.slices,'image')})</option>`).join('');
      $('gtrcCtCompanion').value=ctCandidates.some(c=>c.key===prevCt)?prevCt:'';
    }
    if(!hasGtrc)showError($('gtrcOptionsError'),'');
    $('promptPanel').hidden=!prompted().length;
    if(prompted().length){renderNodalPromptGuidance();loadPromptSlice();}
    const warnings=[];if(tasks.some(t=>t.output==='report'))warnings.push('AI output is a research draft requiring radiologist review. Diagnostic chest/abdomen CT only; coverage, HU or resource checks can refuse generation. Reports run after segmentation.');
    if(tasks.some(t=>t.licensed))warnings.push('Selected models require a licence key. See the licence terms in model details.');
    if(tasks.some(t=>t.noncommercial))warnings.push('Selected models have non-commercial weights. See the licence terms in model details.');
    if(tasks.some(t=>t.research_only))warnings.push('The publishers of selected models allow research use only.');
    if(tasks.some(t=>t.weights_license_unresolved))warnings.push('The licence of the weights is not settled for some selected models; see model details.');
    if(tasks.some(t=>t.requires_ct))warnings.push('The matching CT is paired by Study and Frame of Reference. This does not establish registration.');
    $('reviewWarnings').textContent=warnings.join(' ');$('reviewWarnings').hidden=!warnings.length;
    const runs=plans.reduce((n,p)=>n+p.models.length,0);
    $('startJob').textContent=`Start ${counted(plans.length,'job')} · ${counted(runs,plans.length===1?'model':'model run')}`;
    $('startJob').disabled=state.starting||!plans.length||plans.some(p=>p.reason||!p.models.length)||invalid.length>0;
  }
  function renderNodalPromptGuidance(){
    const data=state.metadata.nodal,region=state.nodalContext?data?.regions.find(r=>r.id===state.nodalRegion):null;
    $('promptRegion').innerHTML='<option value="">General target</option>'+(data?.regions||[]).map(r=>`<option value="${esc(r.id)}">${esc(r.title)}</option>`).join('');
    $('promptRegion').value=region?.id||'';
    $('nodalPromptHelp').hidden=!data||!prompted().some(t=>meta(t).nodalRegions.length);
    $('promptRegionNote').textContent=region?.prompt_note||'Select a lymph-node region for optional guidance.';
    $('promptGuidance').innerHTML=prompted().map(t=>`<p>${esc((region&&data?.guidance[t.name])||PROMPT_HELP[t.name]||`${meta(t).title}: ${t.prompt}. ${t.limitations||t.description||''}`)}</p>`).join('');
    const chips=promptSuggestions(state.catalog,state.selected,region?.id||'',state.metadata,selectedSeries(),state.upload?.series||[]);
    $('promptSuggestions').innerHTML=chips.map((chip,i)=>`<div class="prompt-suggestion"><button type="button" data-prompt-chip="${i}" title="${esc('Exact VoxTell v1.1 string · '+chip.source)}">${esc(chip.text)}</button>${chip.experimental?`<span class="small">${esc(data.experimental_label)}</span>`:''}</div>`).join('');
    $('promptSuggestionsNote').textContent=chips.length?'Exact VoxTell v1.1 strings. A chip replaces Target description in the shared prompt; all selected prompted models receive that text.':'No verified text chips for the selected models and region.';
  }
  $('promptRegion').onchange=()=>{state.nodalContext=!!$('promptRegion').value;if(state.nodalContext)state.nodalRegion=$('promptRegion').value;state.presetNotice='';renderNodalPromptGuidance();};
  $('promptSuggestions').onclick=e=>{
    const button=e.target.closest('[data-prompt-chip]');if(!button)return;
    const chip=promptSuggestions(state.catalog,state.selected,state.nodalRegion,state.metadata,selectedSeries(),state.upload?.series||[])[Number(button.dataset.promptChip)];
    if(!chip)return;
    try{prompt=insertPromptSuggestion(readPrompt(),chip);writePrompt();showError($('promptError'),'');$('promptText').focus();}
    catch(error){showError($('promptError'),error.message);}
  };
  function resetPrompt(){prompt={positive_points:[],negative_points:[],box:null,text:''};boxCorner=null;$('promptText').value='';writePrompt();showError($('promptError'),'');}
  function writePrompt(){ $('promptJson').value=JSON.stringify(prompt,null,2);$('promptText').value=prompt.text||'';drawPrompt(); }
  function readPrompt(){try{const p=JSON.parse($('promptJson').value);if(!p||typeof p!=='object'||Array.isArray(p))throw Error();return p;}catch(_){throw Error('Prompt JSON must be a valid JSON object.');}}
  async function loadPromptSlice(){
    if(!state.series||!state.upload)return;const index=Number($('promptSlice').value),token=++previewToken;
    $('promptSliceLabel').textContent=`${index+1} of ${state.series.slices} (index ${index})`;$('previewError').hidden=true;
    $('promptImage').style.visibility='hidden';promptTransform=null;$('promptOverlay').replaceChildren();
    $('promptCanvas').querySelectorAll('[data-p-edge]').forEach(el=>{el.hidden=true;});
    const key=`${state.upload.upload_id}/${state.series.key}`;
    try {
      if(promptSeriesKey!==key){
        const info=await request(`/api/v1/uploads/${encodeURIComponent(state.upload.upload_id)}/series/${encodeURIComponent(state.series.key)}/viewer`);
        if(token!==previewToken)return;promptSeries=info.series;promptSeriesKey=key;
      }
    }catch(_){if(token===previewToken)$('previewError').hidden=false;return;}
    $('promptImage').onload=()=>{if(token===previewToken)drawPrompt();};$('promptImage').onerror=()=>{if(token===previewToken)$('previewError').hidden=false;};
    $('promptImage').src=previewURL(state.series,index);drawPrompt();
  }
  function drawPrompt(){
    const s=state.series;if(!s)return;const index=Number($('promptSlice').value);let html='';
    $('promptStatus').textContent=`${Array.isArray(prompt.positive_points)?prompt.positive_points.length:0} positive · ${Array.isArray(prompt.negative_points)?prompt.negative_points.length:0} negative · ${prompt.box?'1 box':'no box'}${boxCorner?' · Choose the second corner on this slice.':''}`;
    if(promptSeriesKey!==`${state.upload?.upload_id}/${s.key}`)return;
    const display=DicomUI.displayOrientation(promptSeries,$('promptStandard').checked);
    const width=$('promptCanvas').getBoundingClientRect().width;if(!width)return;
    const spacing=promptSeries.pixel_spacing,[across,down]=DicomUI.displaySize(s.columns,s.rows,display,spacing),height=width*down/across;
    $('promptCanvas').style.height=`${height}px`;
    const t=promptTransform=DicomUI.imageTransform(s.columns,s.rows,width,height,{zoom:1,x:0,y:0},display,spacing);
    Object.assign($('promptImage').style,{position:'absolute',left:'0',top:'0',width:`${s.columns}px`,height:`${s.rows}px`,transformOrigin:'0 0',
      transform:`matrix(${t.a},${t.b},${t.c},${t.d},${t.x-.5*(t.a+t.c)},${t.y-.5*(t.b+t.d)})`});
    if($('promptImage').complete&&$('promptImage').naturalWidth)$('promptImage').style.visibility='visible';
    const position=p=>{const [x,y]=DicomUI.pixelToScreen(p,t);return `left:${x}px;top:${y}px`;};
    for(const [key,cls] of [['positive_points','positive'],['negative_points','negative']]){
      if(!Array.isArray(prompt[key]))continue;for(const p of prompt[key]){if(!Array.isArray(p)||p.length!==3||p.some(v=>!Number.isFinite(v))||p[2]!==index)continue;html+=`<span class="prompt-marker ${cls}" style="${position(p)}">${cls==='positive'?'+':'−'}</span>`;}
    }
    const box=prompt.box;if(Array.isArray(box)&&box.length===2&&box.every(p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite))&&index>=Math.min(box[0][2],box[1][2])&&index<=Math.max(box[0][2],box[1][2])){
      const [a,b]=box.map(p=>DicomUI.pixelToScreen(p,t));
      html+=`<span class="prompt-box" style="left:${Math.min(a[0],b[0])}px;top:${Math.min(a[1],b[1])}px;width:${Math.abs(b[0]-a[0])}px;height:${Math.abs(b[1]-a[1])}px"></span>`;
    }
    if(boxCorner&&boxCorner[2]===index)html+=`<span class="prompt-marker" style="${position(boxCorner)}">1</span>`;
    $('promptOverlay').innerHTML=html;
    const markers=DicomUI.orientationMarkers(promptSeries,display),positions={top:[width/2,14],bottom:[width/2,height-14],left:[18,height/2],right:[width-18,height/2]};
    $('promptCanvas').querySelectorAll('[data-p-edge]').forEach(el=>{const edge=el.dataset.pEdge;el.hidden=false;el.textContent=markers[edge];el.style.left=`${positions[edge][0]}px`;el.style.top=`${positions[edge][1]}px`;});
  }
  function addPoint(point){
    try{prompt=readPrompt();const s=state.series;if(point.some((v,i)=>!Number.isFinite(v)||v<0||v>=[s.columns,s.rows,s.slices][i]))throw Error('The point must be within this series.');
      const mode=$('promptMode').value;if(mode==='box'){if(!boxCorner)boxCorner=point;else{if(boxCorner[2]!==point[2])throw Error('Both box corners must be on the same slice. Clear the prompt to restart the box.');prompt.box=[boxCorner,point];boxCorner=null;}}
      else{const key=mode+'_points';if(!Array.isArray(prompt[key]))prompt[key]=[];prompt[key].push(point);}
      showError($('promptError'),'');writePrompt();
    }catch(error){showError($('promptError'),error.message);}
  }
  $('promptImage').onclick=e=>{if(!$('previewError').hidden||!e.target.naturalWidth||!promptTransform)return;const s=state.series,r=$('promptCanvas').getBoundingClientRect(),p=DicomUI.screenToPixel([e.clientX-r.left,e.clientY-r.top],promptTransform);addPoint([Math.max(0,Math.min(s.columns-1,Math.floor(p[0]+.5))),Math.max(0,Math.min(s.rows-1,Math.floor(p[1]+.5))),Number($('promptSlice').value)]);};
  $('promptStandard').onchange=drawPrompt;
  new ResizeObserver(()=>drawPrompt()).observe($('promptCanvas'));
  $('addPoint').onclick=()=>addPoint([$('promptColumn').valueAsNumber,$('promptRow').valueAsNumber,Number($('promptSlice').value)]);
  $('promptSlice').oninput=loadPromptSlice;$('clearPrompt').onclick=resetPrompt;
  $('promptText').oninput=()=>{try{prompt=readPrompt();prompt.text=$('promptText').value;$('promptJson').value=JSON.stringify(prompt,null,2);showError($('promptError'),'');}catch(error){showError($('promptError'),error.message);}};
  $('promptJson').oninput=()=>{try{prompt=readPrompt();$('promptText').value=typeof prompt.text==='string'?prompt.text:'';boxCorner=null;drawPrompt();showError($('promptError'),'');}catch(error){showError($('promptError'),error.message);}};
  $('gtrcFdgThreshold').oninput=()=>showError($('gtrcOptionsError'),'');
  $('gtrcPsmaThreshold').oninput=()=>{state.psmaEdited=true;showError($('gtrcOptionsError'),'');};
  $('gtrcCtCompanion').onchange=()=>showError($('gtrcOptionsError'),'');
  function routeStartError(message){
    if(message==='Upload not found or expired'){
      uploads.seg.session=null;goStep(0);$('resumeUpload').hidden=false;
      showError(uploads.seg.error,'The server no longer has this upload. If you have already started it, look in Jobs. Otherwise send the same files again with Retry upload / inspection.');
    }
    else if(/postprocess|SBRT|crop/i.test(message)&&!$('postprocessPanel').hidden){showError($('postprocessError'),message);$('postprocessError').scrollIntoView({block:'center'});}
    else if(/SUV|threshold|companion CT|gtrc/i.test(message)&&!$('gtrcOptionsPanel').hidden){showError($('gtrcOptionsError'),message);$('gtrcOptionsError').scrollIntoView({block:'center'});}
    else if(/prompt|point|corner|coordinate|VoxTell|MedSAM|PAM|SAT3D/i.test(message)&&prompted().length){showError($('promptError'),message);$('promptError').scrollIntoView({block:'center'});}
    else if(/series|paired|same Study|CBCT/i.test(message)){goStep(1);showError($('seriesError'),message);}
    else if(/model|task|licen/i.test(message)){goStep(2);showError($('modelError'),message);}
    else showError($('startError'),message);
  }
  $('startJob').onclick=async()=>{
    if(state.starting)return;showError($('startError'),'');showError($('promptError'),'');showError($('postprocessError'),'');showError($('gtrcOptionsError'),'');
    for(const t of chosen()){const error=reason(t);if(error){goStep(2);showError($('modelError'),`${meta(t).title}: ${error}`);return;}}
    if(plan().some(p=>p.reason||!p.models.length)){renderReview();return;}
    if(!state.selected.size){goStep(2);showError($('modelError'),'Choose segmentation, an AI draft report, or both.');return;}
    const gtrcCheck=validateGtrcOptions(state.selected,selectedSeries(),state.upload?.series||[],{fdgThreshold:$('gtrcFdgThreshold').value,psmaThreshold:$('gtrcPsmaThreshold').value,psmaEdited:Boolean(state.psmaEdited),ctSeriesKey:$('gtrcCtCompanion').value});
    if(gtrcCheck.error){showError($('gtrcOptionsError'),gtrcCheck.error);$('gtrcOptionsError').scrollIntoView({block:'center'});return;}
    let promptValue='';if(prompted().length){try{prompt=readPrompt();const error=boxCorner?'Complete the second box corner or clear the prompt.':validatePrompt(prompt,prompted(),state.series);if(error)throw Error(error);promptValue=JSON.stringify(prompt);}catch(error){showError($('promptError'),error.message);$('promptError').scrollIntoView({block:'center'});return;}}
    state.starting=true;steps();$('startJob').disabled=true;$('startJob').textContent='Starting…';
    let failure=null;
    try{const form=new FormData();state.seriesKeys.forEach(key=>form.append('series_keys',key));chosen().forEach(t=>form.append('models',t.name));form.append('roles',JSON.stringify(reviewedChoices()));if(promptValue)form.append('prompt_json',promptValue);
      if(Object.keys(gtrcCheck.taskOptions).length)form.append('task_options',JSON.stringify(gtrcCheck.taskOptions));
      if($('prostatePostprocess').checked&&cropAvailable())form.append('postprocess','prostate_sbrt_crop');
      const result=await request(`/api/v1/uploads/${encodeURIComponent(state.upload.upload_id)}/jobs`,{method:'POST',body:form});
      result.ids.forEach(id=>{rememberJob(id);newJobs.add(id);});$('jobNotice').textContent=result.ids.length===1?'Job queued. Follow progress and download results here.':`${result.ids.length} jobs queued from one upload; they run one after another`;$('jobNotice').hidden=false;
      state.upload=null;state.series=null;state.seriesKeys=[];state.roles={};state.modelsEdited=false;state.psmaEdited=false;state.selected.clear();$('gtrcFdgThreshold').value='';$('gtrcPsmaThreshold').value='3.0';$('gtrcCtCompanion').value='';seriesViewer?.destroy();seriesViewer=null;uploads.seg.files=[];uploads.seg.session=null;uploads.seg.selection.textContent='No files selected';uploads.seg.progress.hidden=true;$('assessment').textContent='';$('toSeries').hidden=true;resetPrompt();
      location.hash=result.ids.length===1?'jobs/'+encodeURIComponent(result.ids[0]):'jobs';pollJobs();
    }catch(error){failure=error;}
    finally{state.starting=false;$('startJob').disabled=false;steps();if(!state.upload)goStep(0,false);else renderReview();if(failure&&!(failure.code==='compute'&&Compute.explain($('startError'),failure)))routeStartError(failure.message);}
  };
  $('cropForm').onsubmit=async e=>{
    e.preventDefault();const c=uploads.crop;if(c.busy)return;showError(c.error,'');
    if(!c.files.length){showError(c.error,'Choose CT and matching RTSTRUCT files first.');return;}
    const margin=$('cropMargin').valueAsNumber;if(!Number.isFinite(margin)||margin<0){showError(c.error,'Margin must be finite and non-negative.');return;}
    uploadBusy(c,true);$('cropSubmit').disabled=true;$('cropMargin').disabled=true;$('cropKeepUids').disabled=true;
    try{const base=await uploadSession(c),form=new FormData();form.append('margin_mm',String(margin*10));form.append('keep_uids',String($('cropKeepUids').checked));uploadStatus(c,'Upload complete. Queueing CPU crop…');
      const result=(await uploadRequest(base+'/prostate-sbrt-crop',{method:'POST',body:form})).body;rememberJob(result.id);uploadStatus(c,'CPU crop queued. Follow progress in Jobs.');c.session=null;c.files=[];c.selection.textContent='No files selected';$('jobNotice').textContent='CPU crop queued.';$('jobNotice').hidden=false;location.hash='jobs';pollJobs();
    }catch(error){if(error.status===404)c.session=null;showError(c.error,error.message);}
    finally{uploadBusy(c,false);$('cropSubmit').disabled=false;$('cropMargin').disabled=false;$('cropKeepUids').disabled=false;}
  };
  let remembered=[];try{const saved=JSON.parse(localStorage.getItem('dicomJobs')||'[]');if(Array.isArray(saved))remembered=saved.filter(x=>typeof x==='string'&&/^[A-Za-z0-9-]+$/.test(x));}catch(_){}
  function rememberJob(id){remembered=[id,...remembered.filter(x=>x!==id)].slice(0,100);try{localStorage.setItem('dicomJobs',JSON.stringify(remembered));}catch(_){} }
  const jobRows=new Map(),jobData=new Map(),newJobs=new Set(),deletedJobs=new Set();let polling=false;
  function updateJob(j){
    let row=jobRows.get(j.id);if(!row){row=$('jobTemplate').content.firstElementChild.cloneNode(true);row.dataset.job=j.id;jobRows.set(j.id,row);row.querySelector('[data-field=retry]').onclick=()=>retryJob(j.id,row);}
    const field=name=>row.querySelector(`[data-field="${name}"]`),busy=!TERMINAL.has(j.status),models=j.models||[],total=j.model_total||models.length,pct=jobProgress(j).percent;
    updateText(field('title'),jobTitle(j,reportTask()));row.classList.toggle('is-new',newJobs.has(j.id));row.dataset.batch=j.batch_id||j.id;
    field('title').href=field('open').href='#jobs/'+encodeURIComponent(j.id);
    const elapsed=(busy?Date.now()/1000:(j.finished||j.completed||j.updated||j.created))-j.created;
    updateText(field('meta'),`${new Date(j.created*1000).toLocaleString()} · ${busy?'Elapsed':'Duration'} ${duration(elapsed)} · ${j.batch_size>1?`Series ${j.batch_index} of ${j.batch_size} · `:''}${j.id}`);
    updateText(field('status'),humanize(cancelling(j)?'cancelling':j.status));field('status').className='pill '+(TERMINAL.has(j.status)||['processing','transferring','retrieving','queued'].includes(j.status)?j.status:'');
    const stage=jobProgress(j,undefined,modelTitle),hasStage=stage.activeStage;updateText(field('stage'),hasStage?[stage.text,stage.stageTime,stage.warning||stage.last].filter(Boolean).join(' · '):'');field('stage').classList.toggle('stall-warning',Boolean(stage.warning));field('detail').hidden=hasStage;
    updateText(field('models'),models.map(modelTitle).join(' · '));updateText(field('detail'),titledDetail(j,modelTitle));
    field('progressWrap').hidden=!busy&&pct===null;if(pct===null)field('progress').removeAttribute('value');else field('progress').value=pct;
    const progress=[];if(j.model_index&&total)progress.push(`Model ${j.model_index} of ${total}`);else if(busy&&total)progress.push(`${counted(total,'model')} queued`);
    if(j.total_bytes&&(j.status==='transferring'||j.status==='retrieving'))progress.push(`${formatBytes(j.transferred_bytes||0)} / ${formatBytes(j.total_bytes)}`);
    if(pct!==null)progress.push(`${Math.round(pct)}%`);updateText(field('progressText'),progress.join(' · '));
    field('report').hidden=!j.report_status;updateText(field('report'),reportStatusText(j,reportTask()));
    field('errors').hidden=!j.error;updateText(field('error'),j.error||'');
    field('download').hidden=!hasResults(j);field('download').href=`/api/v1/jobs/${encodeURIComponent(j.id)}/result`;
    const hasReport=j.status==='complete'&&['generated','not_generated'].includes(j.report_status);
    field('viewReport').hidden=!hasReport;field('viewReport').href=`/jobs/${encodeURIComponent(j.id)}/report`;
    field('reportJson').hidden=!hasReport;field('reportJson').href=`/api/v1/jobs/${encodeURIComponent(j.id)}/report`;
    field('retry').hidden=!canRetry(j);return row;
  }
  async function pollJobs(){
    if(polling)return;polling=true;let summaries=[],listSucceeded=false;
    try{try{const result=await request('/api/v1/jobs');summaries=result.jobs;listSucceeded=true;showError($('jobsError'),'');}catch(error){showError($('jobsError'),'Could not refresh jobs: '+error.message);summaries=remembered.map(id=>({id}));}
      let next=0,failed=0;const jobs=[];
      await Promise.all(Array.from({length:Math.min(4,summaries.length)},async()=>{while(next<summaries.length){const summary=summaries[next++];try{const j=await request('/api/v1/jobs/'+encodeURIComponent(summary.id));if(!deletedJobs.has(j.id))jobData.set(j.id,j);jobs.push(j);}catch(error){if(error.status===404)continue;failed++;if(jobData.has(summary.id))jobs.push(jobData.get(summary.id));}}}));
      const grouped=groupBatchJobs(jobs.filter(j=>!deletedJobs.has(j.id)));jobs.splice(0,jobs.length,...grouped);const present=new Set(jobs.map(j=>j.id));
      if(listSucceeded){for(const [id,row] of jobRows){if(!present.has(id)){row.remove();jobRows.delete(id);jobData.delete(id);}}}
      if(failed)showError($('jobsError'),`${failed} job detail request${failed===1?'':'s'} failed. Retained rows may be out of date; the next refresh will retry.`);
      if(jobs.length){$('jobs').querySelector('.empty')?.remove();jobs.forEach((j,i)=>{const row=updateJob(j),current=$('jobs').children[i];if(current!==row)$('jobs').insertBefore(row,current||null);});}
      else if(listSucceeded&&!failed&&!jobRows.size)$('jobs').innerHTML='<p class="empty panel">No jobs yet. Start with a study in New job.</p>';
      const count=jobCount(listSucceeded?summaries.filter(j=>!deletedJobs.has(j.id)):jobs);updateText($('jobCount'),count.text);$('jobCount').setAttribute('aria-label',count.label);
      if(detailId)refreshDetail();
    }finally{polling=false;}
  }
  async function retryJob(id,row){const button=row.querySelector('[data-field=retry]'),error=row.querySelector('[data-field=retryError]');button.disabled=true;showError(error,'');try{await request(`/api/v1/jobs/${encodeURIComponent(id)}/retry`,{method:'POST'});await pollJobs();}catch(e){Compute.explain(error,e);}finally{button.disabled=false;}}
  $('refreshJobs').onclick=pollJobs;
  let clearTargets;
  function hideTargets(){
    clearTargets?.();
    clearTargets = null;
    $('targetsTab').hidden = true;
    if (!$('targetsPanel').hidden) selectResultTab('report');
  }
  function selectResultTab(name, focus=false){
    if(name === 'targets' && !clearTargets && !$('targetsTab').hidden){
      const id = detailId;
      clearTargets = GuidelineTargets.mount($('targetsContent'), id, buildId => {
        if (id !== detailId || !jobViewer) return;
        detailInfo = null;
        $('structuresContent').textContent = 'Loading structures…';
        const viewer = jobViewer;
        viewer.load('/api/v1/jobs/' + encodeURIComponent(id) + '/viewer', false, buildId).then(() => {
          if (viewer === jobViewer && !viewer.info && !viewer.el('error').hidden) renderStructures();
        });
        if (buildId) selectResultTab('structures', true);
      }, name => meta({name}).title, name => modelToRunNote(state.catalog, name));
    }
    document.querySelectorAll('[data-result-tab]').forEach(button=>{
      const selected=button.dataset.resultTab===name;button.setAttribute('aria-selected',String(selected));button.tabIndex=selected?0:-1;
      $(button.getAttribute('aria-controls')).hidden=!selected;if(selected&&focus)button.focus();
    });
    // Leaving a long plan part-way down would show the end of the next panel.
    const side=document.querySelector('.results-side');if(side.getBoundingClientRect().top<0)side.scrollIntoView();
  }
  document.querySelectorAll('[data-result-tab]').forEach(button=>{
    button.onclick=()=>selectResultTab(button.dataset.resultTab);
    button.onkeydown=e=>{
      const names=[...document.querySelectorAll('[data-result-tab]')].filter(b=>!b.hidden).map(b=>b.dataset.resultTab);
      const i=names.indexOf(button.dataset.resultTab), count=names.length;
      let next;if(e.key==='ArrowRight')next=(i+1)%count;else if(e.key==='ArrowLeft')next=(i+count-1)%count;else if(e.key==='Home')next=0;else if(e.key==='End')next=count-1;else return;
      e.preventDefault();selectResultTab(names[next],true);
    };
  });
  let detailRequest=0, deleting=false;
  async function refreshDetail(){
    const id=detailId,token=detailToken,serial=++detailRequest;if(!id)return;
    try{
      const job=await request(`/api/v1/jobs/${encodeURIComponent(id)}`);
      if(token!==detailToken||serial!==detailRequest)return;
      jobData.set(id,job);showError($('jobDetailError'),'');
      const models=job.models||[];
      updateText($('jobDetailTitle'),jobTitle(job,reportTask(),true));
      updateText($('jobDetailMeta'),`${id} · ${job.batch_size>1?`Series ${job.batch_index} of ${job.batch_size} · `:''}${new Date(job.created*1000).toLocaleString()} · ${models.map(modelTitle).join(' · ')}`);
      let siblings=job.batch_size>1?groupBatchJobs([...jobData.values()].filter(j=>j.batch_id===job.batch_id)):[];
      if(job.batch_size>1&&siblings.length<job.batch_size){
        try{
          const batch=await request(`/api/v1/jobs?batch_id=${encodeURIComponent(job.batch_id)}`);
          siblings=groupBatchJobs(batch.jobs.filter(j=>j.batch_id===job.batch_id));
        }catch(_){/* Keep links already available; the next refresh retries. */}
        if(token!==detailToken||serial!==detailRequest)return;
      }
      $('batchSiblings').hidden=!siblings.length;
      updateLinks($('batchSiblings'),siblings.map(j=>`<a class="chip" href="#jobs/${encodeURIComponent(j.id)}" ${j.id===id?'aria-current="page"':''}>${esc(jobTitle(j,reportTask()))} · ${esc(humanize(j.status))}</a>`).join(''));
      updateText($('jobDetailStatus'),humanize(cancelling(job)?'cancelling':job.status));$('jobDetailStatus').className='pill '+(TERMINAL.has(job.status)||['queued','processing','retrieving','transferring'].includes(job.status)?job.status:'');
      const progress=jobProgress(job,undefined,modelTitle);
      $('jobDetailProgress').textContent=[progress.text,progress.elapsed,progress.stageTime,progress.last,transferText(job)].filter(Boolean).join(' · ');
      if(progress.percent!==null)$('jobDetailBar').value=progress.percent;else $('jobDetailBar').removeAttribute('value');
      $('jobDetailBar').hidden=TERMINAL.has(job.status);
      $('jobDetailStall').hidden=!progress.warning;updateText($('jobDetailStall'),progress.warning||'');
      $('jobDetailModels').replaceChildren(...modelChecklist(job,undefined,modelTitle).map(item=>{
        const li=document.createElement('li');li.textContent=item.text;li.title=item.name;li.dataset.status=item.status;return li;
      }));
      const place=[TERMINAL.has(job.status)?'':Compute.placeText(job),(job.detail||'').includes(job.compute_note)?'':titledDetail({...job,detail:job.compute_note},modelTitle)].filter(Boolean).join(' ');
      $('jobDetailCompute').textContent=place;$('jobDetailCompute').hidden=!place;
      $('cancelJob').hidden=TERMINAL.has(job.status)||job.status==='staging'||Boolean(job.tool);$('cancelJob').disabled=cancelling(job);
      if($('cancelDialog').open&&TERMINAL.has(job.status))$('cancelDialog').close();
      $('jobDetailLiveLog').hidden=!job.current_task;
      if($('jobDetailLiveLog').open)refreshLiveLog(job,token);
      updateText($('jobDetailReportStatus'),reportStatusText(job,reportTask()));
      $('jobDetailErrors').hidden=!job.error;updateText($('jobDetailFailure'),job.error||'');
      $('retryDetail').hidden=!canRetry(job);$('deleteJob').disabled=deleting||!canDeleteJob(job);
      $('deleteJob').title=canDeleteJob(job)?'Delete job and its files':'Deletion is available after the job stops running';
      if($('deleteDialog').open)$('confirmDelete').disabled=deleting||!canDeleteJob(job);
      $('jobResults').hidden=!hasResults(job);
      if (job.status === 'complete' && !job.tool) $('targetsTab').hidden = false;
      else hideTargets();
      ReportDraft.show($('reportDraft'), job, request);
      if(hasResults(job)&&!detailLoaded&&!detailLoading)loadResults(job,token);
      if(!hasResults(job)&&detailLoaded){detailLoaded=false;jobViewer?.destroy();jobViewer=null;}
    }catch(error){if(token===detailToken&&serial===detailRequest){showError($('jobDetailError'),`Could not load this job: ${error.message}`);$('deleteJob').disabled=true;}}
  }
  let logRequest=0;
  async function refreshLiveLog(job,token){
    const serial=++logRequest;
    if(!job.current_task)return;
    try{
      const result=await request(`/api/v1/jobs/${encodeURIComponent(job.id)}/log?task=${encodeURIComponent(job.current_task)}&lines=40`);
      if(token!==detailToken||serial!==logRequest)return;
      $('jobDetailLog').textContent=result.lines.join('\n')||'Waiting for task log…';
    }catch(error){if(token===detailToken&&serial===logRequest)$('jobDetailLog').textContent='Log unavailable: '+error.message;}
  }
  $('jobDetailLiveLog').ontoggle=()=>{const job=jobData.get(detailId);if($('jobDetailLiveLog').open&&job)refreshLiveLog(job,detailToken);};
  async function loadResults(job,token){
    detailLoading=true;detailReport=null;detailInfo=null;
    const base=`/api/v1/jobs/${encodeURIComponent(job.id)}`;
    $('reportContent').textContent='Loading report…';$('structuresContent').textContent='Loading structures…';$('reportDownloads').hidden=true;showError($('downloadError'),'');
    $('resultDownload').href=base+'/result';$('jsonDownload').href=base+'/report';$('htmlDownload').href=base+'/report/html';
    jobViewer?.destroy();jobViewer=new DicomUI.Viewer($('jobViewer'),{overlays:true,modelTitle,onMetadata:info=>{
      if(token!==detailToken)return;detailInfo=info;renderStructures();
    }});
    const [metadata,report]=await Promise.allSettled([jobViewer.load(base+'/viewer'),request(base+'/report')]);
    if(token!==detailToken)return;
    detailInfo=metadata.status==='fulfilled'?(jobViewer.info||metadata.value):null;
    if(report.status==='fulfilled'){
      detailReport=report.value;$('reportDownloads').hidden=false;
      $('reportContent').innerHTML=`<p class="report-link"><a href="/jobs/${encodeURIComponent(job.id)}/report" target="_blank" rel="noopener">Open full report ↗</a></p>`+reportMarkup(detailReport);
    }else{
      const expected=detailInfo?.report||job.report_status||(job.models||[]).includes(reportTask());
      $('reportContent').textContent=expected?`Report unavailable: ${report.reason.message}. Use Refresh to retry.`:'No AI report was requested for this job.';
    }
    renderStructures();detailLoaded=true;detailLoading=false;
  }
  function renderStructures(){
    if(!detailInfo){$('structuresContent').textContent='Structure metadata is unavailable. Use Refresh to retry. Downloads remain available.';return;}
    if(detailInfo.contours_state==='failed'){$('structuresContent').textContent=`Contours unavailable: ${detailInfo.contours_error}`;return;}
    if(detailInfo.contours_ready===false){$('structuresContent').textContent='Contours loading…';return;}
    const content = $('structuresContent');
    const table = document.createElement('table');
    const header = table.createTHead().insertRow();
    for (const title of ['Structure set','ROI','Slice range (index)','Approx. mL']) {
      const cell = document.createElement('th');
      cell.textContent = title;
      header.append(cell);
    }
    const body = table.createTBody();
    for (const set of detailInfo.structure_sets) {
      const addSet = row => {
        const cell = row.insertCell();
        cell.textContent = set.build_id ? set.label : modelTitle(set.model);
        if (!set.build_id) cell.title = set.model;
      };
      if (set.overlay_status === 'failed') {
        const row = body.insertRow();
        addSet(row);
        const message = row.insertCell();
        message.colSpan = 3;
        message.className = 'target-warning';
        message.textContent = 'Overlay failed';
        continue;
      }
      for (const roi of set.rois) {
        const matches = set.build_id ? [] : (detailReport?.segmentation_summary || [])
          .filter(s => s.model === set.model).flatMap(s => s.rois || []).filter(r => r.name === roi.name);
        const volume = matches.length === 1 ? matches[0].approx_volume_ml : null;
        const row = body.insertRow();
        addSet(row);
        const cell = row.insertCell();
        cell.textContent = DicomUI.roiLabel(roi);
        if (roi.partial || roi.small || roi.exchanged) cell.className = 'target-warning';
        row.insertCell().textContent = roi.slices.length ? roi.slices[0] + '–' + roi.slices.at(-1) : 'No matching slices';
        row.insertCell().textContent = Number.isFinite(volume) ? volume : '—';
      }
    }
    if (!body.rows.length) { content.textContent = 'No RTSTRUCT structures are available for this job.'; return; }
    const wrapper = document.createElement('div');
    wrapper.className = 'table-scroll';
    wrapper.append(table);
    content.replaceChildren(wrapper);
  }
  $('refreshDetail').onclick=()=>{detailLoaded=false;refreshDetail();};
  $('retryDetail').onclick=async()=>{
    const id=detailId,token=detailToken;$('retryDetail').disabled=true;showError($('retryDetailError'),'');
    try{await request(`/api/v1/jobs/${encodeURIComponent(id)}/retry`,{method:'POST'});if(token===detailToken){detailLoaded=false;refreshDetail();}pollJobs();}
    catch(error){if(token===detailToken)Compute.explain($('retryDetailError'),error);}
    finally{$('retryDetail').disabled=false;}
  };
  $('markdownDownload').onclick=()=>{
    if(!detailReport)return;
    const url=URL.createObjectURL(new Blob([reportMarkdown(detailReport)],{type:'text/markdown;charset=utf-8'}));
    const link=document.createElement('a');link.href=url;link.download=`${detailId}-report.md`;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  };
  $('cancelJob').onclick=()=>{showError($('cancelError'),'');$('cancelDialog').dataset.job=detailId;$('confirmCancel').disabled=false;$('cancelDialog').showModal();};
  $('confirmCancel').onclick=async()=>{
    $('confirmCancel').disabled=true;
    try{await request(`/api/v1/jobs/${encodeURIComponent($('cancelDialog').dataset.job)}/cancel`,{method:'POST'});$('cancelDialog').close();await refreshDetail();pollJobs();$('jobDetailTitle').focus();}
    catch(error){showError($('cancelError'),error.message);$('confirmCancel').disabled=false;}
  };
  $('deleteJob').onclick=()=>{
    if(!canDeleteJob(jobData.get(detailId)))return;
    $('deleteIdentity').textContent=detailId;$('deleteDialog').dataset.job=detailId;showError($('deleteError'),'');$('confirmDelete').disabled=false;$('deleteDialog').showModal();
  };
  $('deleteDialog').addEventListener('cancel',e=>{if(deleting)e.preventDefault();});
  $('confirmDelete').onclick=async()=>{
    const id=$('deleteDialog').dataset.job;if(deleting||!canDeleteJob(jobData.get(id)))return;
    deleting=true;$('confirmDelete').disabled=true;$('cancelDelete').disabled=true;$('deleteJob').disabled=true;
    try{
      await request(`/api/v1/jobs/${encodeURIComponent(id)}`,{method:'DELETE'});
      deletedJobs.add(id);jobRows.get(id)?.remove();jobRows.delete(id);jobData.delete(id);remembered=remembered.filter(value=>value!==id);
      try{localStorage.setItem('dicomJobs',JSON.stringify(remembered));}catch(_){}
      $('deleteDialog').close();$('jobNotice').textContent=`Deleted job ${id} and its files.`;$('jobNotice').hidden=false;location.hash='jobs';pollJobs();
    }catch(error){showError($('deleteError'),error.message);}
    finally{deleting=false;$('cancelDelete').disabled=false;$('confirmDelete').disabled=false;if(detailId)refreshDetail();}
  };
  async function refreshHealth(){
    try{const h=await request('/api/v1/health'),worker=workerStatus(h);state.health=h;
      updateText($('health'),worker.text);$('health').className='health pill '+worker.level;$('version').textContent=h.version||state.config?.version||'';
      if(state.step===3){const crop=cropAvailable();$('postprocessPanel').hidden=!crop;if(!crop)$('prostatePostprocess').checked=false;}
    }catch(error){$('health').textContent=Compute.say('Worker status unavailable');$('health').className='health pill bad';}
  }
  async function loadConfig(){
    try{state.config=await request('/api/v1/config');const c=state.config;if(Number.isFinite(c.retention_hours))$('retention').textContent=`Uploads and results are deleted automatically after ${c.retention_hours} hours.`;
      if(Number.isFinite(c.max_upload_bytes))$('uploadLimit').textContent=`Maximum upload: ${formatBytes(c.max_upload_bytes)}. After a lost connection the upload continues where it stopped.`;
      if(c.version)$('version').textContent=c.version;
      Compute.init(c,{request,changed:()=>{refreshHealth();loadCatalog();}});
    }catch(_){/* Older servers keep the explicit configured-retention fallback. */}
  }
  async function initialize(){
    setArea(location.hash.slice(1));steps();resetPrompt();pollJobs();loadConfig().then(refreshHealth);
    try{state.metadata=await request('/static/ui-catalog.json');if(jobViewer?.info){jobViewer.renderROIs();renderStructures();}}catch(_){/* Explicit classification and title fallbacks remain available offline. */}
    loadCatalog();
  }
  initialize();setInterval(pollJobs,4000);setInterval(refreshHealth,30000);
}
if(typeof module!=='undefined'&&module.exports)module.exports={GuidelineTargets,uploadUnits,AdminSettings,nodalSections,regionPreset,promptSuggestions,insertPromptSuggestion,roleCandidates,reviewedRole,roleChoicesForSubmit,taskRoleReason,roleOptionLabel,jobProgress,modelChecklist,transferText,jobCount,workerStatus,preselectSeries,defaultSelection,seriesPlan,batchBlockedReason,jobTitle,groupBatchJobs,hasResults,canRetry,cancelling,defaultModels,modelToRunNote,presentation,executesRemotely,supports,matchingCTSeries,pairedCT,validateGtrcOptions,blockedReason,cropSupported,validatePrompt,structureInfo,humanize,safeReference,primarySelection,canDeleteJob,reportMarkdown,reportMarkup,licenceBadges,counted,reportStatusText,isReportSection,GROUPS};
