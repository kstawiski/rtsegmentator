'use strict';
// Run runUiBrowserChecks(iframe) in a same-origin harness that serves the real UI
// with ui_fixture.js loaded before app.js. No inference or patient data is used.
async function runUiBrowserChecks(frame) {
  const results=[],win=frame.contentWindow,doc=win.document,$=id=>doc.getElementById(id);
  const assert=(value,message)=>{if(!value)throw Error(message);results.push(message);};
  const settle=()=>new Promise(r=>setTimeout(r,100));
  async function waitFor(test){for(let i=0;i<100;i++){if(test())return;await settle();}throw Error('Timed out waiting for UI');}
  await waitFor(()=>$('catalogStatus').textContent==='');
  const transfer=new win.DataTransfer();transfer.items.add(new win.File(['synthetic'], 'synthetic.dcm'));
  $('files').files=transfer.files;$('files').dispatchEvent(new win.Event('change'));
  await waitFor(()=>!$('seriesStep').hidden);
  assert($('selection').textContent.startsWith('1 file ·'),'Upload count uses singular file');
  const selectedSeries=()=>[...doc.querySelectorAll('#series input:checked')].map(input=>input.value);
  assert(selectedSeries().join(',')==='synthetic-ct,synthetic-mr','CT and MR preselected; 3-image localiser excluded');
  assert($('seriesCount').textContent==='2 of 3 series selected','Selection count covers all inspected series');
  $('clearSeries').click();assert(selectedSeries().length===0,'Clear removes every selected series');
  $('toModels').click();assert(!$('seriesError').hidden&&$('modelsStep').hidden,'Continue requires at least one selected series');
  $('selectAllSeries').click();assert(selectedSeries().length===3,'Select all CT and MR includes the localiser on explicit request');
  doc.querySelector('input[value="synthetic-localiser"]').click();
  const ctCheckbox=doc.querySelector('input[value="synthetic-ct"]');ctCheckbox.focus();ctCheckbox.click();
  assert(doc.activeElement.value==='synthetic-ct','Checkbox keeps keyboard focus after selection changes');
  doc.activeElement.click();
  const beforePreview=selectedSeries().join(',');
  doc.querySelector('[data-preview="2"]').focus();doc.activeElement.click();await settle();
  assert(doc.activeElement.dataset.preview==='2','Preview button keeps keyboard focus');
  assert(selectedSeries().join(',')===beforePreview,'Preview does not change processing selection');
  assert(doc.querySelector('[data-series-index="2"]').classList.contains('is-previewed'),'Preview card visibly marked');
  $('toModels').click();await settle();
  assert($('selectionCount').textContent==='4 models selected','CT/MR defaults select four models');
  assert($('modelsSummary').textContent==='4 models selected','Step summary shows four models');
  assert($('segmentAction').checked&&!$('reportAction').checked,'Segmentation starts selected; report remains unticked');
  assert(!$('catalogPicker').hidden,'Full catalogue visible without another action');
  assert([...doc.querySelectorAll('.model-group')].every(group=>group.open),'Every catalogue group starts expanded');
  assert(!doc.querySelector('input[value="synthetic_unavailable"]'),'Unavailable catalogue models hidden by default');
  $('showUnavailable').checked=true;$('showUnavailable').dispatchEvent(new win.Event('change'));await settle();
  assert(doc.querySelector('input[value="synthetic_unavailable"]').disabled,'Show unavailable reveals the model with selection disabled');
  $('showUnavailable').checked=false;$('showUnavailable').dispatchEvent(new win.Event('change'));await settle();
  assert(doc.querySelector('input[value="synthetic_prompt"]').disabled,'Interactive model disabled for multiple series');
  assert($('modelGroups').textContent.includes('Select a single series to use interactive models'),'Interactive gating reason shown');
  $('toReview').click();await settle();
  assert(doc.querySelectorAll('[data-plan-series]').length===2,'Review shows one plan per selected series');
  assert([...doc.querySelectorAll('[data-plan-series]')].every(card=>card.querySelectorAll('li').length===2),'Each default plan contains two compatible models');
  assert($('reviewContent').textContent.includes('117 structures'),'Review uses the same derived structure count as the model cards');
  assert($('startJob').textContent==='Start 2 jobs · 4 model runs'&&!$('startJob').disabled,'Start names job and model-run counts');
  doc.querySelector('[data-back="2"]').click();await settle();
  doc.querySelector('input[value="heart_key_task"]').click();
  doc.querySelector('[data-back="1"]').click();doc.querySelector('input[value="synthetic-mr"]').click();
  $('toModels').click();await settle();
  assert($('selectionCount').textContent==='5 models selected','Changing series preserves an edited model selection');
  $('restoreDefaults').click();assert($('selectionCount').textContent==='2 models selected','Restore defaults follows the current CT-only selection');
  doc.querySelector('[data-back="1"]').click();doc.querySelector('input[value="synthetic-mr"]').click();$('toModels').click();await settle();
  assert($('selectionCount').textContent==='4 models selected','Series changes update defaults again after restore');
  $('clearModels').click();doc.querySelector('input[value="total"]').click();$('toReview').click();await settle();
  assert($('startJob').disabled&&doc.querySelector('[data-plan-series="synthetic-mr"]').textContent.includes('No compatible model'),'A series with no compatible model blocks Start and explains why');
  doc.querySelector('[data-back="2"]').click();$('restoreDefaults').click();await settle();
  const tray=()=>doc.querySelector('.selection-tray').getBoundingClientRect();
  const visible=el=>{const r=el.getBoundingClientRect();return r.top>=0&&r.bottom<=tray().top&&r.right<=win.innerWidth;};
  for(const width of [1280,1024,1440]){
    frame.style.width=width+'px';await settle();
    $('restoreDefaults').scrollIntoView({block:'end'});await settle();
    assert(visible($('restoreDefaults')),`Restore defaults is reachable above tray at ${width}x800`);
    $('clearModels').scrollIntoView({block:'end'});await settle();
    assert(visible($('clearModels')),`Final action is reachable above tray at ${width}x800`);
  }
  frame.style.width='1280px';await settle();
  $('modelSearch').value='heart_key_task';$('modelSearch').dispatchEvent(new win.Event('input'));await settle();
  assert($('modelResults').textContent.startsWith('1 model shown'),'Filtered result count uses singular model');
  assert(doc.querySelector('.group-count').textContent==='1 model','Group count uses singular model');
  assert($('modelGroups').textContent.includes('Licence key required'),'Commercial TotalSegmentator flag shows licence key badge');
  $('modelSearch').value='nv_segment';$('modelSearch').dispatchEvent(new win.Event('input'));await settle();
  const row=name=>doc.querySelector(`input[value="${name}"]`).closest('.model-row');
  assert(row('nv_segment_ct_auto').querySelector('summary').textContent==='117 structures · details','Model card uses the derived structure count');
  const details=row('nv_segment_ctmr_ct_body').querySelector('details');details.open=true;
  assert(details.querySelector('.structures').textContent.split(', ').length===117,'Expanded card contains the full generated structure list');
  assert(details.querySelector('.structure-note').textContent==='Only structures found in the scan are written to the RTSTRUCT.','Expanded card explains scan-dependent omissions');
  details.open=false;

  assert(!row('nv_segment_ct_auto').querySelector('.badge.license'),'NV-Segment-CT has no restriction badge');
  assert(row('nv_segment_ct_auto').textContent.includes('NVIDIA Open Model License.'),'Permissive licence note remains in details');
  assert(row('nv_segment_ctmr_ct_body').querySelector('.badge.license').textContent==='Non-commercial weights','CTMR has non-commercial badge');
  $('modelSearch').value='';$('modelSearch').dispatchEvent(new win.Event('input'));await settle();
  const initialHeight=tray().height;
  for(const input of doc.querySelectorAll('input[name=models]'))if(!input.checked&&!input.disabled)input.click();
  await settle();assert(tray().height>initialHeight,'Multiple selected names expand tray');
  for(const width of [1024,1280,1440]){
    frame.style.width=width+'px';await settle();
    $('clearModels').scrollIntoView({block:'end'});await settle();
    assert(visible($('clearModels')),`Wrapped selection reserves enough room at ${width}x800`);
    const reserved=parseFloat(win.getComputedStyle($('modelsStep')).paddingBottom);
    assert(reserved>=tray().height+14,`Reserved space tracks measured tray at ${width}px`);
  }
  $('clearModels').focus();$('modelSearch').focus();await settle();assert(visible($('modelSearch')),'Keyboard focus can scroll above tray');
  $('toReview').click();await settle();assert(!$('reviewStep').hidden,'Review remains accessible');
  assert(parseFloat(win.getComputedStyle(doc.documentElement).scrollPaddingBottom)===0,'Tray reservation clears when leaving selection');
  assert($('reviewWarnings').textContent.includes('require a licence key'),'Review explains licence key requirement');
  assert($('reviewWarnings').textContent.includes('non-commercial weights'),'Review explains non-commercial weights');
  doc.querySelector('[data-back="2"]').click();await settle();$('restoreDefaults').click();$('toReview').click();await settle();
  $('startJob').click();await waitFor(()=>win.location.hash==='#jobs');
  await waitFor(()=>doc.querySelectorAll('[data-batch="synthetic-batch"]').length===2);
  assert(win.uiBatchRequests.length===1,'One request creates all selected series jobs');
  assert(win.uiBatchRequests[0].keys.join(',')==='synthetic-ct,synthetic-mr'&&win.uiBatchRequests[0].models.length===4,'Batch request contains two series and four defaults');
  assert($('jobNotice').textContent==='2 jobs queued from one upload; they run one after another','Batch notice explains sequential execution');
  const jobOrder=[...doc.querySelectorAll('[data-job]')].map(row=>row.dataset.job);
  assert(jobOrder[0]==='qa-batch-0'&&jobOrder[1]==='qa-batch-1'&&jobOrder[2]==='qa-unrelated','Batch rows stay together in series order, newest batch first');
  assert(doc.querySelector('[data-job="qa-batch-1"]').textContent.includes('Series 2 of 2'),'Batch row includes series position');
  assert(doc.querySelectorAll('.job.is-new').length===2,'New batch jobs highlighted');
  const runningBatch=doc.querySelector('[data-job="qa-batch-0"]'),queuedBatch=doc.querySelector('[data-job="qa-batch-1"]');
  assert(runningBatch.querySelector('[data-field=title]').textContent==='Synthetic CT · CT','Running batch title preserves series metadata');
  assert(runningBatch.querySelector('[data-field=stage]').textContent.includes('43/117 structures'),'Running batch card shows stage and progress');
  assert(queuedBatch.querySelector('[data-field=detail]').textContent==='Queued behind 1 earlier job','Queued sibling has singular queue wording');
  const highlight=win.getComputedStyle(runningBatch);
  assert(highlight.outlineStyle==='none'&&highlight.borderLeftWidth==='4px','New job uses one border highlight without an outline');
  win.location.hash='jobs/qa-batch-0';await waitFor(()=>$('batchSiblings').querySelectorAll('a').length===2);
  assert($('batchSiblings').textContent.includes('Synthetic MR')&&$('batchSiblings').textContent.includes('Queued'),'Sibling links show series and status');
  await waitFor(()=>$('jobDetailProgress').textContent.includes('43/117 structures'));
  assert(Math.abs($('jobDetailBar').value-100*43/117)<.01,'Running batch detail has a determinate progress bar');
  assert($('jobDetailModels').textContent.includes('Whole-body organs · TotalSegmentator · running')&&$('jobDetailModels').textContent.includes('Body organs · NV-Segment-CTMR (CT) · waiting'),'Running batch detail shows model checklist with sibling links');
  $('jobDetailLiveLog').open=true;await waitFor(()=>$('jobDetailLog').textContent.includes('Synthetic task log'));
  assert($('jobDetailLog').textContent.includes('43'),'Running batch live log is available');
  win.location.hash='jobs/qa-batch-1';await waitFor(()=>$('jobDetailProgress').textContent.includes('Queued behind 1 earlier job'));
  assert($('batchSiblings').querySelectorAll('a').length===2,'Queued sibling retains batch navigation');
  win.location.hash='jobs';await waitFor(()=>!$('jobsPage').hidden);await settle();
  const earlier=doc.querySelector('[data-job="qa-earlier"] [data-field=report]');
  assert(earlier.textContent==='AI report: not run (an earlier step failed)','Jobs list distinguishes report not run');
  assert(doc.querySelector('[data-job="qa-report"] [data-field=report]').textContent.startsWith('AI report: Failed'),'Jobs list preserves actual report failure');
  assert(doc.querySelector('[data-job="qa-active"] [data-field=stage]').textContent.includes('43/117 structures'),'Jobs list shows current task stage and counts');
  win.location.hash='jobs/qa-active';await waitFor(()=>$('jobDetailProgress').textContent.includes('43/117 structures'));
  assert($('jobDetailProgress').textContent.includes('last activity'),'Status panel shows activity age');
  assert(Math.abs($('jobDetailBar').value-100*43/117)<.01,'Stage progress bar is determinate');
  assert($('jobDetailModels').textContent.includes('✓ Whole-body organs · TotalSegmentator · done · 2m 0s'),'Completed model shows duration');
  assert($('jobDetailModels').textContent.includes('Whole-body organs · NV-Segment-CT · running'),'Checklist identifies running model');
  assert($('jobDetailModels').textContent.includes('CT draft report · NV-Reason-CT · waiting'),'Checklist identifies waiting model');
  $('jobDetailLiveLog').open=true;await waitFor(()=>$('jobDetailLog').textContent.includes('Synthetic task log'));
  assert($('jobDetailLog').textContent.includes('<no markup>')&&!$('jobDetailLog').children.length,'Live log is shown as plain text');
  win.location.hash='jobs/qa-earlier';await waitFor(()=>$('jobDetailReportStatus').textContent.includes('not run'));
  assert($('jobDetailReportStatus').textContent===earlier.textContent,'Job detail and list use the same not-run wording');
  const fixtureFetch = win.fetch;
  let legacyArchive = false;
  const responsibility = 'The clinical decision on every structure remains with the clinician.';
  const note = (text, locator) => ({text,rule_refs:[{locator}]});
  const capture = async (id, element) => {
    if (!window.captureTarget) return;
    element.setAttribute('data-capture',id);
    await window.captureTarget(id);
    element.removeAttribute('data-capture');
  };
  win.fetch = async (url, options) => {
    const response = await fixtureFetch(url,options);
    if (legacyArchive && String(url).endsWith('/targets/synthetic-build') && options?.method !== 'DELETE') {
      const saved = await response.json();
      delete saved.verification_status;
      saved.plan.warnings = [{code:'evidence_verification_invalid'}];
      saved.plan.evidence_verification = {status:'absent',warning:'Invalid verification record'};
      return new win.Response(JSON.stringify(saved));
    }
    if (!String(url).includes('/targets/plan') && !String(url).endsWith('/protocols')) return response;
    const data = await response.json();
    if (Array.isArray(data)) {
      data[0].facts.push({key:'private_colour',kind:'clinical',question:'Which colour?',type:'enum',
        values:['test_red','no_label'],labels:{test_red:'Red sample'}},
        {key:'private_set',kind:'clinical',question:'Which markings?',type:'enum_set',
          values:['test_line'],labels:{test_line:'Solid line'}});
      data.push({...data[0],id:'organs',title:'Synthetic organs',facts:[],parameters:[],supplied_sources:[]});
    } else if (win.targetPreview.protocol_id==='organs') {
      Object.assign(data.plan,{title:'Synthetic organs',volumes:[],organs_at_risk:{
        region:{name:'Test organ',status:'included',state:'to be drawn manually',
          rules_not_executed:[{reason:'Draw the outline.'}]},
        copy:{name:'Sample',status:'included',state:'included',executed_steps:['Copy test_input to Sample.']}
      },anatomy:{test_input:{source:{roi:'test_input'}}},visual_references:[],unanswered_not_needed:{},
        clinical_decision:responsibility,evidence_verification:{status:'invalid'},
        warnings:[{code:'evidence_verification_invalid'}]});
    } else {
      Object.assign(data.plan,{clinical_decision:responsibility,organ_protocols:[{id:'organs'}],
        anatomy:{bladder:{source:{roi:'urinary_bladder'}}},
        unknown_facts:{private_set:{question:'Which markings?'}},
        answered_questions:[{question:'Is the switch on?',label:'Yes',answer:true},
          {question:'Which colour?',label:'Red sample',answer:'test_red'}],
        enumeration:{limit_reached:['Pending']}});
      Object.assign(data.plan.volumes[0],{dicom_type:'CTV',state:'unresolved',unknown_facts:['private_set'],
        advice:[note('Check the outline.','Shared passage')]});
      data.plan.volumes.push(
        {name:'Outer ring',status:'excluded',state:'excluded by rule',restriction_refs:[{locator:'Restriction passage'}]},
        {name:'Inner ring',status:'excluded',state:'not indicated by the answers given'},
        {name:'Other',status:'no_applicable_rule',state:'no rule of the protocol applies'},
        {name:'Outline',dicom_type:'CTV',status:'included',state:'included',effective_constructibility:'full',
          outputs:[{name:'Outline',executed_steps:['Expand urinary_bladder, margin 5 mm (minimum).',
            'Contract the result of step 1, margin 2 mm (maximum).',
            'Expand the result of step 2, margin 1 mm (approximate).',
            'Contract the result of step 3, margin 1 mm (optional).']}],
          advice:[note('Review the border.','Advice passage')]});
    }
    return new win.Response(JSON.stringify(data));
  };
  win.location.hash='jobs/qa-complete';await waitFor(()=>$('reportContent').querySelector('.report-section-heading'));
  const headings=[...$('reportContent').querySelectorAll('.report-section-heading')].map(el=>el.textContent);
  assert(headings.join(',')==='CHEST,ABDOMEN','Report renders anatomical labels as section headings');
  assert(!$('reportContent').querySelector('.report-section-heading .badge'),'Section headings have no finding badges');
  assert($('reportContent').textContent.includes('not checked against segmentation'),'Unmapped finding badge uses plain wording');
  assert($('reportContent').textContent.includes('12.5 mm [1]'),'Numeric result and citation survive rendering');
  const key = (el,key) => el.dispatchEvent(new win.KeyboardEvent('keydown',{key,bubbles:true,cancelable:true}));
  const choose = (el,value) => {
    el.focus();
    el.value=value;
    el.dispatchEvent(new win.Event('change',{bubbles:true}));
  };
  const targetButton = text => [...$('targetsPanel').querySelectorAll('button')].find(b=>b.textContent===text);
  key($('reportTab'),'End');
  assert(doc.activeElement===$('targetsTab')&&!$('targetsPanel').hidden,'End selects Targets on a complete job');
  key($('targetsTab'),'ArrowRight');
  assert(doc.activeElement===$('reportTab'),'Right wraps to Report');
  key($('reportTab'),'ArrowLeft');
  assert(doc.activeElement===$('targetsTab')&&!$('targetsPanel').hidden,'ArrowLeft wraps to visible Targets');
  await waitFor(()=>$('targetsPanel').querySelector('select'));
  const picker=$('targetsPanel').querySelector('select');
  const panel=$('targetsPanel'),card=panel.querySelector('.target-card');
  assert(!picker.value && card.innerText.includes('Quotations not yet checked against the source text.'),'Guideline shows absent verification');
  assert(['Topic last checked for new guidelines on 2005-01-01.', 'This check is older than the review interval. Newer guidelines may exist.',
    '2 newly found documents on this topic have not been read yet.', '1 newer document on this topic',
    'Screening does not cover the last check.'].every(s=>card.innerText.includes(s)),'Guideline shows currency lines');
  assert(['Source superseded by New synthetic guideline','Correction reviewed','Correction not reviewed'].every(s=>card.innerText.includes(s)),
    'Guideline shows replacement and correction reviews');
  assert(win.getComputedStyle(panel.querySelector('.target-notice')).position==='static','Notice stays in flow');
  const [,foreign,stale,invalid]=panel.querySelectorAll('.target-card');
  assert(foreign.innerText.includes('The quotation check belongs to another file.')&&foreign.innerText.includes('Record belongs to Sample')&&
    stale.innerText.includes('The protocol or its sources changed after the quotations were checked.')&&
    stale.innerText.includes('Changed tool version')&&invalid.innerText.includes('The quotation check is invalid.'),
    'Cards distinguish foreign, stale and invalid checks');
  assert(foreign.innerText.includes('Topic never checked.')&&!/overdue|older than/.test(foreign.innerText),
    'Never checked is distinct from an overdue check');
  choose(picker,'synthetic-switch');
  const [answer,reading,colour,distance]=panel.querySelectorAll('fieldset select');
  assert(reading.options[1].text==='Round'&&reading.options[2].text==='Square'&&
    panel.innerText.includes('Two passages of the guideline differ here. Choose the one your department follows.')&&
    panel.textContent.includes('First test passage')&&panel.textContent.includes('Second test passage'),
    'Conflict readings have labels and citations before preview');
  assert(!answer.value&&!distance.value&&targetButton('Start build').disabled,'Questions and distances start unanswered');
  assert(reading.closest('fieldset').innerText.includes('First test passage')&&
    reading.closest('fieldset').innerText.includes('Second test passage'),'Both conflict citations are visible');
  await capture('conflict',reading.closest('fieldset'));
  assert(colour.options[1].text==='Red sample'&&colour.options[2].text==='no label'&&
    panel.innerText.includes('Solid line'),'Enumeration and set labels precede planning with fallback');
  choose(colour,'test_red');
  choose(answer,'yes');
  choose(distance,'1');
  const [minimum,maximum]=panel.querySelectorAll('input[type=number]');
  choose(minimum,'1');choose(maximum,'6');
  assert(!minimum.checkValidity()&&!maximum.checkValidity(),'Qualifiers retain their required bounds');
  choose(minimum,'6');choose(maximum,'1');
  assert(!minimum.max&&!maximum.min&&minimum.checkValidity()&&maximum.checkValidity(),'Qualifiers allow values beyond printed range');
  targetButton('Review plan').click();
  await waitFor(()=>!targetButton('Start build').disabled);
  assert(win.targetPreview.facts.enabled===true&&win.targetPreview.parameter_selections.size===1,'Preview carries the selected answers');
  assert(['margin at least 6 mm (chosen; the guideline gives 2 mm; above the printed range, permitted by the minimum)','Part of Pair · incomplete','seed · approximation',
    'Contract Shape for Trimmed','Mark the centre.','These questions cannot change the plan','Is the test dot blue?',
    'Figures and landmarks to consult','test landmark','Will be built in part. Manual work remains.',
    'Plan ready. The uploaded file is checked when the build starts.'].every(s=>panel.innerText.includes(s))&&
    !panel.innerText.includes('private_trim'),'Plan shows value with notice, warnings, instructions and references');
  const list=panel.querySelector('.target-states'),preview=list.parentElement;
  const structure = title => [...preview.querySelectorAll('article')].find(c=>c.querySelector('h4').innerText.startsWith(title+' ·'));
  const pending=structure('Pending'),outline=structure('Outline');
  assert(preview.innerText.split(responsibility).length===2&&list.previousElementSibling.innerText===responsibility,
    'Responsibility once before the structures');
  assert(list.innerText.includes('Outer ring')&&list.innerText.includes('Excluded by a rule of the guideline.')&&
    list.innerText.includes('Restriction passage')&&list.innerText.includes('Not indicated by the answers given.'),
    'List distinguishes restriction and indication');
  assert(structure('Outer ring').querySelector('.target-warning').innerText==='Excluded by a rule of the guideline.'&&
    structure('Outer ring').innerText.includes('Restriction passage')&&
    structure('Inner ring').innerText.includes('Not indicated by the answers given.')&&
    !structure('Inner ring').querySelector('.target-warning'),'Detail distinguishes restriction and indication');
  assert(structure('Other').innerText.includes('No rule of the guideline applies to these answers.'),'Gap has its own state');
  assert(outline.innerText.includes('Will be built by rule.')&&!outline.innerText.includes('Manual work')&&
    /Advice from the guideline.*Review the border.*Advice passage/s.test(outline.textContent),'Advice keeps full construction');
  assert(['Expand Urinary bladder, margin at least 5 mm.', 'at most 2 mm','about 1 mm','optional 1 mm']
    .every(text=>outline.innerText.includes(text)),'Executed steps use input names and all qualifiers');
  assert(/Not decided yet.*Waits for · Which markings.*Holds under every answer.*Manual work.*Mark the centre.*Advice from the guideline.*Check the outline.*Shared passage/s.test(pending.textContent),
    'Undecided detail names question before shared work and advice');
  assert(pending.innerText.includes('Too many open questions to check every combination. Answer more questions to decide this structure.')&&
    !outline.innerText.includes('Too many open questions'),'Limit notice belongs to the affected structure');
  assert(/Your answers.*Which colour. · Red sample.*Unanswered questions.*Which markings.*These questions cannot change the plan.*Is the test dot blue/s.test(preview.innerText)&&
    win.targetPreview.facts.private_colour==='test_red','Answered, open and immaterial questions are separate');
  assert(!/private_|test_red|urinary_bladder|unresolved|no_applicable_rule/.test(preview.innerText),'Plan hides internal names');
  const stage=$('jobViewer').querySelector('[data-v=stage]'),side=doc.querySelector('.results-side');
  for(const width of [1024,1280,1440]){
    frame.style.width=width+'px';await settle();
    pending.scrollIntoView();await settle();
    const image=stage.getBoundingClientRect(),shown=pending.getBoundingClientRect();
    assert(side.scrollHeight<=side.clientHeight&&image.top>=0&&image.bottom<=win.innerHeight&&shown.top>=0&&shown.top<win.innerHeight,
      `Images stay in view while the whole plan scrolls with the page at ${width}px`);
  }
  frame.style.width='1280px';await settle();
  await capture('states',list);
  await capture('undecided',pending);
  outline.querySelector('details').open=true;
  await capture('advice',outline);
  const upload=$('targetsPanel').querySelector('input[type=file]');
  // A fresh list: clearing the first upload control emptied the list shared with `transfer`.
  const contourFile=new win.DataTransfer();contourFile.items.add(new win.File(['synthetic'], 'contours.dcm'));
  upload.files=contourFile.files;
  upload.dispatchEvent(new win.Event('change',{bubbles:true}));
  assert(targetButton('Start build').disabled&&$('targetsPanel').textContent.includes('The answers changed. Review the plan again.'),'File change invalidates preview');
  targetButton('Review plan').click();
  await waitFor(()=>!targetButton('Start build').disabled);
  targetButton('Start build').click();
  await waitFor(()=>$('targetsPanel').textContent.includes('Queue position'));
  assert(win.targetSubmission.get('rtstruct').size>0&&JSON.parse(win.targetSubmission.get('facts')).facts.enabled,'Multipart build carries file and answers');
  await waitFor(()=>targetButton('Show in viewer'));
  assert($('targetsPanel').querySelector('a[download]').href.endsWith('/synthetic-build/download'),'Download is build specific');
  await waitFor(()=>panel.querySelectorAll('.target-history button').length===2);
  const detail=panel.querySelector('.target-detail'),history=panel.querySelector('.target-history');
  const summary='0 built in full · 1 partial · 0 not built · 1 manual only';
  assert(detail.innerText.includes(summary)&&history.innerText.includes(summary)&&!history.innerText.includes('complete'),
    'Result and history each show the actual counts');
  const flags=['Protocol not verified (absent)','Source superseded'];
  assert(flags.every(s=>detail.innerText.includes(s)&&history.innerText.includes(s)),'Both build views show source warnings');
  assert(['Dot · CTV','Draw the dot by hand.','Cut at the image boundary · Shape'].every(s=>detail.innerText.includes(s)),
    'Detail shows manual volume and boundary cut');
  assert(!/undefined|null|NaN/.test(doc.body.innerText),'No missing values in rendered text');
  const working=win.fetch;
  win.fetch=async(url,options)=>String(url).endsWith('/viewer')?new win.Response('{"detail":"Synthetic viewer failure"}',{status:500}):working(url,options);
  targetButton('Show in viewer').click();
  await waitFor(()=>$('jobViewer').textContent.includes('Synthetic viewer failure'));await settle();
  assert($('structuresContent').textContent.startsWith('Structure metadata is unavailable'),'A viewer failure after a build ends the loading message of the Structures tab');
  win.fetch=working;$('targetsTab').click();
  targetButton('Show in viewer').click();
  await waitFor(()=>$('jobViewer').textContent.includes('Trimmed · CTV · partial'));
  assert([...$('structuresContent').querySelectorAll('tr')].some(row=>row.cells[1]?.textContent==='Trimmed · CTV · partial'&&
    flags.every(s=>row.cells[0].textContent.includes(s))),'Structures row shows type, partial and source warnings');
  assert(flags.every(s=>$('jobViewer').innerText.includes(s)),'Viewer shows source warnings');
  const modelRow=[...$('structuresContent').querySelectorAll('tr')].find(row=>row.cells[1]?.textContent==='liver');
  assert(modelRow.cells[0].textContent==='Whole-body organs · TotalSegmentator'&&modelRow.cells[0].title==='total','Structures row shows the model title and keeps its task name');
  const search=$('jobViewer').querySelector('[data-v=search]');
  for(const query of ['whole-body','total','liver']){
    search.value=query;search.dispatchEvent(new win.Event('input',{bubbles:true}));
    const groups=[...$('jobViewer').querySelectorAll('.roi-groups details')].filter(group=>!group.hidden);
    assert(groups.length===1&&groups[0].querySelector('summary').textContent==='Whole-body organs · TotalSegmentator · RTstruct · 1 ROI','Structure found by '+query);
  }
  search.value='';search.dispatchEvent(new win.Event('input',{bubbles:true}));
  assert($('jobViewer').innerText.includes('Other build · Overlay failed') &&
    $('structuresContent').textContent.includes('Overlay failed'),'Failed overlay is visible beside a readable build');
  $('targetsTab').click();
  legacyArchive=true;
  history.querySelectorAll('button')[1].click();
  await waitFor(()=>detail.innerText.includes('Protocol not verified (invalid)'));
  assert(detail.innerText.includes('Draw the dot by hand.'),'Legacy invalid verification preserves the manual checklist');
  legacyArchive=false;
  const originalConfirm=win.confirm;
  try {
    win.confirm=()=>false;
    targetButton('Delete build').click();
    await settle();
    assert(!win.targetDeleteSent&&!!targetButton('Delete build'),'Cancelling deletion sends no DELETE');
    win.confirm=()=>true;
    targetButton('Delete build').click();
    await waitFor(()=>$('targetsPanel').textContent.includes('No builds yet.'));
    assert(!targetButton('Delete build'),'Confirmed deletion removes the build');
  } finally { win.confirm=originalConfirm; }
  const linked=targetButton('Organs at risk for this region: Synthetic organs');
  assert(linked&&!preview.innerText.includes('Draw the outline.'),'Regional protocol is linked without merging');
  linked.click();
  assert(picker.value==='organs'&&targetButton('Start build').disabled&&!preview.childElementCount,'Opening organs clears the earlier plan');
  targetButton('Review plan').click();
  await waitFor(()=>!targetButton('Start build').disabled);
  assert(!panel.innerText.includes('uploaded file is checked'),'A plan without a contour upload does not mention one');
  assert(win.targetPreview.protocol_id==='organs'&&win.location.hash.includes('qa-complete')&&
    !Object.keys(win.targetPreview.facts).length,'Separate organ plan for the same job');
  assert(!preview.innerText.includes('Target structures')&&preview.innerText.includes('Organs at risk')&&
    structure('Test organ').innerText.includes('To be drawn manually. Instructions below.')&&
    structure('Test organ').innerText.includes('Draw the outline.'),'Manual organ without target section');
  assert(structure('Sample').innerText.includes("Copied from the model's test input."),'Organ copy uses display name');
  assert(preview.innerText.includes('The quotation check is invalid. Protocol not verified.'),'Plan preserves invalid quotation check');
  await capture('organs',preview);
  win.fetch=fixtureFetch;
  win.location.hash='jobs/qa-batch-0';await waitFor(()=>$('batchSiblings').querySelectorAll('a').length===2&&$('jobDetailProgress').textContent);
  const refresh=async()=>{let asked=0;const before=win.fetch;win.fetch=async(...args)=>{const reply=await before(...args);if(String(args[0]).endsWith('/jobs/'+win.location.hash.split('/')[1]))asked++;return reply;};
    $('refreshDetail').click();await waitFor(()=>asked);await settle();win.fetch=before;};
  $('batchSiblings').querySelectorAll('a')[1].focus();await refresh();
  assert(doc.activeElement===$('batchSiblings').querySelectorAll('a')[1],'A refresh keeps keyboard focus on a sibling link');
  const spoken=[];const heard=new win.MutationObserver(list=>spoken.push(...list));
  heard.observe($('jobDetailPage'),{subtree:true,childList:true,characterData:true});
  await refresh();await refresh();heard.disconnect();
  assert(!spoken.some(m=>(m.target.closest?m.target:m.target.parentElement).closest('[role=status],[role=alert]')),'An unchanged job is not announced again at every refresh');
  win.location.hash='jobs/qa-earlier';await waitFor(()=>$('jobDetailFailure').textContent==='Synthetic test failure');
  $('jobDetailErrors').open=true;win.getSelection().selectAllChildren($('jobDetailFailure'));await refresh();
  assert(win.getSelection().toString()==='Synthetic test failure','A refresh keeps the selected text of an error');
  // A poll that started before a deletion must not bring the deleted job back.
  win.location.hash='jobs/qa-report';await waitFor(()=>!$('deleteJob').disabled);
  await waitFor(()=>$('jobs').querySelector('[data-job="qa-report"]'));
  let release,deleted=false;const held=new Promise(resolve=>{release=resolve;}),normalFetch=win.fetch;
  win.fetch=async(url,options)=>{
    const path=String(url).split('?')[0];
    if(options?.method==='DELETE'){deleted=true;return new win.Response('{}');}
    if(path==='/api/v1/jobs'){
      const data=await(await normalFetch(url,options)).json();
      if(deleted)data.jobs=data.jobs.filter(j=>j.id!=='qa-report');
      return new win.Response(JSON.stringify(data));
    }
    const reply=await normalFetch(url,options);
    if(path==='/api/v1/jobs/qa-active'&&!deleted)await held;
    return reply;
  };
  await new Promise(r=>setTimeout(r,4200)); // The next poll reads the job and then waits.
  $('deleteJob').click();$('confirmDelete').click();
  await waitFor(()=>win.location.hash==='#jobs');
  assert(!$('jobs').querySelector('[data-job="qa-report"]'),'A deleted job leaves the list at once');
  release();await settle();await settle();
  assert(!$('jobs').querySelector('[data-job="qa-report"]'),'A poll that was running during the deletion does not bring the job back');
  win.fetch=normalFetch;
  win.location.hash='jobs/qa-archived-0';await waitFor(()=>$('batchSiblings').textContent.includes('Archived Synthetic MR'));
  assert($('batchSiblings').querySelectorAll('a').length===2,'Direct link to an older job retrieves siblings outside the recent-jobs list');
  assert($('targetsTab').hidden&&!$('targetsContent').childElementCount,'Leaving the job clears the form and hides Targets');
  // A second study: one series was rejected during inspection.
  const inspected=win.fetch;
  win.fetch=async(url,options)=>{
    const reply=await inspected(url,options);
    if(url!=='/api/v1/upload-sessions/ui-fixture')return reply;
    const data=await reply.json();
    data.result.series=data.result.series.map(s=>s.key==='synthetic-localiser'?{...s,unavailable_reason:'Series assessment rejected 1 image'}:s);
    data.result.series.push({...data.result.series.find(s=>s.key==='synthetic-mr'),key:'synthetic-mixed',description:'Synthetic mixed b-values',
      volume_problem:'The series has 48 images but only 24 slice positions',hbv_options:[{b_value:1000}]});
    return new win.Response(JSON.stringify(data));
  };
  win.location.hash='new';await settle();
  const again=new win.DataTransfer();again.items.add(new win.File(['synthetic'],'second.dcm'));
  $('files').files=again.files;$('files').dispatchEvent(new win.Event('change'));
  await waitFor(()=>!$('seriesStep').hidden);
  $('selectAllSeries').click();
  assert(selectedSeries().join(',')==='synthetic-ct,synthetic-mr','Select all leaves out a series that cannot be processed or is not one volume');
  const mixed=doc.querySelector('input[value="synthetic-mixed"]');
  assert(mixed.disabled&&mixed.closest('.series-card').textContent.includes('The series has 48 images but only 24 slice positions. You can still choose its diffusion images'),'A series that is not one volume shows the reason and cannot be selected');
  doc.querySelector('input[value="synthetic-mr"]').click();$('toModels').click();await settle();
  doc.querySelector('input[name=models][value="synthetic_prompt"]').click();$('toReview').click();await settle();
  $('promptColumn').value=5;$('promptRow').value=6;$('addPoint').click();
  assert(JSON.parse($('promptJson').value).positive_points.length===1,'A point is added to the prompt');
  doc.querySelector('[data-step="1"]').click();await settle();doc.querySelector('[data-preview="1"]').click();await settle();
  doc.querySelector('[data-step="3"]').click();await settle();
  assert(JSON.parse($('promptJson').value).positive_points.length===1,'Looking at another series keeps the prompt of the chosen series');
  doc.querySelector('[data-step="1"]').click();doc.querySelector('input[value="synthetic-mr"]').click();doc.querySelector('input[value="synthetic-ct"]').click();await settle();
  $('toModels').click();await settle();doc.querySelector('[data-step="1"]').click();doc.querySelector('input[value="synthetic-mr"]').click();doc.querySelector('input[value="synthetic-ct"]').click();await settle();
  assert(!JSON.parse($('promptJson').value).positive_points.length,'Choosing another series clears the prompt');
  // The server deleted the upload before Start.
  let sessions=0;const kept=win.fetch;
  win.fetch=async(url,options)=>{
    if(String(url).endsWith('/uploads/ui-fixture/jobs'))return new win.Response('{"detail":"Upload not found or expired"}',{status:404});
    if(url==='/api/v1/upload-sessions')sessions++;
    return kept(url,options);
  };
  $('toModels').click();await settle();$('restoreDefaults').click();$('toReview').click();await settle();$('startJob').click();await settle();
  assert(!$('uploadStep').hidden&&$('uploadError').textContent.includes('no longer has this upload')&&!$('resumeUpload').hidden,'An expired upload says what to do and offers to send the files again');
  $('resumeUpload').click();await waitFor(()=>!$('seriesStep').hidden);
  assert(sessions===1,'The same files are sent again after an expired upload');
  win.fetch=inspected;
  assert(win.uiFixtureErrors.length===0,'No browser script errors or unexpected API requests');
  return {passed:results.length,results,errors:win.uiFixtureErrors};
}
