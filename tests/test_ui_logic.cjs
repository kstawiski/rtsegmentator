'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const ui = require('../static/app.js');
const metadata = require('../static/ui-catalog.json');
const ct = {modality:'CT',study_uid:'study',frame_uid:'frame',columns:32,rows:24,slices:8};
const pet = {...ct,modality:'PT'};
const mr = {...ct,modality:'MR'};
const task = (name,extra={})=>({name,modality:'CT',enabled:true,...extra});

test('clinical grouping uses explicit ambiguous-task overrides and an unknown-task fallback',()=>{
  assert.equal(ui.presentation(task('siam_v3_head_mr_ct'),metadata).group,'brain');
  assert.equal(ui.presentation(task('cervix_cbct'),metadata).group,'ctv');
  assert.equal(ui.presentation(task('hnlnl_2d3d'),metadata).group,'ctv');
  assert.equal(ui.presentation(task('cerr_ct_lung_smit'),metadata).group,'tumour');
  assert.equal(ui.presentation(task('abdominal_muscles'),metadata).group,'oar');
  assert.equal(ui.presentation(task('future_worker_xyz'),metadata).group,'other');
  assert.equal(ui.presentation(task('head_tumor_prompt',{prompt:'box'}),metadata).group,'interactive');
  assert.equal(ui.presentation(task('future_report',{output:'report'}),metadata).group,'report');
});

test('small files travel together, large and partly sent files alone',()=>{
  const units=(...args)=>JSON.stringify(ui.uploadUnits(...args));
  assert.equal(units([4,4,4,20,0,4],[0,0,0,0,0,0],100,10),'[[0,1],[2,4,5],[3]]');
  assert.equal(units([4,4,4],[4,2,0],100,10),'[[1],[2]]'); // After an interruption: done, half sent, not sent.
  assert.equal(units([1,1,1],[0,0,0],2,10),'[[0,1],[2]]');
  assert.equal(units([4,4],[0,0],0,10),'[[0],[1]]'); // A portal that takes one file for each request.
});

test('modality filtering retains multi-modality SIAM and PET-only models',()=>{
  const siam=task('siam_v3_head_mr_ct',{modality:'MR',modalities:['MR','CT']});
  assert(ui.supports(siam,ct)); assert(ui.supports(siam,mr)); assert(!ui.supports(siam,pet));
  assert(!ui.supports(task('total_mr',{modality:'MR'}),ct));
  assert(ui.supports(task('pet_model',{modality:'PT'}),pet));
});

test('availability retains exact catalog and missing dependency reasons',()=>{
  const restricted=task('external',{enabled:false,status:'orientation_revalidation_pending',missing:['checkpoint','orientation marker']});
  assert.equal(ui.blockedReason(restricted,ct,[ct]),'Orientation revalidation pending · Missing: checkpoint; orientation marker');
  assert.equal(ui.humanize('staging'),'Preparing images');
  assert.equal(ui.blockedReason(task('licensed',{licensed:true}),ct,[ct]),'');
});

test('reports are refused for CBCT and non-CT series',()=>{
  const report=task('nv_reason_ct_report',{output:'report'});
  assert.match(ui.blockedReason(report,{...ct,cbct:true,cbct_reason:'cone-beam acquisition'},[ct]),/cone-beam acquisition/);
  assert.match(ui.blockedReason(report,mr,[mr]),/Requires CT/);
  assert.equal(ui.blockedReason(report,ct,[ct]),'');
});

test('PET pairing uses both Study and Frame of Reference',()=>{
  const model=task('isrt_pet1_early_rigid',{modality:'PT',requires_ct:true});
  assert.match(ui.blockedReason(model,pet,[pet]),/same Study and Frame/);
  assert.match(ui.blockedReason(model,pet,[pet,{...ct,frame_uid:'different'}]),/same Study and Frame/);
  assert.equal(ui.blockedReason(model,pet,[pet,ct]),'');
  assert.equal(ui.blockedReason(task('dotatate_pet_lesions',{modality:'PT'}),pet,[pet]),'');
});

test('SBRT post-processing is only exposed for local CT total inference',()=>{
  const selected=new Set(['total']),catalog=[task('total')];
  assert(ui.cropSupported(ct,selected,catalog,{worker_mode:'local'},null));
  assert(ui.cropSupported(ct,selected,catalog,null,{worker_mode:'local'}));
  assert(!ui.cropSupported(ct,selected,catalog,{worker_mode:'ssh'},null));
  assert(!ui.cropSupported(mr,selected,catalog,{worker_mode:'local'},null));
  assert(!ui.cropSupported(ct,new Set(['total_mr']),catalog,{worker_mode:'local'},null));
  assert(!ui.cropSupported(ct,selected,[task('total',{execution_backend:'ssh'})],{worker_mode:'local'},null));
  assert(!ui.cropSupported(ct,selected,catalog,{worker_mode:'local',remote_gpu_tasks:['total']},null));
  assert(!ui.cropSupported(ct,selected,catalog,null,null));
  const newer=task('total_v3'),both=new Set(['total','total_v3']);
  assert(ui.cropSupported(ct,new Set(['total_v3']),[newer],{worker_mode:'local'},null));
  assert(ui.cropSupported(ct,new Set(['total_v3']),[newer],{worker_mode:'desktop'},null));
  assert(ui.cropSupported(ct,both,[...catalog,newer],{worker_mode:'local',remote_gpu_tasks:['total']},null));
  // The crop would use total_v3, which does not run on this server.
  assert(!ui.cropSupported(ct,both,[...catalog,newer],{worker_mode:'local',remote_gpu_tasks:['total_v3']},null));
});

test('point, box and text validation follows each model input contract',()=>{
  const validate=(value,names)=>ui.validatePrompt(value,names.map(name=>task(name)),ct);
  assert(validate({},['pam_prompted']));
  assert.equal(validate({positive_points:[[3,5,2]]},['pam_prompted','sat3d_prompted']),'');
  assert.match(validate({negative_points:[[3,5,2]]},['sat3d_prompted']),/positive/);
  assert.match(validate({positive_points:[[32,5,2]]},['pam_prompted']),/outside/);
  assert.match(validate({positive_points:[[3,5,Infinity]]},['pam_prompted']),/finite/);
  assert.match(validate({positive_points:[['3',5,2]]},['pam_prompted']),/finite/);
  assert.match(validate({box:[[1,2,3],[5,6,4]]},['medsam_vit_b_box_2d']),/same slice/);
  assert.equal(validate({box:[[1,2,3],[5,6,4]]},['segvol_prompted_ct']),'');
  assert.match(validate({box:[[1,2,3],[5,6,3]]},['medical_sam3_3d_prompted']),/medical concept/);
  assert.equal(validate({box:[[1,2,3],[5,6,3]],text:'spleen'},['medical_sam3_3d_prompted']),'');
  assert.equal(validate({text:'spleen'},['voxtell_v1_1_text_prompted']),'');
  assert.match(validate({text:'x'.repeat(513)},['voxtell_v1_1_text_prompted']),/512/);
  assert.match(validate({text:'spleen\n'},['voxtell_v1_1_text_prompted']),/printable/);
  assert.match(validate({text:'spleen'},['voxtell_v1_1_text_prompted','pam_prompted']),/positive/);
  assert.match(validate([],['pam_prompted']),/object/);
  assert.match(validate({positive_points:null,text:'spleen'},['segvol_prompted_ct']),/lists/);
});

test('structure labels use only the derived contract for every output kind',()=>{
  const fixed={structure_kind:'fixed',structure_names:['Liver','Spleen'],structure_count:2};
  for(const structures of ['999 foreground labels, an invented total',['A','B','C'],'liver, spleen, kidney_left']){
    const result=ui.structureInfo(task('total',{...fixed,description:'TotalSegmentator CT segmentation',structures}),{count:88,structures:['Wrong']});
    assert.equal(result.label,'2 structures · details');
    assert.equal(result.text,'Liver, Spleen');
    assert.equal(result.note,'Only structures found in the scan are written to the RTSTRUCT.');
  }
  assert.equal(ui.structureInfo({...fixed,structure_note:'All detections share one aggregate ROI.'}).extraNote,
    'All detections share one aggregate ROI.');
  assert.equal(ui.structureInfo({structure_kind:'variable',structure_names:['Node'],structure_count:null,
    structure_note:'one ROI per detected node'}).label,'Variable count · one ROI per detected node');
  const prompted=ui.structureInfo({structure_kind:'prompted',structure_names:['Prompted_Target'],structure_count:null,
    structure_note:'One selected target.'});
  assert.equal(prompted.label,'One structure per prompt');
  assert.equal(prompted.text,'Prompted_Target');
  assert.match(ui.structureInfo({structure_kind:'report',structures:'JSON, Markdown and HTML; no RTSTRUCT'}).label,/Report formats/);
  assert.equal(ui.structureInfo({structure_kind:'unresolved',structure_note:'Checkpoint metadata absent.'}).label,
    'Structure list unavailable: Checkpoint metadata absent.');
  assert.match(ui.structureInfo({structures:'117 foreground labels'},{count:117}).label,/^Structure list unavailable:/);
});

test('references permit only explicit web links, never executable URLs',()=>{
  assert.equal(ui.safeReference('javascript:alert(1)'),'');
  assert.equal(ui.safeReference('data:text/html,example'),'');
  assert.equal(ui.safeReference('/api/v1/jobs'),'');
});

test('remote execution badges cover both routed tasks and whole SSH workers',()=>{
  assert(ui.executesRemotely(task('total'),{worker_mode:'ssh'},null));
  assert(ui.executesRemotely(task('total'),null,{worker_mode:'ssh'}));
  assert(ui.executesRemotely(task('total'),{worker_mode:'local',remote_gpu_tasks:['total']},null));
  assert(ui.executesRemotely(task('total',{execution_backend:'ssh'}),null,null));
  assert(!ui.executesRemotely(task('total'),{worker_mode:'local'},null));
});

const viewer = require('../static/viewer.js');
const near = (a,b) => assert.ok(Math.abs(a-b) < 1e-9, `${a} != ${b}`);

test('viewer fits the stored pixel grid, with contours at pixel centres and no implicit flips',()=>{
  const t = viewer.imageTransform(100, 50, 400, 300);
  assert.deepEqual(t,{scale:4,a:4,b:0,c:0,d:4,x:2,y:52});
  assert.deepEqual(viewer.pixelToScreen([0,0],t),[2,52]);
  assert.deepEqual(viewer.pixelToScreen([99,49],t),[398,248]);
  // Image edges are half a pixel from the centres and share the contour transform.
  assert.deepEqual(viewer.pixelToScreen([-.5,-.5],t),[0,50]);
  assert.deepEqual(viewer.pixelToScreen([99.5,49.5],t),[400,250]);
  const panned = viewer.imageTransform(100,50,400,300,{zoom:2,x:35,y:-20});
  assert.deepEqual(viewer.pixelToScreen([0,0],panned),[-161,-66]);
  assert.deepEqual(viewer.pixelToScreen([10,12],panned),[-81,30]);
});

test('pixels of unequal height and width are drawn in their real proportions, with even contour lines',()=>{
  // Row spacing 4 mm and column spacing 2 mm: 128 columns and 64 rows cover a square.
  for(const swap of [false,true]) {
    const display=swap?{a:0,b:-1,c:1,d:0}:{a:1,b:0,c:0,d:1},spacing=[4,2];
    const t=viewer.imageTransform(128,64,400,300,undefined,display,spacing);
    const [a,b]=[[-.5,-.5],[127.5,63.5]].map(p=>viewer.pixelToScreen(p,t));
    near(Math.abs(b[0]-a[0]),300);near(Math.abs(b[1]-a[1]),300);
    near((a[0]+b[0])/2,200);near((a[1]+b[1])/2,150);
    const back=viewer.screenToPixel(viewer.pixelToScreen([31,7],t),t);near(back[0],31);near(back[1],7);
    const g={columns:128,rows:64,width:400,height:300,display,pixel_spacing:spacing},anchor=[210,90];
    const pixel=viewer.screenToPixel(anchor,t),view=viewer.zoomAt({zoom:1,x:0,y:0},2,anchor,g);
    const moved=viewer.pixelToScreen(pixel,viewer.imageTransform(128,64,400,300,view,display,spacing));
    near(moved[0],anchor[0]);near(moved[1],anchor[1]);
  }
  for(const spacing of [[1,1],[],[0,2],[NaN,1],undefined,null])
    assert.deepEqual(viewer.imageTransform(100,50,400,300,undefined,undefined,spacing),viewer.imageTransform(100,50,400,300));
  const priorWindow=global.window;global.window={devicePixelRatio:2};
  try {
    const series={columns:128,rows:64,slices:3,modality:'MR',orientation:'coronal',pixel_spacing:[4,2],window_presets:[]};
    const elements=Object.fromEntries(['canvas','top','bottom','left','right','readout','opacity','mode'].map(k=>[k,{style:{},setAttribute(){}}]));
    elements.opacity.value='80';elements.mode.value='outline';
    let matrix;const strokes=[];
    const ctx={setTransform(...m){matrix=m;},drawImage(){},beginPath(){},rect(){},clip(){},moveTo(){},lineTo(){},closePath(){},
      stroke(){strokes.push([ctx.lineWidth*Math.hypot(matrix[0],matrix[1]),ctx.lineWidth*Math.hypot(matrix[2],matrix[3])]);}};
    viewer.Viewer.prototype.draw.call({el:k=>elements[k],geometry:()=>({...series,width:400,height:300,display:{a:1,b:0,c:0,d:1}}),info:{series},
      window:'auto',index:1,view:{zoom:1,x:0,y:0},ctx,image:{},paths:['a','b'].map(key=>({key,paths:[[[2,1],[4,1],[4,3]]]})),
      visible:new Set(['a','b']),rois:[]});
    assert.deepEqual(strokes,[[3.2,3.2],[3.2,3.2]]);
  } finally {global.window=priorWindow;}
});

test('viewer inverse transform and zoom preserve the image point under the chosen anchor',()=>{
  for(const [columns,rows,width,height] of [[512,512,600,400],[48,32,537,333],[32,48,1024,300]]){
    const g = {columns,rows,width,height}, view={zoom:1.7,x:-21,y:38},anchor=[123.25,222.5];
    const before = viewer.imageTransform(columns,rows,width,height,view);
    const pixel = viewer.screenToPixel(anchor,before);
    const afterView = viewer.zoomAt(view,1.25,anchor,g);
    const after = viewer.imageTransform(columns,rows,width,height,afterView);
    const projected = viewer.pixelToScreen(pixel,after);
    near(projected[0],anchor[0]);near(projected[1],anchor[1]);
    const roundTrip = viewer.screenToPixel(viewer.pixelToScreen([27.2,13.6],after),after);
    near(roundTrip[0],27.2);near(roundTrip[1],13.6);
    const restored = viewer.zoomAt(afterView,.8,anchor,g);
    near(restored.zoom,view.zoom);near(restored.x,view.x);near(restored.y,view.y);
    assert.deepEqual(view,{zoom:1.7,x:-21,y:38});
    assert.equal(viewer.zoomAt(view,100,anchor,g).zoom,8);
    assert.equal(viewer.zoomAt(view,.001,anchor,g).zoom,.5);
  }
});

test('ROI visibility uses structure-set keys, survives filtering, and jumps to an existing plane',()=>{
  const keys=['modelA:1','modelB:1','modelA:2'];
  const all=viewer.visibility(keys);
  const hidden=viewer.setVisible(all,['modelA:1'],false);
  assert.deepEqual([...hidden],['modelB:1','modelA:2']);
  assert.equal(all.size,3);
  assert.deepEqual([...viewer.visibility(keys,hidden)],['modelB:1','modelA:2']);
  assert.equal(viewer.setVisible(hidden,keys,false).size,0);
  assert.equal(viewer.setVisible(hidden,keys,true).size,3);
  assert.equal(viewer.middleSlice({slices:[1,2,9]}),2);
  assert.equal(viewer.middleSlice({slices:[]}),null);
});

test('contour groups show the model title, keep the task name and leave ROI names alone',t=>{
  const element=tag=>Object.assign(new TargetElement(tag),{dataset:{},style:{}});
  global.document={createElement:element};
  t.after(()=>{delete global.document;});
  const parts={overlays:element('div'),empty:element('p'),groups:element('div')};
  const roi={name:'heart_atrium_left',key:'k',slices:[1],color:'#fff'};
  const view={overlays:true,rois:[roi],modelTitle:name=>ui.presentation(task(name),metadata).title,
    el:name=>parts[name],contoursBuilding:()=>false,syncROIs(){},filterROIs(){},
    info:{structure_sets:[{model:'total',label:'RTstruct',rois:[roi]},
      {model:'total',label:'RTstruct',rois:[],overlay_status:'failed'},{build_id:'b',model:'total',label:'My build',rois:[]}]}};
  viewer.Viewer.prototype.renderROIs.call(view);
  const [set,failed,build]=parts.groups.find('summary');
  assert.equal(set.textContent.trim(),'Whole-body organs · TotalSegmentator · RTstruct · 1 ROI');
  assert.equal(set.title,'total');
  assert.match(failed.dataset.search,/whole-body organs.*\btotal$/);
  assert.equal(build.textContent.trim(),'My build · 0 ROIs');
  assert.equal(build.title,undefined);
  const row=parts.groups.find('div').find(d=>d.className==='roi-row');
  assert.match(row.dataset.search,/whole-body organs · totalsegmentator.* total heart_atrium_left$/);
  assert.equal(row.find('span')[1].textContent.trim(),'heart_atrium_left');
});

test('primary actions require explicit choice, support either or both, and use modality defaults',()=>{
  const catalog=[task('total'),task('total_mr',{modality:'MR'}),task('other'),task('nv_reason_ct_report',{output:'report'})];
  const selected=new Set();
  let next=ui.primarySelection(selected,'segment',true,catalog,ct);
  assert.deepEqual([...next],['total']);assert.equal(selected.size,0);
  next=ui.primarySelection(next,'report',true,catalog,ct);
  assert.deepEqual([...next],['total','nv_reason_ct_report']);
  next=ui.primarySelection(next,'segment',false,catalog,ct);
  assert.deepEqual([...next],['nv_reason_ct_report']);
  next=ui.primarySelection(next,'report',false,catalog,ct);assert.equal(next.size,0);
  assert.deepEqual([...ui.primarySelection(new Set(),'segment',true,catalog,mr)],['total_mr']);
  assert.deepEqual([...ui.primarySelection(new Set(['other']),'segment',true,catalog,ct)],['other']);
  for(const series of [mr,pet,{...ct,cbct:true,cbct_reason:'Detected cone-beam CT'}]){
    assert.equal(ui.primarySelection(new Set(),'report',true,catalog,series).size,0);
  }
  const blocked=[task('total',{enabled:false,status:'unavailable'}),task('nv_reason_ct_report',{output:'report',enabled:false,status:'acceptance_missing'})];
  assert.equal(ui.primarySelection(new Set(),'segment',true,blocked,ct).size,0);
  assert.equal(ui.primarySelection(new Set(),'report',true,blocked,ct).size,0);
});

test('job deletion remains disabled for every nonterminal and unknown state',()=>{
  for(const status of ['queued','processing','transferring','retrieving','unknown',undefined])assert.equal(ui.canDeleteJob({status}),false);
  for(const status of ['complete','failed','cancelled'])assert.equal(ui.canDeleteJob({status}),true);
  assert.equal(ui.canDeleteJob(null),false);
});

test('report rendering retains refusal, partial and withheld markers, flags and numeric measurements',()=>{
  const report={status:'generated',regions:[{region:'chest',sections:{findings:[
    {heading:'Lungs',text:'Not in scanned volume — statement withheld',organ_status:'absent'},
    {heading:'Heart',text:'Synthetic 12.5 mm finding [partly in the scanned volume]',organ_status:'partial'},
    {heading:'<script>',text:'<img src=x onerror=alert(1)>',organ_status:'unmapped'}],technique:['Synthetic'],impression:['Research draft'],labels:['Test']},
    flags:[{status:'generation_truncated',reason:'Reached token limit 1024'}],unchecked_headings:['Unknown']}],coverage:{heart:{volume_ml:12.345,slice_range:[1,4],touches_first_slice:true}},segmentation_summary:[]};
  const html=ui.reportMarkup(report),md=ui.reportMarkdown(report);
  for(const text of ['12.5','12.345','1024','withheld','Partial coverage','requires radiologist review'])assert.ok(html.includes(text),text);
  assert.ok(!html.includes('<script>'));assert.ok(!html.includes('<img src=x'));assert.ok(html.includes('&lt;script&gt;'));
  for(const text of ['absent','partial','generation_truncated','12.345','1024'])assert.ok(md.includes(text),text);
  const refused=ui.reportMarkup({status:'not_generated',reason:'HU check failed',regions:[]});
  assert.ok(refused.includes('Not generated'));assert.ok(refused.includes('HU check failed'));assert.ok(refused.includes('No region report generated'));
});

test('report coverage remains distinct from generated regions and the viewer slice grid',()=>{
  const report={status:'not_generated',reason:'Insufficient resources',covered_regions:['chest'],regions:[],
    coverage_slice_convention:'Zero based, inferior to superior in closest-canonical mask grid',
    flags:[{section:'impression',index:0,absent_organs:['liver']}],model:'example-model',revision:'123abc'};
  const html=ui.reportMarkup(report),md=ui.reportMarkdown(report);
  for(const text of ['Chest','closest-canonical','Absent anatomy flag','liver','index 0','123abc'])assert.ok(html.includes(text),text);
  assert.ok(md.includes('Regions covered: chest'));
  assert.ok(md.includes('closest-canonical'));
});

test('counts distinguish zero, one and multiple models and structures',()=>{
  for(const noun of ['model','structure','active job','file','image','slice']){
    assert.equal(ui.counted(0,noun),`0 ${noun}s`);
    assert.equal(ui.counted(1,noun),`1 ${noun}`);
    assert.equal(ui.counted(2,noun),`2 ${noun}s`);
  }
  assert.equal(ui.structureInfo(task('one',{structure_kind:'fixed',structure_names:['Heart'],structure_count:1})).label,'1 structure · details');
  assert.equal(ui.structureInfo(task('one',{structure_kind:'fixed',structure_names:['Heart'],structure_count:1})).label,'1 structure · details');
});

test('licence badges use explicit catalog flags independently of descriptions',()=>{
  assert.deepEqual(ui.licenceBadges({licensed:true}),['Licence key required']);
  assert.deepEqual(ui.licenceBadges({licensed:false,noncommercial:true}),['Non-commercial weights']);
  assert.deepEqual(ui.licenceBadges({licensed:true,noncommercial:true}),['Licence key required','Non-commercial weights']);
  assert.deepEqual(ui.licenceBadges({code_noncommercial:true,research_only:true}),['Non-commercial code','Research use only']);
  assert.deepEqual(ui.licenceBadges({licensed:false,license_note:'NVIDIA Open Model License.'}),[]);
  assert.deepEqual(ui.licenceBadges({description:'Research-only UI; requires review.',license:'OpenMDW-1.1'}),[]);
});

test('empty anatomical report labels are headings and real unmapped statements remain findings',()=>{
  const findings=[
    {heading:'CHEST',text:'',organ_status:'unmapped'},
    {heading:'ABDOMEN',text:'  ',organ_status:'unmapped'},
    {heading:'Medical devices',text:'Synthetic 12.5 mm device [1].',organ_status:'unmapped'},
    {heading:'CHEST',text:'Synthetic observation [2].',organ_status:'unmapped'},
    {heading:'UNKNOWN',text:'',organ_status:'unmapped'},
    {heading:'Liver',text:'Statement withheld',organ_status:'absent'}
  ];
  const report={status:'generated',regions:[{region:'chest',sections:{findings},unchecked_headings:['CHEST','ABDOMEN','Medical devices','UNKNOWN']}]};
  const html=ui.reportMarkup(report),md=ui.reportMarkdown(report);
  assert.equal((html.match(/class="report-section-heading"/g)||[]).length,2);
  assert.match(html,/<h5[^>]*>CHEST<\/h5>/);
  assert.match(html,/<h5[^>]*>ABDOMEN<\/h5>/);
  assert.equal((html.match(/class="finding"/g)||[]).length,4);
  assert.ok(html.includes('not checked against segmentation'));
  assert.ok(!html.includes('>unmapped<'));
  assert.ok(html.includes('12.5 mm device [1]'));
  assert.ok(html.includes('Synthetic observation [2]'));
  assert.ok(html.includes('Withheld · absent anatomy'));
  assert.ok(html.includes('Not checked against segmentation: Medical devices; UNKNOWN.'));
  assert.match(md,/#### CHEST\n#### ABDOMEN/);
  assert.ok(md.includes('Medical devices [not checked against segmentation]: Synthetic 12.5 mm device [1].'));
  assert.equal(report.regions[0].sections.findings[0].organ_status,'unmapped');
});

test('report status distinguishes earlier failures, report failures and uncertain legacy jobs',()=>{
  const report='nv_reason_ct_report';
  const base={status:'failed',models:['total','lung',report],report_status:'failed',report_reason:'Task failed; see job error'};
  const notRun='AI report: not run (an earlier step failed)';
  const failed='AI report: Failed · Task failed; see job error';
  assert.equal(ui.reportStatusText({...base,model_index:1,completed_models:[]}),notRun);
  assert.equal(ui.reportStatusText({...base,model_index:2,completed_models:['total']}),notRun);
  assert.equal(ui.reportStatusText({...base,completed_models:[]}),notRun);
  assert.equal(ui.reportStatusText({...base,model_index:0}),notRun);
  assert.equal(ui.reportStatusText({...base,model_index:2}),notRun);
  assert.equal(ui.reportStatusText({...base,model_index:3}),failed);
  assert.equal(ui.reportStatusText({...base,model_index:2,remote_task_active:report}),failed);
  // The report can fail before its first heartbeat, leaving the segmentation index.
  assert.equal(ui.reportStatusText({...base,model_index:2,completed_models:['total','lung']}),failed);
  assert.equal(ui.reportStatusText({...base,model_index:2,completed_models:['total','lung',report]}),failed);
  assert.equal(ui.reportStatusText(base),failed);
  assert.equal(ui.reportStatusText({...base,models:[report],model_index:0}),failed);
  assert.equal(ui.reportStatusText({...base,status:'processing',report_status:'running',report_reason:'',model_index:2}),'AI report: Running');
  assert.equal(ui.reportStatusText({...base,status:'queued',report_status:'pending',report_reason:''}),'AI report: Pending');
  assert.equal(ui.reportStatusText({...base,status:'complete',report_status:'not_generated',report_reason:'Coverage insufficient'}),'AI report: Not generated · Coverage insufficient');
  assert.equal(ui.reportStatusText({...base,status:'complete',report_status:'generated',report_reason:''}),'AI report: Generated');
  assert.equal(ui.reportStatusText({status:'failed',models:['total']}),'');
  assert.equal(ui.reportStatusText({...base,models:['total','custom_report'],model_index:1},'custom_report'),notRun);
});


test('section labels do not appear as failed coverage checks in report flags',()=>{
  const sectionFlag={region:'chest',section:'findings',heading:'CHEST',status:'unmapped'};
  const actualFlag={region:'chest',section:'findings',heading:'Devices',status:'unmapped'};
  const report={status:'generated',regions:[{region:'chest',sections:{findings:[
    {heading:'CHEST',text:'',organ_status:'unmapped'},{heading:'Devices',text:'12 mm [1].',organ_status:'unmapped'}]},
    flags:[sectionFlag,actualFlag]}],flags:[sectionFlag,actualFlag]};
  const html=ui.reportMarkup(report);
  assert.ok(html.includes('<h5 class="report-section-heading">CHEST</h5>'));
  assert.ok(!html.includes(': CHEST'));
  assert.ok(html.includes(': Devices'));
  assert.equal(report.flags.length,2,'Original JSON evidence remains unchanged');
});

// Independently enumerate the eight possible stored in-plane axis orders/signs
// for each patient plane, including the reported MSD vertical-flip case.
for (const [plane,right,down,expected] of [
  ['axial',[1,0,0],[0,1,0],{left:'R',right:'L',top:'A',bottom:'P'}],
  ['coronal',[1,0,0],[0,0,-1],{left:'R',right:'L',top:'H',bottom:'F'}],
  ['sagittal',[0,1,0],[0,0,-1],{left:'A',right:'P',top:'H',bottom:'F'}],
]) {
  for (const swap of [false,true]) for (const sx of [-1,1]) for (const sy of [-1,1]) {
    test(`${plane} standard display: swap=${swap}, column sign=${sx}, row sign=${sy}`,()=>{
      const series={column_direction:(swap?down:right).map(v=>v*sx),row_direction:(swap?right:down).map(v=>v*sy)};
      const display=viewer.displayOrientation(series);
      assert.deepEqual(viewer.orientationMarkers(series,display),expected);
      assert.deepEqual(viewer.displayOrientation(series,false),{a:1,b:0,c:0,d:1});
      const columns=7,rows=5,width=420,height=300,view={zoom:1.4,x:21,y:-17};
      const t=viewer.imageTransform(columns,rows,width,height,view,display);
      const displayColumns=swap?rows:columns,displayRows=swap?columns:rows;
      const scale=Math.min(width/displayColumns,height/displayRows)*view.zoom;
      const origin=[(width-displayColumns*scale)/2+view.x,(height-displayRows*scale)/2+view.y];
      // Independent expected raster location for every asymmetric source pixel.
      for(let x=0;x<columns;x++) for(let y=0;y<rows;y++) {
        const u=swap?(sy>0?y:rows-1-y):(sx>0?x:columns-1-x);
        const v=swap?(sx>0?x:columns-1-x):(sy>0?y:rows-1-y);
        const screen=viewer.pixelToScreen([x,y],t);
        near(screen[0],origin[0]+(u+.5)*scale);near(screen[1],origin[1]+(v+.5)*scale);
        const roundTrip=viewer.screenToPixel(screen,t);near(roundTrip[0],x);near(roundTrip[1],y);
        // Canvas drawImage starts at (-.5,-.5). Its source pixel centre (x+.5,y+.5)
        // and the contour vertex (x,y) must coincide under the SAME canvas matrix.
        const imagePoint=[t.a*((x+.5)-.5)+t.c*((y+.5)-.5)+t.x,t.b*((x+.5)-.5)+t.d*((y+.5)-.5)+t.y];
        near(imagePoint[0],screen[0]);near(imagePoint[1],screen[1]);
      }
      const anchor=[151.2,92.8],g={columns,rows,width,height,display};
      const pixel=viewer.screenToPixel(anchor,t),next=viewer.zoomAt(view,1.25,anchor,g);
      const projected=viewer.pixelToScreen(pixel,viewer.imageTransform(columns,rows,width,height,next,display));
      near(projected[0],anchor[0]);near(projected[1],anchor[1]);
    });
  }
}

test('edge letters follow stored orientation when standard display is disabled',()=>{
  const series={column_direction:[1,0,0],row_direction:[0,-1,0]};
  assert.deepEqual(viewer.orientationMarkers(series,viewer.displayOrientation(series,false)),{left:'R',right:'L',top:'P',bottom:'A'});
  assert.deepEqual(viewer.orientationMarkers(series,viewer.displayOrientation(series,true)),{left:'R',right:'L',top:'A',bottom:'P'});
});

test('oblique edges stay as stored and use at most two letters, strongest first',()=>{
  for(const series of [
    {column_direction:[.8,0,.6],row_direction:[0,1,0]},
    {column_direction:[Math.SQRT1_2,Math.SQRT1_2,0],row_direction:[-Math.SQRT1_2,Math.SQRT1_2,0]},
  ]) assert.deepEqual(viewer.displayOrientation(series),{a:1,b:0,c:0,d:1});
  assert.deepEqual(viewer.orientationMarkers({column_direction:[.8,0,.6],row_direction:[0,1,0]}),{left:'RF',right:'LH',top:'A',bottom:'P'});
  assert.equal(viewer.directionLabel([Math.sqrt(1-.3**2),-.3,0]),'LA');
  assert.equal(viewer.directionLabel([Math.sqrt(1-.299**2),-.299,0]),'L');
  assert.equal(viewer.directionLabel([-.4,.5,.7681145748]),'HP');
  assert.equal(viewer.directionLabel([0,0,-1]),'F');
  assert.equal(viewer.directionLabel([NaN,0,0]),'?');
});

test('canvas image and contours use one affine for every signed permutation at device pixel ratio 2',()=>{
  const priorWindow=global.window;global.window={devicePixelRatio:2};
  try {
    for(const swap of [false,true]) for(const sx of [-1,1]) for(const sy of [-1,1]) {
      const series={columns:7,rows:5,slices:3,modality:'CT',orientation:'axial',
        column_direction:swap?[0,sx,0]:[sx,0,0],row_direction:swap?[sy,0,0]:[0,sy,0],
        window_presets:[{id:'test',label:'Test',center:40,width:400}]};
      const display=viewer.displayOrientation(series),g={...series,width:420,height:300,display};
      const elements=Object.fromEntries(['canvas','top','bottom','left','right','readout','opacity','mode'].map(k=>[k,{style:{},setAttribute(){}}]));
      elements.opacity.value='80';elements.mode.value='outline';
      let matrix,imagePixel,contourPixel,drawCount=0;
      const map=([x,y])=>[matrix[0]*x+matrix[2]*y+matrix[4],matrix[1]*x+matrix[3]*y+matrix[5]];
      const ctx={setTransform(...m){matrix=m;drawCount++;},drawImage(img,x,y,w,h){
        assert.equal(w,7);assert.equal(h,5);imagePixel=map([x+2.5,y+1.5]);
      },beginPath(){},rect(){},clip(){},moveTo(x,y){contourPixel=map([x,y]);},lineTo(){},closePath(){},stroke(){}};
      viewer.Viewer.prototype.draw.call({el:k=>elements[k],geometry:()=>g,info:{series},window:'test',index:1,
        view:{zoom:1.7,x:19,y:-31},ctx,image:{},paths:[{key:'roi',paths:[[[2,1],[4,1],[4,3]]]}],
        visible:new Set(['roi']),rois:[{key:'roi',color:'#123456'}]});
      assert.equal(drawCount,1);assert.deepEqual(contourPixel,imagePixel);
      assert.deepEqual(['top','bottom','left','right'].map(k=>elements[k].textContent),['A','P','R','L']);
    }
  } finally {global.window=priorWindow;}
});

test('preselection includes eligible CT/MR and excludes scouts, localisers and PET',()=>{
  const rows=[{...ct,key:'ct',slices:20},{...mr,key:'mr',slices:80},
    {...ct,key:'short',slices:3},{...ct,key:'scout',slices:30,description:'CT Scout'},
    {...mr,key:'localiser',slices:25,image_type:['LOCALIZER']},{...pet,key:'pet',slices:200}];
  assert.deepEqual(ui.preselectSeries(rows),['ct','mr']);
  assert.deepEqual(ui.preselectSeries([rows[2]]),['short']);
  assert.deepEqual(ui.preselectSeries([rows[5]]),['pet']);
  assert.deepEqual(ui.preselectSeries([]),[]);
});

const defaultsCatalog=[task('total'),task('nv_segment_ctmr_ct_body'),task('total_mr',{modality:'MR'}),
  task('nv_segment_ctmr_mri_body',{modality:'MR'}),task('nv_reason_ct_report',{output:'report'})];
test('defaults follow CT/MR mix, availability, and user edits until restored',()=>{
  assert.deepEqual([...ui.defaultSelection(defaultsCatalog,[ct])],['total','nv_segment_ctmr_ct_body']);
  assert.deepEqual([...ui.defaultSelection(defaultsCatalog,[mr])],['total_mr','nv_segment_ctmr_mri_body']);
  assert.equal(ui.defaultSelection(defaultsCatalog,[ct,mr]).size,4);
  assert.equal(ui.defaultSelection(defaultsCatalog,[pet]).size,0);
  assert.equal(ui.defaultSelection(defaultsCatalog.map(t=>({...t,enabled:false})),[ct,mr]).size,0);
  assert.deepEqual([...ui.defaultSelection([task('total')],[ct])],['total']);
  const edited=new Set(['nv_reason_ct_report']);
  assert.deepEqual(ui.defaultSelection(defaultsCatalog,[ct,mr],edited,true),edited);
  assert.equal(ui.defaultSelection(defaultsCatalog,[ct,mr],edited,false).size,4);
  assert.equal(ui.defaultSelection(defaultsCatalog,[mr],new Set(),true).size,0);
});

test('CT starts with the newer whole-body model and falls back to the earlier one',()=>{
  const newer=[...defaultsCatalog,task('total_v3')];
  assert.deepEqual([...ui.defaultSelection(newer,[ct])].sort(),['nv_segment_ctmr_ct_body','total_v3']);
  assert.deepEqual(ui.defaultModels(newer,'CT'),['total_v3','nv_segment_ctmr_ct_body']);
  const disabled=[...defaultsCatalog,task('total_v3',{enabled:false,status:'not_enabled_on_this_server'})];
  for(const catalog of [defaultsCatalog,disabled]){
    assert.deepEqual([...ui.defaultSelection(catalog,[ct])],['total','nv_segment_ctmr_ct_body']);
    assert.deepEqual(ui.defaultModels(catalog,'CT'),['total','nv_segment_ctmr_ct_body']);
  }
  // Before the setup no model runs. The newer one is still the default.
  assert.equal(ui.defaultModels([task('total',{enabled:false}),task('total_v3',{enabled:false})],'CT')[0],'total_v3');
  assert.deepEqual(ui.defaultModels(newer,'MR'),['total_mr','nv_segment_ctmr_mri_body']);
  assert.deepEqual(ui.defaultModels(newer,'PT'),[]);
  // Someone who chose the earlier version keeps it.
  assert.deepEqual([...ui.defaultSelection(newer,[ct],new Set(['total']),true)],['total']);
});

test('Targets says when a server has only the earlier whole-body model',()=>{
  assert.match(ui.modelToRunNote(defaultsCatalog,'total_v3'),/only the earlier version, which works too/);
  assert.equal(ui.modelToRunNote([...defaultsCatalog,task('total_v3')],'total_v3'),'');
  assert.equal(ui.modelToRunNote([],'total_v3'),'');
  assert.equal(ui.modelToRunNote(defaultsCatalog,'body'),'');
  const install=task('total_v3',{enabled:false,status:'server_installation_required',status_note:'Install it on a server.'});
  assert.equal(ui.modelToRunNote([install],'total_v3'),'Install it on a server.');
});

test('the model list says which whole-body CT model is newer',()=>{
  const purpose=name=>ui.presentation(task(name),metadata).purpose;
  assert.match(purpose('total'),/^Earlier version/);
  assert.match(purpose('total_v3'),/^Default CT starting model.*Newer/);
});

test('segmentation action restores modality defaults and removes all segmentation models',()=>{
  const report='nv_reason_ct_report',selected=new Set([report]);
  const both=ui.primarySelection(selected,'segment',true,defaultsCatalog,[ct,mr],[ct,mr]);
  assert.equal(both.size,5);
  assert.deepEqual(ui.primarySelection(both,'segment',false,defaultsCatalog,[ct,mr]),selected);
  assert.deepEqual(ui.primarySelection(new Set([report,'disappeared_model']),'segment',false,defaultsCatalog,[ct,mr]),selected);
  assert(!ui.primarySelection(new Set(),'report',false,defaultsCatalog,[ct,mr]).size);
});

test('per-series plan subsets models and reports, names unprocessable series and missing PET pairs',()=>{
  const cbct={...ct,key:'cbct',cbct:true};
  const selected=new Set(defaultsCatalog.map(t=>t.name));
  const plan=ui.seriesPlan([ct,mr,cbct],selected,defaultsCatalog);
  assert.deepEqual(plan.map(p=>p.models.map(t=>t.name)),[
    ['total','nv_segment_ctmr_ct_body','nv_reason_ct_report'],
    ['total_mr','nv_segment_ctmr_mri_body'],['total','nv_segment_ctmr_ct_body']]);
  assert(plan.every(p=>!p.reason));
  assert.equal(ui.seriesPlan([ct],selected,[...defaultsCatalog].reverse())[0].models.at(-1).name,'nv_reason_ct_report');
  assert.match(ui.seriesPlan([mr],new Set(['total']),defaultsCatalog)[0].reason,/No compatible model/);
  assert.match(ui.seriesPlan([cbct],new Set(['nv_reason_ct_report']),defaultsCatalog)[0].reason,/CBCT/);
  const paired=task('paired',{modality:'PT',requires_ct:true});
  assert.match(ui.seriesPlan([pet],new Set(['paired']),[paired])[0].reason,/same Study/);
  assert.equal(ui.seriesPlan([pet],new Set(['paired']),[paired],[pet,ct])[0].reason,'');
});

test('interactive models stay visible but are disabled for more than one series',()=>{
  const prompted=task('synthetic_prompt',{prompt:'points'});
  assert.equal(ui.batchBlockedReason(prompted,[ct,mr],[ct,mr]),'Select a single series to use interactive models');
  assert.equal(ui.batchBlockedReason(prompted,[ct],[ct]),'');
  assert.match(ui.seriesPlan([ct,mr],new Set(['synthetic_prompt']),[prompted])[0].reason,/single series/);
});

test('job titles and grouping keep batch series together in series order',()=>{
  assert.equal(ui.jobTitle({series:{description:'Synthetic CT',modality:'CT'}}),'Synthetic CT · CT');
  assert.equal(ui.jobTitle({series:{description:'',modality:'PT'}}),'Image series · PET');
  assert.equal(ui.jobTitle({models:['total']}),'1 model · segmentation job');
  assert.equal(ui.jobTitle({models:['total']},'nv_reason_ct_report',true),'Segmentation results');
  assert.equal(ui.jobTitle({models:['nv_reason_ct_report']}),'AI draft report');
  const jobs=[{id:'old',created:1},{id:'second',batch_id:'batch',batch_index:2,created:3},
    {id:'new',created:4},{id:'first',batch_id:'batch',batch_index:1,created:2}];
  assert.deepEqual(ui.groupBatchJobs(jobs).map(j=>j.id),['new','first','second','old']);
  assert.equal(jobs[1].id,'second','Grouping does not mutate input ordering');
});

test('job status formats stage counts, elapsed time and CPU activity without false stalls',()=>{
  const job={status:'processing',created:100,current_task:'total',stage:'Validating RTSTRUCT geometry',stage_key:'rtstruct_validation',stage_done:43,stage_total:117,stage_started:120,last_activity:130,last_cpu_activity:195,stall_threshold:20};
  const result=ui.jobProgress(job,200);
  assert.equal(result.text,'total: Validating RTSTRUCT geometry · 43/117 structures');
  assert.equal(result.elapsed,'Elapsed 1m 40s');assert.equal(result.stageTime,'stage 1m 20s');
  assert.equal(result.last,'last activity 5 s ago');assert.equal(result.warning,'');
  assert.equal(result.percent,100*43/117);
  assert.match(ui.jobProgress({...job,last_cpu_activity:130},200).warning,/The model has shown no activity for/);
  assert.match(ui.jobProgress({...job,task_remote:true},200).warning,/The model has shown no activity for/);
  assert.equal(ui.jobProgress({...job,status:'complete',updated:180},200).warning,'');
  assert.equal(ui.jobProgress({status:'processing',detail:'Starting'},200).percent,null);
});

test('model checklist shows completed duration, running elapsed and waiting models',()=>{
  const rows=ui.modelChecklist({status:'processing',models:['first','second','third'],completed_models:['first'],current_task:'second',task_timings:{first:{duration:65,status:'done'},second:{started:100,status:'running'}}},130);
  assert.deepEqual(rows.map(row=>row.status),['done','running','waiting']);
  assert.equal(rows[0].text,'✓ first · done · 1m 5s');
  assert.equal(rows[1].text,'second · running · 30s');
  assert.equal(ui.modelChecklist({status:'failed',models:['second'],current_task:'second',task_timings:{second:{status:'failed'}}})[0].status,'failed');
});


test('queued recovery and transfers do not display a previous task stage as current',()=>{
  const stale={status:'queued',current_task:'total',detail:'Retry queued',stage:'Validating RTSTRUCT geometry',stage_done:43,stage_total:117,stage_started:100,last_activity:100,progress:0,created:90,stall_warning:true};
  assert.equal(ui.jobProgress(stale,2000).text,'Retry queued');
  assert.equal(ui.jobProgress(stale,2000).percent,0);
  assert.equal(ui.jobProgress(stale,2000).warning,'');
  assert.equal(ui.jobProgress({...stale,status:'transferring',detail:'Sending DICOM series'},2000).text,'Sending DICOM series');
});


test('a finished task waiting for export never shows a task stall warning',()=>{
  const result=ui.jobProgress({status:'processing',current_task:'total',created:100,stage:'Exporting results',stage_done:1,stage_total:1,last_activity:100,stall_warning:true,task_timings:{total:{status:'done'}}},2000);
  assert.equal(result.activeStage,false);assert.equal(result.warning,'');assert.equal(result.percent,null);
});

test('models accepted with no structures are shown as completed with their duration',()=>{
  const rows=ui.modelChecklist({status:'complete',models:['total'],no_structures_found:['total'],task_timings:{total:{status:'failed',duration:15}}});
  assert.equal(rows[0].text,'✓ total · done · 15s');
});

test('job progress and checklist use the catalog title of a model',()=>{
  const title=name=>ui.presentation(task(name),metadata).title;
  const job={status:'processing',models:['total','cads_open_556_rt_oars'],completed_models:['total'],current_task:'cads_open_556_rt_oars',
    stage:'Running',stage_done:1,stage_total:2,created:100,task_timings:{}};
  assert.deepEqual(ui.modelChecklist(job,200,title).map(row=>row.text),
    ['✓ Whole-body organs · TotalSegmentator · done','Radiotherapy organs at risk · CADS · running']);
  assert.match(ui.jobProgress(job,200,title).text,/^Radiotherapy organs at risk · CADS: Running/);
});

test('job messages show the titles of the models of the job',()=>{
  const title=name=>ui.presentation(task(name),metadata).title;
  const job={status:'complete_with_errors',models:['total','cads_open_556_rt_oars'],created:100,finished:200,
    detail:'No structures found by total, cads_open_556_rt_oars. See total_mr.'};
  assert.equal(ui.jobProgress(job,200,title).text,
    'No structures found by Whole-body organs · TotalSegmentator, Radiotherapy organs at risk · CADS. See total_mr.');
});

test('a finished transfer shows one size',()=>{
  assert.equal(ui.transferText({}),'');
  assert.equal(ui.transferText({transferred_bytes:93847552,total_bytes:93847552}),'89.5 MiB sent to the worker');
  assert.equal(ui.transferText({transferred_bytes:1048576,total_bytes:93847552}),'1.0 MiB of 89.5 MiB sent to the worker');
});

test('the job count covers every job and names the active ones',()=>{
  const jobs=['complete','failed','processing'].map(status=>({status}));
  assert.deepEqual(ui.jobCount([]),{text:'0',label:'0 jobs, 0 active'});
  assert.deepEqual(ui.jobCount(jobs.slice(0,2)),{text:'2',label:'2 jobs, 0 active'});
  assert.deepEqual(ui.jobCount(jobs),{text:'3 · 1 active',label:'3 jobs, 1 active'});
});

test('worker status is green when reachable, amber when limited and red only when unreachable',()=>{
  const ssh={status:'ok',worker_mode:'ssh',worker_reachable:true,gpu_free_mb:20173,gpu_total_mb:24576};
  assert.deepEqual(ui.workerStatus(ssh),{text:'Worker reachable · GPU memory 19.7 / 24.0 GiB free',level:'good'});
  assert.deepEqual(ui.workerStatus({...ssh,gpu_free_mb:null,gpu_total_mb:null}),
    {text:'Worker reachable · GPU memory not reported',level:'warning'});
  assert.deepEqual(ui.workerStatus({...ssh,status:'degraded',worker_reachable:false,gpu_free_mb:null,gpu_total_mb:null}),
    {text:'Worker unreachable',level:'bad'});
  assert.equal(ui.workerStatus({...ssh,status:'degraded'}).level,'warning');
  assert.match(ui.workerStatus({...ssh,status:'degraded',catalog_error:'x'}).text,/Model list could not be refreshed/);
  const remote=ui.workerStatus({...ssh,status:'degraded',worker_mode:'local',remote_gpu_tasks:['x'],remote_worker_reachable:false});
  assert.deepEqual(remote,{text:'GPU available · 19.7 / 24.0 GiB free · Remote GPU worker unreachable',level:'warning'});
  assert.equal(ui.workerStatus({status:'ok',worker_mode:'colab',worker_reachable:true}).level,'good');
});

test('GTRC PET/CT options require user-entered FDG threshold, allow PSMA default/override, and resolve multiple matching CTs',()=>{
  const petSeries={...pet,key:'pet1'};
  const ct1={...ct,key:'ct1'};
  const ct2={...ct,key:'ct2'};
  assert.equal(ui.matchingCTSeries(petSeries,[petSeries,ct1,ct2]).length,2);

  // FDG requires user-entered threshold in [0.1, 100.0]
  assert.match(ui.validateGtrcOptions(new Set(['gtrc_fdg_petct_ttb']),[petSeries],[petSeries,ct1],{fdgThreshold:''}).error,/requires a patient-specific FDG SUVbw threshold/);
  assert.match(ui.validateGtrcOptions(new Set(['gtrc_fdg_petct_ttb']),[petSeries],[petSeries,ct1],{fdgThreshold:'0.02'}).error,/between 0.1 and 100.0/);
  const fdgValid=ui.validateGtrcOptions(new Set(['gtrc_fdg_petct_ttb']),[petSeries],[petSeries,ct1],{fdgThreshold:'2.97'});
  assert.equal(fdgValid.error,'');
  assert.deepEqual(fdgValid.taskOptions,{gtrc_fdg_petct_ttb:{suv_threshold:2.97,source:'user-entered'}});

  // PSMA uses published-default 3.0 unless edited/overridden
  const psmaDefault=ui.validateGtrcOptions(new Set(['gtrc_psma_petct_ttb']),[petSeries],[petSeries,ct1],{psmaThreshold:'3.0',psmaEdited:false});
  assert.equal(psmaDefault.error,'');
  assert.deepEqual(psmaDefault.taskOptions,{gtrc_psma_petct_ttb:{suv_threshold:3.0,source:'published-default'}});
  const psmaOverride=ui.validateGtrcOptions(new Set(['gtrc_psma_petct_ttb']),[petSeries],[petSeries,ct1],{psmaThreshold:'2.5',psmaEdited:true});
  assert.equal(psmaOverride.error,'');
  assert.deepEqual(psmaOverride.taskOptions,{gtrc_psma_petct_ttb:{suv_threshold:2.5,source:'user-entered'}});

  // Multiple matching CTs require explicit companion selection
  assert.match(ui.validateGtrcOptions(new Set(['gtrc_psma_petct_ttb']),[petSeries],[petSeries,ct1,ct2],{psmaThreshold:'3.0'}).error,/Multiple CT series/);
  const explicitCt=ui.validateGtrcOptions(new Set(['gtrc_psma_petct_ttb']),[petSeries],[petSeries,ct1,ct2],{psmaThreshold:'3.0',ctSeriesKey:'ct2'});
  assert.equal(explicitCt.error,'');
  assert.equal(explicitCt.taskOptions.gtrc_psma_petct_ttb.ct_series_key,'ct2');
});

// Minimal DOM for the same control readers and renderers the portal uses.
const targets = ui.GuidelineTargets;
class TargetElement {
  constructor(tag) { this.tag = tag; this.children = []; this.value = ''; }
  append(...items) { this.children.push(...items); }
  replaceChildren(...items) { this.children = items; }
  set textContent(text) { this.label = text; this.children = []; }
  get textContent() { return [this.label, ...this.children.map(x => x.textContent)].join(' '); }
  find(tag) { return [...(this.tag === tag ? [this] : []), ...this.children.flatMap(x => x.find(tag))]; }
  get childElementCount() { return this.children.length; }
  setAttribute(name, value) { this[name] = value; }
  focus() { this.focused = true; }
  reportValidity() { return true; }
  set innerHTML(_) { throw Error('Unexpected HTML'); }
}
function targetTest(name, fn) {
  test('targets · ' + name, t => {
    global.document = {createElement:tag => new TargetElement(tag)};
    t.after(() => { delete global.document; });
    return fn(new TargetElement('div'),t);
  });
}
targetTest('unknown, false, true, enum, set and empty set', box => {
  const fields = ['boolean','enum','enum_set'].map(type => [type, targets.question(box,
    {type, kind:'clinical', question:type, values:['left','right']})]);
  const read = () => targets.answers('example', fields, []);
  assert.deepEqual(read(), {schema:'rtsegmentator.clinical-facts',schema_version:'1.0',protocol_id:'example',
    facts:{},parameter_selections:{}});
  const [bool, choice] = box.find('select');
  const [unknown, left, right] = box.find('input');
  assert.equal(unknown.checked, true);
  unknown.checked = false;
  unknown.onchange();
  bool.value = 'no';
  choice.value = 'left';
  assert.deepEqual(read().facts, {boolean:false,enum:'left',enum_set:[]});
  bool.value = 'yes';
  left.checked = right.checked = true;
  left.onchange();
  assert.deepEqual(read().facts, {boolean:true,enum:'left',enum_set:['left','right']});
  unknown.checked = true;
  unknown.onchange();
  assert.equal(left.checked, false);
  assert.equal(read().facts.enum_set, undefined);
  right.checked = true;
  right.onchange();
  assert.deepEqual(read().facts.enum_set, ['right']);
});
targetTest('parameters start blank and preserve zero', box => {
  const params = [['distance',targets.parameter(box,{name:'distance',unit:'mm',qualifier:'approximate',range:{min:5,max:7}})],
    ['offset',targets.parameter(box,{name:'offset',unit:'cm',options:[0,1]})]];
  const read = () => targets.answers('example', [], params).parameter_selections;
  assert.deepEqual(read(), {});
  const [number] = box.find('input');
  assert.deepEqual([number.min,number.max,number.step],[5,7,'any']);
  assert.match(box.textContent,/about 5 to 7 mm/);
  number.value = '5.5';
  box.find('select')[0].value = '0';
  assert.deepEqual(read(), {distance:5.5,offset:0});
});
targetTest('outdated plan and late preview cannot start a build', () => {
  const gate = targets.planGate();
  assert.equal(gate.ready(), false);
  const first = gate.invalidate();
  gate.accept(first);
  assert.equal(gate.ready(), true);
  gate.invalidate();
  gate.accept(first);
  assert.equal(gate.ready(), false);
  gate.accept(gate.invalidate());
  assert.equal(gate.ready(), true);
});
targetTest('catalog text, warnings and citations', box => {
  const markup = '<b onclick="bad()">ROI</b>';
  const source = {title:markup,year:2001,issuing_body:'Test',document_type:'guideline'};
  targets.catalogEntry(box, {title:markup,source,encoder_notes:markup,currency:{stale:true,unscreened_candidates:1,
    newer_current_sources:[source]},evidence_verification:{status:'absent'},
    model_sources:[{roi:markup,task:'total',status:'missing',reason:'missing_file'}],
    supplied_sources:[{roi:markup,definition_note:markup}]});
  targets.question(box,{type:'boolean',question:markup,note:markup,kind:'source_conflict',
    rule_refs:[{locator:'Test location',rule_id:'test',quote:markup}]});
  assert.ok(box.textContent.split(markup).length >= 8);
  assert.equal(box.find('b').length,0);
  for (const text of ['never checked','have not been read yet','Quotations not yet checked','total','Test location','Two passages of the guideline differ here.']) assert.ok(box.textContent.includes(text));
  assert.equal(viewer.roiLabel({name:markup,dicom_type:'CTV',partial:true}),markup+' · CTV · partial');
});
targetTest('citations print the paper place when present and the locator otherwise', box => {
  targets.question(box, {type:'boolean', question:'Place?', kind:'clinical', rule_refs:[
    {source_id:'example', rule_id:'r1', locator:'uro.txt, text L144', place:'Table 4'},
    {source_id:'example', rule_id:'r2', locator:'p. 1'}]});
  assert.ok(box.textContent.includes('example · r1 · Table 4'), box.textContent);
  assert.ok(!box.textContent.includes('uro.txt'), box.textContent);
  assert.ok(box.textContent.includes('example · r2 · p. 1'), box.textContent);
});
targetTest('plan decisions, companions, blockers, operations and checklist', box => {
  const items = ['included','excluded','unresolved','included','included'].map((status,i) => ({name:'V'+i,status,
    outputs:i===0 || i===4 ? [{name:'V'+i}] : [],effective_constructibility:i===4?'partial':'full',
    unknown_facts:i===2?['flag']:[],condition:{equals:{fact:'flag',value:true}}}));
  items[0].part_of_target = {name:'Pair',companions:[{name:'V2',status:'unresolved',outputs:[]}],warnings:['target_part_missing']};
  items[3].rules_not_executed = [{reason:'Draw by hand',rule_refs:[{rule_id:'manual',locator:'Test'}]}];
  const plan = {title:'Test',volumes:items,organs_at_risk:{organ:{name:'Organ',status:'unresolved',unknown_facts:['flag']}},
    warnings:[{message:'Overdue'}],unknown_facts:{flag:{question:'Flag?'}},source_conflicts:{},manual_evidence:[],clip_borders:[]};
  targets.renderPlan(box,{plan,steps:{V0:[{id:'grow',op:'expand',inputs:['seed'],anterior_mm:2},
    {id:'cut',op:'limit_extent',inputs:['grow','seed'],border:'inferior',direction:'superior',landmark:'centroid'}]}},
    {facts:[{key:'flag',question:'Flag?'}]});
  for (const text of ['Included when','Excluded.','Not decided yet.','Part of Pair','no output planned','Needed for · V2, Organ',
    'Flag?” answered Yes','To be drawn manually','Will be built by rule.','Will be built in part.','Draw by hand','manual',
    'anterior 2 mm','inferior border','keep superior']) assert.ok(box.textContent.includes(text),text);
  assert.ok(!box.find('article')[4].textContent.includes('Manual work remains.'));
});
const outcome = {name:'Shape',dicom_type:'CTV',outcome:'constructed',volume_cm3:2,inputs:{},partial_causes:[],
  omissions:{},missing_required:[],truncated_inputs:[]};
for (const [cause,text] of Object.entries({protocol_partial:'manual completion',omitted_inputs:'Optional inputs',
  truncated_inputs:'image boundary',target_part_missing:'companion structure'})) {
  targetTest('partial cause ' + cause, box => {
    assert.equal(targets.renderBuild(box,{state:'complete',structures:[{...outcome,partial:true,partial_causes:[cause]}]}),true);
    assert.ok(box.textContent.includes(text));
    assert.match(box.textContent,/partial/);
  });
}
targetTest('constructed, omitted and missing inputs, no output, failure and timeout', box => {
  const render = structures => targets.renderBuild(box,{state:'complete',structures});
  assert.equal(render([outcome]),true);
  assert.match(box.textContent,/Constructed.*2 cm³/);
  assert.equal(render([{...outcome,volume_cm3:122.34532739257813}]),true);
  assert.match(box.textContent,/Constructed.*122\.3 cm³/);
  assert.doesNotMatch(box.textContent,/122\.34/);
  const input = status => ({source_kind:'supplied_rtstruct',source:{roi:'GTV'},status});
  render([{...outcome,inputs:{drawn:input('segmented'),other:input('truncated_at_field_edge')}}]);
  assert.match(box.textContent,/drawn · Supplied RTSTRUCT · GTV other · Supplied RTSTRUCT · GTV · truncated at field edge/);
  assert.equal(render([{...outcome,outcome:'not_constructed',missing_required:['seed'],reason:'missing_required_input',
    omissions:{region:'failed'},truncated_inputs:['sample']}]),false);
  assert.match(box.textContent,/Nothing was built.*Not built.*Omitted region.*Cut at the image boundary · sample.*Missing required inputs · seed/);
  assert.doesNotMatch(box.textContent,/cm³/);
  assert.equal(render([]),false);
  assert.match(box.textContent,/Nothing was built/);
  for (const [reason,text] of [['timeout','timed out'],['builder_failed','export failed']]) {
    targets.renderBuild(box,{state:'failed',reason,detail:'Private log'});
    assert.ok(box.textContent.includes(text));
    assert.doesNotMatch(box.textContent,/Private log/);
  }
});
targetTest('no persistent answers or HTML interpolation', () => {
  const source = require('node:fs').readFileSync(require.resolve('../static/app.js'),'utf8');
  const code = source.slice(source.indexOf('const GuidelineTargets'),source.indexOf("if (typeof document !== 'undefined')"));
  assert.ok(code.includes('clinical-facts'));
  assert.doesNotMatch(code,/localStorage|sessionStorage|cookie|indexedDB|innerHTML|insertAdjacentHTML|location\./i);
});
targetTest('job form, multipart build, viewer, history, delete and cleanup', async (host, t) => {
  const source = {title:'Synthetic',issuing_body:'Test',year:2001,document_type:'guideline'};
  const protocol = {id:'example',title:'Sample',source,currency:{newer_current_sources:[]},evidence_verification:{status:'verified'},
    model_sources:[],supplied_sources:[{input:'seed',roi:'Sample'}],facts:[{key:'flag',type:'boolean',kind:'clinical',question:'Flag?'}],parameters:[]};
  const record = {id:'abc',created:1,title:'Sample',state:'complete',structures:[outcome]};
  const requests = [], views = [];
  const previous = global.fetch;
  let built = false;
  t.after(() => { global.fetch = previous; delete global.confirm; });
  global.fetch = async (url, options) => {
    const route = url.replace('/api/v1/jobs/example/targets','');
    requests.push({route,...options});
    let data;
    if (route === '/protocols') data = [protocol];
    else if (route === '/plan?steps=true') data = {plan:{title:'Sample',warnings:[],source_conflicts:{},unknown_facts:{},
      volumes:[],organs_at_risk:{}},steps:{}};
    else if (options.method === 'POST') { built = true; data = {id:'abc'}; }
    else if (options.method === 'DELETE') { built = false; data = {}; }
    else data = route === '/abc' ? record : built ? [record] : [];
    return {ok:true,text:async () => JSON.stringify(data)};
  };
  const settle = () => new Promise(resolve => setImmediate(resolve));
  const clear = targets.mount(host,'example',id => views.push(id));
  await settle();
  const [form] = host.find('form');
  const [picker] = host.find('select');
  picker.value = 'example';
  picker.onchange();
  form.onchange();
  const button = text => host.find('button').find(b => b.label === text);
  const [file] = host.find('input');
  file.files = [];
  const answer = host.find('select')[1];
  answer.value = 'no';
  form.onchange();
  await button('Review plan').onclick();
  assert.equal(button('Start build').disabled,false);
  file.files = [new Blob(['synthetic'])];
  form.onchange();
  assert.ok(button('Start build').disabled);
  await button('Review plan').onclick();
  await button('Start build').onclick();
  await settle();
  const posts = requests.filter(r => r.method === 'POST');
  assert.deepEqual(posts.map(p => p.route),['/plan?steps=true','/plan?steps=true','']);
  assert.equal(posts[2].body.get('facts'),posts[1].body);
  assert.equal(JSON.parse(posts[1].body).facts.flag,false);
  assert.equal(await posts[2].body.get('rtstruct').text(),'synthetic');
  assert.equal(answer.value,'no');
  assert.equal(host.find('a')[0].href,'/api/v1/jobs/example/targets/abc/download');
  assert.ok(button('Sample · Build finished · '+new Date(1000).toLocaleString()));
  button('Show in viewer').onclick();
  global.confirm = () => false;
  await button('Delete build').onclick();
  assert.ok(built);
  global.confirm = () => true;
  await button('Delete build').onclick();
  await settle();
  assert.deepEqual(views,['abc',undefined]);
  assert.match(host.textContent,/No builds yet/);
  clear();
  assert.equal(host.childElementCount,0);
  assert.ok(requests.every(r => r.signal.aborted));
});

targetTest('a 409 build refusal clears the preview until the plan is reviewed again', async (host, t) => {
  const source = {title:'Synthetic',issuing_body:'Test',year:2001,document_type:'guideline'};
  const protocol = {id:'example',title:'Sample',source,currency:{newer_current_sources:[]},
    evidence_verification:{status:'verified'},supplied_sources:[],
    model_sources:[{roi:'sample',task:'test_task',required:true,status:'missing',reason:'missing_file'}],
    facts:[{key:'flag',type:'boolean',kind:'clinical',question:'Flag?'}],parameters:[]};
  const record = {id:'abc',created:1,title:'Sample',state:'complete',structures:[]};
  const requests = [];
  const previous = global.fetch;
  let refuse = true;
  t.after(() => { global.fetch = previous; });
  global.fetch = async (url, options = {}) => {
    const route = url.replace('/api/v1/jobs/example/targets','');
    requests.push({route,...options});
    if (route === '/protocols') return {ok:true,text:async () => JSON.stringify([protocol])};
    if (route === '/plan?steps=true') return {ok:true,text:async () => JSON.stringify({plan:{title:'Sample',
      plan_sha256:'a'.repeat(64),warnings:[],source_conflicts:{},unknown_facts:{},volumes:[],organs_at_risk:{}},steps:{}})};
    if (options.method === 'POST') return refuse
      ? {ok:false,status:409,text:async () => JSON.stringify({detail:'The plan changed after the preview. Preview it again.'})}
      : {ok:true,text:async () => JSON.stringify({id:'abc'})};
    return {ok:true,text:async () => JSON.stringify(route === '/abc' ? record : [])};
  };
  const settle = () => new Promise(resolve => setImmediate(resolve));
  const clear = targets.mount(host,'example',() => {},name => name === 'test_task' ? 'Test model' : name,
    name => name === 'test_task' ? 'Needs an RTsegmentator server.' : '');
  await settle();
  assert.match(host.textContent,/Sample \(required input\) · Missing\. The model file is missing\. Model to run · Test model\. Needs an RTsegmentator server\./);
  const [form] = host.find('form');
  const [picker] = host.find('select');
  picker.value = 'example';
  picker.onchange();
  form.onchange();
  const button = text => host.find('button').find(b => b.label === text);
  const posts = () => requests.filter(r => r.method === 'POST').length;
  await button('Review plan').onclick();
  assert.equal(button('Start build').disabled,false);
  assert.match(host.textContent,/Plan ready\./);
  assert.match(host.textContent,/Plan · Sample/);
  await button('Start build').onclick();
  await settle();
  assert.equal(posts(),2);
  assert.ok(host.find('p').some(p => p.label === 'The plan changed after the preview. Preview it again.'));
  assert.equal(button('Start build').disabled,true);
  assert.doesNotMatch(host.textContent,/Plan ready\./);
  assert.doesNotMatch(host.textContent,/Plan · Sample/);
  await button('Start build').onclick();
  await settle();
  assert.equal(posts(),2);
  refuse = false;
  await button('Review plan').onclick();
  assert.equal(button('Start build').disabled,false);
  await button('Start build').onclick();
  await settle();
  assert.equal(posts(),4);
  clear();
});

targetTest('one-sided range limits and outside-range notice', box => {
  for (const qualifier of ['minimum','maximum'])
    targets.parameter(box,{name:qualifier,qualifier,range:{min:2,max:4},unit:'mm'});
  const [lo,hi] = box.find('input');
  assert.deepEqual([lo.min,lo.max,hi.min,hi.max],[2,undefined,undefined,4]);
  const volume = {name:'Test',status:'included',outputs:[{name:'Test'}],
    inputs_used:{seed:{definition_match:'approximation',definition_note:'Test outline'}},
    part_of_target:{name:'Pair',warnings:['target_part_missing'],companions:[]},
    qualified_distances:[{step:'internal_step',parameter:'min',unit:'mm',qualifier:'minimum',field:'margin_mm',
      value:[2,4],notice:'Above the printed range',rule_id:'Example'}]};
  const plan = {title:'Test',warnings:[],parameter_selections:{min:6},parameters:{min:{range:{min:2,max:4}}},
    unanswered_not_needed:{extra:{question:'Test question?'}},visual_references:['test_landmark'],
    unknown_facts:{},source_conflicts:{},manual_evidence:[],clip_borders:[],organs_at_risk:{},
    volumes:[volume,{name:'Other',status:'unresolved',common_manual_rules:[{reason:'Shared instruction'}]}]};
  targets.renderPlan(box,{plan,steps:{Test:[{id:'internal_step',op:'expand',inputs:['seed']}]}},{facts:[]});
  for (const phrase of ['Expand seed for Test','margin at least 6 mm (chosen; the guideline gives 2 to 4 mm; Above the printed range)','Pair · incomplete',
    'seed · approximation','These questions cannot change the plan','Test question?',
    'Holds under every answer','Shared instruction','Figures and landmarks to consult','test landmark'])
    assert.ok(box.textContent.includes(phrase),phrase);
  assert.doesNotMatch(box.textContent,/internal_step/);
  assert.doesNotMatch(box.textContent,/Example/);
});

targetTest('verification, corrections and topic attention', box => {
  const source = {title:'Sample',status:'superseded',superseded_by:['next'],
    corrections:[{reviewed:true,citation:'First'},{reviewed:false,citation:'Second'}]};
  for (const [status,phrase] of Object.entries({verified:'Quotations checked against the source text.',
    absent:'Quotations not yet checked against the source text.',stale:'The protocol or its sources changed',
    foreign:'The quotation check belongs to another file.',invalid:'The quotation check is invalid.'})) {
    box.replaceChildren();
    targets.catalogEntry(box,{title:'Sample',source,replacements:{next:'Second edition'},model_sources:[],supplied_sources:[],
      evidence_verification:{status,warning:'Example reason'},currency:{stale:true,newer_current_sources:[],
        attention:['never_checked','document_changed','report_incomplete','strategies_changed','replacement_withdrawn']}});
    for (const text of [phrase,'Source superseded by Second edition','Correction reviewed · First','Correction not reviewed · Second',
      'Topic never checked.','A document change awaits review.','The check report is incomplete or outdated.',
      'The saved searches changed.','A replacement was withdrawn.']) assert.ok(box.textContent.includes(text),text);
    assert.equal(box.textContent.includes('Example reason'),['stale','foreign'].includes(status));
    assert.doesNotMatch(box.textContent,/older than|overdue/);
  }
});

targetTest('manual-only build reports its saved instructions and source status', box => {
  for (const status of ['absent','stale','invalid','foreign']) {
    const record = {state:'complete',title:'Sample',structures:[],
      counts:{complete:0,partial:0,not_constructed:0,manual_only:1},
      plan:{evidence_verification:{status},source:{status:'current'},additional_sources:[{status:'superseded'}],
        volumes:[{name:'Point',dicom_type:'CTV',status:'included',outputs:[],rules_not_executed:[{reason:'Draw a point.'}]}]}};
    assert.equal(targets.renderBuild(box,record),false);
    assert.ok(box.textContent.includes('Protocol not verified ('+status+')'));
    assert.match(box.textContent,/Source superseded.*Point · CTV.*Draw a point/);
    assert.match(targets.buildSummary(record),/^Nothing was built\. See the manual work in the plan\./);
    assert.doesNotMatch(targets.buildSummary(record),/complete/);
  }
});

targetTest('reading labels and citations precede planning', box => {
  const read = targets.question(box,{kind:'source_conflict',type:'enum',question:'Choose',values:['test_value'],
    readings:{test_value:{label:'First passage',rule_refs:[{rule_id:'Example',locator:'Test page'}]}}});
  assert.match(box.textContent,/Two passages of the guideline differ here\. Choose the one your department follows\./);
  assert.match(box.textContent,/First passage.*Test page/);
  assert.doesNotMatch(box.textContent,/test_value/);
  box.find('select')[0].value='test_value';
  assert.equal(read(),'test_value');
});

const previewPlan = changes => ({title:'Sample',warnings:[],source_conflicts:{},unknown_facts:{},
  manual_evidence:[],clip_borders:[],volumes:[],organs_at_risk:{},...changes});

targetTest('states and restriction citations in list and detail', box => {
  const plan = previewPlan({clinical_decision:'The clinical decision on every structure remains with the clinician.',
    volumes:[{name:'Outer',state:'excluded by rule',status:'excluded',restriction_refs:[{locator:'Rule 12'}]},
      {name:'Inner',state:'not indicated by the answers given',status:'excluded'},
      {name:'Gap',state:'no rule of the protocol applies',status:'no_applicable_rule'}]});
  targets.renderPlan(box,{plan},{facts:[]});
  assert.equal(box.textContent.split(plan.clinical_decision).length,2);
  assert.ok(box.textContent.indexOf(plan.clinical_decision)<box.textContent.indexOf('Outer'));
  for (const group of [box.find('li'),box.find('article')]) {
    assert.equal(group.length,3);
    assert.match(group[0].textContent,/Outer.*Excluded by a rule of the guideline\..*Rule 12/);
    assert.ok(group[0].find('details')[0].open);
    assert.match(group[1].textContent,/Inner.*Not indicated by the answers given\./);
    assert.notEqual(group[0].find('p')[0].className,group[1].find('p')[0].className);
    assert.match(group[2].textContent,/No rule of the guideline applies to these answers\./);
  }
});

targetTest('executed steps preserve advice, full construction and distance qualifiers', box => {
  const plan = previewPlan({anatomy:{seed:{source:{roi:'urinary_bladder'}}},
    volumes:[{name:'Outline',state:'included',status:'included',effective_constructibility:'full',
      outputs:[{name:'Outline',executed_steps:['Expand urinary_bladder, margin 5 mm (minimum).',
        'Contract the result of step 1, margin 4 mm (maximum).',
        'Expand the result of step 2, anterior 2 mm (approximate).',
        'Set the border, offset 3 mm toward superior (optional).']}],
      advice:[{text:'Check the border.',rule_refs:[{locator:'Page one'}]},
        {text:'Review the outline.',rule_refs:[{locator:'Page two'}]}]}]});
  targets.renderPlan(box,{plan,steps:{Outline:[{id:'private_step',op:'expand',inputs:['seed'],rule_refs:[{locator:'Step passage'}]}]}},{facts:[]});
  const card=box.find('article')[0];
  assert.match(card.textContent,/Will be built by rule\..*Advice from the guideline.*Check the border.*Page one.*Review the outline.*Page two/);
  assert.doesNotMatch(card.textContent,/Manual work|urinary_bladder|private_step|seed/);
  assert.match(card.textContent,/Expand Urinary bladder, margin at least 5 mm\..*Step passage.*at most 4 mm.*about 2 mm.*optional 3 mm toward superior/);
});

targetTest('undecided work, labelled answers, open questions and enumeration limit', box => {
  const plan=previewPlan({answered_questions:[{question:'Which colour?',answer:'test_red',label:'Red sample'}],
    unknown_facts:{private_flag:{question:'Which shape?'}},unanswered_not_needed:{extra:{question:'Which size?'}},
    enumeration:{limit_reached:['Outline']},warnings:[{code:'enumeration_limit',message:'Generic limit'}],
    volumes:[{name:'Outline',state:'unresolved',status:'unresolved',unknown_facts:['private_flag'],
      common_manual_rules:[{reason:'Draw the outline.',rule_refs:[{locator:'Page one'}]}],
      rules_not_executed:[{reason:'Conditional work'}],advice:[{text:'Check the border.',rule_refs:[{locator:'Page two'}]}]},
      {name:'Other',state:'unresolved',status:'unresolved'}]});
  targets.renderPlan(box,{plan},{facts:[]});
  assert.match(box.textContent,/Your answers.*Which colour\? · Red sample.*Unanswered questions.*Which shape.*These questions cannot change the plan.*Which size/);
  assert.doesNotMatch(box.textContent,/private_flag|test_red|Conditional work|Generic limit|unresolved/i);
  const [first,other]=box.find('article');
  assert.match(first.textContent,/Not decided yet\..*Waits for · Which shape\?.*Holds under every answer.*Manual work.*Draw the outline.*Page one.*Advice from the guideline.*Check the border.*Page two/);
  assert.ok(first.textContent.includes('Too many open questions to check every combination. Answer more questions to decide this structure.'));
  assert.doesNotMatch(other.textContent,/Too many open questions/);
});

targetTest('enumeration labels and fallback preserve submitted values and conditions', box => {
  const fact={key:'colour',type:'enum',question:'Select test_red or no_label.',values:['test_red','no_label'],labels:{test_red:'Red sample'}};
  const read=targets.question(box,fact);
  targets.question(box,{...fact,type:'enum_set'});
  assert.deepEqual(box.find('option').map(o=>o.label),['Unknown','Red sample','no label']);
  assert.ok(box.find('label').some(l=>l.label==='Red sample'));
  assert.doesNotMatch(box.textContent,/test_red|no_label/);
  box.find('select')[0].value='test_red';
  assert.equal(read(),'test_red');
  const plan=previewPlan({volumes:[{name:'Ring',status:'unresolved',state:'unresolved',
    condition:{equals:{fact:'colour',value:'test_red'}}}]});
  targets.renderPlan(box,{plan},{facts:[fact]});
  assert.match(box.textContent,/Select Red sample or no label.*answered Red sample/);
  assert.doesNotMatch(box.textContent,/test_red|no_label/);
});

targetTest('regional link opens a separate protocol and organs need no target section', box => {
  const plan=previewPlan({organ_protocols:[{id:'regional'}]});
  let opened;
  targets.renderPlan(box,{plan},{facts:[]},[{id:'regional',title:'Regional protocol'}],id=>{opened=id;});
  const [link]=box.find('button');
  assert.equal(link.label,'Organs at risk for this region: Regional protocol');
  assert.equal(box.find('article').length,0);
  link.onclick();
  assert.equal(opened,'regional');
  const manual={name:'Ring',status:'included',state:'to be drawn manually',rules_not_executed:[{reason:'Draw the ring.'}]};
  const organs=previewPlan({organs_at_risk:{ring:manual,copy:{name:'Sample',status:'included',state:'included',
    executed_steps:['Copy test_outline to Sample.'],source:{roi:'test_outline'}}}});
  targets.renderPlan(box,{plan:organs},{facts:[]});
  assert.doesNotMatch(box.textContent,/Target structures/);
  assert.match(box.textContent,/Organs at risk.*Ring.*To be drawn manually\. Instructions below\..*Draw the ring.*Copied from the model's test outline\./);
  targets.renderBuild(box,{state:'complete',plan:organs,structures:[]});
  assert.match(box.textContent,/Ring.*To be drawn manually\. Instructions below\..*Draw the ring/);
});

targetTest('visual references show their note and citations, newer sources show their title', box => {
  const ref = {source_id:'guideline-x',rule_id:'r-1',place:'Figure 2',locator:'L12'};
  const plan = previewPlan({
    anatomy:{test_landmark:{definition_note:'Inspect the landmark on the planning scan.',rule_refs:[ref]}},
    visual_references:['test_landmark'],
    warnings:[{code:'newer_current_source',message:'The topic has a newer current source.',
      detail:{newer_sources:[{id:'new-document',year:2025,title:'Fresh consensus on pelvic targets'}]}}],
    evidence_verification:{status:'verified'},currency:{last_checked:'2026-01-01'},
    source:{id:'sample',title:'Sample guideline',status:'current'},additional_sources:[]});
  targets.renderPlan(box,{plan},{facts:[],currency:{newer_current_sources:[]}});
  assert.ok(box.textContent.includes('Figures and landmarks to consult'));
  assert.ok(box.textContent.includes('test landmark: Inspect the landmark on the planning scan.'));
  assert.ok(box.find('details').some(d => d.textContent.includes('guideline-x · r-1 · Figure 2')));
  assert.ok(box.textContent.includes('Fresh consensus on pelvic targets'));
  assert.doesNotMatch(box.textContent,/new-document|new document/);
});

targetTest('a question keeps its words when one of them is also a stored value', box => {
  const fact = {key:'stage', type:'enum', question:'Was the resection complete?', values:['complete','incomplete'],
    labels:{complete:'Complete resection', incomplete:'Incomplete resection'}};
  targets.question(box, fact);
  assert.ok(box.textContent.includes('Was the resection complete?'));
  const equals = value => ({equals:{fact:'stage', value}});
  const other = {equals:{fact:'flag', value:true}};
  const plan = previewPlan({volumes:[{name:'Ring', status:'unresolved', state:'unresolved',
    condition:{any:[equals('complete'), {all:[{any:[equals('complete'), equals('incomplete')]}, other]}, equals('incomplete')]}}]});
  targets.renderPlan(box, {plan}, {facts:[fact, {key:'flag', type:'boolean', question:'Flag?'}]});
  assert.ok(box.textContent.includes('Included when · “Was the resection complete?” answered Complete resection or Incomplete resection' +
    ' or ((“Was the resection complete?” answered Complete resection or Incomplete resection) and “Flag?” answered Yes)'), box.textContent);
});

targetTest('a long condition is a list', box => {
  const question = key => 'Question ' + key + ' ' + 'word '.repeat(15).trim() + '?';
  const facts = ['a','b','c','d'].map(key => ({key, type:'boolean', question:question(key)}));
  facts.push({key:'stage', type:'enum', question:'Stage?', values:['one','two'], labels:{one:'Stage I', two:'Stage II'}});
  const yes = fact => ({equals:{fact, value:true}});
  const stage = value => ({equals:{fact:'stage', value}});
  const condition = {all:[yes('a'), {any:[yes('b'), stage('one'), stage('two')]}, {not:{all:[yes('c'), yes('d')]}},
    {not:{any:[{all:[yes('b'), yes('c')]}, yes('d')]}}]};
  targets.renderPlan(box, {plan:previewPlan({volumes:[{name:'Ring', status:'unresolved', state:'unresolved', condition}]})}, {facts});
  const card = box.find('article')[0].textContent.replace(/ +/g, ' ');
  assert.ok(card.includes(`Included when all of these are true: “${question('a')}” answered Yes ` +
    `Any of these is true: “${question('b')}” answered Yes “Stage?” answered Stage I or Stage II `), card);
  assert.ok(card.includes('None of these is true: All of these are true:'), card);
  assert.doesNotMatch(card, /\(“|Not \(/);
});

// The rendered list is read back and compared with the condition for every combination of answers.
targetTest('the list shown for every protocol condition means the same as the condition', box => {
  const fs = require('node:fs'), folder = require('node:path').join(__dirname, '../guidelines/protocols');
  const conditions = value => !value || typeof value !== 'object' ? [] :
    Array.isArray(value.all || value.any) || value.not || value.equals?.fact || value.includes?.fact ? [value] :
      Object.values(value).flatMap(conditions);
  const holds = (c, given) => c.all ? c.all.every(v => holds(v, given)) : c.any ? c.any.some(v => holds(v, given)) :
    c.not ? !holds(c.not, given) : c.equals ? given[c.equals.fact] === c.equals.value :
    c.includes ? given[c.includes.fact].includes(c.includes.value) : c.always;
  const used = c => c.all || c.any ? (c.all || c.any).flatMap(used) : c.not ? used(c.not) : c.always ? [] : [(c.equals || c.includes).fact];
  const answers = fact => fact.type === 'boolean' ? [true, false] : fact.type === 'enum' ? fact.values :
    fact.values.reduce((sets, value) => sets.flatMap(set => [set, [...set, value]]), [[]]);
  const joins = {'all of these are true:':v => v.every(Boolean), 'any of these is true:':v => v.some(Boolean),
    'not all of these are true:':v => !v.every(Boolean), 'none of these is true:':v => !v.some(Boolean)};
  // The text and list of one condition as a function of the answers.
  const read = (text, list) => {
    text = text.replace(/^Included when /, '');
    const join = joins[text.toLowerCase()];
    if (join) {
      const items = list.children.map(row => read(row.children[0].label, row.children[1]));
      return given => join(items.map(item => item(given)));
    }
    const [, key, verb, value] = text.match(/^“(\w+) x+” (answered other than|answered|includes|does not include) (.+)$/);
    const values = value.split(' or ');
    return given => {
      const answer = typeof given[key] === 'boolean' ? given[key] ? 'Yes' : 'No' : given[key];
      return (Array.isArray(answer) ? answer.includes(value) : values.includes(answer)) === !/other|not/.test(verb);
    };
  };
  let checked = 0;
  for (const file of fs.readdirSync(folder).filter(name => name.endsWith('.json') && !name.includes('.verification.'))) {
    const protocol = JSON.parse(fs.readFileSync(folder + '/' + file, 'utf8'));
    // Long questions force the list. The values stand for themselves.
    const facts = Object.entries(protocol.facts).map(([key, fact]) => ({key, type:fact.type, values:fact.values,
      question:key + ' ' + 'x'.repeat(200), labels:Object.fromEntries((fact.values || []).map(value => [value, value]))}));
    const all = conditions({...protocol, facts:null});
    targets.renderPlan(box, {plan:previewPlan({volumes:all.map((condition, i) =>
      ({name:'V' + i, status:'unresolved', state:'unresolved', condition}))})}, {facts});
    box.find('article').forEach((card, i) => {
      const at = card.children.findIndex(child => child.label?.startsWith('Included when'));
      const shown = read(card.children[at].label, card.children[at + 1]);
      let rows = [{}];
      for (const key of new Set(used(all[i])))
        rows = rows.flatMap(row => answers(protocol.facts[key]).map(value => ({...row, [key]:value})));
      for (const row of rows) assert.equal(shown(row), holds(all[i], row), file + ' ' + JSON.stringify([all[i], row]));
      checked += rows.length;
    });
  }
  assert.ok(checked > 5000, String(checked));
});

targetTest('a notice keeps its last word when the parameter is named minimum', box => {
  const plan = previewPlan({volumes:[{name:'Ring', status:'included', state:'included', qualified_distances:[
    {step:'grow', parameter:'minimum', value:[1,2], unit:'mm', notice:'minimum above the printed range, permitted by the minimum'}]}]});
  targets.renderPlan(box, {plan}, {facts:[]});
  assert.ok(box.textContent.includes('permitted by the minimum'), box.textContent);
});

targetTest('an open passage choice, a manual companion and a supplied contour are described plainly', box => {
  const conflict = value => ({question:'Which passage?', value, rule_refs:[],
    readings:{one:{label:'First passage', rule_refs:[]}, two:{label:'Second passage', rule_refs:[]}}});
  const manual = (name, peer) => ({name, status:'included', state:'to be drawn manually', outputs:[],
    rules_not_executed:[{reason:'Draw it.'}],
    part_of_target:{name:'Pair', warnings:['target_part_missing'], companions:[{name:peer, status:'included', outputs:[]}]}});
  const plan = value => previewPlan({source_conflicts:{pick:conflict(value)}, visual_references:['fold'],
    volumes:[manual('Left','Right'), manual('Right','Left')],
    organs_at_risk:{organ:{name:'Organ', status:'included', state:'included', constructibility:'full',
      executed_steps:['Copy Organ to Organ.'], source:{kind:'supplied_rtstruct', roi:'Organ'}}}});
  targets.renderPlan(box, {plan:plan('unknown')}, {facts:[]});
  assert.match(box.textContent, /No reading chosen yet\./);
  assert.match(box.textContent, /Find these on the images yourself\./);
  const [left,, organ] = box.find('article');
  assert.ok(left.find('p').some(p => p.textContent === 'Right · To be drawn manually.'));
  assert.match(organ.textContent, /Copied from the supplied contour\./);
  assert.doesNotMatch(organ.textContent, /model/);
  targets.renderPlan(box, {plan:plan('two')}, {facts:[]});
  assert.match(box.textContent, /Reading · Second passage/);
});

targetTest('a copy names the sources the build can use and a declared input is not copied', box => {
  const plan = declarations => previewPlan({declarations, anatomy:{seed:{source:{kind:'model', roi:'liver'}}},
    volumes:[{name:'Shape', status:'included', state:'included', inputs_used:{seed:{}},
      outputs:[{name:'Shape', executed_steps:['Expand liver, margin 1 mm.']}]}],
    organs_at_risk:{organ:{name:'Organ', status:'included', state:'included', executed_steps:['Copy gland to Organ.'],
      source:{kind:'model', roi:'gland'}, alternatives:[{kind:'supplied_rtstruct', roi:'Organ'}]}}});
  targets.renderPlan(box, {plan:plan({})}, {facts:[]});
  assert.match(box.find('article')[1].textContent,
    /Copied from the model's gland, or from the supplied contour if the model has none\./);
  targets.renderPlan(box, {plan:plan({organ:{status:'outside_field_of_view'}, seed:{status:'failed'}})}, {facts:[]});
  const [shape, organ] = box.find('article');
  assert.match(organ.textContent, /Will not be copied: Organ was declared outside the field of view\./);
  assert.match(shape.textContent, /Will not be built: Liver was declared failed\./);
  assert.doesNotMatch(box.textContent, /Copied from|Expand|Will be built/);
});

targetTest('passages of one rule at the same place share one citation line', box => {
  const ref = (locator, quote) => ({source_id:'s', rule_id:'r', place:'Table 1', locator, quote});
  const plan = refs => previewPlan({volumes:[{name:'Ring', status:'included', state:'included', rule_refs:refs}]});
  targets.renderPlan(box, {plan:plan([ref('L1'), ref('L2')])}, {facts:[]});
  assert.equal(box.textContent.split('s · r · Table 1').length, 2);
  targets.renderPlan(box, {plan:plan([ref('L1', 'One.'), ref('L2', 'Two.')])}, {facts:[]});
  assert.deepEqual(box.find('blockquote').map(q => q.textContent), ['One.', 'Two.']);
});

targetTest('parameter form shows its label instead of the key', box => {
  targets.parameter(box,{name:'daily_soft_sa',label:'superior and anterior margin with daily soft-tissue alignment',
    unit:'cm',range:{min:1.5,max:2}});
  assert.ok(box.textContent.includes('Superior and anterior margin with daily soft-tissue alignment'));
  assert.doesNotMatch(box.textContent,/daily soft sa|daily_soft_sa/);
  targets.parameter(box,{name:'other_key',unit:'mm',options:[1,2]});
  assert.match(box.textContent,/other key/i);
});

targetTest('value to choose and organ states', box => {
  const plan = previewPlan({
    parameters: {bony_sa: {unit: 'cm', range: {min: 0, max: 2}}, bony_other: {unit: 'cm', range: {min: 0, max: 2}}},
    volumes: [{name: 'PTV_Bladder', status: 'unresolved', state: 'value to choose',
      unknown_facts: [], unresolved_parameters: ['bony_other', 'bony_sa']}],
    organs_at_risk: {
      bladder: {name: 'Bladder', status: 'included', state: 'included', constructibility: 'full',
        executed_steps: ['Copy urinary_bladder to Bladder.'], source: {roi: 'urinary_bladder'}},
      sigmoid: {name: 'Sigmoid', status: 'excluded', state: 'excluded by rule',
        restriction_refs: [{locator: 'Rule 12'}]},
      rectum: {name: 'Rectum', status: 'excluded', state: 'not indicated by the answers given'},
      bulb: {name: 'Penile bulb', status: 'included', state: 'to be drawn manually', constructibility: 'none',
        action: 'to be drawn manually', rules_not_executed: [{reason: 'Draw the bulb.'}]}
    }});
  targets.renderPlan(box, {plan}, {facts: []});
  assert.match(box.textContent, /PTV_Bladder.*A value is still to be chosen\./);
  assert.doesNotMatch(box.textContent, /bony other|bony sa/);
  assert.match(box.textContent, /Bladder.*Will be built by rule\./);
  assert.match(box.textContent, /Sigmoid.*Excluded by a rule of the guideline\..*Rule 12/);
  assert.match(box.textContent, /Rectum.*Not indicated by the answers given\./);
  assert.match(box.textContent, /Penile bulb.*To be drawn manually\. Instructions below\./);
});

targetTest('excluded cards show only the state sentence and citations', box => {
  const plan = previewPlan({
    volumes: [{name:'Boost', status:'excluded', state:'not indicated by the answers given',
      condition:{equals:{fact:'flag',value:true}}, definition_note:'Approximation note',
      inputs_used:{seed:{definition_match:'approximation', definition_note:'Approximate outline'}},
      rules_not_executed:[{reason:'Draw the boost by hand.'}],
      advice:[{text:'Advice from the old plan.', rule_refs:[{rule_id:'a-1',locator:'L1'}]}],
      outputs:[{name:'Boost'}], executed_steps:['Copy seed to Boost.'],
      qualified_distances:[{step:'grow',parameter:'min',field:'margin_mm',unit:'mm',value:5,rule_id:'q-1'}],
      restriction_refs:[{rule_id:'r-1',locator:'Rule 1'}], rule_refs:[{rule_id:'r-2',locator:'Rule 2'}]}],
    manual_evidence:[{volume:'Boost', step:'grow', field:'margin_mm', rule_id:'r-3', reason_code:['other_quantity'], note:'Source check note.'}]});
  targets.renderPlan(box, {plan, steps:{Boost:[{id:'grow', op:'expand', inputs:['seed']}]}}, {facts:[]});
  const card = box.find('article')[0];
  const text = card.textContent;
  assert.match(text, /Not indicated by the answers given\./);
  assert.match(text, /r-1 · Rule 1/);
  assert.ok(card.find('details').some(d => d.textContent.includes('r-2')));
  for (const phrase of ['Manual work','Draw the boost by hand','Advice from the guideline','Advice from the old plan',
    'Approximation note','Approximate outline','Included when','Copied from','Check Expand','r-3','Source check note',
    'Approximate'])
    assert.ok(!text.includes(phrase), phrase);
});

targetTest('a chosen value is shown with the guideline range', box => {
  const plan = previewPlan({
    parameter_selections:{vessel_margin:6, index_sa:2.5},
    parameters:{vessel_margin:{unit:'mm',range:{min:5,max:7}}, index_sa:{unit:'cm',range:{min:1.5,max:2}},
      node_margin:{unit:'mm',range:{min:5,max:7}}},
    volumes:[
      {name:'Boost', status:'included', outputs:[{name:'Boost'}], qualified_distances:[
        {step:'grow', parameter:'vessel_margin', field:'margin_mm', unit:'mm', qualifier:'approximate', value:[5,7], toward:'posterior'},
        {step:'grow', parameter:'index_sa', field:'margin_mm', unit:'cm', qualifier:'minimum', value:[1.5,2],
          notice:'index_sa above the printed range, permitted by the minimum'}]},
      {name:'Plain', status:'included', outputs:[{name:'Plain'}], qualified_distances:[
        {step:'grow', parameter:'node_margin', field:'margin_mm', unit:'mm', qualifier:'approximate', value:[5,7]}]}]});
  targets.renderPlan(box, {plan, steps:{Boost:[{id:'grow', op:'expand', inputs:['seed']}], Plain:[{id:'grow', op:'expand', inputs:['seed']}]}}, {facts:[]});
  const [boost, plain] = box.find('article').map(a => a.textContent);
  assert.match(boost, /Check Expand · Boost · margin about 6 mm toward posterior \(chosen; the guideline gives 5 to 7 mm\)/);
  assert.match(boost, /Check Expand · Boost · margin at least 2.5 cm \(chosen; the guideline gives 1.5 to 2 cm; above the printed range, permitted by the minimum\)/);
  assert.doesNotMatch(boost, /index_sa|\bindex sa\b/);
  assert.match(plain, /Check Expand · Plain · margin about 5 to 7 mm/);
  assert.doesNotMatch(plain, /chosen/);
});

targetTest('no internal identifiers in clinician text', box => {
  const plan = previewPlan({
    parameters:{index_sa:{unit:'cm',range:{min:1.5,max:2}},
      bony_sa:{unit:'cm',range:{min:0,max:2},label:'Unreduced superior and anterior margin'}},
    parameter_selections:{index_sa:2.5},
    volumes:[
      {name:'CTV_Prostate', status:'included', variant:'mr_higher_dre_negative_prose_l89',
        outputs:[{name:'CTV_Prostate'}], rule_refs:[{source_id:'pmid-1', rule_id:'intact-049', locator:'L89'}],
        qualified_distances:[{step:'grow', parameter:'index_sa', field:'margin_mm', unit:'cm', qualifier:'minimum',
          value:[1.5,2], rule_id:'intact-007'}]},
      {name:'PTV', status:'unresolved', state:'value to choose', unknown_facts:[], unresolved_parameters:['bony_sa']},
      {name:'Alt', status:'included', outputs:[{name:'Alt', alternative_of:'CTV_Prostate', parameters:{bony_sa:1}}]}],
    manual_evidence:[{volume:'CTV_Prostate', step:'grow', field:'anterior_mm', parameter:'index_sa',
      variant:'mr_higher_dre_negative_prose_l89', rule_id:'intact-049',
      reason_code:['other_quantity','direction_implied'], note:'Thresholds concern risk, not distance.',
      what_to_check:['Check which number is the distance.','Check the direction.']}]});
  targets.renderPlan(box, {plan, steps:{CTV_Prostate:[{id:'grow', op:'expand', inputs:['seed']}],
    Alt:[{id:'grow', op:'expand', inputs:['seed']}], PTV:[{id:'grow', op:'expand', inputs:['seed']}]}}, {facts:[]});
  const [prostate] = box.find('article');
  const text = prostate.textContent;
  const lines = [];
  const walk = el => {
    if (el.tag === 'details') return;
    if (el.tag === 'p') lines.push(el.textContent);
    (el.children || []).forEach(walk);
  };
  walk(prostate);
  assert.doesNotMatch(box.textContent, /Variant|mr higher|variant/);
  assert.doesNotMatch(text, /anterior mm|index sa/);
  assert.match(text, /anterior margin/);
  assert.match(text, /margin at least 2.5 cm \(chosen; the guideline gives 1.5 to 2 cm\)/);
  assert.match(text, /Check against the source · Expand · CTV_Prostate · anterior margin · Thresholds concern risk, not distance\./);
  assert.ok(lines.includes('Check which number is the distance.'));
  assert.ok(lines.includes('Check the direction.'));
  assert.ok(!lines.some(line => /other quantity|direction implied|intact-049|intact-007/.test(line)));
  assert.ok(prostate.find('details').some(d => d.textContent.includes('intact-049')));
  assert.match(box.textContent, /A value is still to be chosen: Unreduced superior and anterior margin\./);
  assert.match(box.textContent, /Alternative · Alt Unreduced superior and anterior margin · 1 cm/);
});

targetTest('one check for several directions is shown once', box => {
  const row = (field, note) => ({volume:'Ring', step:'grow', field, rule_id:'r-1', reason_code:'other', note,
    what_to_check:['Read the whole passage.']});
  const plan = previewPlan({volumes:[{name:'Ring', status:'included', outputs:[{name:'Ring'}]}],
    manual_evidence:[row('left_mm','Check the sides.'), row('right_mm','Check the sides.'), row('superior_mm','Check the top.')]});
  targets.renderPlan(box, {plan, steps:{Ring:[{id:'grow', op:'expand', inputs:['seed']}]}}, {facts:[]});
  const text = box.find('article')[0].textContent;
  assert.match(text, /Check against the source · Expand · Ring · left margin, right margin · Check the sides\. Read the whole passage\. Check against the source · Expand · Ring · superior margin · Check the top\./);
  assert.equal(text.split('Read the whole passage.').length, 3);
});

targetTest('an undecided part is not reported as missing', box => {
  const part = (name, peer, warnings) => ({name, status:'unresolved', state:'unresolved',
    part_of_target:{name:'Pair', warnings, companions:[{name:peer, status:'unresolved', outputs:[]}]}});
  const show = warnings => {
    targets.renderPlan(box, {plan:previewPlan({volumes:[part('Left','Right',warnings), part('Right','Left',warnings)]})}, {facts:[]});
    return box.find('article')[0].textContent;
  };
  const waiting = show([]);
  assert.match(waiting, /Part of Pair Right · Not decided yet\./);
  assert.doesNotMatch(waiting, /incomplete|no output planned/);
  assert.match(show(['target_part_missing']), /Part of Pair · incomplete Right · Not decided yet\. · no output planned/);
});

targetTest('organ copy text and exact organ names', box => {
  const plan = previewPlan({
    volumes:[{name:'CTV', status:'included', outputs:[{name:'CTV',
      executed_steps:['Subtract Rectum and Femur_L from the result of step 1.']}]}],
    organs_at_risk:{
      rectum: {name:'Rectum', status:'included', state:'included', constructibility:'full',
        executed_steps:['Copy rectum to Rectum.'], source:{roi:'rectum'}},
      femur_l: {name:'Femur_L', status:'included', state:'included', constructibility:'full',
        executed_steps:['Copy femur_left to Femur_L.'], source:{roi:'femur_left'}},
      bladder: {name:'Bladder', status:'included', state:'included', constructibility:'full',
        executed_steps:['Copy urinary_bladder to Bladder.'], source:{roi:'urinary_bladder'}}}});
  targets.renderPlan(box, {plan}, {facts:[]});
  const [ctv, rectum, femur, bladder] = box.find('article').map(a => a.textContent);
  assert.match(ctv, /Subtract Rectum and Femur_L from the result of step 1\./);
  assert.match(rectum, /Copied from the model\./);
  assert.match(femur, /Copied from the model's femur left\./);
  assert.match(bladder, /Copied from the model's urinary bladder\./);
  assert.match(femur, /Femur_L · ORGAN/);
  assert.doesNotMatch(box.textContent, /Copy |Femur L\b/);
});

targetTest('structure headlines match the content', box => {
  const plan = previewPlan({
    organs_at_risk:{
      small: {name:'SmallBowelLoops', status:'included', state:'included', constructibility:'partial',
        effective_constructibility:'partial', definition_match:'approximation', definition_note:'This mask covers the small bowel.',
        executed_steps:['Copy small_bowel to SmallBowelLoops.'], source:{roi:'small_bowel'}},
      rectum: {name:'Rectum', status:'included', state:'included', constructibility:'full',
        definition_match:'approximation', definition_note:'Rectum mask.', executed_steps:['Copy rectum to Rectum.'],
        rules_not_executed:[{reason:'Edit both ends.'}], source:{roi:'rectum'}},
      canal: {name:'AnalCanal', status:'included', state:'to be drawn manually', constructibility:'none',
        definition_note:'No anal canal mask.', rules_not_executed:[]},
      blank: {name:'Blank', status:'included', state:'included', outputs:[], rules_not_executed:[]}}});
  targets.renderPlan(box, {plan}, {facts:[]});
  const [small, rectum, canal, blank] = box.find('article').map(a => a.textContent);
  assert.match(small, /Will be built from an approximate model structure\. Check the note below\./);
  assert.doesNotMatch(small, /Manual work|Instructions below/);
  assert.match(rectum, /Will be built in part\. Manual work remains\./);
  assert.match(canal, /To be drawn manually\./);
  assert.doesNotMatch(canal, /Instructions below|Manual work/);
  assert.match(blank, /To be drawn manually\./);
  assert.doesNotMatch(blank, /Instructions below/);
});

targetTest('plan notes and warning details are shown', box => {
  const plan = previewPlan({
    encoder_notes:'Read the CTV notes before planning.',
    warnings:[
      {code:'source_superseded', message:'The source has been replaced.', detail:{superseded_by:['old'], current_replacements:['new']}},
      {code:'source_has_corrections', message:'Corrections are recorded.',
        detail:{corrections:[{reviewed:false, citation:'Radiother Oncol 2020', review_note:'Erratum check pending'}]}},
      {code:'evidence_verification_stale', message:'Verification is stale.', detail:{}}],
    evidence_verification:{status:'stale', warning:'The protocol changed after verification.'},
    unknown_facts:{flag:{question:'Flag?', note:'Ask the treating clinician.'}},
    unanswered_not_needed:{extra:{question:'Extra?', note:'Unused question note.'}},
    source_conflicts:{side:{question:'Which side?', note:'Two passages differ on the side.', value:'left',
      readings:{left:{label:'Left', rule_refs:[{rule_id:'c-1', locator:'L1'}]},
        right:{label:'Right', rule_refs:[{rule_id:'c-2', locator:'L2'}]}}}}});
  targets.renderPlan(box, {plan}, {facts:[{key:'flag', question:'Flag?'}]});
  const text = box.textContent;
  assert.match(text, /Notes from the encoding Read the CTV notes before planning\./);
  assert.equal(text.split('Notes from the encoding').length, 2);
  for (const phrase of ['The source has been replaced.', 'Superseded by · old', 'Current replacement · new',
    'Corrections are recorded.', 'Correction · not reviewed · Radiother Oncol 2020 · Erratum check pending',
    'The protocol or its sources changed after the quotations were checked.', 'The protocol changed after verification.',
    'Flag? Ask the treating clinician.', 'Extra? Unused question note.', 'Which side? Two passages differ on the side.'])
    assert.ok(text.includes(phrase), phrase);
});

targetTest('invalid preview and archived warning remain distinct from unchecked quotations', box => {
  const plan=previewPlan({evidence_verification:{status:'invalid'},warnings:[{code:'evidence_verification_invalid'}]});
  targets.renderPlan(box,{plan},{facts:[]});
  assert.match(box.textContent,/The quotation check is invalid\. Protocol not verified\./);
  plan.evidence_verification={status:'absent',warning:'Invalid verification record'};
  targets.renderBuild(box,{state:'complete',plan,structures:[]});
  assert.match(box.textContent,/Protocol not verified \(invalid\)/);
  plan.warnings=[];
  targets.renderBuild(box,{state:'complete',plan,structures:[]});
  assert.match(box.textContent,/Protocol not verified \(absent\)/);
});

targetTest('catalog and plan say when the quotations are not stored', box => {
  const notice='The quotations checked on 2001-02-03 are not stored on this server.';
  const source={title:'Test',issuing_body:'Test',year:2001,document_type:'guideline'};
  const evidence_verification={status:'verified',notice};
  targets.catalogEntry(box,{title:'Sample',source,currency:{newer_current_sources:[]},evidence_verification,
    model_sources:[],supplied_sources:[]});
  assert.equal(box.textContent.split(notice).length,2);
  targets.renderPlan(box,{plan:previewPlan({evidence_verification})},{facts:[]});
  assert.equal(box.textContent.split(notice).length,2);
  targets.renderPlan(box,{plan:previewPlan({evidence_verification:{status:'verified'}})},{facts:[]});
  assert.doesNotMatch(box.textContent,/not stored|undefined/);
});

targetTest('newer document count agrees with the noun', box => {
  const source={title:'Test',issuing_body:'Test',year:2001,document_type:'guideline'};
  for (const n of [1,2]) {
    box.replaceChildren();
    targets.catalogEntry(box,{title:'Sample',source,currency:{newer_current_sources:Array(n).fill(source)},
      evidence_verification:{status:'verified'},model_sources:[],supplied_sources:[]});
    assert.ok(box.textContent.includes(n===1?'1 newer document on this topic':'2 newer documents on this topic'));
  }
});

targetTest('missing parts of a document or protocol leave no empty place', box => {
  const source = {title:'Radical cystectomy', issuing_body:'', year:2021, document_type:null};
  targets.catalogEntry(box, {title:'Sample', site:'Bladder', setting:null, source, currency:{newer_current_sources:[source]},
    evidence_verification:{status:'verified'}, model_sources:[], supplied_sources:[]});
  const texts = box.find('p').map(p => p.label);
  assert.equal(texts.filter(text => text === 'Radical cystectomy · 2021').length, 2, texts.join('|'));
  assert.ok(texts.includes('Bladder'));
  assert.doesNotMatch(box.textContent, /· +·|· *$|null|undefined/);
});

targetTest('a plan folds the newer documents', box => {
  const detail = {newer_sources:[{id:'one', title:'First newer'}, {id:'two', title:'Second newer'}]};
  targets.renderPlan(box, {plan:previewPlan({warnings:[{code:'newer_sources', message:'Newer documents exist.', detail}]})},
    {facts:[], currency:{newer_current_sources:[]}});
  const list = box.find('details').find(d => d.textContent.includes('First newer'));
  assert.ok(list?.textContent.includes('2 newer documents on this topic') && list.textContent.includes('Second newer'));
});

targetTest('a note proposal sets an answer only when the clinician accepts it', async (host, t) => {
  const source = {title:'Synthetic',issuing_body:'Test',year:2001,document_type:'guideline'};
  const protocol = {id:'example',title:'Sample',source,currency:{newer_current_sources:[]},
    evidence_verification:{status:'verified'},model_sources:[],supplied_sources:[],
    facts:[{key:'flag',type:'boolean',kind:'clinical',question:'Flag?'},
      {key:'sides',type:'enum_set',kind:'clinical',question:'Sides?',values:['left','right']},
      {key:'grade',type:'enum',kind:'clinical',question:'Grade?',values:['low','high']}],parameters:[]};
  const proposal = {model:'scripted',proposal_sha256:'f'.repeat(64),semantic_limit:'Check every answer.',
    facts:{flag:{status:'proposed',value:true,excerpts:[{text:'<b>flag present</b>',places:[]}]},
      sides:{status:'proposed',value:['right','left'],excerpts:[{text:'both sides',places:[]}]},
      grade:{status:'not_found',value:null,excerpts:[]}}};
  const requests = [];
  let approved = false;
  const previous = global.fetch;
  t.after(() => { global.fetch = previous; });
  global.fetch = async (url, options = {}) => {
    requests.push({url,...options});
    let data = [];
    if (url === '/api/v1/llm/status') data = {configured:true,model:'example-model',patient_data_approved:approved};
    else if (url.endsWith('/protocols')) data = [protocol];
    else if (url.endsWith('/propose-facts')) data = proposal;
    else if (url.endsWith('/plan?steps=true')) data = {plan:{title:'Sample',plan_sha256:'a'.repeat(64),warnings:[],
      source_conflicts:{},unknown_facts:{},volumes:[],organs_at_risk:{}},steps:{}};
    return {ok:true,text:async () => JSON.stringify(data)};
  };
  const settle = () => new Promise(resolve => setImmediate(resolve));
  const clear = targets.mount(host,'example',() => {});
  await settle();
  const [form] = host.find('form');
  const [picker] = host.find('select');
  picker.value = 'example';
  picker.onchange();
  form.onchange();
  const button = text => host.find('button').find(b => b.label === text);
  assert.match(host.textContent,/Propose answers from a clinical note/);
  assert.match(host.textContent,/has not approved this model for patient data/);
  const [note] = host.find('textarea');
  const invented = host.find('input').find(i => i.type === 'checkbox' && host.find('label')
    .some(l => l.label?.startsWith('The note is invented') && l.children.includes(i)));
  assert.ok(invented);
  await button('Review plan').onclick();
  assert.equal(button('Start build').disabled,false);
  // Typing the note does not invalidate the reviewed plan.
  let stopped = 0;
  note.value = 'Invented note.';
  note.oninput({stopPropagation:() => { stopped += 1; }});
  assert.equal(stopped,1);
  await button('Propose answers').onclick();
  assert.equal(requests.filter(r => r.url.endsWith('/propose-facts')).length,0);
  assert.match(host.textContent,/Confirm that the note is invented/);
  invented.checked = true;
  await button('Propose answers').onclick();
  const asked = requests.filter(r => r.url.endsWith('/propose-facts'));
  assert.equal(asked.length,1);
  assert.equal(asked[0].url,'/api/v1/guidelines/protocols/example/propose-facts');
  assert.deepEqual(JSON.parse(asked[0].body),{text:'Invented note.',synthetic:true});
  assert.match(host.textContent,/<b>flag present<\/b>/);
  assert.equal(host.find('b').length,0);
  assert.match(host.textContent,/Not found in the note or without a usable excerpt: Grade\?/);
  // Nothing changes until an answer is used.
  const [flagSelect] = host.find('select').slice(1);
  assert.equal(flagSelect.value,'');
  assert.equal(button('Start build').disabled,false);
  const uses = host.find('button').filter(b => b.label === 'Use this answer');
  assert.equal(uses.length,2);
  uses[0].onclick();
  assert.equal(flagSelect.value,'yes');
  assert.ok(button('Start build').disabled);
  assert.ok(uses[0].disabled);
  uses[1].onclick();
  await button('Review plan').onclick();
  const plan = JSON.parse(requests.filter(r => r.url.endsWith('/plan?steps=true')).at(-1).body);
  assert.deepEqual(plan.facts,{flag:true,sides:['left','right']});
  assert.deepEqual(plan.basis,{flag:'note-proposal:ffffffffffffffff',sides:'note-proposal:ffffffffffffffff'});
  // A changed answer loses its note basis.
  flagSelect.value = 'no';
  await button('Review plan').onclick();
  const changed = JSON.parse(requests.filter(r => r.url.endsWith('/plan?steps=true')).at(-1).body);
  assert.deepEqual(changed.basis,{sides:'note-proposal:ffffffffffffffff'});
  clear();
});

targetTest('a proposed answer shows its excerpt inside the sentences around it', host => {
  // Offsets count characters, not the UTF-16 units of a JavaScript string.
  const before = '𝟙. Family history: the father had ', found = 'nodal metastases', after = '. The patient has none.';
  const start = 100 + [...before].length;
  targets.renderProposal(host,{semantic_limit:'Check.',facts:{nodes:{status:'proposed',value:true,excerpts:[
    {text:found,places:[{start,end:start + found.length,context:before + found + after,context_start:100}]}]}}},
  [{key:'nodes',type:'boolean',question:'Nodes?'}],() => {});
  const [quote] = host.find('blockquote');
  assert.deepEqual(quote.children.map(part => [part.tag,part.label]),[['span',before],['mark',found],['span',after]]);
});

targetTest('no note box without a configured model, and an approved model needs no confirmation', async (host, t) => {
  const source = {title:'Synthetic',issuing_body:'Test',year:2001,document_type:'guideline'};
  const protocol = {id:'example',title:'Sample',source,currency:{newer_current_sources:[]},
    evidence_verification:{status:'verified'},model_sources:[],supplied_sources:[],
    facts:[{key:'flag',type:'boolean',kind:'clinical',question:'Flag?'}],parameters:[]};
  let status = {configured:false,model:null,patient_data_approved:false};
  const previous = global.fetch;
  t.after(() => { global.fetch = previous; });
  global.fetch = async url => ({ok:true,text:async () => JSON.stringify(url === '/api/v1/llm/status' ? status :
    url.endsWith('/protocols') ? [protocol] : [])});
  const settle = () => new Promise(resolve => setImmediate(resolve));
  for (const [state, box, confirm] of [[status,false,false],
    [{configured:true,model:'m',patient_data_approved:true},true,false],
    [{configured:true,model:'m',patient_data_approved:false,own_settings:true},true,true]]) {
    status = state;
    const clear = targets.mount(host,'example',() => {});
    await settle();
    const [picker] = host.find('select');
    picker.value = 'example';
    picker.onchange();
    assert.equal(/Propose answers from a clinical note/.test(host.textContent),box);
    assert.equal(/The note is invented/.test(host.textContent),confirm);
    if (box) assert.match(host.textContent,state.own_settings ? /You have not approved this model/ : /The administrator approved this model for patient data/);
    clear();
  }
});

targetTest('guidelines appear before the contours of the job are checked', async (host, t) => {
  const source = {title:'Synthetic',issuing_body:'Test',year:2001,document_type:'guideline'};
  const protocol = status => ({id:'example',title:'Sample',source,currency:{newer_current_sources:[]},
    evidence_verification:{status:'verified'},supplied_sources:[],facts:[],parameters:[],
    model_sources:[{roi:'bladder',task:'total',required:true,...(status ? {status} : {})}]});
  const previous = global.fetch;
  t.after(() => { global.fetch = previous; });
  let answer;
  const reply = data => ({ok:true,text:async () => JSON.stringify(data)});
  global.fetch = url => url === '/api/v1/guidelines/protocols' ? Promise.resolve(reply([protocol()])) :
    url === '/api/v1/jobs/example/targets/protocols' ? new Promise(resolve => { answer = resolve; }) :
    Promise.resolve(reply(url === '/api/v1/llm/status' ? {configured:false} : []));
  const settle = () => new Promise(resolve => setImmediate(resolve));
  const clear = targets.mount(host,'example',() => {});
  await settle();
  const [picker] = host.find('select');
  picker.value = 'example';
  picker.onchange();
  assert.match(host.textContent,/Checking the contours of this job/);
  answer(reply([protocol('available')]));
  await settle();
  assert.doesNotMatch(host.textContent,/Checking the contours of this job/);
  assert.match(host.textContent,/Available from total/);
  assert.equal(host.find('select')[0].value,'example');
  clear();
});

targetTest('guidelines do not wait for the language model, whose note box follows when it answers', async (host, t) => {
  const source = {title:'Synthetic',issuing_body:'Test',year:2001,document_type:'guideline'};
  const protocol = {id:'example',title:'Sample',source,currency:{newer_current_sources:[]},
    evidence_verification:{status:'verified'},model_sources:[],supplied_sources:[],
    facts:[{key:'flag',type:'boolean',kind:'clinical',question:'Flag?'}],parameters:[]};
  const previous = global.fetch;
  t.after(() => { global.fetch = previous; });
  let answer;
  const reply = data => ({ok:true,text:async () => JSON.stringify(data)});
  global.fetch = url => url === '/api/v1/llm/status' ? new Promise(resolve => { answer = resolve; }) :
    Promise.resolve(reply(url.endsWith('/protocols') ? [protocol] : []));
  const settle = () => new Promise(resolve => setImmediate(resolve));
  const clear = targets.mount(host,'example',() => {});
  await settle();
  const [picker] = host.find('select');
  assert.ok(picker,'the list is shown');
  picker.value = 'example';
  picker.onchange();
  const answered = host.find('select')[1];
  answered.value = 'yes';
  answer(reply({configured:true,model:'m',patient_data_approved:true}));
  await settle();
  assert.match(host.textContent,/Propose answers from a clinical note/);
  assert.equal(host.find('select')[1],answered);
  assert.equal(answered.value,'yes');
  clear();
});

targetTest('a failed contour check keeps the chosen guideline and its answers', async (host, t) => {
  const source = {title:'Synthetic',issuing_body:'Test',year:2001,document_type:'guideline'};
  const protocol = status => ({id:'example',title:'Sample',source,currency:{newer_current_sources:[]},
    evidence_verification:{status:'verified'},supplied_sources:[],parameters:[],
    facts:[{key:'flag',type:'boolean',kind:'clinical',question:'Flag?'}],
    model_sources:[{roi:'bladder',task:'total',required:true,...(status ? {status} : {})}]});
  const previous = global.fetch;
  t.after(() => { global.fetch = previous; });
  let answer;
  const reply = (data, ok = true) => ({ok,status:ok ? 200 : 409,text:async () => JSON.stringify(data)});
  global.fetch = url => url === '/api/v1/jobs/example/targets/protocols' ? new Promise(resolve => { answer = resolve; }) :
    Promise.resolve(reply(url === '/api/v1/guidelines/protocols' ? [protocol()] : url === '/api/v1/llm/status' ? {configured:false} : []));
  const settle = () => new Promise(resolve => setImmediate(resolve));
  const clear = targets.mount(host,'example',() => {});
  await settle();
  const [picker] = host.find('select');
  picker.value = 'example';
  picker.onchange();
  const answered = host.find('select')[1];
  answered.value = 'yes';
  answer(reply({detail:'The contours of this job are still being read. Try again in a minute.'}, false));
  await settle();
  assert.match(host.textContent,/still being read/);
  assert.doesNotMatch(host.textContent,/Checking the contours of this job/);
  assert.equal(host.find('select')[0].value,'example');
  assert.equal(host.find('select')[1],answered);
  assert.equal(host.find('button').find(b => b.label === 'Review plan').disabled,false);
  host.find('button').find(b => b.label === 'Check the contours again').onclick();
  assert.match(host.textContent,/Checking the contours of this job/);
  answer(reply([protocol('available')]));
  await settle();
  assert.match(host.textContent,/Available from total/);
  assert.doesNotMatch(host.textContent,/still being read/);
  assert.equal(host.find('select')[1].value,'yes');
  clear();
});

test('admin · sign in, save without echoing the key, test and sign out', async t => {
  global.document = {createElement:tag => new TargetElement(tag)};
  const previous = global.fetch;
  t.after(() => { delete global.document; global.fetch = previous; });
  const requests = [];
  let signedIn = false, saved = {base_url:'',model:'',timeout_seconds:120,max_output_tokens:null,max_input_chars:20000,
    patient_data_approved:false,api_key_set:false,api_key_hint:null,updated:null,source:null};
  global.fetch = async (url, options = {}) => {
    requests.push({url,...options});
    const reply = (data, status = 200) => ({ok:status < 300,status,text:async () => JSON.stringify(data)});
    if (url === '/api/v1/admin/session') return reply({password_set:true,signed_in:signedIn});
    if (url === '/api/v1/admin/login') {
      if (JSON.parse(options.body).password !== 'right password') return reply({detail:'Wrong password.'},401);
      signedIn = true; return reply({signed_in:true});
    }
    if (url === '/api/v1/admin/logout') { signedIn = false; return reply({signed_in:false}); }
    if (!signedIn) return reply({detail:'Sign in as administrator.'},401);
    if (url === '/api/v1/admin/llm' && options.method === 'PUT') {
      const body = JSON.parse(options.body);
      saved = {...saved,...body,api_key_set:saved.api_key_set || !!body.api_key,
        api_key_hint:body.api_key ? '…' + body.api_key.slice(-4) : saved.api_key_hint,updated:'2026-12-18T00:00:00Z',source:'portal'};
      delete saved.api_key; delete saved.clear_api_key;
      return reply(saved);
    }
    if (url === '/api/v1/admin/llm') return reply(saved);
    if (url === '/api/v1/admin/llm/test') return reply({ok:true,model:'scripted',seconds:1.2,statuses:{not_found:2,left_to_clinician:1}});
    return reply({detail:'unexpected'},404);
  };
  const host = new TargetElement('div');
  const settle = () => new Promise(resolve => setImmediate(resolve));
  const event = {preventDefault() {}};
  await ui.AdminSettings.mount(host);
  let [password] = host.find('input');
  assert.equal(password.type,'password');
  password.value = 'wrong';
  await host.find('form')[0].onsubmit(event);
  assert.match(host.textContent,/Wrong password/);
  password.value = 'right password';
  await host.find('form')[0].onsubmit(event);
  await settle();
  assert.match(host.textContent,/Language model/);
  assert.match(host.textContent,/No key is saved/);
  const inputs = () => host.find('input');
  const [base, model, key] = inputs();
  assert.equal(key.type,'password');
  base.value = 'https://api.example.test/v1';
  model.value = 'example-model';
  key.value = 'fake-key-abcd1234';
  await host.find('form')[0].onsubmit(event);
  await settle();
  const put = requests.find(r => r.method === 'PUT');
  assert.equal(put.headers['Content-Type'],'application/json');
  assert.deepEqual(JSON.parse(put.body),{base_url:'https://api.example.test/v1',model:'example-model',
    clear_api_key:false,timeout_seconds:120,max_output_tokens:null,max_input_chars:20000,patient_data_approved:false,
    api_key:'fake-key-abcd1234'});
  assert.match(host.textContent,/Saved\./);
  assert.match(host.textContent,/A key is saved \(…1234\)\. Leave this blank to keep it\./);
  assert.doesNotMatch(host.textContent,/fake-key/);
  assert.equal(inputs()[2].value,'');
  // A blank key field keeps the saved key.
  await host.find('form')[0].onsubmit(event);
  await settle();
  assert.equal('api_key' in JSON.parse(requests.filter(r => r.method === 'PUT')[1].body),false);
  await host.find('button').find(b => b.label === 'Test connection').onclick();
  assert.match(host.textContent,/Connected\. scripted answered in 1\.2 s: 2 not found, 1 left to clinician\./);
  await host.find('button').find(b => b.label === 'Sign out').onclick();
  assert.match(host.textContent,/Administrator password/);
  assert.equal(ui.AdminSettings.testText({ok:false,message:'Endpoint returned HTTP 401'}),
    'The test failed: Endpoint returned HTTP 401');
});

test('admin · without a password the page explains how to set one', async t => {
  global.document = {createElement:tag => new TargetElement(tag)};
  const previous = global.fetch;
  t.after(() => { delete global.document; global.fetch = previous; });
  global.fetch = async () => ({ok:true,text:async () => JSON.stringify({password_set:false,signed_in:false})});
  const host = new TargetElement('div');
  await ui.AdminSettings.mount(host);
  assert.match(host.textContent,/set-admin-password/);
  assert.equal(host.find('input').length,0);
  assert.deepEqual(host.find('pre').map(block => block.label),[
    'python portal_llm.py set-admin-password --data /data',
    'docker compose exec rtsegmentator /opt/rtsegmentator/venv/bin/python portal_llm.py set-admin-password']);
  assert.match(host.textContent,/PORTAL_DATA.*PORTAL_CONFIG_DIR.*--config-dir/);
  assert.doesNotMatch(host.textContent,/--data PORTAL_DATA/);
});

test('admin · the desktop app opens the settings without a password', async t => {
  const {host,requests,button,event} = await adminPage(t,{
    'GET /api/v1/admin/session':() => [{password_set:false,signed_in:true,own_settings:true}],
    'PUT /api/v1/admin/llm':() => [{notices:[]}]},{source:'environment'});
  const check = () => {
    assert.equal(button('Sign out'),undefined);
    assert.deepEqual(host.find('h2').map(h => h.label),['Language model']);
    assert.doesNotMatch(host.textContent,/dministrator|portal|server/);
    assert.match(host.textContent,/only for a model on this computer\./);
  };
  check();
  await host.find('form')[0].onsubmit(event);
  assert.match(host.textContent,/Saved\./);
  check();
  assert.deepEqual(requests.map(r => r.url),['/api/v1/admin/session',...Array(3).fill('/api/v1/admin/llm')]);
});

async function adminPage(t, routes, change = {}) {
  global.document = {createElement:tag => new TargetElement(tag)};
  const previous = global.fetch;
  t.after(() => { delete global.document; global.fetch = previous; });
  const requests = [], settings = {base_url:'https://api.example.test/v1',model:'old-model',timeout_seconds:120,
    max_output_tokens:null,max_input_chars:20000,patient_data_approved:true,api_key_set:true,api_key_hint:'…1234',
    updated:null,source:'portal',warnings:[],...change};
  global.fetch = async (url, options = {}) => {
    const body = options.body && JSON.parse(options.body);
    requests.push({url,method:options.method,body});
    const [data, status = 200] = routes[(options.method || 'GET') + ' ' + url]?.(body) ||
      [url === '/api/v1/admin/session' ? {password_set:true,signed_in:true} : settings];
    return {ok:status < 300,status,text:async () => JSON.stringify(data)};
  };
  const host = new TargetElement('div');
  await ui.AdminSettings.mount(host);
  return {host,requests,button:text => host.find('button').find(b => b.label === text),
    box:() => host.find('input').filter(i => i.type === 'checkbox').at(-1),event:{preventDefault() {}}};
}

test('admin · list models, pick one and confirm the approval again', async t => {
  const {host,requests,button,box,event} = await adminPage(t,{
    'POST /api/v1/admin/llm/models':body => [body.base_url.includes('silent') ?
      {ok:false,models:[],message:'Endpoint returned HTTP 404'} : {ok:true,models:['a-model','b-model']}],
    'PUT /api/v1/admin/llm':() => [{notices:['The saved API key was removed.']}]},
    {warnings:['Other accounts on the server could read llm.json.']});
  assert.match(host.textContent,/Other accounts on the server could read llm\.json/);
  const [base, model] = host.find('input');
  assert.equal(box().checked,true);
  await button('List models').onclick();
  assert.deepEqual(requests.at(-1).body,{base_url:'https://api.example.test/v1'});
  const [choice] = host.find('select');
  assert.deepEqual(choice.find('option').map(o => o.value),['','a-model','b-model']);
  choice.value = 'b-model';
  choice.onchange();
  assert.equal(model.value,'b-model');
  assert.equal(box().checked,false);
  assert.match(host.textContent,/Tick the box again only if the approval covers the new one/);
  base.value = 'https://silent.example.test/v1';
  base.oninput();
  await button('List models').onclick();
  assert.equal(host.find('select').length,0);
  assert.match(host.textContent,/Endpoint returned HTTP 404\. Type the model name\./);
  await host.find('form')[0].onsubmit(event);
  let sent = requests.filter(r => r.method === 'PUT').at(-1).body;
  assert.equal(sent.patient_data_approved,false);
  assert.equal('patient_data_confirmed' in sent,false);
  assert.match(host.textContent,/Saved\. The saved API key was removed\./);
  // The page was drawn again from the saved settings.
  await host.find('form')[0].onsubmit(event);
  sent = requests.filter(r => r.method === 'PUT').at(-1).body;
  assert.equal(sent.patient_data_approved,true);
  assert.equal('patient_data_confirmed' in sent,false);
  host.find('input')[1].value = 'c-model';
  host.find('input')[1].oninput();
  box().checked = true;
  await host.find('form')[0].onsubmit(event);
  sent = requests.filter(r => r.method === 'PUT').at(-1).body;
  assert.deepEqual([sent.model,sent.patient_data_approved,sent.patient_data_confirmed],['c-model',true,true]);
});

test('admin · every change of the address or the model clears the approval', async t => {
  const {host,requests,button,box,event} = await adminPage(t,{
    'POST /api/v1/admin/llm/models':() => [{ok:true,models:['c-model']}]});
  const [base, model] = host.find('input');
  await button('List models').onclick();
  const [choice] = host.find('select');
  for (const change of [() => { model.value = 'b-model'; model.oninput(); },
    () => { base.value = 'https://other.example.test/v1'; base.oninput(); },
    () => { choice.value = 'c-model'; choice.onchange(); }]) {
    box().checked = true;
    change();
    assert.equal(box().checked,false);
  }
  // A box ticked after the last change stays, also when the same name is entered again.
  box().checked = true;
  choice.onchange();
  assert.equal(box().checked,true);
  await host.find('form')[0].onsubmit(event);
  const sent = requests.find(r => r.method === 'PUT').body;
  assert.deepEqual([sent.base_url,sent.model,sent.patient_data_approved,sent.patient_data_confirmed],
    ['https://other.example.test/v1','c-model',true,true]);
});

test('admin · change the password', async t => {
  let wrong = true;
  const {host,requests,event} = await adminPage(t,{
    'PUT /api/v1/admin/password':() => wrong ? [{detail:'Wrong password.'},400] : [{signed_in:true}]});
  const form = host.find('form')[1], [old, fresh, again] = form.find('input');
  assert.deepEqual([old,fresh,again].map(i => i.type),['password','password','password']);
  old.value = 'old passphrase'; fresh.value = 'new passphrase'; again.value = 'other passphrase';
  await form.onsubmit(event);
  assert.match(form.textContent,/The two new passwords differ/);
  assert.equal(requests.some(r => r.method === 'PUT'),false);
  again.value = fresh.value;
  await form.onsubmit(event);
  assert.match(form.textContent,/Wrong password/);
  wrong = false;
  await form.onsubmit(event);
  assert.deepEqual(requests.at(-1).body,{current_password:'old passphrase',new_password:'new passphrase'});
  assert.match(form.textContent,/Password changed/);
  assert.deepEqual([old.value,fresh.value,again.value],['','','']);
});

test('admin · keyboard focus follows a page that is drawn again', async t => {
  let signedIn = false;
  const {host,event} = await adminPage(t,{'GET /api/v1/admin/session':() => [{password_set:true,signed_in:signedIn}],
    'POST /api/v1/admin/login':() => { signedIn = true; return [{signed_in:true}]; },
    'PUT /api/v1/admin/llm':() => [{notices:[]}]});
  const focused = () => ['h2','p'].flatMap(tag => host.find(tag)).filter(item => item.focused).map(item => item.label);
  await host.find('form')[0].onsubmit(event);
  assert.deepEqual(focused(),['Language model']);
  await host.find('form')[0].onsubmit(event);
  assert.deepEqual(focused(),['Saved.']);
});

test('admin · an ended session asks for the password and keeps the entries', async t => {
  let ended = false;
  const refuse = answer => () => ended ? [{detail:'Sign in as administrator.'},401] : [answer];
  const {host,requests,button,event} = await adminPage(t,{
    'POST /api/v1/admin/login':() => { ended = false; return [{signed_in:true}]; },
    'POST /api/v1/admin/llm/test':refuse({ok:true,model:'m',seconds:1,statuses:{not_found:1}}),
    'POST /api/v1/admin/llm/models':refuse({ok:true,models:[]}),
    'PUT /api/v1/admin/password':refuse({signed_in:true}),
    'PUT /api/v1/admin/llm':refuse({notices:[]})});
  const model = host.find('input')[1], [settings, password] = host.find('form');
  model.value = 'typed-model';
  for (const act of [() => settings.onsubmit(event),() => button('Test connection').onclick(),() => button('List models').onclick(),
    () => { for (const field of password.find('input')) field.value = 'new passphrase'; return password.onsubmit(event); }]) {
    ended = true;
    await act();
    assert.match(host.textContent,/The session has ended\. Sign in again\. Your entries are kept\./);
    assert.equal(host.find('input').length,1);
    host.find('input')[0].value = 'right password';
    await host.find('form')[0].onsubmit(event);
    assert.equal(host.find('input')[1],model);
    assert.equal(model.value,'typed-model');
    assert.match(settings.textContent + password.textContent,/Signed in\. Repeat the last step\./);
  }
  await settings.onsubmit(event);
  assert.equal(requests.filter(r => r.method === 'PUT').at(-1).body.model,'typed-model');
});

const reportDraft = require('../static/report-draft.js');
const settled = () => new Promise(resolve => setImmediate(resolve));
function reportPage(t, status, replies) {
  global.document = {createElement:tag => new TargetElement(tag)};
  t.after(() => { delete global.document; });
  const requests = [];
  const request = async (url, options) => {
    requests.push({url, ...options});
    if (url === '/api/v1/llm/status') return status;
    const reply = replies(url, options);
    if (reply instanceof Error) throw reply;
    return reply;
  };
  const host = new TargetElement('div');
  const control = (title, n = 0) => host.find('label').filter(l => l.label === title)[n].children[0];
  const press = title => host.find('button').find(b => b.label === title && !b.hidden).onclick();
  const submit = () => host.find('form')[0].onsubmit({preventDefault() {}});
  return {host, request, requests, control, press, submit};
}
const reportJob = {id:'job-1',status:'complete',series:{modality:'CT',description:'NAME IN HEADER',series_uid:'1.2.3'}};

test('report draft · without a model the page says so and offers no form', async t => {
  const status = {configured:false,model:null,patient_data_approved:false};
  const {host, request, press} = reportPage(t, status, () => null);
  reportDraft.show(host, {...reportJob,id:'job-0',status:'processing'}, request);
  assert.equal(host.hidden,true);
  reportDraft.show(host, {...reportJob,id:'job-0'}, request);
  await settled();
  assert.match(host.textContent,/No language model is configured\. The administrator can set one on the Admin page\./);
  assert.equal(host.find('form').length,0);
  Object.assign(status,{own_settings:true});
  await press('Check again');
  assert.match(host.textContent,/No language model is configured\. Set one on the Admin page\./);
  Object.assign(status,{configured:true,model:'m'});
  await press('Check again');
  assert.equal(host.find('form').length,1);
  assert.match(host.textContent,/You have not approved this model for patient data\./);
});

test('report draft · sends the entered items, shows sources, rejections and unused findings', async t => {
  const draft = {model:'m',template_version:'report-2.0',limits:'Limits <text>.',
    sections:{technique:[{text:'Axial CT.',ids:['examination']}],findings:[{text:'The left <b>kidney</b> measures 36.9 mL.',ids:['F1','F1'],not_in_findings:['atrophic','<b>']}],impression:[]},
    rejected:[{section:'impression',text:'Focus of 9 mm.',reason:'unsupported measurement'}],unused:['F2']};
  let measured = 0, answer = draft;
  const {host, request, requests, control, press, submit} = reportPage(t, {configured:true,model:'m',patient_data_approved:false},
    url => url.endsWith('/volumes') ? (measured += 1, {structures:[{model:'total',name:'liver',volume_ml:900},
      {model:'total',name:'kidney_left',volume_ml:36.9},{model:'total',name:'lung_left',volume_ml:2150,exchanged:true}]}) : answer);
  reportDraft.show(host, reportJob, request);
  await settled();
  assert.match(host.textContent,/not from the images/);
  assert.match(host.textContent,/radiologist must review and sign/);
  assert.match(host.textContent,/has not approved this model for patient data/);
  assert.equal(control('Modality').value,'CT');
  control('Body region').value = ' abdomen ';
  control('Technique').value = 'Axial CT';
  control('Finding').value = 'Small left kidney.';
  await press('Add a structure volume');
  const volumes = control('Add a structure volume');
  assert.deepEqual(volumes.find('option').map(o => o.label),['Choose a structure','liver · 900 mL','kidney left · 36.9 mL','lung left · 2150 mL · left and right look exchanged']);
  assert.deepEqual(volumes.find('option').map(o => Boolean(o.disabled)),[false,false,false,true]);
  volumes.value = '1';
  volumes.onchange();
  press('Add finding');
  control('Finding',1).value = 'No free fluid.';
  const invented = host.find('input').find(i => i.type === 'checkbox');
  assert.equal(invented.required,true);
  invented.checked = true;
  await submit();
  const sent = requests.at(-1);
  assert.equal(sent.url,'/api/v1/llm/draft-report?synthetic=true');
  assert.deepEqual(JSON.parse(sent.body),{schema:'rtsegmentator.report-findings',schema_version:'1.0',
    examination:{modality:'CT',body_region:'abdomen',technique:'Axial CT'},
    findings:[{id:'F1',text:'Small left kidney.',measurements:[{name:'volume',value:36.9,unit:'mL',structure:'kidney left'}]},
      {id:'F2',text:'No free fluid.'}]});
  assert.match(host.textContent,/The left <b>kidney<\/b> measures 36\.9 mL\. +Based on Finding 1: Small left kidney\. · kidney left volume 36\.9 mL/);
  assert.deepEqual(host.find('p').filter(p => /^Not in the cited/.test(p.label)).map(p => [p.label,p.className]),
    [['Not in the cited findings: atrophic, <b>.','target-warning small']]);
  assert.match(host.textContent,/Based on Examination: CT · abdomen · Axial CT/);
  assert.match(host.textContent,/Focus of 9 mm\. +Impression\. It gives a measurement that the findings it cites do not contain\./);
  assert.match(host.textContent,/Findings not used in the draft +Finding 2: No free fluid\./);
  assert.doesNotMatch(host.textContent,/findings changed/);
  // A later edit marks the draft; a failed request keeps it and says why.
  host.find('form')[0].oninput();
  assert.match(host.textContent,/The findings changed after this draft/);
  answer = Error('Endpoint returned HTTP 401');
  await submit();
  assert.match(host.textContent,/Endpoint returned HTTP 401/);
  assert.match(host.textContent,/Focus of 9 mm/);
  // One measurement serves all findings of the job, and each job keeps its own form.
  await press('Add a structure volume');
  assert.equal(measured,1);
  reportDraft.show(host, {...reportJob,id:'job-2'}, request);
  await settled();
  assert.equal(control('Finding').value,'');
  reportDraft.show(host, reportJob, request);
  assert.equal(control('Finding').value,'Small left kidney.');
  press('Remove finding');
  assert.equal(control('Finding').value,'No free fluid.');
  assert.deepEqual(host.find('legend').map(l => l.label),['Examination','Finding 1']);
});

test('report draft · an approved model needs no confirmation', async t => {
  const {host, request, requests, control, submit} = reportPage(t, {configured:true,model:'m',patient_data_approved:true},
    () => Error('Not now'));
  reportDraft.show(host, {...reportJob,id:'job-3'}, request);
  await settled();
  assert.equal(host.find('input').some(i => i.type === 'checkbox'),false);
  control('Finding').value = 'Text';
  await submit();
  assert.equal(requests.at(-1).url,'/api/v1/llm/draft-report?synthetic=false');
});

test('report draft · copy leaves out rejected sentences and Markdown keeps everything escaped', () => {
  const data = {examination:{modality:'CT',body_region:'chest',technique:'Axial CT'},clinical_question:'Why?',
    findings:[{id:'F1',text:'A *focus*.'},{id:'F2',text:'Two <b>.'}]};
  const draft = {model:'m_1',template_version:'report-2.0',limits:'Limits.',
    sections:{technique:[],findings:[{text:'A *focus*.',ids:['F1']}],impression:[{text:'Focus.',ids:['F1'],not_in_findings:['cT_x','new']}]},
    rejected:[{section:'findings',text:'Bad # sentence.',reason:'unsupported number'}],unused:['F2']};
  const text = reportDraft.plainText(draft);
  assert.match(text,/^DRAFT\. A language model wrote this draft from the supplied findings, not from the images\. A radiologist must review and sign it\.\n\nFindings\nA \*focus\*\.\n\nImpression\nFocus\.\n$/);
  const markdown = reportDraft.markdown(draft,data);
  for (const part of ['Model m\\_1 · Template report-2.0','- A \\*focus\\*. [Finding 1]\n',
    '- Focus. [Finding 1]\n  - Not in the cited findings: cT\\_x, new.\n','- Findings: Bad \\# sentence. (It gives a number',
    '## Findings not used in the draft\n\n- Finding 2: Two &lt;b&gt;.','- Clinical question: Why?','## Limits of the checks\n\nLimits.'])
    assert.ok(markdown.includes(part),part);
  assert.doesNotMatch(markdown,/## Technique/);
  draft.sections.technique = [{text:'A liver mass.',ids:['examination'],not_in_examination:['liver','mass']}];
  assert.ok(reportDraft.markdown(draft,data).includes('- A liver mass. [Examination]\n  - Not in the examination entered: liver, mass.\n'));
});

test('report draft · nothing is stored and model text never becomes HTML', () => {
  const code = require('node:fs').readFileSync(require.resolve('../static/report-draft.js'),'utf8');
  assert.doesNotMatch(code,/localStorage|sessionStorage|cookie|indexedDB|innerHTML|insertAdjacentHTML|console\./i);
});
