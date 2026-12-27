'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const ui = require('../static/app.js');
const {Compute} = require('../static/compute.js');
const capable = {os:'windows',arch:'x64',ram_gb:31.8,disk_free_gb:212.4,device:'gpu',capable:true,installable:true,reason:'Synthetic GPU with 12 GB of graphics memory.',
  gpu:{kind:'cuda',name:'Synthetic GPU',memory_mb:12282}};
const weak = {os:'macos',arch:'arm64',ram_gb:7.6,disk_free_gb:null,device:'cpu',capable:false,reason:'It has too little memory.',
  gpu:{kind:null,name:null,memory_mb:null}};

test('the facts name the hardware and never invent a value',()=>{
  assert.deepEqual(Compute.facts(capable),[['Graphics','Synthetic GPU, 12 GB'],['Memory','32 GB'],['Free disk space','212 GB'],['System','Windows, x64']]);
  assert.deepEqual(Compute.facts(weak),[['Graphics','No supported graphics card'],['Memory','7.6 GB'],['Free disk space','Not known'],['System','macOS, arm64']]);
  assert.equal(Compute.facts({...weak,gpu:{kind:'mps',name:'Apple M3',memory_mb:16384}})[0][1],'Apple M3');
});

test('each state of the local models offers the action that fits it',()=>{
  const view=(state,extra={},hardware=capable)=>Compute.runtimeView({hardware,runtime:{state,detail:'',progress:null,error:null,size_bytes:null,...extra}});
  assert.equal(view('absent').action,'Set up local models');
  assert(!view('absent').remove);
  assert.equal(view('installing',{detail:'Downloading',progress:40}).text,'Downloading');
  assert.equal(view('installing',{progress:40}).progress,40);
  assert.equal(view('installing').progress,null);
  assert.equal(view('installing').action,undefined);
  assert.equal(view('ready').progress,undefined);
  assert.match(view('ready',{size_bytes:7.4*1024**3}).text,/use 7\.4 GB/);
  assert(view('ready').remove&&!view('ready').action);
  assert.deepEqual([view('failed',{error:'No connection.'}).error,view('failed').action],['No connection.','Try the setup again']);
  assert.equal(view('outdated').action,'Update local models');
  const kept=view('ready',{detail:'TotalSegmentator 2.18.0.',error:'The update failed.'});
  assert.deepEqual([kept.label,kept.error,kept.text],['Ready','The update failed.','The local models are set up. TotalSegmentator 2.18.0.']);
  assert.equal(view('absent',{detail:'Not installed. The download is 3 GB.'}).text,'Not installed. The download is 3 GB.');
  const impossible=view('absent',{},{...weak,installable:false});
  assert.deepEqual([impossible.action,impossible.text],[undefined,'Connect a compute server or Google Colab to run the models.']);
  assert.equal(view('unheard of',{detail:'Busy'}).text,'Busy');
  assert.equal(view('absent').verdict,'This computer can run the models.');
  const slow=view('absent',{},weak);
  assert.deepEqual([slow.verdict,slow.action,slow.primary],['This computer cannot run the models. It has too little memory.','Set up anyway',false]);
});

test('the compute server shows its state and only what it reported',()=>{
  const server={connected:true,checking:false,url:'https://gpu.example.org',encrypted:true,version:'1.2.0',gpu:{name:'Synthetic GPU',memory_mb:24576},
    queue:{running:1,waiting:2},problem:null};
  const label=extra=>Compute.serverView({server:{...server,...extra}}).label,row=(extra,name)=>new Map(Compute.serverFacts({server:{...server,...extra}})).get(name);
  assert.deepEqual([label({}),label({connected:false}),label({checking:true,problem:'Checking'}),label({problem:'No answer.'})],
    ['Connected','Not connected','Checking…','Not available']);
  assert.deepEqual(Compute.serverFacts({server}),[['Address','https://gpu.example.org'],['Graphics','Synthetic GPU, 24 GB'],['Version','1.2.0'],['Queue','3 jobs']]);
  assert.equal(row({queue:{running:1,waiting:0}},'Queue'),'1 job');
  assert.equal(row({queue:{running:0,waiting:0}},'Queue'),'Empty');
  assert.equal(row({problem:'No answer.'},'Queue'),undefined);
  assert.equal(row({gpu:null},'Graphics'),'No supported graphics card');
  assert.deepEqual(Compute.serverFacts({server:{...server,version:null,gpu:null,queue:null}}),[['Address','https://gpu.example.org']]);
});

test('Google Colab counts as connected only with consent and an account',()=>{
  const label=(accepted,connected)=>Compute.colabView({consent:{accepted},account:{connected}}).label;
  assert.deepEqual([label(false,false),label(false,true),label(true,false),label(true,true)],['Not set up','Not set up','Not connected','Connected']);
  assert.equal(Compute.accountText({consent:{accepted:true},account:{connected:false,detail:'Google ended this sign-in.'}}),
    'Google ended this sign-in. Jobs use the GPU of your own Google account.');
  assert.equal(Compute.accountText({consent:{accepted:false},account:{connected:false}}),'Accept the conditions first.');
  assert.equal(Compute.unitsText({balance:87.36}),'Compute units left: 87.4');
  assert.equal(Compute.unitsText({balance:0}),'Compute units left: 0');
  assert.match(Compute.unitsText(null),/did not report/);
});

test('retention speaks of the copy in the app and of days',()=>{
  assert.equal(Compute.retention(720),'Image copies and results are deleted after 30 days. Your original files stay.');
  assert.match(Compute.retention(24),/after 24 hours/);
  assert.match(Compute.retention(50),/after 50 hours/);
  assert.match(Compute.retention(24*365*100),/until you delete them/);
});

test('a server page keeps its wording',()=>{
  assert.equal(Compute.say('Uploading 1 of 2'),'Uploading 1 of 2');
  assert.equal(Compute.placeText({execution_backend:'colab'}),'');
});

test('a cancelled or failed job can be retried and offers what finished',()=>{
  const cancelled={status:'cancelled',models:['first','second'],completed_models:['first'],partial_results:true};
  assert(ui.hasResults(cancelled)&&ui.canRetry(cancelled)&&ui.canDeleteJob(cancelled));
  assert(!ui.hasResults({status:'cancelled'})&&!ui.hasResults({status:'failed'})&&ui.hasResults({status:'failed',partial_results:true})&&ui.hasResults({status:'complete'}));
  assert(ui.canRetry({status:'failed'})&&!ui.canRetry({status:'complete'})&&!ui.canRetry({status:'processing'}));
  assert(ui.cancelling({status:'processing',cancel_requested:5})&&!ui.cancelling({...cancelled,cancel_requested:5})&&!ui.cancelling({status:'queued'}));
  assert.deepEqual(ui.modelChecklist(cancelled).map(row=>row.text),['✓ first · done','second · not finished']);
  assert.deepEqual(ui.modelChecklist({...cancelled,status:'failed',models:['first','second','third'],current_task:'second'}).map(row=>row.status),['done','failed','not finished']);
  const lost={...cancelled,completed_models:[],task_timings:{first:{status:'done'}}};
  assert.deepEqual([lost,{...lost,status:'processing'}].map(job=>ui.modelChecklist(job)[0].status),['not finished','done']);
  assert.equal(ui.jobCount([cancelled,{status:'processing'}]).text,'2 · 1 active');
});

test('models and transfers name the place where a desktop job runs',()=>{
  const job={status:'processing',execution_backend:'colab',models:['first','second'],completed_models:['first'],current_task:'second',
    compute_note:'',task_backends:{first:'local',second:'colab'},total_bytes:2097152,transferred_bytes:1048576};
  assert.deepEqual(ui.modelChecklist(job).map(row=>row.text),['✓ first · done · this computer','second · running · Google Colab']);
  assert.equal(ui.transferText(job),'1.0 MiB of 2.0 MiB sent to Google Colab');
  const silent={...job,stage:'Running',stage_started:1,last_activity:1,stall_threshold:10};
  assert.equal(ui.jobProgress(silent,1000).warning,'No answer from Google Colab for 16m 39s. The app keeps trying to reach it.');
  const own={...silent,execution_backend:'server',task_backends:{first:'local',second:'server'}};
  assert.equal(ui.modelChecklist(own)[1].text,'second · running · your compute server');
  assert.equal(ui.transferText(own),'1.0 MiB of 2.0 MiB sent to your compute server');
  assert.match(ui.jobProgress(own,1000).warning,/^No answer from your compute server for/);
  const {compute_note,...server}=silent;
  assert.match(ui.transferText(server),/sent to the worker$/);
  assert.match(ui.jobProgress(server,1000).warning,/The portal will restart or stop it on its own/);
});

test('the desktop header shows what the app reports',()=>{
  assert.deepEqual(ui.workerStatus({worker_mode:'desktop',status:'ok',worker:'Next job: Google Colab (T4)'}),{text:'Next job: Google Colab (T4)',level:'good'});
  assert.deepEqual(ui.workerStatus({worker_mode:'desktop',status:'degraded',worker:'Models cannot run yet. Open Compute.',catalog_error:'x'}),
    {text:'Models cannot run yet. Open Compute. · Model list could not be refreshed',level:'warning'});
});

test('the desktop app offers the prostate crop and explains disabled models',()=>{
  const ct={modality:'CT'},total={name:'total',modality:'CT',enabled:true};
  assert(ui.cropSupported(ct,new Set(['total']),[total],{worker_mode:'desktop'},null));
  const blocked=ui.blockedReason({name:'external',modality:'CT',enabled:false,status:'server_installation_required',status_note:'Needs a server installation.'},ct,[ct]);
  assert(blocked.includes('Needs a server installation.')&&!blocked.includes('server_installation_required'));
});
