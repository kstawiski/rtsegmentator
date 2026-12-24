'use strict';
// The desktop app for the UI test harness. Loaded after ui_fixture.js for /__ui_fixture?desktop.
fixtureModels.push(model('hnlnl_2d3d',{enabled:false,status:'server_installation_required',status_note:'Needs an RTsegmentator server. The desktop app does not include it.'}));
const desktopRequests=window.desktopRequests=[];
const desktop=window.desktopState={
  hardware:{os:'windows',arch:'x64',ram_gb:31.8,disk_free_gb:212.4,gpu:{kind:'cuda',name:'Synthetic RTX 4070',memory_mb:12282},device:'gpu',capable:true,installable:true,reason:'Synthetic RTX 4070 with 12 GB of graphics memory.'},
  runtime:{state:'absent',detail:'Not installed. The download is 3.1 GB. The installation needs 12 GB of free disk space.',progress:null,device:null,size_bytes:null,error:null},
  server:{guide:'https://example.org/compute-server/',connected:false,checking:false,url:null,encrypted:null,version:null,gpu:null,queue:null,problem:null},
  account:{connected:false,email:null,detail:'Not signed in to Google Colab.'},settings:{backend:'auto',gpu:'T4'},gpus:['T4','L4','A100'],
  consent:{version:1,accepted:false,accepted_at:null,points:[
    'The images of every job that runs on Google Colab are uploaded to Google. The app first removes the DICOM attributes that identify the patient.',
    'The pictures themselves are not changed. Text that is burned into an image and the face in a head scan are uploaded and can still identify a person. So can an overlay that an older scanner stored inside the pixel data. The app sends it too and does not show it.',
    'Google processes the images in your own Google account.','Google Colab can cost money.','You need the right to send these images to Google.']},active:{}};
const desktopJob=(id,extra)=>({id,created:Date.now()/1000-300,updated:Date.now()/1000,models:['total','lung_vessels'],completed_models:['total'],
  model_total:2,task_timings:{total:{status:'done',duration:120}},...extra});
const desktopJobs=window.desktopJobs=[
  desktopJob('desk-running',{status:'processing',execution_backend:'colab',current_task:'lung_vessels',model_index:2,stage:'Uploading the images',stage_key:'transfer',
    stage_started:Date.now()/1000-20,last_activity:Date.now()/1000-3,total_bytes:52428800,transferred_bytes:20971520,task_backends:{total:'local',lung_vessels:'colab'},
    compute_note:'This computer ran out of memory during lung_vessels. lung_vessels moved to Google Colab.'}),
  desktopJob('desk-cancelled',{status:'cancelled',detail:'Cancelled before lung_vessels finished. RTSTRUCT files ready for download',partial_results:true,finished:Date.now()/1000,task_backends:{total:'local'}}),
  desktopJob('desk-stopped',{status:'cancelled',detail:'Cancelled.',completed_models:[],task_timings:{},finished:Date.now()/1000})];
function desktopEffective(){
  const {settings,runtime,account,consent,hardware,server}=desktop,may=place=>['auto',place].includes(settings.backend);
  if(may('local')&&runtime.state==='ready')return {backend:'local',text:`The next job runs on this computer with ${hardware.gpu.name}.`};
  if(may('server')&&server.connected&&!server.problem)return {backend:'server',text:`The next job runs on your compute server with ${server.gpu.name}.`};
  if(may('colab')&&account.connected&&consent.accepted)return {backend:'colab',text:`The next job runs on Google Colab with ${settings.gpu==='T4'?'a':'an'} ${settings.gpu} GPU.`};
  return {backend:null,text:{colab:'Google Colab is not connected. Finish the setup, or choose another place.',
    server:server.problem?server.problem+' Try again later, or choose another place.':'No compute server is connected. Connect a server, or choose another place.'}[settings.backend]||
    'The local models are not set up. Set up the local models, or connect a compute server or Google Colab.'};
}
const desktopRefusal=()=>({detail:desktopEffective().text.replace(/\.$/,' on the Compute page.'),code:'compute',link:'/#compute'});
const serverFetch=window.fetch;
window.fetch=async(input,options={})=>{
  const path=new URL(typeof input==='string'?input:input.url,location.href).pathname,method=options.method||'GET';
  const answer=(body,status=200)=>new Response(JSON.stringify(body),{status,headers:{'Content-Type':'application/json'}});
  const sent=typeof options.body==='string'?JSON.parse(options.body):undefined;
  if(method!=='GET')desktopRequests.push({method,path,body:sent});
  if(path==='/api/v1/config')return answer({worker_mode:'desktop',report_task:reportName,max_upload_bytes:21474836480,retention_hours:720,version:'1.2.0'});
  if(path==='/api/v1/health'){
    const {backend}=desktopEffective();
    return answer({status:backend?'ok':'degraded',worker_mode:'desktop',worker:backend?`Next job: ${{local:'this computer ('+desktop.hardware.gpu.name,server:'your compute server ('+desktop.server.gpu?.name,colab:'Google Colab ('+desktop.settings.gpu}[backend]})`:'Models cannot run yet. Open Compute.',version:'1.2.0'});
  }
  if(path==='/api/v1/jobs')return answer({jobs:desktopJobs});
  const job=desktopJobs.find(j=>path.startsWith('/api/v1/jobs/'+j.id));
  if(job&&path.endsWith('/cancel')){
    if(window.desktopCancelFails)return answer({detail:'The job has already finished.'},409);
    Object.assign(job,{cancel_requested:true,detail:'Cancelling'});return answer(job,202);
  }
  if(job&&path.endsWith('/retry'))return answer(desktopRefusal(),409);
  if(job&&path.endsWith(job.id))return answer(job);
  if(path==='/api/v1/uploads/ui-fixture/jobs'&&!desktopEffective().backend)return answer(desktopRefusal(),409);
  if(!path.startsWith('/api/v1/compute'))return serverFetch(input,options);
  const action=method+' '+path.slice('/api/v1/compute'.length);
  if(action==='PUT ')Object.assign(desktop.settings,sent);
  else if(action==='POST /runtime')Object.assign(desktop.runtime,{state:'installing',progress:37,detail:'Downloading the model software, 1.1 of 2.9 GB'});
  else if(action==='POST /runtime/cancel')Object.assign(desktop.runtime,{state:'absent',progress:null,detail:'Not installed.'});
  else if(action==='DELETE /runtime')Object.assign(desktop.runtime,{state:'absent',detail:'Not installed.',size_bytes:null});
  else if(action==='PUT /server'){
    if(sent.key!=='good-key')return answer({detail:'The compute server did not accept the access key. Copy the key again from the computer that runs the server.'},400);
    Object.assign(desktop.server,{connected:true,url:sent.url,encrypted:sent.url.startsWith('https:'),version:'1.2.0',gpu:{name:'Synthetic RTX A5000',memory_mb:24564},queue:{running:1,waiting:1}});
  }
  else if(action==='DELETE /server')Object.assign(desktop.server,{connected:false,url:null,encrypted:null,version:null,gpu:null,queue:null,problem:null});
  else if(action==='POST /colab/consent')Object.assign(desktop.consent,{accepted:sent.accepted,accepted_at:sent.accepted?'2026-01-02T10:00:00+00:00':null});
  else if(action==='POST /colab/sign-in')return answer({url:'https://accounts.google.com/synthetic'});
  else if(action==='POST /colab/sign-in/complete'){
    if(sent.code!=='good-code')return answer({detail:'Google did not accept this code. Open the page again and copy the new code.'},400);
    Object.assign(desktop.account,{connected:true,email:'user@example.org'});
  }
  else if(action==='POST /colab/sign-out')Object.assign(desktop.account,{connected:false,email:null});
  else if(action==='GET /colab/usage')return answer({usage:{balance:87.36}});
  else if(action!=='GET ')window.uiFixtureErrors.push('Unexpected fixture request: '+action);
  return answer({...desktop,effective:desktopEffective()});
};
