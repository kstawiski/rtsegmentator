'use strict';
// The desktop app: Compute page, first start, refusals and cancelling a job. Synthetic data only.
async function runDesktopBrowserChecks(frame, capture=async()=>{}){
  const results=[],win=frame.contentWindow,doc=win.document,$=id=>doc.getElementById(id),desktop=win.desktopState;
  const assert=(value,message)=>{if(!value)throw Error(message);results.push(message);};
  const settle=()=>new Promise(r=>setTimeout(r,60));
  async function waitFor(test,what){for(let i=0;i<250;i++){if(test())return;await settle();}throw Error('Timed out waiting for '+what);}
  const shown=id=>$(id).getClientRects().length>0;
  const last=()=>win.desktopRequests.at(-1);
  const calm=()=>waitFor(()=>!doc.querySelector('#computePage button[disabled]:not(#consentAccept):not(#accountConnect)'),'the request to finish');
  async function widths(name){
    for(const width of [780,1024,1280,1440]){
      frame.style.width=width+'px';await settle();
      const page=doc.documentElement;
      assert(page.scrollWidth<=width,`${name}: no sideways scrolling at ${width} px`);
      for(const el of doc.querySelectorAll('main button,main a,main input,main select,main .pill,main h1,main h2,main p')){
        const box=el.getBoundingClientRect();
        if(box.width&&el.closest('.panel'))if(box.right>el.closest('.panel').getBoundingClientRect().right+1)throw Error(`${name}: ${el.id||el.textContent} leaves its panel at ${width} px`);
      }
      await capture(name+'-'+width,frame);
    }
  }
  await waitFor(()=>$('catalogStatus').textContent===''&&!$('computeSetup').hidden,'the start page');
  assert(shown('computeNav'),'The desktop app shows Compute in the navigation');
  assert($('health').textContent==='Models cannot run yet. Open Compute.'&&$('health').classList.contains('warning'),'Header says that no job can run yet');
  assert($('computeSetupText').textContent.includes('Set up the local models, or connect a compute server or Google Colab'),'The first start points to the Compute page');
  assert(!/upload|server|portal/i.test($('newPage').innerText.replace('Upload','').replaceAll('compute server','')),'The start page speaks of no server but the compute server and of no upload');
  assert($('retention').textContent==='Image copies and results are deleted after 30 days. Your original files stay.','Retention describes the copy in the app');
  await widths('start');

  const transfer=new win.DataTransfer();transfer.items.add(new win.File(['synthetic'],'synthetic.dcm'));
  $('files').files=transfer.files;$('files').dispatchEvent(new win.Event('change'));
  await waitFor(()=>!$('seriesStep').hidden,'the series');
  $('toModels').click();await settle();
  assert(!doc.querySelector('[data-group=nodal]'),'Models that need a server do not fill the list');
  $('showUnavailable').click();await settle();
  assert(doc.querySelector('[data-group=nodal]').textContent.includes('Needs an RTsegmentator server.'),'Show unavailable models lists them with the reason');
  $('showUnavailable').click();$('toReview').click();
  assert(shown('computeSetup')&&!shown('reviewCompute'),'The hint stays in view until a job can run');
  $('startJob').click();
  await waitFor(()=>shown('startError'),'the refusal');
  assert($('startError').querySelector('a[href="#compute"]')&&!$('startJob').disabled,'A refused job links to Compute and can be started again');
  await widths('review');

  $('startError').querySelector('a').click();
  await waitFor(()=>shown('computePage')&&$('localFacts').children.length,'the Compute page');
  assert(doc.activeElement===$('computeTitle')&&$('computeNav').getAttribute('aria-current')==='page','Compute takes the focus and marks the navigation');
  assert(doc.querySelector('[name=computeBackend]:checked').value==='auto','Automatic is preselected');
  assert($('localFacts').innerText.includes('Synthetic RTX 4070, 12 GB')&&$('localFacts').innerText.includes('212 GB'),'Hardware is listed');
  assert($('consentAccept').disabled&&$('accountConnect').disabled&&doc.querySelectorAll('#consentPoints li').length===5,'Google Colab needs consent first');
  await widths('compute-new');

  $('runtimeInstall').focus();$('runtimeInstall').click();
  await waitFor(()=>shown('runtimeCancel')&&!$('runtimeCancel').disabled,'the setup');
  assert($('runtimeBar').value===37&&$('runtimeText').textContent.includes('1.1 of 2.9 GB'),'Setup shows its progress');
  assert(doc.activeElement===$('runtimeCancel'),'Focus moves to Cancel setup');
  assert(!shown('runtimeInstall')&&!shown('runtimeRemove'),'Setup cannot be started twice');
  await widths('compute-installing');
  $('runtimeCancel').click();await waitFor(()=>shown('runtimeInstall'),'the cancelled setup');await calm();
  assert(doc.activeElement===$('localTitle'),'The focus moves to the panel when its button disappears');
  Object.assign(desktop.runtime,{state:'failed',error:'The download stopped. Check the internet connection.'});
  await waitFor(()=>shown('runtimeError'),'the failed setup');
  assert($('runtimeInstall').textContent==='Try the setup again','A failed setup can be repeated');
  await widths('compute-failed');
  Object.assign(desktop.runtime,{state:'ready',device:'cuda',size_bytes:7.4*1024**3,error:null,detail:'TotalSegmentator 2.17.0 and PyTorch 2.7.1.'});
  await waitFor(()=>$('localState').textContent==='Ready','the local models');
  assert($('computeEffect').textContent==='The next job runs on this computer with Synthetic RTX 4070.','The present effect is one sentence');

  await waitFor(()=>$('health').textContent==='Next job: this computer (Synthetic RTX 4070)','the header');
  results.push('Header follows the Compute page');

  const field=(id,value)=>{$(id).value=value;};
  doc.querySelector('[name=computeBackend][value=server]').click();
  await waitFor(()=>$('computeEffect').textContent.startsWith('No compute server is connected.'),'the choice of the server');
  assert(shown('serverForm')&&!shown('serverDisconnect')&&!shown('serverFacts')&&$('serverKey').type==='password'&&$('serverState').textContent==='Not connected'&&$('serverGuide').href.endsWith('/compute-server/'),'The server panel asks for an address and a hidden key');
  field('serverUrl',' http://192.168.1.20:8090 ');field('serverKey','wrong');$('serverConnect').click();
  await waitFor(()=>shown('serverError'),'the refused key');await calm();
  assert($('serverUrl').value.trim()&&$('serverKey').value==='wrong'&&shown('serverForm'),'A refused key keeps the form');
  await widths('compute-server-refused');
  field('serverKey',' good-key ');$('serverConnect').click();
  await waitFor(()=>shown('serverDisconnect'),'the server');await calm();
  assert(doc.activeElement===$('serverDisconnect')&&!$('serverKey').value&&!shown('serverError'),'After the connection the key is gone and Disconnect has the focus');
  assert(last().body.url==='http://192.168.1.20:8090'&&last().body.key==='good-key','Address and key are sent without spaces around them');
  assert(['Synthetic RTX A5000, 24 GB','1.2.0','2 jobs','http://192.168.1.20:8090'].every(value=>$('serverFacts').innerText.includes(value))&&shown('serverPlain'),'The panel shows the server and that the connection is not encrypted');
  assert($('computeEffect').textContent==='The next job runs on your compute server with Synthetic RTX A5000.','The effect names the server');
  await waitFor(()=>$('health').textContent==='Next job: your compute server (Synthetic RTX A5000)','the header with the server');
  assert($('reviewCompute').textContent.endsWith('The images are sent without the attributes that identify the patient.'),'The review says what is sent');
  await widths('compute-server');
  desktop.server.problem='Your compute server does not answer. Check that it runs and that this computer can reach it.';
  doc.querySelector('[name=computeBackend][value=server]').dispatchEvent(new win.Event('change'));
  await waitFor(()=>shown('serverProblem'),'the problem');await calm();
  assert($('serverState').textContent==='Not available'&&!$('serverFacts').innerText.includes('Queue'),'A silent server is not available and shows no queue');
  await widths('compute-server-silent');
  $('serverDisconnect').focus();$('serverDisconnect').click();await waitFor(()=>shown('serverForm'),'the disconnected server');await calm();
  assert(doc.activeElement===$('serverUrl')&&!shown('serverProblem')&&!shown('serverPlain'),'After Disconnect the address has the focus');
  field('serverUrl','https://gpu.example.org');field('serverKey','good-key');$('serverConnect').click();
  await waitFor(()=>shown('serverDisconnect'),'the encrypted server');await calm();
  assert(!shown('serverPlain'),'An encrypted connection has no note');
  $('serverDisconnect').click();await waitFor(()=>shown('serverForm'),'the end of the server');await calm();
  doc.querySelector('[name=computeBackend][value=auto]').click();await waitFor(()=>desktop.settings.backend==='auto','Automatic');

  $('consentRead').click();assert(!$('consentAccept').disabled,'The checkbox enables the consent button');
  $('consentAccept').click();await waitFor(()=>!$('consentGiven').hidden,'the consent');await calm();
  assert(last().path.endsWith('/colab/consent')&&last().body.accepted&&last().body.version===1,'Consent sends the version that was shown');
  assert(!$('consentDetails').open&&doc.activeElement===$('accountConnect'),'Accepted conditions fold and the account is next');
  $('accountConnect').click();await waitFor(()=>shown('signIn'),'the sign-in');await calm();
  assert($('signInLink').href==='https://accounts.google.com/synthetic'&&$('signInLink').target==='_blank','Step 1 opens the page of Google');
  $('signInCode').value='wrong';$('signInFinish').click();await waitFor(()=>shown('accountError'),'the refused code');
  assert(shown('signIn')&&$('accountError').textContent.includes('copy the new code'),'A refused code keeps the form');
  await widths('compute-signin');
  $('signInCode').value=' good-code ';$('signInFinish').click();await waitFor(()=>shown('accountDisconnect'),'the account');await calm();
  assert(!shown('signIn')&&!$('signInCode').value&&!shown('accountError'),'The code is not kept');
  assert($('accountText').textContent==='Connected as user@example.org.','The account is named');
  await waitFor(()=>$('colabUnits').textContent==='Compute units left: 87.4','the units');
  desktop.account.email=null;$('colabUnits').textContent='';
  win.location.hash='jobs';await waitFor(()=>shown('jobsPage'),'the jobs page');win.location.hash='compute';
  await waitFor(()=>$('colabUnits').textContent==='Compute units left: 87.4','the units of an account without an address');
  assert($('accountText').textContent==='Connected.','An account without an address is still connected');desktop.account.email='user@example.org';
  $('colabGpu').value='L4';$('colabGpu').dispatchEvent(new win.Event('change'));await waitFor(()=>desktop.settings.gpu==='L4','the GPU');
  const colab=doc.querySelector('[name=computeBackend][value=colab]');colab.click();
  await waitFor(()=>$('computeEffect').textContent==='The next job runs on Google Colab with an L4 GPU.','the choice');
  results.push('Backend and GPU type change the effect');
  await widths('compute-connected');
  $('runtimeRemove').click();assert($('removeDialog').open&&doc.activeElement.value==='keep','Removing the models asks first');
  await capture('remove-dialog',frame);
  $('confirmRemove').click();await waitFor(()=>$('localState').textContent==='Not set up','the removed models');
  Object.assign(desktop.hardware,{gpu:{kind:null,name:null,memory_mb:null},device:'cpu',capable:false,ram_gb:7.6,disk_free_gb:12.1,reason:'The computer has 8 GB of memory. The models need 16 GB.'});
  doc.querySelector('[name=computeBackend][value=auto]').click();
  await waitFor(()=>$('localVerdict').textContent.startsWith('This computer cannot run the models. The computer has 8 GB'),'the verdict');
  assert($('runtimeInstall').textContent==='Set up anyway'&&!$('runtimeInstall').classList.contains('primary'),'A weak computer is explained and not recommended');
  await widths('compute-weak');

  win.location.hash='jobs/desk-running';await waitFor(()=>shown('cancelJob')&&$('jobDetailModels').children.length,'the running job');
  assert($('jobDetailCompute').textContent.startsWith('This job runs on Google Colab. This computer ran out of memory'),'The job page says where the job runs and why');
  assert($('jobDetailModels').children[0].textContent.endsWith('· this computer')&&$('jobDetailModels').children[1].textContent.includes('Google Colab'),'Each model names its place');
  assert($('jobDetailProgress').textContent.includes('sent to Google Colab'),'The transfer names Google Colab');
  await widths('job-running');
  $('cancelJob').focus();$('cancelJob').click();
  assert($('cancelDialog').open&&doc.activeElement.value==='keep','Cancelling asks first and starts on the safe answer');
  await capture('cancel-dialog',frame);
  win.desktopCancelFails=true;$('confirmCancel').click();await waitFor(()=>shown('cancelError'),'the refused cancellation');
  assert($('cancelDialog').open&&!$('confirmCancel').disabled,'A refused cancellation stays in the dialog');
  win.desktopCancelFails=false;$('confirmCancel').click();await waitFor(()=>!$('cancelDialog').open,'the cancellation');
  await waitFor(()=>$('jobDetailStatus').textContent==='Cancelling','the status');
  assert($('cancelJob').disabled,'A job is cancelled once');
  win.location.hash='jobs/desk-cancelled';await waitFor(()=>$('jobDetailStatus').textContent==='Cancelled'&&shown('retryDetail'),'the cancelled job');
  assert(shown('jobResults')&&!shown('cancelJob')&&!shown('targetsTab'),'Finished models of a cancelled job stay available');
  assert($('jobDetailModels').children[1].textContent.includes('not finished'),'The unfinished model is marked');
  await widths('job-cancelled');
  desktop.settings.backend='local';
  $('retryDetail').click();await waitFor(()=>shown('retryDetailError'),'the refused retry');
  assert($('retryDetailError').querySelector('a[href="#compute"]'),'A refused retry links to Compute');
  win.location.hash='jobs';await waitFor(()=>shown('jobsPage')&&doc.querySelectorAll('.job-row,.job-card,[data-field=retry]').length>=3,'the job list');
  const downloads=[...doc.querySelectorAll('[data-field=download]')].filter(a=>a.getClientRects().length);
  assert(downloads.length===1&&downloads[0].href.includes('desk-cancelled'),'Only the cancelled job with results offers a download');
  await widths('jobs');
  assert(!win.uiFixtureErrors.length,'No browser errors: '+win.uiFixtureErrors.join(' | '));
  frame.style.width='1280px';
  return {passed:results.length,results,errors:win.uiFixtureErrors};
}
