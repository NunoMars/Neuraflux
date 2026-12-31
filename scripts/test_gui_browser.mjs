// Optional real Chromium acceptance: node scripts/test_gui_browser.mjs PYTHON CHROME
import {spawn,spawnSync} from 'node:child_process';
import {mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join,resolve} from 'node:path';
import {createServer} from 'node:net';
import {randomBytes} from 'node:crypto';
import assert from 'node:assert/strict';
const [python,chrome]=process.argv.slice(2);
if(!python||!chrome)throw Error('Provide Python executable and Chromium executable');
const temp=await mkdtemp(join(tmpdir(),'neuraflux-gui-browser-'));
let engine,browser,ws;
const delay=ms=>new Promise(r=>setTimeout(r,ms));
async function until(fn,limit=20000){const end=Date.now()+limit;while(Date.now()<end){try{const result=await fn();if(result)return result;}catch{}await delay(100);}throw Error('Timed out waiting for condition');}
try{
 const fixture=join(temp,'synthetic-test-only.gguf'),backend=resolve('backend');
 const created=spawnSync(python,['-c','from pathlib import Path; import sys; from inference_engine.test_standalone import make_gguf; print(make_gguf(Path(sys.argv[1]),text_vocab=True))',fixture],{encoding:'utf8',env:{...process.env,PYTHONPATH:backend}});
 assert.equal(created.status,0,created.stderr);const sha=created.stdout.trim();
 const socket=createServer();await new Promise(r=>socket.listen(0,'127.0.0.1',r));const port=socket.address().port;await new Promise(r=>socket.close(r));
 const token=randomBytes(32).toString('base64url'),origin=`http://127.0.0.1:${port}`;
 engine=spawn(python,['-m','inference_engine.standalone','serve','--gui','--model',fixture,'--sha256',sha,'--ram-mib','8','--context','16','--port',String(port)],{env:{...process.env,PYTHONPATH:backend,NEURAFLUX_API_TOKEN:token},stdio:['ignore','ignore','pipe'],windowsHide:true});
 let errors='';engine.stderr.on('data',d=>{errors+=d.toString()});
 await until(async()=>{if(engine.exitCode!==null)throw Error(errors);const r=await fetch(origin+'/health',{headers:{Authorization:`Bearer ${token}`}});return r.ok;});
 const profile=join(temp,'chrome');browser=spawn(chrome,['--headless=new','--disable-gpu','--disable-background-networking','--disable-sync','--no-default-browser-check','--no-first-run','--disable-default-apps','--disable-component-update','--remote-debugging-port=0',`--user-data-dir=${profile}`,'about:blank'],{stdio:['ignore','ignore','pipe'],windowsHide:true});
 let browserErrors='';browser.stderr.on('data',d=>browserErrors+=d.toString());
 const devport=await until(async()=>Number((await readFile(join(profile,'DevToolsActivePort'),'utf8')).split('\n')[0])).catch(e=>{throw Error(`Chromium startup: ${e.message} (exit=${browser.exitCode}) ${browserErrors}`);});
 const pages=await (await fetch(`http://127.0.0.1:${devport}/json/list`)).json();
 const target=pages.find(p=>p.type==='page');assert.ok(target);
 ws=new WebSocket(target.webSocketDebuggerUrl);await new Promise((r,j)=>{ws.addEventListener('open',r,{once:true});ws.addEventListener('error',j,{once:true});});
 let id=0;const waiting=new Map(),failures=[],network=[];
 ws.addEventListener('message',e=>{const m=JSON.parse(e.data);if(m.id&&waiting.has(m.id)){const [r,j]=waiting.get(m.id);waiting.delete(m.id);m.error?j(Error(m.error.message)):r(m.result);}if(m.method==='Runtime.exceptionThrown')failures.push(m.params.exceptionDetails.text);if(m.method==='Network.requestWillBeSent')network.push(m.params.request.url);});
 function rpc(method,params={}){return new Promise((r,j)=>{const n=++id;waiting.set(n,[r,j]);ws.send(JSON.stringify({id:n,method,params}));});}
 async function js(expression){const response=await rpc('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(response.exceptionDetails)throw Error(response.exceptionDetails.text);return response.result.value;}
 await rpc('Runtime.enable');await rpc('Network.enable');await rpc('Page.enable');await rpc('Emulation.setDeviceMetricsOverride',{width:1440,height:940,deviceScaleFactor:1,mobile:false});await rpc('Page.navigate',{url:origin+'/gui/'});
 await until(()=>js(`document.querySelector('#connect')?.textContent.includes('Connect')`));
 assert.equal(await js(`getComputedStyle(document.body).backgroundColor !== 'rgba(0, 0, 0, 0)' || getComputedStyle(document.body).backgroundImage.startsWith('radial-gradient')`),true);
 await js(`document.querySelector('#token').value=${JSON.stringify(token)}; document.querySelector('#connect').click();true`);
 await until(()=>js(`document.querySelector('#connection').textContent.includes('Connected')`));
 assert.equal(await js(`document.querySelector('#model-name').textContent`),'synthetic-test-only.gguf');
 assert.equal(await js(`document.querySelector('#token').value`),'');
 const screenshot=await rpc('Page.captureScreenshot',{format:'png'});await writeFile(resolve('gui-browser-proof.png'),Buffer.from(screenshot.data,'base64'));
 await js(`document.querySelector('#max-tokens').value='2'; document.querySelector('#prompt').value='Hello'; document.querySelector('#send').click();true`);
 await until(()=>js(`document.querySelector('#message').textContent.startsWith('Completed')`));
 assert.equal(await js(`document.querySelectorAll('.turn.answer').length`),1);
 assert.notEqual(await js(`document.querySelector('#throughput').textContent`),'—');
 assert.equal(await js(`document.querySelector('#gpu-peak').textContent`),'Unavailable');
 // Literal HTML prompt is added as text, never DOM markup. No model-specific output claimed.
 await js(`document.querySelector('#mode').value='tokens';document.querySelector('#prompt').value='[1,2]';document.querySelector('#send').click();true`);
 await until(()=>js(`document.querySelectorAll('.turn.answer').length===2`));
 assert.equal(await js(`localStorage.length+sessionStorage.length`),0);
 assert.ok(network.every(u=>u===origin+'/favicon.ico'||u.startsWith(origin+'/')),JSON.stringify(network));
 assert.deepEqual(failures,[]);
 await js(`document.querySelector('#mode').value='text';document.querySelector('#prompt').value='<img src=x onerror=alert(1)>';document.querySelector('#send').click();true`);
 await until(()=>js(`!document.querySelector('#send').disabled`));
 assert.equal(await js(`document.querySelectorAll('#transcript img').length`),0);
 assert.ok(await js(`document.querySelector('#transcript').textContent.includes('<img src=x onerror=alert(1)>')`));
 assert.equal(await js(`localStorage.length+sessionStorage.length`),0);
 assert.deepEqual(failures,[]);
 assert.ok(network.every(u=>u.startsWith(origin+'/')),JSON.stringify(network));
 console.log(JSON.stringify({status:'passed',browser:'Chromium headless',model:'synthetic only',text_and_token_prompts:2,literal_html_prompt_safe:true,local_requests:network.length,no_browser_storage:true,gpu_metric:'Unavailable',screenshot:'gui-browser-proof.png'}));
}finally{
 if(ws)ws.close();for(const child of [browser,engine])if(child&&child.exitCode===null){child.kill();await new Promise(r=>{child.once('exit',r);setTimeout(r,2000);});}
 for(let attempt=0;attempt<5;attempt++){try{await rm(temp,{recursive:true,force:true});break;}catch{await delay(500);}}
}
