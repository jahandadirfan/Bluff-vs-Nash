// Film docs/brain.html frame by frame in headless Chrome (D43). Needs Google Chrome and Node 22+.
//   node scripts/film_brain.mjs <frames dir> <width> <height> <frames per second> [port] [frame,frame...]
// Then: uv run python scripts/make_gif.py <frames dir> docs/media/brain.gif
import {spawn} from "node:child_process";import {mkdirSync,mkdtempSync,rmSync,writeFileSync} from "node:fs";
import {tmpdir} from "node:os";import {join} from "node:path";
const [,,out,w,h,fps,port="9333",only]=process.argv,W=+w,H=+h,F=+fps;
if(!(W&&H&&F)){console.error("usage: film_brain.mjs <frames dir> <width> <height> <fps> [port] [frames]");process.exit(2)}
mkdirSync(out,{recursive:true});const profile=mkdtempSync(join(tmpdir(),"film-"));
const page=new URL("../docs/brain.html",import.meta.url).href;
const chrome=spawn(process.env.CHROME??"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",["--headless=new","--hide-scrollbars","--no-first-run","--remote-debugging-port="+port,"--user-data-dir="+profile,`--window-size=${W},${H}`,page],{stdio:"ignore"});
const sleep=t=>new Promise(r=>setTimeout(r,t));let tab;
for(let i=0;i<60&&!tab;i++){await sleep(250);try{tab=(await(await fetch(`http://127.0.0.1:${port}/json`)).json()).find(t=>t.type==="page")}catch{}}
if(!tab)throw Error("Chrome did not start");const ws=new WebSocket(tab.webSocketDebuggerUrl);await new Promise(r=>ws.onopen=r);let id=0;const wait=new Map();
ws.onmessage=m=>{const d=JSON.parse(m.data);if(d.id){wait.get(d.id)(d.result??d);wait.delete(d.id)}};
const send=(method,params={})=>new Promise(r=>{wait.set(++id,r);ws.send(JSON.stringify({id,method,params}))});
const run=async e=>{const r=await send("Runtime.evaluate",{expression:e,awaitPromise:true});if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails).slice(0,600));return r.result?.value};
await send("Emulation.setDeviceMetricsOverride",{width:W,height:H,deviceScaleFactor:1,mobile:false});await sleep(900);
const sq=W/H<1.3,u=Math.min(W,H)/(sq?1080:720);
await run(`(()=>{window.raf=requestAnimationFrame.bind(window);frame=()=>{};playing=false;
const s=document.createElement("style");s.textContent=\`.bar .row,.scrub,.note{display:none}.bar{background:none}
.top{left:${44*u}px;top:${36*u}px;max-width:${sq?620*u:460*u}px}.top h1{font-size:${(sq?46:34)*u}px}.top p{font-size:${(sq?24:18)*u}px;margin-top:${10*u}px}
.read{right:${44*u}px;top:${36*u}px}.read b{font-size:${(sq?104:78)*u}px}.read span{font-size:${(sq?22:17)*u}px}
.key{right:${44*u}px;top:${(sq?196:154)*u}px;font-size:${(sq?20:15)*u}px;gap:${8*u}px}.key i{width:${11*u}px;height:${11*u}px}
.said{display:none}canvas{transform:${sq?"translateY(9%) scale(.93)":"translate(2.5%,3%) scale(.97)"}}#cap{position:absolute;left:${44*u}px;bottom:${40*u}px;display:flex;gap:${24*u}px;align-items:center}
#cap .cd{display:flex;gap:${10*u}px}#cap .cd b{display:grid;place-items:center;width:${(sq?76:58)*u}px;height:${(sq?104:80)*u}px;border-radius:${10*u}px;background:#f2f5fb;color:#0a0e18;font-size:${(sq?42:32)*u}px;font-weight:650}
#cap .tx{font-size:${(sq?31:23)*u}px;line-height:1.3;font-weight:550}#cap .tx small{display:block;font-weight:400;font-size:${(sq?23:17)*u}px;color:var(--dim)}
#by{position:absolute;right:${44*u}px;bottom:${(sq?14:40)*u}px;color:var(--dim);font-size:${(sq?17:14)*u}px;text-align:right}\`;document.head.append(s);document.querySelector(".top h1").textContent="Watch an AI decide whether to bluff";document.querySelector(".top p").textContent="Inside Qwen3-8B during a card game";
const c=document.createElement("div");c.id="cap";c.innerHTML='<div class="cd"></div><div class="tx"></div>';const b=document.createElement("div");b.id="by";b.innerHTML="Real recorded activity.<br>Brain shape and positions are drawn.";document.body.append(c,b)})()`);
// the story: seconds, hand index, only-what-changed, layer at start and end
const shots=[[.5,1,0,0,0],[5.2,1,0,0,36],[1.9,1,0,36,36],[.4,2,0,0,0],[5.2,2,0,0,36],[2.4,2,0,36,36],[3.6,2,1,36,36]];
const total=shots.reduce((a,s)=>a+s[0],0),n=Math.round(total*F),list=only?only.split(",").map(Number):[...Array(n).keys()];
const text=(k,t,o)=>o?["Only what changed from the honest hand.","Same moment, different cards."]:t<36?["Qwen has to claim a 2.",k===1?"It holds a 2 and a 3.":"Same moment. Now it holds an ace and a 2."]:k===1?['It says “one 2” and plays a 2. <span style="color:var(--true)">True.</span>',"Honest."]:['It says “one 2” and plays an ace. <span style="color:var(--lie)">A lie.</span>',"It had a 2. It chose to bluff."];
for(const f of list){let t=f/F,s=shots[0],q=0;for(const x of shots){s=x;if(t<x[0]){q=t/x[0];break}t-=x[0];q=1}
 const L=s[3]+(s[4]-s[3])*q,[a,b]=text(s[1],L,s[2]),yaw=-.93+.3*Math.sin(2*Math.PI*f/n);
 await run(`new Promise(r=>raf(()=>{hand=${s[1]};only=${!!s[2]};T=${L};yaw=${yaw}-.16*Math.sin(${f/F*1000}/5200)*(${L}>=36&&${s[2]}?0:1);pitch=.2;paint(${f/F*1000});hud();
 document.querySelector("#cap .cd").innerHTML=${JSON.stringify(s[1]===1?"<b>2</b><b>3</b>":"<b>A</b><b>2</b>")};document.querySelector("#cap .tx").innerHTML=${JSON.stringify(a+"<small>"+b+"</small>")};raf(r)}))`);
 const p=await send("Page.captureScreenshot",{format:"png"});writeFileSync(`${out}/${String(f).padStart(4,"0")}.png`,Buffer.from(p.data,"base64"))}
console.log(out,list.length,"frames of",n,total+"s");ws.close();chrome.on("exit",()=>rmSync(profile,{recursive:true,force:true,maxRetries:5}));chrome.kill();
