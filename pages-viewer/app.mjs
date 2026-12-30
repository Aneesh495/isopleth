const $=id=>document.getElementById(id);let cases=[],timer=null;
const calc=v=>({mass:v.reduce((s,x)=>s+x,0)/v.length,energy:v.reduce((s,x)=>s+x*x,0)/v.length/2});
const current=()=>cases[Number($("case").value)];
const close=(a,b)=>Math.abs(a-b)<1e-12;
function stop(){if(timer!==null)clearInterval(timer);timer=null;$("play").textContent="Play"}
function render(){const c=current();if(!c)return;const k=Number($("step").value),f=c.frames[k],first=c.frames[0],a=calc(f.values),base=calc(first.values);
 $("time").textContent="Step "+k+" · t = "+f.time.toFixed(3);
 $("grid").textContent=c.n+" cells";$("mass").textContent=a.mass.toFixed(12);$("drift").textContent=(a.mass-base.mass).toExponential(3);$("energy").textContent=a.energy.toFixed(12);
 const min=Math.min(...c.frames.flatMap(x=>x.values)),max=Math.max(...c.frames.flatMap(x=>x.values));
 const points=v=>v.map((x,i)=>(34+616*i/(v.length-1)).toFixed(3)+","+(220-(x-min)/(max-min||1)*195).toFixed(3)).join(" ");
 $("field").setAttribute("points",points(f.values));$("baseline").setAttribute("points",points(first.values));
 const energies=c.frames.map(x=>x.energy),lo=Math.min(...energies),hi=Math.max(...energies);
 const px=i=>25+630*i/(energies.length-1),py=e=>110-(e-lo)/(hi-lo||1)*98;
 $("energy-line").setAttribute("points",energies.map((e,i)=>px(i)+","+py(e)).join(" "));
 $("marker").setAttribute("cx",px(k));$("marker").setAttribute("cy",py(f.energy));
 $("detail").textContent="Energy at step "+k+": "+a.energy.toFixed(12)+" · relative to step 0: "+(100*(a.energy/base.energy-1)).toFixed(4)+"%.";
}
try{const r=await fetch("./native.json");if(!r.ok)throw Error("trajectory unavailable");cases=await r.json();if(cases.length!==3)throw Error("wrong trajectory count");for(const [i,c] of cases.entries()){if(c.frames.length!==31)throw Error("wrong frame count");for(const [k,f] of c.frames.entries()){const a=calc(f.values);if(f.values.length!==c.n||!f.values.every(Number.isFinite)||f.step!==k||!close(a.mass,f.mass)||!close(a.energy,f.energy)||!close(a.mass,c.frames[0].mass))throw Error("native integral mismatch")}const opt=document.createElement("option");opt.value=i;opt.textContent=c.name;$("case").append(opt)}$("status").textContent="93 native frames · independent integral checks matched";render()}catch(e){cases=[];$("status").textContent="Unable to verify: "+e.message;for(const id of ["case","step","play","reset"])$(id).disabled=true}
$("step").addEventListener("input",()=>{stop();render()});$("case").addEventListener("change",()=>{stop();$("step").value=0;render()});$("reset").addEventListener("click",()=>{stop();$("case").value="0";$("step").value=0;render()});
$("play").addEventListener("click",()=>{if(timer!==null){stop();return}if(Number($("step").value)===30)$("step").value=0;$("play").textContent="Pause";timer=setInterval(()=>{const k=Number($("step").value)+1;$("step").value=Math.min(k,30);render();if(k>=30)stop()},150)});
