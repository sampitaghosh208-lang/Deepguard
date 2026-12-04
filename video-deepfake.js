const input=document.getElementById("videoFile");
const drop=document.getElementById("drop");
const button=document.getElementById("analyzeBtn");
function choose(file){
 if(!file)return;
 const ext="."+file.name.split(".").pop().toLowerCase();
 if(![".mp4",".mov",".avi",".mkv",".webm"].includes(ext)){alert("Choose MP4, MOV, AVI, MKV or WEBM.");return;}
 document.getElementById("fileName").textContent=`Selected: ${file.name} (${(file.size/1048576).toFixed(1)} MB)`;
 button.disabled=false;
}
input.addEventListener("change",()=>choose(input.files[0]));
["dragenter","dragover"].forEach(e=>drop.addEventListener(e,x=>{x.preventDefault();drop.classList.add("drag")}));
["dragleave","drop"].forEach(e=>drop.addEventListener(e,x=>{x.preventDefault();drop.classList.remove("drag")}));
drop.addEventListener("drop",e=>{if(e.dataTransfer.files[0]){input.files=e.dataTransfer.files;choose(input.files[0]);}});
button.addEventListener("click",async()=>{
 const file=input.files[0];if(!file)return;
 button.disabled=true;button.textContent="Analyzing...";
 const wrap=document.getElementById("progressWrap");wrap.style.display="block";
 document.getElementById("progressBar").style.width="40%";
 const form=new FormData();form.append("file",file);
 try{
  const response=await fetch("/api/video-deepfake/analyze",{method:"POST",body:form});
  const data=await response.json();if(!response.ok)throw new Error(data.detail||"Analysis failed");
  render(data);document.getElementById("progressBar").style.width="100%";
 }catch(err){alert(err.message);}
 finally{button.disabled=false;button.textContent="Run forensic analysis →";}
});
function esc(s){return String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));}
function render(d){
 document.getElementById("state").textContent="ANALYSIS COMPLETE";
 document.getElementById("riskScore").textContent=d.risk_score;
 document.getElementById("riskLevel").textContent=d.risk_level.toUpperCase()+" REVIEW";
 document.getElementById("duration").textContent=d.video.duration_seconds;
 document.getElementById("sampled").textContent=d.video.sampled_frames;
 document.getElementById("faceCoverage").textContent=d.video.face_detected_percent+"%";
 document.getElementById("indicators").innerHTML=d.indicators.map(x=>`<div class="indicator"><div class="indicator-head"><span>${esc(x.name)}</span><b>${x.score}/100</b></div><div class="bar"><i style="width:${x.score}%"></i></div><small>${esc(x.description)}</small></div>`).join("");
 document.getElementById("timeline").innerHTML=d.timeline.map(x=>`<div class="event"><time>${Number(x.timestamp).toFixed(2)}s</time><div><b>${esc(x.type)}</b><p>${esc(x.detail)}</p></div></div>`).join("");
 document.getElementById("limitations").textContent=d.limitations.join(" ")+" "+d.summary;
 document.querySelector(".output")?.scrollIntoView({behavior:"smooth"});
}
