const $ = id => document.getElementById(id);
let local = false, running = false;
const percent = v => typeof v === 'number' && Number.isFinite(v) ? `${(v*100).toFixed(1)}%` : '—';
const count = v => Number.isFinite(v) ? v.toLocaleString() : '—';
function render(report) {
  if (!report || typeof report !== 'object' || !report.test_metrics || typeof report.test_metrics !== 'object' || Array.isArray(report.test_metrics)) throw Error('This file does not contain test_metrics.');
  const m=report.test_metrics, cv=report.cv_metrics || {};
  $('dataset').textContent=report.dataset || 'Imported report';
  const cards=[['Balanced accuracy',m.balanced_accuracy,'Average across both classes'],['Precision',m.precision,'Correct positive predictions'],['Recall',m.recall,'Attacks detected'],['F1 score',m.f1,'Precision and recall balance']];
  $('cards').innerHTML=cards.map(([name,v,desc])=>`<div class="card"><div class="card-title">${name}<span>◈</span></div><div class="value">${percent(v)}</div><small>${desc}</small></div>`).join('');
  const matrix=report.test_confusion_matrix_labels_0_1;
  const values=Array.isArray(matrix) && matrix.length===2 && matrix.every(row=>Array.isArray(row)&&row.length===2) ? matrix.flat() : [];
  $('matrix').innerHTML=['True negative','False positive','False negative','True positive'].map((label,i)=>`<div class="cell"><strong>${count(values[i])}</strong><span>${label}</span></div>`).join('');
  const metrics=[['Accuracy',m.accuracy],['ROC-AUC',m.roc_auc],['PR-AUC',m.pr_auc],['False positive rate',m.fpr],['False negative rate',m.fnr],['CV balanced acc.',cv.balanced_accuracy]];
  $('metrics').innerHTML=metrics.map(([name,v])=>`<div class="metric-row"><span>${name}</span><div class="bar"><i style="width:${typeof v==='number'&&Number.isFinite(v)?Math.max(0,Math.min(100,v*100)):0}%"></i></div><strong>${percent(v)}</strong></div>`).join('');
}

render({test_metrics:{}});
let ready=false, current=null, polling=null;
function updateButtons(){ $('run').disabled=!local||running; $('analyze').disabled=!local||!ready||running; }
async function refresh(){
  try {
    const response=await fetch('/api/status',{cache:'no-store'}); if(!response.ok) throw Error();
    const data=await response.json(); local=true; running=data.running; ready=data.detector_ready;
    $('connection').textContent='LOCAL SERVICE CONNECTED';
    $('notice').textContent=ready?'Detector ready. Upload a compatible traffic CSV to analyze it.':'Detector not ready. Run training to create a model and its matching preprocessor; the older model alone cannot be used for detection.';
    $('run-status').textContent=running?'Training in progress?':data.exit_code===null?'Ready to train.':`Last training run ${data.exit_code===0?'completed':'failed'} (exit code ${data.exit_code}).`;
    $('logs').hidden=!data.log; $('logs').textContent=data.log||'';
    if(data.report)render(data.report);
    updateButtons();
    if(running){clearTimeout(polling);polling=setTimeout(refresh,3000);}
  } catch {local=false;ready=false;updateButtons();$('connection').textContent='SERVICE OFFLINE';$('notice').textContent='Detection requires the local Python service. A Vercel deployment needs a separately hosted backend; it is not connected yet.';}
}
function showResults(result){
  current=result; $('total').textContent=result.total.toLocaleString();$('attacks').textContent=result.attacks.toLocaleString();$('normal').textContent=result.normal.toLocaleString();$('rate').textContent=percent(result.attacks/result.total);$('download').disabled=false;
  $('results-note').textContent=`Showing first ${Math.min(100,result.total).toLocaleString()} of ${result.total.toLocaleString()} flows. Download for all rows. Attack threshold: 50%.`;
  const body=$('result-rows');body.replaceChildren();
  for(const row of result.rows.slice(0,100)){
    const tr=document.createElement('tr');
    const source=[row.src_ip,row.src_port].filter(Boolean).join(':')||'?';
    const destination=[row.dst_ip,row.dst_port].filter(Boolean).join(':')||'?';
    for(const [index,value] of [row.row,source,destination,row.proto||'?',row.prediction,percent(row.attack_probability)].entries()){
      const td=document.createElement('td');td.textContent=value;if(index===4)td.className=row.prediction==='Attack'?'prediction-attack':'prediction-normal';tr.appendChild(td);
    }body.appendChild(tr);
  }
}
$('detect-form').addEventListener('submit',async event=>{
  event.preventDefault();const file=$('traffic-file').files[0];if(!file||!local||!ready||running)return;
  if(file.size>20*1024*1024){$('detect-status').textContent='File exceeds 20 MiB. Split it into smaller CSV files.';return;}
  $('analyze').disabled=true;$('detect-status').textContent='Analyzing traffic?';
  try{const r=await fetch('/api/detect',{method:'POST',headers:{'Content-Type':'text/csv'},body:file});const data=await r.json();if(!r.ok)throw Error(data.error||'Detection failed.');showResults(data);$('detect-status').textContent=`Analysis complete: ${data.total.toLocaleString()} flows processed.`;}
  catch(e){$('detect-status').textContent=e.message;}
  finally{updateButtons();}
});
$('download').addEventListener('click',()=>{
  if(!current)return;const columns=['row',...current.columns,'prediction','attack_probability'];
  const quote=value=>{let s=String(value??'');if(/^[\s]*[=+@\-\t\r]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"';};
  const csv=[columns.map(quote).join(','),...current.rows.map(row=>columns.map(key=>quote(row[key])).join(','))].join('\r\n');
  const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));const a=document.createElement('a');a.href=url;a.download='traffic-predictions.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
});
$('run').addEventListener('click',async()=>{if(!local||running)return;try{const r=await fetch('/api/run',{method:'POST'});const data=await r.json();if(!r.ok)throw Error(data.error||'Unable to start');await refresh();}catch(e){$('run-status').textContent=e.message;}});
refresh();
