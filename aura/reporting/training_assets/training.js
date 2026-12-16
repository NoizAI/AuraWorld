const $ = id => document.getElementById(id);
const source = new URL(new URLSearchParams(location.search).get('source') || 'index.html', document.baseURI);
let latest = null, metadata = {}, loading = false, comparisonKey = '';
const sections = new Map(), comparisons = new Map();
const mediaURL = value => value ? new URL(value, source).href : null;
const shortID = value => value.match(/(?:^|-)(c\d+)$/)?.[1]?.toUpperCase() || value;
const difficultyName = value => ({basic:'Basic',medium:'Medium',hard:'Hard'}[value] || 'Unspecified');
const names={camera:'Camera',spatial:'Spatial layout',action_physics:'Action and physics',subjects:'Subject identity and appearance',temporal:'Temporal stability',appearance:'Scene appearance',visual_quality:'Visual quality'};
function el(tag,text,cls){const node=document.createElement(tag);if(text!==undefined)node.textContent=text;if(cls)node.className=cls;return node}
// These controls belong to the shared renderer, including saved report documents.
for(const [id,tag] of [['evaluation-views','nav'],['evaluation-scope','p']]){
  if(!$(id)){const node=el(tag);node.id=id;document.querySelector('header').append(node);}
}
$('evaluation-views').setAttribute('aria-label','Select a test set');
const fmt=v=>v===null||v===undefined?'—':Number(v).toFixed(2);
const countLabel=(count,noun)=>count+' '+noun+(count===1?'':'s');
function chart(id,rows,xKey,yKey,maxY){if(rows.length>600){const all=rows;rows=all.filter((_,i)=>i%Math.ceil(all.length/600)===0);if(rows.at(-1)!==all.at(-1))rows.push(all.at(-1))}const svg=$(id),w=svg.viewBox.baseVal.width,h=230,p=38;svg.replaceChildren();if(!rows.length)return;const xs=rows.map(r=>r[xKey]),ys=rows.map(r=>r[yKey]);const lo=Math.min(0,...ys),hi=maxY||Math.max(...ys)*1.08||1,xmax=Math.max(...xs)||1;
 const make=(tag,attrs,text)=>{const n=document.createElementNS('http://www.w3.org/2000/svg',tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));if(text!==undefined)n.textContent=text;svg.append(n);return n};
 for(let i=0;i<3;i++){const y=p+(h-p*2)*i/2;make('line',{x1:p,x2:w-p,y1:y,y2:y,class:'chart-grid'});make('text',{x:2,y:y+4,class:'chart-label'},(hi-(hi-lo)*i/2).toFixed(2))}
 const points=rows.map(r=>`${p+r[xKey]/xmax*(w-p*2)},${h-p-(r[yKey]-lo)/(hi-lo)*(h-p*2)}`).join(' ');make('polyline',{points,class:'chart-line'});
 rows.forEach(r=>{const n=make('circle',{cx:p+r[xKey]/xmax*(w-p*2),cy:h-p-(r[yKey]-lo)/(hi-lo)*(h-p*2),r:2.7,fill:'#176e67'});const t=document.createElementNS(n.namespaceURI,'title');t.textContent=`${r[xKey]}: ${r[yKey].toFixed(4)}`;n.append(t)});
 make('text',{x:p,y:h-6,class:'chart-label'},'0');make('text',{x:w-p,y:h-6,'text-anchor':'end',class:'chart-label'},String(xmax))}

// Offscreen epoch videos do not all download at once. Explicit playback loads the whole group.
function loadVideo(v) { if (!v.getAttribute('src')) { v.src = v.dataset.src; v.load(); } }
const visibleVideos = new IntersectionObserver(entries => {
  for (const entry of entries) if (entry.isIntersecting) { loadVideo(entry.target); visibleVideos.unobserve(entry.target); }
}, {rootMargin:'250px'});
function video(url) {
  const v = el('video'); v.dataset.src = mediaURL(url); v.controls = true; v.muted = true;
  v.playsInline = true; v.preload = 'metadata'; visibleVideos.observe(v);
  v.addEventListener('loadedmetadata', () => { v.style.aspectRatio = `${v.videoWidth}/${v.videoHeight}`; });
  return v;
}
const bufferedVideos = new WeakMap();
function bufferVideo(v) {
  if (!bufferedVideos.has(v)) bufferedVideos.set(v, (async () => {
    const response=await fetch(v.dataset.src);
    if(!response.ok)throw Error('Video unavailable · HTTP '+response.status);
    const url=URL.createObjectURL(await response.blob());
    if(!v.isConnected){URL.revokeObjectURL(url);throw Error('Case changed');}
    v.dataset.buffered=url;v.src=url;v.load();
  })().catch(error=>{bufferedVideos.delete(v);throw error;}));
  return bufferedVideos.get(v);
}
function release(node) {
  for (const v of node.querySelectorAll('video')) { visibleVideos.unobserve(v); v.pause(); if(v.dataset.buffered)URL.revokeObjectURL(v.dataset.buffered); v.removeAttribute('src'); v.load(); }
}
function syncControls(container, getVideos, title) {
  const bar = el('div', undefined, 'sync-controls');
  const play = el('button', 'Play together'), pause = el('button', 'Pause'), reset = el('button', 'Rewind');
  const seek = el('input'); seek.type='range'; seek.min='0'; seek.max='8'; seek.step='.02'; seek.value='0'; seek.setAttribute('aria-label', title+' playback position');
  const state = el('span','', 'sync-status'); state.setAttribute('aria-live','polite');
  let generation = 0, busy = false;
  const videos = () => getVideos().filter(v => !v.closest('[hidden]'));
  const stop = () => { generation++; videos().forEach(v => v.pause()); play.disabled=false; };
  async function ready(v) {
    await bufferVideo(v); if (v.readyState >= 3) return;
    return new Promise((resolve,reject) => {
      const finish = error => { clearTimeout(timer); v.removeEventListener('canplay',done); v.removeEventListener('error',failed); error ? reject(error) : resolve(); };
      const done = () => finish(), failed = () => finish(Error('Video failed to load'));
      const timer = setTimeout(() => finish(Error('Video still buffering. Try again later.')),20000);
      v.addEventListener('canplay',done,{once:true}); v.addEventListener('error',failed,{once:true});
    });
  }
  play.onclick = async () => {
    const token=++generation, group=videos(); if (!group.length) return;
    play.disabled=true; state.textContent=`Buffering ${countLabel(group.length,'video')}…`;
    try {
      await Promise.all(group.map(ready)); if(token!==generation || group.some(v=>!v.isConnected || v.closest('[hidden]')))return;
      seek.max=String(Math.min(...group.map(v=>v.duration))); const at=Math.min(Number(seek.value),Number(seek.max));
      group.forEach(v=>v.currentTime=at); await Promise.all(group.map(v=>v.play()));
      if(token!==generation){group.forEach(v=>v.pause());return;} state.textContent=`Playing ${countLabel(group.length,'video')}`;
    } catch(error) { group.forEach(v=>v.pause()); state.textContent=error.message; }
    finally { if(token===generation)play.disabled=false; }
  };
  pause.onclick=()=>{stop();state.textContent='Paused';};
  reset.onclick=()=>{stop();seek.value='0';videos().forEach(v=>{if(v.readyState)v.currentTime=0;});state.textContent='Rewound';};
  seek.oninput=()=>{busy=true;videos().forEach(v=>{loadVideo(v);if(v.readyState)v.currentTime=Number(seek.value);});busy=false;};
  // One clock drives the slider and corrects noticeable drift; metadata loading never starts playback.
  const tick=setInterval(()=>{
    if(!bar.isConnected){clearInterval(tick);return;}
    const group=videos(), leader=group.find(v=>!v.paused); if(!leader || busy)return;
    seek.value=String(leader.currentTime);
    group.forEach(v=>{if(v!==leader && !v.paused && Math.abs(v.currentTime-leader.currentTime)>.15)v.currentTime=leader.currentTime;});
  },250);
  bar.append(play,pause,reset,seek,state);container.append(bar);
}
function tile(title, proxy=false) {
  const node=el('article',undefined,'tile'+(proxy?' proxy':''));
  const head=el('div',undefined,'tile-head');head.append(el('h3',title),el('span','','state'));
  node.append(head,el('div',undefined,'media'),el('div','','reasons'),el('div',undefined,'links'));return node;
}
function updateTile(node, task, proxyURL=null) {
  const url=proxyURL || task?.video || null, state=node.querySelector('.state');
  const label=proxyURL?'Input':task?.state || 'Awaiting checkpoint';
  state.className='state '+(task?.status || task?.state || '');state.textContent=label+(task?.score!==null && task?.score!==undefined?` · Score ${fmt(task.score)} points`:'');
  const signature=JSON.stringify([url,proxyURL?null:task?.epoch]);
  if(node.dataset.media!==signature){
    release(node);const media=node.querySelector('.media');media.replaceChildren(url?video(url):el('div',task?'Awaiting inference results':'Awaiting checkpoint for this epoch','placeholder'));node.dataset.media=signature;
    const links=node.querySelector('.links');links.replaceChildren();if(url){const a=el('a',proxyURL?'Open proxy':'Open video');a.href=mediaURL(url);a.target='_blank';a.rel='noopener';links.append(a);}
  }
  const reasons=node.querySelector('.reasons');reasons.replaceChildren();
  if(task?.dimensions && Object.keys(task.dimensions).length){
    const scores=el('div',undefined,'dimension-scores');
    for(const [name,row] of Object.entries(task.dimensions)){const item=el('span',`${names[name]||name} ${fmt(row.score)}`);item.title=row.reason;scores.append(item);}
    reasons.append(scores);
  }
  if(task?.delta_from_initial!==null && task?.delta_from_initial!==undefined)reasons.append(el('p','Change from epoch 0 · '+fmt(task.delta_from_initial)+' points'));
  if(task?.groups)reasons.append(el('p',Object.entries(task.groups).map(([k,v])=>k+': '+v).join(' · ')));
  if(proxyURL && task?.camera_metrics)reasons.append(el('pre',JSON.stringify({target:task.complexity_target,measured:task.camera_metrics},null,2)));
  if(task?.reasons?.length)reasons.append(el('p','Needs improvement · '+task.reasons.map(r=>names[r]||r).join(' · ')));
  if(task?.evidence_limited_dimensions?.length)reasons.append(el('p','Limited evidence · '+task.evidence_limited_dimensions.map(r=>names[r]||r).join(', ')));
  if(task?.technical_reason)reasons.append(el('p',task.technical_reason));
}
function condition(row) {
  const details=el('details',undefined,'condition'), refs=row.condition?.references || [];
  details.append(el('summary',`Inputs · Proxy${refs.length?' + '+countLabel(refs.length,'subject reference'):' (no additional subject references)'}`));
  const images=el('div',undefined,'references');
  refs.forEach(ref=>{const f=el('figure'),img=el('img');img.src=mediaURL(ref.url);img.alt=ref.subject_id+' identity reference';img.loading='lazy';f.append(img,el('figcaption',ref.subject_id));images.append(f);});
  details.append(images,el('pre',row.condition?.prompt || 'Empty prompt'));return details;
}
function allEpochs() {
  const present=[...latest.ready_epochs,...latest.tasks.map(t=>t.epoch)];
  return [...new Set([...present, ...(latest.expected_epochs || [])])].sort((a,b)=>a-b);
}
function caseRows(){return [...new Map(latest.tasks.map(t=>[t.case_id,t])).values()];}
function taskFor(id,epoch){return latest.tasks.find(t=>t.case_id===id && t.epoch===Number(epoch));}
function selectOptions(select,rows,fallback) {
  const previous=select.value, signature=JSON.stringify(rows);
  if(select.dataset.options===signature)return;
  select.replaceChildren();for(const [value,text] of rows){const option=el('option',text);option.value=String(value);select.append(option);}
  select.value=rows.some(([value])=>String(value)===previous)?previous:String(fallback);
  select.dataset.options=signature;
}
function renderComparison() {
  const row=caseRows().find(t=>t.case_id===$('compare-case').value);if(!row)return;
  const epochs=[$('compare-a').value,$('compare-b').value], key=JSON.stringify([row.case_id,...epochs]);
  if(key!==comparisonKey){
    $('compare-controls').querySelectorAll('button')[1]?.click();
    release($('comparison'));$('comparison').replaceChildren();comparisons.clear();
    const proxy=tile('Input proxy',true);updateTile(proxy,{camera_metrics:row.camera_metrics,complexity_target:row.complexity_target,groups:row.groups},row.proxy);$('comparison').append(proxy);
    epochs.forEach((epoch,i)=>{const node=tile('Epoch '+epoch);comparisons.set(i,node);$('comparison').append(node);});
    $('compare-condition').replaceChildren(condition(row));comparisonKey=key;
  }
  epochs.forEach((epoch,i)=>updateTile(comparisons.get(i),taskFor(row.case_id,epoch)));
  $('compare-description').textContent=`${shortID(row.case_id)} · ${difficultyName(row.difficulty)} · ${row.description}`;
}
function renderCases() {
  const epochs=allEpochs(), query=$('search').value.trim().toLowerCase(), selected=$('epoch').value;
  let count=0;
  for(const row of caseRows()){
    let entry=sections.get(row.case_id);
    if(!entry){
      const section=el('section',undefined,'case-section');section.dataset.caseId=row.case_id;
      const head=el('div',undefined,'case-heading');head.append(el('h2',shortID(row.case_id)),el('span',difficultyName(row.difficulty),'tag'));
      head.querySelector('h2').title=row.case_id;section.append(head,el('p',row.description,'case-description'));
      const grid=el('div',undefined,'case-grid'),proxy=tile('Input proxy',true);updateTile(proxy,{camera_metrics:row.camera_metrics,complexity_target:row.complexity_target,groups:row.groups},row.proxy);grid.append(proxy);
      syncControls(section,()=>Array.from(grid.querySelectorAll('video')),shortID(row.case_id));section.append(grid,condition(row));$('cases').append(section);
      entry={section,grid,tiles:new Map()};sections.set(row.case_id,entry);
    }
    const matches=($('difficulty').value==='all'||row.difficulty===$('difficulty').value) && (!query || (row.case_id+' '+row.description).toLowerCase().includes(query));
    let visible=0;
    for(const epoch of epochs){
      let node=entry.tiles.get(epoch);if(!node){node=tile('Epoch '+epoch);node.dataset.epoch=String(epoch);entry.grid.append(node);entry.tiles.set(epoch,node);}
      const task=taskFor(row.case_id,epoch), verdict=$('verdict').value;
      const shown=(selected==='all'||Number(selected)===epoch) && (verdict==='all'||task?.status===verdict||verdict==='pending'&&task?.status!=='SCORED');
      node.hidden=!shown;if(!shown)node.querySelectorAll('video').forEach(v=>v.pause());else{visible++;updateTile(node,task);}
    }
    entry.section.hidden=!matches||!visible;
    if(entry.section.hidden)entry.section.querySelectorAll('video').forEach(v=>v.pause());else count++;
  }
  $('case-count').textContent=`${count} / ${countLabel(sections.size,'case')}`;$('empty').hidden=count!==0;
}
function renderProgress() {
  const cases=latest.case_count || caseRows().length,epochs=allEpochs();$('epoch-progress').replaceChildren();$('epochs').replaceChildren();
  for(const epoch of epochs){
    const tasks=latest.tasks.filter(t=>t.epoch===epoch),r=latest.epochs.find(e=>e.epoch===epoch),made=tasks.filter(t=>t.video).length;
    const complete=r?.score_complete,ready=latest.ready_epochs.includes(epoch)||tasks.length>0;
    const active=tasks.some(t=>t.state==='Inference in progress or unconfirmed');
    const stage=latest.pending_reason?'Awaiting evaluation':complete?'Evaluation complete':!ready?'Awaiting checkpoint':made<cases?(active?'Running inference':'Awaiting inference'):'Scoring';
    const b=el('button',`Epoch ${epoch} · ${made}/${cases}`);b.append(el('small',`${stage}${r?.score!==null&&r?.score!==undefined?' · '+fmt(r.score)+(complete?' points':' points (provisional)'):''}`));
    b.dataset.epoch=String(epoch);b.setAttribute('aria-pressed',String($('epoch').value===String(epoch)));
    b.onclick=()=>{$('epoch').value=String(epoch);$('compare-b').value=String(epoch);renderCases();renderComparison();renderProgress();};$('epoch-progress').append(b);
    const tr=el('tr',undefined,epoch===latest.best?'best':'');
    [epoch,fmt(latest.epoch_losses[epoch]),`${made}/${cases}`,`${r?.scored||0}/${cases}`,fmt(r?.score)+(r?.score!==null&&r?.score!==undefined&&!complete?' (provisional)':''),r?fmt(r.p10):'—',stage].forEach(v=>tr.append(el('td',String(v))));$('epochs').append(tr);
  }
}
function render(data) {
  latest=data;const rows=caseRows(),epochs=allEpochs(),available=epochs.filter(e=>latest.tasks.some(t=>t.epoch===e&&t.video));
  const diagnostic=data.purpose==='training_diagnostic';
  const title=diagnostic?'Training set diagnostics':'Test results by epoch';
  document.title=data.experiment+' · '+title;document.querySelector('h1').textContent=title;$('experiment').textContent=data.experiment;
  $('updated').textContent='Updated '+new Date(data.updated_at).toLocaleString();
  const cases=countLabel(data.case_count || rows.length, diagnostic?'training case':'test case');
  $('scope').textContent=`${cases} × ${countLabel(epochs.length,'epoch')}. ${data.input_contract}`;
  if(data.initial_model){
    const sourceRound=metadata.round_number ? 'Round '+(metadata.round_number-1) : 'Previous round';
    $('scope').textContent+=' · Epoch 0 · '+(data.initial_model.kind==='initial_lora'
      ? sourceRound+', epoch '+(data.initial_model.source_epoch??'unknown')+' (initial LoRA)' : 'Base H3');
  }
  const selectionNote={no_improvement_over_initial_model:'No improvement over the initial model',initial_model_retained_pending_evaluation:'Keeping the initial model until evaluation finishes',initial_model_evaluation_incomplete:'Initial model evaluation incomplete'}[data.selection?.reason];
  if(selectionNote)$('scope').textContent+=' · '+selectionNote;
  if(data.pending_reason)$('scope').textContent+=' · '+data.pending_reason;
  const identity=data.comparison_key || metadata.evaluation_views?.[data.testset]?.comparison_key;
  const scoringRule=data.rubric || (identity?.rubric_sha256 ? 'Frozen · '+identity.rubric_sha256.slice(0,12) : 'unknown');
  $('evaluation-scope').textContent='Test set · '+(data.testset || 'unknown')+' · Scoring rules · '+scoringRule+'. Compare scores and gains only for the same test set and scoring rules.';
  $('demo').hidden=!data.fixture;$('error').textContent=data.warnings.join(' · ');$('score-rule').textContent=data.score_rule;$('score-title').textContent=diagnostic?'Training diagnostic score':'Test set score';$('score-column').textContent='Score / 100';$('secondary-score').textContent='P10';
  selectOptions($('verdict'),[['all','All results'],['SCORED','Scored'],['pending','Pending'],['FAILED','Call failed'],['UNCERTAIN','Unconfirmed']],'all');
  const final=data.loss.at(-1);$('training-state').textContent=final?`Training step ${final.step} · Latest loss ${final.loss.toFixed(5)} · Epochs saved ${data.ready_epochs.length}/${epochs.filter(e=>e>0).length}`:'Awaiting training data';
  chart('loss-chart',data.loss,'step','loss');$('loss-state').textContent=final?`Step ${final.step} · loss ${final.loss.toFixed(5)} · ${countLabel(final.ranks,'rank')}`:'Awaiting training data';
  const savedLoss=Object.entries(data.epoch_losses).filter(([,value])=>value!==null).sort((a,b)=>Number(a[0])-Number(b[0])).at(-1);
  $('epoch-loss-state').textContent=savedLoss?`Last completed epoch ${savedLoss[0]} · Mean loss ${Number(savedLoss[1]).toFixed(5)}`:'';
  chart('score-chart',data.epochs.filter(e=>e.score!==null&&e.score!==undefined),'epoch','score',100);$('score-state').textContent=data.best===null?'Best epoch available after scoring finishes':'Best so far · Epoch '+data.best;
  if(diagnostic){$('training-state').textContent='Inference and scoring use a fixed model. Training is disabled.';$('loss-chart').parentElement.hidden=true;$('score-state').textContent='Low scores guide route A augmentation and have no effect on model selection.';}
  selectOptions($('compare-case'),rows.map(t=>[t.case_id,`${shortID(t.case_id)} · ${difficultyName(t.difficulty)} · ${t.description.slice(0,54)}`]),rows[0]?.case_id);
  for(const [id,value] of [['compare-a',available[0]??epochs[0]],['compare-b',available.at(-1)??epochs.at(-1)]]) selectOptions($(id),epochs.map(e=>[e,'Epoch '+e]),value);
  selectOptions($('epoch'),[['all','All epochs'],...epochs.map(e=>[e,'Epoch '+e])],'all');
  renderProgress();renderComparison();renderCases();
  let details=$('evaluation-details');if(!details){details=el('details');details.id='evaluation-details';$('score-rule').after(details);}
  details.replaceChildren(el('summary','Test set version, initial model and group scores'));
  details.append(el('pre',JSON.stringify({testset:data.testset,sha256:data.testset_sha256,evaluated_at:data.evaluated_at,
    initial_model:data.initial_model,selection:data.selection},(key,value)=>key==='path'?undefined:value,2)));
  for(const row of data.epochs){const table=el('table');const caption=el('caption','Epoch '+row.epoch+' · Dimensions and categories');table.append(caption);
    for(const [name,value] of Object.entries(row.dimensions||{})){const tr=el('tr');tr.append(el('td',names[name]||name),el('td',fmt(typeof value==='number'?value:value.score)));table.append(tr);}
    for(const [group,values] of Object.entries(row.groups||{}))for(const [name,value] of Object.entries(values)){const tr=el('tr');tr.append(el('td',group+' / '+name),el('td',fmt(value.score)),el('td','P10 '+fmt(value.p10)),el('td',value.complete?'Complete':'Incomplete'));table.append(tr);}
    details.append(table);
  }
}
async function refresh() {
  if(loading)return;loading=true;
  try {
    const views=await fetch(new URL('evaluations.json',document.baseURI),{cache:'no-store'});
    if(views.ok){const registry=await views.json();metadata.round_number=registry.round_number;metadata.evaluation_views=registry.views;$('evaluation-views').replaceChildren();
      for(const view of Object.values(registry.views).sort((a,b)=>(a.round_number??Infinity)-(b.round_number??Infinity))){const a=el('a',view.label+(view.pending?' · Awaiting evaluation':''));const u=new URL(location.href);u.searchParams.set('source',view.source);a.href=u.href;a.style.marginRight='1.5em';$('evaluation-views').append(a);}}
    const url=new URL('progress.json',source);url.searchParams.set('t',Date.now());const response=await fetch(url,{cache:'no-store'});if(!response.ok)throw Error('HTTP '+response.status);render(await response.json());
  } catch(error) {$('error').textContent='Progress update failed. Keeping previous results. '+error.message;}
  finally {loading=false;}
}
$('data-link').href=new URL('progress.json',source).href;
for(const id of ['compare-case','compare-a','compare-b'])$(id).onchange=renderComparison;
for(const id of ['epoch','difficulty','verdict'])$(id).onchange=()=>{renderCases();renderProgress();};$('search').oninput=renderCases;
syncControls($('compare-controls'),()=>Array.from($('comparison').querySelectorAll('video')),'Comparison');
refresh();
setInterval(refresh, 15000);
const fontURL=new URLSearchParams(location.search).get('font') || window.TRAINING_REPORT_FONT;
if(fontURL){const font=new FontFace('Training Report',`url(${JSON.stringify(new URL(fontURL,location.href).href)})`);font.load().then(f=>{document.fonts.add(f);document.documentElement.style.setProperty('--report-font','"Training Report", system-ui, sans-serif');}).catch(()=>{});}
