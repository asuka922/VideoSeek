'use strict';

const $ = id => document.getElementById(id);
const player = $('player');
const aliases = ['#sft', '#evidence', '#qa-eval', '#ingest', '#collection'];
if (aliases.includes(location.hash)) location.replace('/lab'+location.hash);
const labels = {
  queued: '等待处理', running: '核对画面', needs_input: '请确认来源', cancelled: '已取消',
  failed: '任务失败', answered: '已回答', abstained: '证据不足',
  plan: '分析问题', retrieve: '检索候选', observe: '查看画面', verify: '验证引用',
  chooser: '选择来源', hybrid: '混合路由', original: 'Qwen3-VL', sft: 'LoRA',
  base: '基座', screen: '录屏识别', capability: '能力检查',
  planner: '规划', search: '检索时段', library_search: '候选检索', clarify: '等待选择',
  match_controls: '匹配界面文字', assess_gap: '核对证据缺口',
  nearby: '补看相邻画面', ocr: 'OCR 原文', vlm: '视觉模型',
  confirm: '确认来源', finish: '生成引用', early_stop: '提前停止', abstain: '证据不足',
  retry: '从上一步重试', cancel: '取消', translate: '翻译检索词',
  survey: '按画面变化取样', complement: '补看未覆盖的时段', same: '同源补看',
  switch: '切换来源', ranked: '按排序回看', uniform: '均匀取帧', tail: '回看结尾',
  later: '需要后续画面', earlier: '需要更早画面', another: '需要其他来源',
  enough: '观察已足够', more: '仍有疑问', adaptive: '自适应选段', static: '固定选段',
  adapter_missing: '缺少规划适配器', planner_missing: '缺少规划基座', ocr_unavailable: '未安装录屏识字模型',
  recheck_unsupported: '复核规划器的拒答', unknown: '首次观察'
};
const nameOf = k => labels[k] || k || '—';
const state = {videos: [], id: null, playerID: null, history: [], task: null,
  timer: 0, generation: 0, profile: null, submitting: false, pollErrors: 0};
function make(tag, parent, text, cls) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  parent.append(el);
  return el;
}
function icon(parent, id) {
  const ns='http://www.w3.org/2000/svg';
  const el=document.createElementNS(ns, 'svg'), use=document.createElementNS(ns, 'use');
  use.setAttribute('href','#i-'+id); el.setAttribute('aria-hidden','true');
  el.append(use); parent.append(el);
}
function button(parent, text, fn, cls) {
  const el = make('button', parent, text, cls);
  el.type = 'button'; el.onclick = fn;
  return el;
}
function time(t) {
  const secs=Math.max(0, Math.floor(t));
  return [Math.floor(secs / 60), secs%60].map(n => String(n).padStart(2,'0')).join(':');
}
function atTime(t) { return time(t) + '.' + Math.floor((t % 1)*10); }
function message(text='') {
  $('notice').hidden=!text;
  $('notice').textContent=text;
}
async function api(url, init={}) {
  const r=await fetch(url,init);
  const data=await r.json().catch(()=>null);
  if (!r.ok) throw Error(typeof data?.detail==='string'?data.detail:'请求失败，请核对问题和视频。');
  return data;
}
function send(url, data={}, key=null) {
  const headers={'Content-Type':'application/json'};
  if (key) headers['Idempotency-Key']=key;
  return api(url,{method:'POST',headers,body:JSON.stringify(data)});
}
function picture(parent, key, t) {
  const img=make('img',parent);
  img.alt=''; img.loading='lazy';
  img.src='/api/videos/'+key+'/frame?at='+t;
  img.onerror=()=> { img.hidden=true; };
}
function updateControls() {
  $('limit').textContent='最多 '+$('budget').value+' 帧 · '+(state.id==='library'?'全库':'单视频');
  const textOnly=$('mode').value==='screen' && $('screenReader').value==='ocr';
  $('screenReader').disabled=$('mode').value==='visual';
  const missing = textOnly ? !(state.profile?.profiles.search && state.profile?.ocr) : !state.profile?.profiles.quick;
  $('ask').title=missing?'当前模式缺少必要的本地模型，请点右上角查看状态。':'';
  $('ask').disabled=state.submitting || !state.id || missing;
  $('scope').setAttribute('aria-pressed',String(state.id==='library'));
  $('scope').textContent=state.id==='library'?'选择单个视频':'搜索全库';
  $('scope').disabled=!state.videos.length;
}
function selectTab(history) {
  $('historyTab').setAttribute('aria-pressed',String(history));
  $('libraryTab').setAttribute('aria-pressed',String(!history));
  $('history').hidden=!history;
  $('library').hidden=history;
  if (history) refreshHistory().catch(e=>message(e.message));
}
function renderFiles() {
  const box=$('files');
  box.replaceChildren();
  const term=$('search').value.trim().toLocaleLowerCase();
  const visible=state.videos.filter(v=>v.name.toLocaleLowerCase().includes(term));
  if (!visible.length) make('p',box,term?'没有找到这个文件。':'视频库为空。可导入 256 MiB 以内的 MP4。');
  for (const v of visible) {
    const btn=button(box,undefined,()=>choose(v.id));
    btn.setAttribute('aria-current',String(state.id===v.id));
    btn.title=v.name;
    picture(btn,v.id,Math.min(v.duration*.19,5));
    const info=make('span',btn);
    make('b',info,v.name);
    make('small',info,time(v.duration));
  }
}
const demoChange='活动报名中，参加场次从什么改成了什么？按先后说出两项。';
const demoResult='活动报名最后显示的处理结果是什么？';
function askDemo(source, question) {
  if (state.submitting) return;
  $('mode').value='screen'; $('screenReader').value='ocr'; $('confirm').value='auto';
  $('budget').value='6'; $('policy').value='adaptive'; $('early').checked=true;
  choose(source);
  $('question').value=question;
  $('askForm').requestSubmit();
}
function suggestions() {
  const choices=({
    screen:['配送方式从什么改成了什么？','最后出现了什么处理结果？'],
    visual:['画面中能看到哪些主要场景？','这个人手里拿的是什么？'],
    auto:['请概括视频中能看到的主要场景。','操作前后，画面发生了什么变化？']
  })[$('mode').value];
  const cur=state.videos.find(v=>v.id===state.id);
  if (cur?.name==='demo.mp4' && $('mode').value!=='screen') choices.unshift('画面里的人是怎么处理面饼的？');
  if (state.profile?.showcase) {
    choices.splice(0,choices.length,
      demoChange, demoResult,
      '活动报名提交前最后选定的参加场次是什么？之后页面显示的结果是什么？');
  }
  const box=$('prompts'); box.replaceChildren();
  for (const text of choices) icon(button(box,text,()=>{$('question').value=text;$('question').focus();}),'arrow');
}
function playSource(key,t=0,play=false) {
  const v=state.videos.find(row=>row.id===key);
  if (!v) return;
  $('empty').hidden=true; player.hidden=false;
  if (state.playerID!==key) {
    state.playerID=key;
    player.poster='/api/videos/'+key+'/frame?at='+Math.min(v.duration*.25,9);
    player.src='/api/videos/'+key;
  }
  player.pause();
  player.currentTime=Math.max(0,Math.min(v.duration-.01,t));
  if (play) player.play().catch(()=>message('浏览器未能播放该文件，请核对视频编码。'));
  if (state.id==='library') $('description').textContent='正在预览 '+v.name+' · '+time(v.duration);
}
function reset() {
  clearTimeout(state.timer);
  state.generation++;
  state.task=null; state.pollErrors=0;
  if (state.profile?.showcase) $('sample').hidden=false;
  $('start').hidden=false; $('result').hidden=true;
  $('details').open=false;
  $('evidence').replaceChildren();
  make('p',$('evidence'),'提交问题后，这里会显示实际查看的帧和时间点。','blank');
  $('frameCount').textContent='尚未取帧';
  history.replaceState(null,'',location.pathname);
  message();
}
function choose(key, fresh=true) {
  if (fresh) reset();
  state.id=key;
  const file=state.videos.find(v=>v.id===key);
  if (file) {
    $('title').textContent=file.name;
    $('description').textContent=time(file.duration)+' · 单个视频';
    playSource(file.id);
  } else {
    state.playerID=null;
    player.pause(); player.removeAttribute('src'); player.load(); player.hidden=true;
    const library=key==='library';
    $('title').textContent=library?'整个视频库':'选择视频';
    $('description').textContent=library?state.videos.length+' 个本地来源':'从左侧导入一段 MP4 视频。';
    $('empty').hidden=false; $('open').hidden=library || state.profile?.showcase;
    $('emptyTitle').textContent=library?'跨视频查找画面':'从一段本地视频开始';
    $('emptyText').textContent=library?'候选相近时，先选择要核对的视频。':'导入 MP4，查看回答对应的画面。';
    if (library && state.profile?.showcase) {
      $('emptyTitle').textContent='同一次报名，两种结尾';
      $('emptyText').textContent='先从全库提问，选中完整录屏，再对比两段视频的处理结果。';
    }
  }
  renderFiles(); suggestions(); updateControls();
}
async function refreshHistory() {
  state.history=await api('/api/reviews');
  const box=$('recent'); box.replaceChildren();
  if (!state.history.length) make('p',box,'还没有问答记录。');
  for (const item of state.history) {
    const btn=button(box,undefined,()=>openTask(item.task_id));
    btn.setAttribute('aria-current',String(state.task?.task_id===item.task_id));
    btn.title=item.question;
    const text=make('span',btn);make('b',text,item.question);
    const date=new Date(item.created*1000);
    make('small',text,nameOf(item.status)+' · '+date.toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit'}));
  }
}
function jump(id,t) {
  const v=state.task.evidence.find(e=>e.id===id);
  if (!v || state.task.outdated.includes(v.video_id)) return;
  playSource(v.video_id,t);
  for (const el of $('evidence').children) el.classList.toggle('selected',el.dataset.id===id);
  if (matchMedia('(max-width:810px)').matches) player.scrollIntoView({block:'center'});
}
function renderEvidence(task) {
  const box=$('evidence'); box.replaceChildren();
  $('frameCount').textContent=task.usage.frames+' / '+task.request.budget+' 帧';
  if (!task.evidence.length) make('p',box, task.status==='needs_input'?'确认来源后开始看帧。':'当前没有已完成的画面观察。','blank');
  for (const view of task.evidence) {
    const group=make('div',box,undefined,'clip');
    group.dataset.id=view.id;
    const header=make('div',group,undefined,'head');
      make('b',header,view.id+(view.reader==='ocr'?' · OCR':''));
    make('span',header,view.video_name+'  ·  '+time(view.span[0])+' – '+time(view.span[1]));
    if (task.outdated.includes(view.video_id)) {
      make('p',group,'来源已变更，原引用不可回放。','caption');
      continue;
    }
    const frames=make('div',group,undefined,'shots');
    view.frames.forEach((at,i)=>{
      const btn=button(frames,undefined,()=>jump(view.id,at));
      picture(btn,view.video_id,at);
      make('time',btn,atTime(at));
        const hit=[...(task.facts||[]),...(task.partial_facts||[])].find(f=>f.ref===view.id && f.at===at);
        make('span',btn,hit?(hit.label||'')+hit.text:view.observations[i]);
        if (hit) btn.classList.add('cited');
        btn.title='跳转到 '+atTime(at)+' · '+view.observations[i];
    });
  }
}


function renderTask(task) {
  const active=['queued','running'].includes(task.status);
  const previous=state.task;
  state.task=task;
  $('start').hidden=true; $('result').hidden=false;
  $('cancel').hidden=!(active || task.status==='needs_input');
  $('status').parentElement.dataset.state=task.status;
  $('status').textContent=task.status==='running'?nameOf(task.stage):nameOf(task.status);
  $('asked').textContent=task.question;
  $('answer').textContent=task.answer || task.error?.message ||
    (task.status==='needs_input'?(task.clarification||'这些视频都可能相关。请选择要继续核对的来源。'):'可以切换页面，稍后从历史记录继续查看。');
  const actions=$('actions'),refs=$('citations');
  actions.replaceChildren();refs.replaceChildren();
  const outdated=task.outdated||[];
  if (task.status==='needs_input') {
    for (const src of task.sources) {
      const unavailable=outdated.includes(src.id);
      const card=button(actions,undefined,()=>transition('resume',{video_id:src.id,version:task.version}),'choice');
      if (!unavailable) picture(card,src.id,Math.min(src.duration-.01,(src.span[0]+src.span[1])*.5));
      const label=make('span',card,src.name+' · '+time(src.duration));
      if (unavailable) { label.textContent+=' · 原来源不可用'; card.disabled=true; }
      else icon(card,'arrow');
    }
  } else if (task.status==='failed' && task.error.retryable) {
    button(actions,'从上一步重试',()=>transition('retry'),'outline');
  }
  if (state.profile?.showcase) {
    $('sample').hidden=true;
    if (state.id==='library' && !state.playerID) {
      $('emptyTitle').textContent=task.status==='needs_input'?'请确认要查看的录屏':nameOf(task.status);
      $('emptyText').textContent=task.status==='needs_input'?'选择一段候选视频后继续。首次演示建议选择完整录屏。':'在「历史」中可随时回到此问题。';
    }
    const next=$('demoNext');
    next.replaceChildren();
    if (!active && task.status!=='needs_input') {
      for(const [key,label] of [['完整','核对完整录屏的结果'],['仅进度','核对仅有进度的录屏']]){
        const video=state.videos.find(v=>v.name==='活动报名-'+key+'.mp4');
        if (video && !(task.question===demoResult && task.request.video_id===video.id))
          button(next,label,()=>askDemo(video.id,demoResult));
      }
      button(next,'重新全库提问',()=>askDemo('library',demoChange));
    }
    next.hidden=!next.childElementCount;
  }
  if (task.partial_facts?.length) make('p',refs,'仅能确认以下部分','caption');
  for (const f of [...task.facts,...(task.partial_facts||[])]) {
    const view=[...task.citations,...(task.partial_citations||[])].find(v=>v.id===f.ref);
    if (!view) continue;
    const at=f.at??view.frames[0];
    const btn=button(refs,undefined,()=>jump(f.ref,at));
    icon(btn,'play');
    make('b',btn,f.ref+' · '+atTime(at));
    make('span',btn,(f.label||'')+f.text);
    btn.disabled=outdated.includes(view.video_id);
    btn.title=btn.disabled?'来源或版本已变化':view.video_name;
  }
  const usage=task.usage;
  const observed=usage.ocr_frames ? ' · OCR '+usage.ocr_frames+' 帧' : '';
  $('usage').textContent=usage.visual_calls+' 次视觉模型调用 · '+usage.frames+' 帧'+observed+' · 执行 '+(task.ms/1000).toFixed(1)+' s';
  const trace=$('trace'); trace.replaceChildren();
  const entry=t=>make('li',trace,t);
  entry('请求 '+nameOf(task.planner)+'，实际 '+nameOf(task.effective_planner));
  if (task.fallback.length) entry('备用路径 · '+task.fallback.map(nameOf).join('，'));
  for (const t of task.trace) {
    if (t.tool==='inspect_frames') entry([t.evidence_id,t.reader?nameOf(t.reader):'',nameOf(t.action),nameOf(t.need),t.anchor!=null?atTime(t.anchor):''].filter(Boolean).join(' · '));
    else if (t.searched) entry(nameOf(t.tool)+' · '+t.searched+' 个来源，'+t.candidates+' 个候选 · '+t.ms+' ms');
    else entry([nameOf(t.tool),t.reason||t.query||t.code].filter(Boolean).join(' · '));
  }
  entry('排队 '+(task.wait_ms/1000).toFixed(1)+' s · 文字识别 '+usage.ocr_frames+' 帧（复用 '+(usage.ocr_cache_hits||0)+' 帧） · '+usage.prompt_tokens+' 输入 / '+usage.completion_tokens+' 输出 token');
  if (task.failed_steps?.length) entry('另有 '+task.failed_steps.length+' 次失败步骤，额外视觉调用 '+task.failed_steps.reduce((a,v)=>a+v.usage.visual_calls,0)+' 次');
  if (task.localizer) entry('定位 '+task.localizer+' · 候选排序 '+task.ranker);
  if (outdated.length) message('部分来源已变更。相关历史引用已停止回放，请重新检索。');
  renderEvidence(task);
  if (task.citations.length && previous?.status!=='answered') {
    const view=task.citations[0];
    if (!outdated.includes(view.video_id)) playSource(view.video_id,task.facts[0]?.at??view.frames[0]);
  }
}
function follow(task) {
  clearTimeout(state.timer);
  const gen=state.generation;
  state.pollErrors=0;
  renderTask(task);
  const url=new URL(location.href);
  url.searchParams.set('task',task.task_id);
  history.replaceState(null,'',url);
  refreshHistory().catch(e=>message(e.message));
  if (!['queued','running'].includes(task.status)) return;
  async function tick() {
    try {
      const now=await api('/api/reviews/'+task.task_id);
      if (state.generation!==gen) return;
      if (state.pollErrors) message();
      state.pollErrors=0;
      if (now.version!==state.task?.version) { follow(now); return; }
    } catch {
      if (state.generation!==gen) return;
      message('暂时无法获取任务状态，正在重新连接。');
      state.pollErrors++;
    }
    state.timer=setTimeout(tick,Math.min(5000,600*(1+state.pollErrors)));
  }
  state.timer=setTimeout(tick,500);
}
async function openTask(id) {
  reset();
  const gen=state.generation;
  try {
    const task=await api('/api/reviews/'+id);
    if (gen!==state.generation) return;
    choose(task.request.video_id,false);
    $('question').value=task.question;
    for (const key of ['mode','budget','policy','planner']) $(key).value=task.request[key];
    $('screenReader').value=task.request.screen_reader||'vlm';
    $('confirm').value=task.request.confirmation;
    $('early').checked=task.request.early_stop;
    suggestions(); updateControls(); follow(task);
  } catch (e) { message(e.message); }
}
async function transition(action, body) {
  const id=state.task?.task_id;
  if (!id) return;
  const gen=++state.generation;
  clearTimeout(state.timer);
  message();
  try {
    const task=await send('/api/reviews/'+id+'/'+action,body);
    if (gen===state.generation) follow(task);
  } catch (e) {
    if (gen!==state.generation) return;
    await openTask(id); message(e.message);
  }
}
$('askForm').onsubmit=async ev=>{
  ev.preventDefault();
  const text=$('question').value.trim();
  if (!text || state.submitting || !state.id) return;
  reset();
  const gen=state.generation;
  state.submitting=true;updateControls();
  const req={video_id:state.id,query:text,mode:$('mode').value,budget:Number($('budget').value),
    planner:$('planner').value,policy:$('policy').value,confirmation:$('confirm').value,
    screen_reader:$('screenReader').value,early_stop:$('early').checked};
  try {
    const task=await send('/api/reviews',req,crypto.randomUUID());
    if (gen===state.generation) follow(task);
  } catch (e) { if (gen===state.generation) message(e.message); }
  finally {state.submitting=false;updateControls();}
};
$('question').onkeydown=e=>{
  if (e.key==='Enter' && !e.isComposing && !e.shiftKey && !$('ask').disabled) {
    e.preventDefault(); $('askForm').requestSubmit();
  }
};
$('cancel').onclick=()=>transition('cancel');
$('libraryTab').onclick=()=>selectTab(false);
$('historyTab').onclick=()=>selectTab(true);
$('fresh').onclick=()=>{selectTab(false);choose(state.id);$('question').value='';$('question').focus();};
$('search').oninput=renderFiles;
$('budget').onchange=updateControls;
$('mode').onchange=()=>{suggestions();updateControls();};
$('screenReader').onchange=updateControls;
$('settings').onclick=()=>{
  const open=$('options').hidden;
  $('options').hidden=!open;$('settings').setAttribute('aria-expanded',String(open));
};
$('scope').onclick=()=>choose(state.id==='library'?state.videos[0]?.id:'library');
$('sample').onclick=()=>{
  if(state.profile?.showcase){
    askDemo('library',demoChange);
    return;
  }
  reset(); $('start').hidden=true; $('result').hidden=false;
  $('cancel').hidden=true;
  $('status').textContent='调试样例存档 · 未发起推理';
  $('asked').textContent='活动报名中，参加场次从什么改成了什么？按先后说出两项。';
  $('answer').textContent='修改前为周一下午。修改后为周三上午。';
  $('actions').replaceChildren(); $('citations').replaceChildren();
  $('usage').textContent='示例来自模拟操作录屏。原片未随源码分发，无法跳转。';
  $('trace').replaceChildren();
  for (const s of ['识别为操作录屏，寻找同一字段的两个状态','按画面变化取样，再补看未覆盖的片段','按实际时间核对两项原文']) make('li',$('trace'),s);
  $('frameCount').textContent='示例 · 2 条引用';
  $('evidence').replaceChildren();
  for (const f of ['E1　00:07　参加场次　周一下午','E2　00:13　参加场次　周三上午']) make('div',$('evidence'),f,'clip');
};

$('import').onclick=$('open').onclick=()=>$('file').click();
$('file').onchange=async()=>{
  const file=$('file').files[0];
  if (!file) return;
  $('file').value='';
  const note=$('ingest');
  ++ingestVersion;
  note.hidden=false;
  if (!file.size || file.size>256*1024*1024 || !file.name.toLowerCase().endsWith('.mp4')) {
    note.textContent='请选择 256 MiB 以内的 MP4。';return;
  }
  if (!state.profile?.profiles.search) { note.textContent='请先准备 CLIP 模型，详见本机状态。';return; }
  const data=new FormData();
  data.append('file',file);
  const gen=state.generation;
  $('import').disabled=$('open').disabled=true;
  try {
    note.textContent='正在提交…';
    const task=await api('/api/jobs',{method:'POST',body:data});
    await followIngest(task,gen);
  } catch (e) {note.textContent=e.message;}
  finally {$('import').disabled=$('open').disabled=false;}
};
let ingestVersion=0;
const ingestKey='videoseek.ingest';
function rememberIngest(id) {
  try {
    if (id) sessionStorage.setItem(ingestKey,id);
    else sessionStorage.removeItem(ingestKey);
  } catch { /* Storage can be disabled. The server still owns the job. */ }
}
async function followIngest(task,gen) {
  const note=$('ingest'), version=++ingestVersion;
  rememberIngest(task.id);
  note.hidden=false;
  while (['queued','running'].includes(task.state)) {
    note.textContent=task.name+' · '+(task.state==='queued'?'等待索引…':'正在提取视频特征…');
    await new Promise(done=>setTimeout(done,800));
    if (version!==ingestVersion) return;
    task=await api('/api/jobs/'+task.id);
    if (version!==ingestVersion) return;
  }
  if (task.state!=='done') {
    note.textContent=task.name+' · '+(task.error||'视频入库失败。');
    if (task.state==='failed') button(note,'重试入库',async()=>{
      const gen=state.generation;
      note.textContent='正在重新提交…';
      try { await followIngest(await send('/api/jobs/'+task.id+'/retry'),gen); }
      catch(e) { note.textContent=e.message; }
    },'quiet');
    return;
  }
  note.textContent=task.name+' · 索引已就绪';
  const latest=await api('/api/videos');
  if (version!==ingestVersion) return;
  state.videos=latest;
  rememberIngest(null);
  if (gen===state.generation && !state.task) {
    $('search').value='';
    choose(task.id);
  } else renderFiles();
}
async function reconnectIngest() {
  const version=ingestVersion, gen=state.generation;
  let saved;
  try { saved=sessionStorage.getItem(ingestKey); } catch { /* optional */ }
  const jobs=await api('/api/jobs');
  if (version!==ingestVersion || version) return;
  // Restore this tab's own failure or completion, even if the worker finished
  // between the initial video list and job fetch. Never replace a task link.
  const recent=jobs.find(j=>j.id===saved);
  const job=recent || jobs.find(j=>['queued','running'].includes(j.state));
  const taskLink=new URL(location.href).searchParams.has('task');
  if (job) await followIngest(job, !taskLink && (recent || !state.id) ? gen : null);
  else if (saved) rememberIngest(null);
}
function health(profile) {
  state.profile=profile;
  const ok=profile.profiles.quick;
  $('health').className='quiet '+(ok?'good':'warn');
  const textOnly=!ok && profile.profiles.search && profile.ocr;
  $('health').querySelector('span').textContent=ok?'本机就绪':textOnly?'录屏可用':'查看缺项';
  const inventory=$('inventory');
  inventory.replaceChildren();
  const status=(key,text,ready)=>{
    const row=make('div',inventory,undefined,'head');
    make('b',row,key);make('span',row,text,ready?'ready':'missing');
  };
  status('CLIP 图文检索',profile.profiles.search?'已安装':'缺少模型',profile.profiles.search);
  const vision=profile.groups.runner.ready && profile.groups.vlm.ready;
  status('Qwen3-VL 视觉推理',vision?'已安装':'缺少模型或运行器',vision);
  status('定位模型',profile.localizer,profile.groups.locator.ready);
  status('时段排序',profile.moment_ranker==='selector'?'学习排序':'不同来源优先',profile.groups.moments.ready);
  status('工具规划',profile.planner_ready?'LoRA + 控制器':'使用视觉模型规划',profile.planner_ready);
  status('录屏文字识别',profile.ocr?'已安装':'使用原图观察',profile.ocr);
  status('选择题帧引用',profile.groups.point.ready?'学习模型':'CLIP 回退',profile.groups.point.ready);
  make('p',inventory,'这里只检查本机文件。完整性校验请运行 python -m tools.runtime verify quick。');
  if (!ok) make('p',inventory,'按 README 在本机准备 tools.fetch、tools.fetch_runner 与 tools.fetch_vlm 所需文件。未配置模型时可查看存档示例。');
  if (profile.showcase) {
    $('import').hidden=true;
    document.querySelector('nav a[href="/lab"]').hidden=true;
    $('empty').classList.add('showcase');
    document.querySelector('#library .subtle').hidden=true;
    $('mode').value='screen'; $('screenReader').value='ocr';
    $('ingest').hidden=false; $('ingest').textContent='独立演示库 · 两段模拟录屏';
    $('sourceNote').textContent='演示库与个人视频库隔离。用 start.cmd 打开常规工作台并导入自己的视频。';
    $('sample').className='';
    $('sample').replaceChildren(); icon($('sample'),'play');
    $('sample').append('试一次全库提问'); make('span',$('sample'),'真实运行');
    $('empty').append($('sample'));
    $('question').placeholder='先核对参加场次，再问页面的处理结果。';
  } else if (textOnly) {
    $('mode').value='screen'; $('screenReader').value='ocr'; suggestions();
    message('当前可核对录屏里的表单原文和结果。自然视频问答还需准备本地视觉模型。');
  } else if (!ok) message('本地问答组件尚未齐备，可点击右上角查看缺项或浏览存档。');
  updateControls();
}
$('health').onclick=()=>$('runtime').showModal();
$('close').onclick=()=>$('runtime').close();
async function init() {
  try {
    const [videos,profile]=await Promise.all([api('/api/videos'),api('/api/runtime')]);
    state.videos=videos;
    health(profile); choose(profile.showcase?'library':videos[0]?.id||null,false);
    if (!profile.showcase) reconnectIngest().catch(e=>message(e.message));
    const task=new URL(location.href).searchParams.get('task');
    if (task && /^[a-f0-9]{32}$/.test(task)) {selectTab(true);await openTask(task);}
    else await refreshHistory();
  } catch (e) { message('本机服务不可用。'+e.message); }
}
init();
