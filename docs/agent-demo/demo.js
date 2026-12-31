// Presentation layer for the offline prototype. No external fonts, libraries or services.
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const paths = {
 plus:'M12 5v14M5 12h14',x:'M6 6l12 12M18 6 6 18',menu:'M4 6h16M4 12h16M4 18h16',
 up:'M12 20V4m-7 7 7-7 7 7',chevron:'m9 6 6 6-6 6',down:'m6 9 6 6 6-6',
 history:'M3 10a9 9 0 1 1 2 8M3 4v6h6M12 7v5l4 2',
 reset:'M3 10a9 9 0 1 1 2 8M3 4v6h6',help:'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M9 9a3 3 0 1 1 4 2.8q-1 .4-1 2M12 17v.1',
 pin:'M20 10c0 5-8 12-8 12S4 15 4 10a8 8 0 1 1 16 0M15 10a3 3 0 1 1-6 0 3 3 0 0 1 6 0',
 pulse:'M2 12h5l3-8 4 16 3-8h5',shield:'M12 2 3.5 5v6q0 7 8.5 11 8.5-4 8.5-11V5ZM8 12l2.5 2.5L16 9',
 edit:'M13 5H6a2 2 0 0 0-2 2v11a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2v-7M10 14l.6-3L19 2.6a1.4 1.4 0 0 1 2 2L12.5 13Z',
 chart:'M3 4h18v16H3zM14 4v16m-7-9v5m3-8v8',flask:'M9 3h6m-5 0v6l-6 10a1.6 1.6 0 0 0 1.5 2h13a1.6 1.6 0 0 0 1.5-2L14 9V3M7 14h10',
 spark:'M10 3c1.4 7 2.9 8.6 9 10-6 1.3-7.6 3-9 9-1.3-6-3-7.8-9-9 6-1.3 7.6-3 9-10ZM19 2v6m-3-3h6',
 chat:'M5 4h14a2 2 0 0 1 2 2v11a2 2 0 0 1-2 2H9l-6 3V6a2 2 0 0 1 2-2Z',
 plan:'M9 5V3h6v4H9V5H6a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2h-3M8 12h8M8 16h6',
 check:'m5 12 4.5 4.5L19 7',play:'M7 4.5 19 12 7 19.5Z',pause:'M8 5v14M16 5v14',stop:'M6 6h12v12H6z',
 swords:'m3 3 4 1 11 12-2 2L4 7ZM14 20l6-6m-3 3 4 4M15 9l5-6 1 1-1 4-3 3M9 15l-6 6m1-7 6 6',
 clock:'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 7v5l3 2',
 boxes:'m12 2 9 5-9 5-9-5Zm0 10v10M3 7v10l9 5 9-5V7M7.5 4.5l9 5',
 sun:'M17 12a5 5 0 1 1-10 0 5 5 0 0 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.4 1.4m11.2 11.2L19 19M5 19l1.4-1.4M17.6 6.4 19 5',
 drop:'M12 2C9 6 4.5 11 4.5 15a7.5 7.5 0 0 0 15 0C19.5 11 15 6 12 2ZM8 15q0 2 2 3',
 speed:'M4 17a9 9 0 1 1 16 0M9 17h6m-3-2 5-6'
};
const icon = name => '<svg viewBox="0 0 24 24" fill="'+(['play','stop'].includes(name)?'currentColor':'none')+'" stroke="currentColor" stroke-width="'+(name==='pause'?3:1.8)+'" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+paths[name]+'"/></svg>';
const brand = '<svg viewBox="0 0 40 44" aria-hidden="true"><path fill="#78adff" d="M1 7 20 1l19 6v15c0 10-11 17-19 21C12 39 1 32 1 22Z"/><path fill="#3169ee" d="M4 9 20 4l16 5v13q0 8-16 18Q4 30 4 22Z"/><path fill="#204ccc" d="M20 4v36q16-10 16-18V9Z"/><path fill="white" d="M9 13h4v4h4v-4h6v4h4v-4h4v7l-2 2v7h-6v-4a3 3 0 0 0-6 0v4h-6v-7l-2-2Z"/><path fill="#ffd363" d="m20 6 4 4-4 4-4-4Z"/></svg>';
const coins = '<g stroke="#c2750b" stroke-width="1.1"><path fill="#ed9b15" d="M3 17v12c0 5 23 5 23 0V17Z"/><path fill="#ffda49" d="M3 21c2 5 21 5 23 0v4c-1 5-22 5-23 0Z"/><ellipse fill="#fff175" cx="14.5" cy="17" rx="11.5" ry="4.5"/><circle fill="#f8ac16" cx="23" cy="14" r="11.5"/><circle fill="#ffe457" cx="21.8" cy="13" r="11"/><circle fill="#ffc531" stroke="#eba40d" cx="21.8" cy="13" r="8"/></g><path fill="#fff8ac" d="m21.5 6 2 5 5 2-5 2-2 5-2-5-5-2 5-2Z"/>';
const bottle = '<path fill="#f7cfff" stroke="#ad4eb6" stroke-width="1.4" d="M13 6h10v6c9 5 13 18 2 21H11C0 30 4 17 13 12Z"/><rect x="13" y="2" width="10" height="6" rx="1.5" fill="#cd8942" stroke="#985420"/><rect x="11" y="7" width="14" height="4" rx="2" fill="#fff1ff" stroke="#b276bd"/><path fill="#c52cce" d="M9 20c5-4 11 2 18-1 6 10-1 13-5 13h-8c-6 0-10-5-5-12Z"/><path fill="#f76be8" d="M10 19q5-3 10 0t7 0q0 9-10 10t-7-10Z"/><ellipse cx="13" cy="21" rx="2.6" ry="4" fill="white" opacity=".8" transform="rotate(30 13 21)"/>';
const oil = '<path d="M18 2C16 10 5 15 5 23a13 12 0 0 0 26 0C31 15 21 10 18 2Z" fill="#2c2450" stroke="#241c41" stroke-width="1.2"/><path d="M18 5C13 14 7 15 7 23c0 5 4 8 8 8 8 0 12-9 7-17Z" fill="#55437d"/><path d="M17 9C7 18 7 23 11 26q0-6 6-8Z" fill="#988cc3"/><path d="m11 20 3-4" stroke="#ded6f2" stroke-width="2.5" stroke-linecap="round"/>';
const resourceArt=[coins,bottle,oil].map(g=>'<svg viewBox="0 0 36 36" aria-hidden="true">'+g+'</svg>');
const presetIcons=['boxes','swords','sun','drop'];
const avatar='<span class="avatar">'+icon('spark')+'</span>';
$('logo').innerHTML=brand;
document.querySelectorAll('[data-i]').forEach(el=>el.innerHTML=icon(el.dataset.i));
const S=SIM;
let tasks=[],t,serial=0,speed=1,toastTimer;
const money=S.money;
const dialog=$('modal'), flow=$('flow'), input=$('input');
const button=(action,label,cls='ghost',i='')=>`<button type="button" class="${cls}" data-do="${action}">${i?icon(i):''}${esc(label)}</button>`;
const presets=(full=false)=>S.labels.map((l,i)=>`<button data-do="preset-${i}">${icon(presetIcons[i])}<span>${l}${full?`<small>${esc(S.presetTexts[i])}</small>`:''}</span></button>`).join('');
$('presets').innerHTML=presets();
const title=task=>task.phase==='empty'?'新建任务':S.title(task.pending||task.plan);
function toast(msg) {
  $('toast').textContent=msg;
  clearTimeout(toastTimer);
  toastTimer=setTimeout(()=>$('toast').textContent='',3200);
}
function setHTML(id,content) {
  const el=$(id);
  if(el._rendered!==content){el.innerHTML=content;el._rendered=content;}
}
function agent(body) {
  return `<article class="agent">${avatar}<div class="reply"><div class="who">AutoCOC Agent</div>${body}</div></article>`;
}
function combinedView(p) {
  if(p.mode!=='both')return '';
  const stock=S.full(t,p),count=t.fights>=p.rounds;
  return `<div class="combined"><span class="${stock?'ok':''}">${S.stockGoal(p)} · ${stock?'已达标':'未达标'}</span><span class="${count?'ok':''}">已打 ${t.fights} 场 · 至少 ${p.rounds} 场${count?' ✓':''}</span></div>`;
}
function planView() {
  const p=t.pending||t.plan,steps=S.steps(p);
  const index=steps.findIndex(step=>step[0]===t.stage);
  const plan=steps.map(([id,name,desc],i)=>{
    const done=t.phase==='done'||(t.phase!=='ready'&&i<index);
    const active=S.active(t)&&i===index;
    const mark=done?icon('check'):i+1;
    if(active&&id==='battle')desc=t.deploy?`第 ${t.fights+1} 场 · ${t.deploy}出战中`:`已完成 ${t.fights} 场 · ${desc}`;
    return `<li class="step ${done?'finished':active?'active':''}"><span class="index">${mark}</span><div><strong>${esc(name)}</strong><div class="detail">${esc(desc)}</div></div></li>`;
  }).join('');
  const footer=(t.phase==='ready'&&t.messages.at(-1)?.role!=='plan')||S.active(t)?'':t.phase==='ready'?`<div class="start-area">${button('start','开始任务','primary','play')}</div>`:`<div class="progress-note ${t.phase}">${icon(t.phase==='done'?'check':'pulse')}${esc(t.info)}</div>`;
  return `<section class="plan" aria-label="任务计划"><div class="plan-head"><h2>${icon('plan')}任务计划</h2>${S.ended(t)?'':button('edit','编辑计划','text','edit')}</div><ol class="steps">${plan}</ol>${combinedView(p)}${footer}</section>`;
}
function resultView() {
  const lines=[`已完成 ${t.fights} 场战斗 · 用时 ${S.time(t.seconds)} · 估费 ${money(t.cost)}`,S.lines(t)];
  if(t.ores)lines.push('闪亮矿石 18,200 · 辉光矿石 740 · 星辉矿石 126');
  lines.push(`周期维护 ${t.maintenance} 次 · 异常恢复 ${t.recoveries} 次`);
  if(t.phase==='stopped'&&t.deploy)lines.push('停止时本场尚未结束，未计入战斗场数。');
  const done=t.phase==='done';
  return agent(`<p>${done?'已完成「'+esc(title(t))+'」。这是本次模拟结果。':'任务已停止，不会自动继续。这是停止时的记录。'}</p><div class="result">${esc(lines.join('\n'))}</div>`);
}
function drawThread(scroll) {
  const y=flow.scrollTop, wasNearBottom=flow.scrollHeight-y-flow.clientHeight<52;
  let html=t.messages.map(m=>{
    if(m.role==='user')return `<p class="bubble">${esc(m.text)}</p>`;
    return agent(`<p>${esc(m.text)}</p>`+(m.role==='plan'?planView():''));
  }).join('');
  if(t.phase==='empty'&&!t.messages.length)html=`<div class="welcome">${avatar}<h2>今天想让村庄做什么？</h2><p>直接告诉我目标，或从常用方案开始。</p><div class="choices">${presets(true)}</div></div>`;
  if(S.ended(t))html+=resultView();
  setHTML('thread',html);
  flow.scrollTop=scroll==='top'?0:scroll||wasNearBottom?flow.scrollHeight:y;
}
function drawSide() {
  const stock=t.stock.map((v,i)=>{
    const colors=['#f3b325','#d956cf','#685493'];
    const n=S.pct(t,i);
    const format=x=>x.toLocaleString('en-US');
    return `<div class="resource">${resourceArt[i]}<div><div class="metric"><strong>${S.keys[i]}</strong><b>${n}%</b></div><div class="track"><span style="width:${n}%;--tone:${colors[i]}"></span></div><small>${format(v)} / ${format(S.caps[i])}</small></div></div>`;
  }).join('');
  setHTML('resources',stock);
  $('location').textContent=t.fault?.key==='lost'?'重新连接':t.deploy&&!S.ended(t)?'战斗中':t.phase==='stopped'&&t.deploy?'已停止':'主村';
  setHTML('numbers',`<div><span>${icon('swords')}战斗场次</span><b>${t.fights}</b> 场</div><div><span>${icon('clock')}模拟用时</span><b>${S.time(t.seconds)}</b></div>`);
  const cap=t.plan.budget;
  const bar=cap===null?'':`<div class="track"><span style="width:${t.shortfall?100:Math.min(100,t.cost*100/cap)}%;${t.phase==='budget'?'--tone:#dd811c':''}"></span></div>`;
  setHTML('cost',`<b>${money(t.cost)}</b><small> / ${money(cap)} · 估费</small>${bar}`+(t.shortfall?'<div class="detail">模拟额度不足，保存预算后恢复</div>':''));
  setHTML('speed',`${icon('speed')}${speed}× 速度`);
  $('inject-label').textContent=t.queued?'已安排 · '+S.faults[t.queued][0]:t.fault?'正在处理 · '+S.faults[t.fault.key][0]:'模拟异常';
  document.querySelector('[data-do="budget"]').disabled=S.ended(t);
  document.querySelector('[data-do="inject"]').disabled=!!t.fault||t.phase==='budget'||S.ended(t)||t.phase==='empty';
}
function drawControls() {
  let html='',chips=[];
  if(S.active(t)) {
    const status=t.phase==='budget'||t.phase==='recover'?t.info:t.pending?'新目标将在本场回村后生效':t.pausedAfter?'本场回村后暂停':t.info;
    const budget=t.phase==='budget',paused=t.phase==='paused';
    html=`<div class="summary" role="status"><button class="brief" data-do="jump" title="查看当前计划">${icon('plan')} 计划</button>　${esc(status)}</div>`;
    html+=budget?button('budget','调整预算','primary'):paused?button('resume','继续任务','primary','play'):button('pause',t.pausedAfter?'取消暂停':'暂停','ghost',t.pausedAfter?'play':'pause');
    html+=button('stop','停止','ghost stop','stop');
    chips=['还差多少？','再打 5 场','改成打 5 场','只补满黑油'];
  }else if(S.ended(t)) {
    html=`<div class="summary">已保留本次模拟记录</div>${button('repeat','再跑一次','ghost','reset')}${button('new','新建任务','primary','plus')}`;
  }else if(t.phase==='ready') {
    chips=['只补满黑油','改成打 5 场',t.plan.budget===null?'预算 10 元':'预算不限'];
    if(t.messages.at(-1)?.role!=='plan') {
      html=`<div class="summary">${esc(title(t))}</div>${button('jump','查看计划')}${button('start','开始任务','primary','play')}`;
    }
  }
  setHTML('controls',html);
  setHTML('chips',chips.map(x=>button('chip',x,'')).join(''));
  input.placeholder=S.active(t)?'继续提要求，例如“只补满黑油”或“暂停”':S.ended(t)?'输入下一项任务…':t.phase==='empty'?'例如，打五场，然后查一下矿石…':'告诉我你想做什么，或调整当前任务…';
}
function render(scroll=false) {
  $('title').textContent=title(t);
  $('phase').textContent=t.pausedAfter?'暂停中':S.phases[t.phase];
  $('phase').className=t.phase;
  setHTML('history',tasks.map(a=>`<button data-do="history-${a.id}" class="${a===t?'current':''}" title="${esc(title(a))} · ${S.phases[a.phase]}">${icon('chat')}<span>${esc(title(a))}</span><small>${a===t?'当前':S.phases[a.phase]}</small></button>`).join(''));
  drawThread(scroll);drawSide();drawControls();
}
function selectTask(task) {
  if(tasks.some(a=>a!==task&&S.active(a)))throw Error('已有运行中的任务');
  if(t)t.draft=input.value;
  t=task;
  input.value=t.draft;
  $('input').dispatchEvent(new Event('input'));
  render(t.phase==='ready'?'top':true);
}
function createTask() {
  const a=S.fresh(++serial);
  tasks.unshift(a);selectTask(a);
}
function explain(p) {
  if(p.mode==='both')return `同一场战斗同时算补库和场次。${S.stockGoal(p)}且总计至少打完 ${p.rounds} 场后结束。`;
  if(p.mode==='daily')return '我会按顺序完成主村操作，完成后汇报结果。';
  const end=p.mode==='rounds'?`完成 ${p.rounds} 场后停止`:(p.any?'任一目标满仓就停止':'选中的资源全部满仓就停止');
  return `已为你排好计划。每场回村后检查进度，${end}。`;
}
function savePlan(p,why='') {
  const first=t.phase==='empty', previous=t.pending||t.plan;
  if(!S.apply(t,p)) {S.say(t,'预算要大于零，且不能低于已经产生的估费。');return;}
  if(first)S.say(t,explain(p),'plan');
  else {
    const merged=p.mode==='both'&&(previous.mode!=='both'||p.rounds!==previous.rounds);
    const ack=merged
      ?`已合并到当前任务，${t.deploy?'本场回村后生效。':''}每场同时算补库和场次。\n${S.stockGoal(p)}且累计至少打完 ${p.rounds} 场才结束。已完成 ${t.fights} 场${t.deploy?'，正在打的这一场不算新追加的场数':''}。预算${money(p.budget)}。`
      :`${why||'计划已更新'} · ${S.title(p)}。${t.pending?'当前战斗先打完，回村后使用新目标。':t.phase==='ready'?'确认后点「开始任务」。':'已按新计划安排后续步骤。'}本次预算${money(p.budget)}。`;
    if(t.phase==='ready') {
      for(const msg of t.messages)if(msg.role==='plan')msg.role='agent';
      S.say(t,ack,'plan');
    } else S.say(t,ack);
  }
}
function send(raw) {
  const text=raw.trim();
  if(!text)return;
  const r=S.interpret(text,t);
  if(r.command){dispatch(r.command);return;}
  if(S.ended(t)&&!r.query)createTask();
  S.say(t,text,'user');
  if(r.error)S.say(t,r.error);
  else if(r.query) {
    const p=t.pending||t.plan;
    const countLeft=S.hasCount(p)?`场次目标${p.rounds>t.fights?'还差 '+(p.rounds-t.fights)+' 场':'已达成'}。`:'';
    const stockLeft=S.hasStock(p)?(S.full(t,p)?'库存目标已达成。':p.targets.map(i=>S.keys[i]+'还差 '+(S.caps[i]-t.stock[i]).toLocaleString('en-US')).join('，')+'。'):'';
    const remain=countLeft+stockLeft;
    S.say(t,`${S.lines(t)}。\n${t.phase==='empty'?'':remain}已完成 ${t.fights} 场，模拟估费 ${money(t.cost)}。`);
  } else if('limit' in r) {
    S.say(t,S.setBudget(t,r.limit)?'任务预算已设为'+money(r.limit)+'。你想做什么？':'请输入有效的预算金额。');
  } else savePlan(r.plan);
  render(true);
}
function reset() {
  tasks=[];serial=0;speed=1;createTask();
  send(S.presetTexts[0]);render('top');
}
let confirmAction=null;
function closePanel(){
  document.body.classList.remove('nav-open','side-open');
}
function modal(name,body,action='',label='',danger=false) {
  closePanel();
  delete dialog.dataset.record;
  confirmAction=action;
  dialog.innerHTML=`<div class="dialog-head"><h2 id="modal-title">${esc(name)}</h2>${button('dismiss','','icon','x')}</div>${body}<div id="error" class="error" role="alert"></div>`+
    (action?`<div class="dialog-foot">${button('dismiss','取消')}${button('confirm',label,danger?'danger':'primary')}</div>`:'');
  dialog.querySelector('[data-do="dismiss"]').setAttribute('aria-label','关闭');
  if(!dialog.open)dialog.showModal();
}
function ask(name,description,label,act) {
  modal(name,`<p>${esc(description)}</p>`,()=>{dialog.close();act();},label,true);
}
const checkbox=(id,label,v)=>`<label><input type="checkbox" id="${id}" ${v?'checked':''}>${label}</label>`;
const checked=id=>$(id).checked;
function budgetForm(p) {
  return `<div class="edit-box">
    <div class="row"><label for="amount">本次预算（元）</label><input type="number" id="amount" min="0.01" step="0.01" value="${p.budget===null?10:(p.budget/100).toFixed(2)}"></div>
    <div class="row">${checkbox('unlimited','本次不限预算',p.budget===null)}</div>
  </div>`;
}
function readBudget() {
  if(checked('unlimited'))return null;
  const n=$('amount').valueAsNumber;
  if(!$('amount').checkValidity()||!Number.isSafeInteger(Math.round(n*100))||Math.round(n*100)<Math.max(1,t.cost))throw Error('请输入大于零且不低于当前估费的金额，精确到分。');
  return Math.round(n*100);
}
function syncBudget(){
  $('amount').disabled=checked('unlimited');
}
function editBudget() {
  modal('设置本次预算',`<p>本次已估费 <b>${money(t.cost)}</b>。暂停和重连会保留已用额度。${t.shortfall?'正在演练额度不足，保存可用预算即可恢复。':''}</p>${budgetForm(t.plan)}<p class="detail">演示用固定金额模拟费用。常规战斗每场 ¥0.03，公告判断每次 ¥0.01，活动赠兵不计费。没有真实扣款。</p>`,()=>{
    const value=readBudget();
    if(t.phase==='budget'&&value!==null&&value-t.cost<(t.fault||t.shortfall?1:3))throw Error('剩余金额不足以继续，请增加预算或选择不限。');
    S.setBudget(t,value);
    S.log(t,'本次预算已设为'+money(value)+'。');
    dialog.close();render();toast(t.info);
  },'保存预算');
  syncBudget();
}
function editPlan(){
  const p=t.pending||t.plan;
  const modes=[['stock','补满指定资源'],['both','库存和场次都达标'],['rounds','按战斗场数'],['daily','仅主村操作']];
  modal('编辑任务计划',`<div class="row"><label for="mode">结束条件</label><select id="mode">${modes.map(([k,v])=>`<option value="${k}" ${k===p.mode?'selected':''}>${v}</option>`).join('')}</select></div>
    <div id="targets"><fieldset><legend>目标资源</legend>${S.keys.map((k,i)=>checkbox('res'+i,k,p.targets.includes(i))).join('')}</fieldset>
    <div class="row">${checkbox('any','任一选中资源满仓即算库存达标',p.any)}</div></div>
    <div class="row" id="roundField"><label id="count-label" for="count">总战斗场数</label><input type="number" id="count" value="${p.rounds}" min="1" max="999"></div>
    <div class="edit-box">
      <div class="row" id="giftRow">${checkbox('gift','活动赠兵优先，用完切换常规军队',p.gift)}</div>
      <div class="row">${checkbox('collect','收集主村资源',p.collect)}${checkbox('ask','免费求援',p.ask)}</div>
      <div class="row">${checkbox('army','检查军队',p.army)}${checkbox('ore','最后查看矿石',p.ore)}</div>
      <div class="row" id="intervalRow"><label for="interval">维护间隔（分钟）</label><input type="number" id="interval" min="0" max="1440" value="${p.interval}"></div>
      <div id="intervalHint" class="detail">回村时重复已选的收集、求援和检查军队。设为 0 关闭。</div>
    </div>${budgetForm(p)}<p class="detail">${t.deploy?'本场打完后，新的目标才会生效。':'演示设置只影响本次模拟任务。'}</p>`,()=>{
      const q={...p,mode:$('mode').value,budget:readBudget()};
      if(S.hasCount(q)){
        q.rounds=$('count').valueAsNumber;
        if(!Number.isInteger(q.rounds)||q.rounds<1||q.rounds>999)throw Error('场数需要是 1 到 999 之间的整数。');
      }
      if(S.hasStock(q)){
        q.targets=[0,1,2].filter(i=>checked('res'+i));q.any=checked('any');
        if(!q.targets.length)throw Error('请至少选择一种目标资源。');
      }
      for(const k of ['collect','ask','army','ore','gift'])q[k]=checked(k);
      const chores=q.collect||q.ask||q.army;
      if(q.mode==='daily'&&!chores&&!q.ore)throw Error('请选择至少一项主村操作。');
      q.interval=q.mode!=='daily'&&chores?$('interval').valueAsNumber:0;
      if(!Number.isInteger(q.interval)||q.interval<0||q.interval>1440)throw Error('请输入 0 至 1440 之间的整数分钟。');
      dialog.close();savePlan(q,'已保存');render(true);
    },'保存计划');
  syncEdit();
}
function syncEdit() {
  syncBudget();
  const m=$('mode').value;
  $('targets').hidden=!S.hasStock({mode:m});$('roundField').hidden=!S.hasCount({mode:m});
  $('count-label').textContent=m==='both'?'至少打满（累计场数）':'总战斗场数';
  $('giftRow').hidden=m==='daily';
  const hide=m==='daily'||!['collect','ask','army'].some(checked);
  $('intervalRow').hidden=hide;$('intervalHint').hidden=hide;
}
function showLog() {
  const list=[...t.logs].reverse().map(l=>`<li><time>${l.at}</time><span>${esc(l.text)}</span></li>`).join('');
  modal('运行记录',`<p>按模拟时间倒序显示，查看时演示计时暂停。</p><ol class="log">${list||'<li>暂无记录，试着先生成一份计划。</li>'}</ol>`);
}
function showHelp(){
  modal('先试试这四步',`<p><b>1　看计划</b><br>从常用方案开始，或在新任务里输入“打五场，再查矿石”。编辑计划后点「开始任务」。</p>
  <p><b>2　追加或改目标</b><br>补库时说“再打五场”，会保留补库目标，从下一场起再打至少五场。说“改成打五场”会取消补库，改按累计五场结束。交战中先打完当前这一场。</p>
  <p><b>3　试恢复</b><br>到右侧「模拟异常」选择场景。断线会自行恢复，额度不足时可在预算设置里补充。窄屏点右上角面板图标。</p>
  <p><b>4　看结果</b><br>随时查看「运行记录」。演示默认加速时间，可切换速度。查看历史任务只读，当前任务照常运行。其他弹窗打开时模拟暂时冻结。</p>
  <p class="detail">本页只理解示例附近的中文短句，所有游戏与模型行为均为本地模拟。每个新任务使用独立的初始库存。刷新页面会清空本次会话。</p>`);
}
function injectMenu() {
  const list=Object.entries(S.faults).map(([id,[n,d]])=>`<button data-do="fault-${id}"><span><b>${n}${id===t.queued?' · 待演练':''}</b><small>${d}</small></span>${icon('chevron')}</button>`).join('');
  modal('模拟异常',`<p>${['ready','paused'].includes(t.phase)?'选择一个场景，任务开始或继续时触发。再点一次可取消。':'选择后立即演练。模拟过程可在运行记录中查看。'}</p><div class="options">${list}</div>`);
}
function viewRecord(a) {
  const rows=a.logs.slice().reverse().map(l=>`<li><time>${l.at}</time><span>${esc(l.text)}</span></li>`).join('');
  modal('任务记录 · 只读',`<p><b>${esc(title(a))}</b> · ${S.phases[a.phase]}</p>
    <p>${a.fights} 场 · ${S.time(a.seconds)} · 估费 ${money(a.cost)}<br>${S.lines(a)}</p>
    <p class="detail">查看记录不会执行旧任务，也不会打断当前任务。</p><ol class="log">${rows}</ol>`);
  dialog.dataset.record='true';
}
function scheduleNext(fn) {
  if(S.active(t)) {
    ask('停止当前任务？','同一时间只演示一项任务。切换前会停止当前任务并保留进度记录。','停止并切换',()=>{S.stop(t);fn();});
  }else fn();
}
function preset(i){
  scheduleNext(()=>{
    const keepLimit=t.phase==='empty';
    if(!keepLimit)createTask();
    let msg=S.presetTexts[i];
    if(keepLimit&&i===0)msg=msg.replace(/预算\s*10\s*元/,t.plan.budget===null?'预算不限':'预算 '+t.plan.budget/100+' 元');
    send(msg);render('top');
  });
}
function dispatch(act,el) {
  if(act==='menu'||act==='side'){document.body.classList.add(act==='menu'?'nav-open':'side-open');return;}
  if(act==='confirm'){
    try{confirmAction();}catch(e){$('error').textContent=e.message;}
    return;
  }
  if(act==='dismiss'){dialog.close();return;}
  closePanel();
  if(act==='close')return;
  if(act==='speed') {speed=speed===4?1:speed*2;drawSide();toast('已切换至 '+speed+'× 演示速度');return;}
  if(act==='budget'&&!S.ended(t)){editBudget();return;}
  if(act==='edit'&&!S.ended(t)){editPlan();return;}
  if(act==='jump'){flow.querySelector('.plan')?.scrollIntoView({block:'center'});return;}
  if(act==='log'){showLog();return;}
  if(act==='inject'){injectMenu();return;}
  if(act==='help'){showHelp();return;}
  if(act==='reset'){ask('重置整个演示？','当前任务和页面内的模拟历史都会清空。','重置演示',reset);return;}
  if(act==='new'){scheduleNext(()=>{if(t.phase!=='empty'||t.messages.length)createTask();input.focus();});return;}
  if(act==='repeat'){const p={...t.plan};createTask();S.say(t,'重新执行「'+S.title(p)+'」。','user');savePlan(p);render('top');return;}
  if(act.startsWith('preset-')){preset(+act.slice(7));return;}
  if(act.startsWith('history-')) {
    const a=tasks.find(x=>x.id===+act.slice(8));
    if(a===t)showLog();
    else if(a&&S.ended(a))viewRecord(a);
    else if(a&&S.active(t))viewRecord(a);
    else if(a)selectTask(a);
    return;
  }
  if(act.startsWith('fault-')){
    dialog.close(); S.inject(t,act.slice(6)); toast(t.info);render(true);return;
  }
  if(act==='chip'){send(el.textContent);return;}
  if(act==='send'){
    const raw=input.value;input.value='';$('input').dispatchEvent(new Event('input'));
    send(raw);if(!dialog.open)input.focus();return;
  }
  if(act==='start'&&t.phase==='ready'){
    if(tasks.some(S.active)){toast('已有任务正在运行，请先返回当前任务。');return;}
    S.start(t);render(true);return;
  }
  if(act==='pause'&&['recover','running'].includes(t.phase)){S.pause(t);render();return;}
  if(act==='resume'&&t.phase==='paused'){S.resume(t);render();return;}
  if(act==='stop'&&S.active(t)){
    ask('停止本次任务？','将停止执行并保留记录，不能从停止处继续。若想稍后接着做，请选择暂停。','确认停止',()=>{S.stop(t);render(true);});return;
  }
  toast('当前状态下无法执行这条指令。');
}
document.addEventListener('click',e=>{
  const el=e.target.closest('[data-do]');
  if(el&&!el.disabled)dispatch(el.dataset.do,el);
});
input.addEventListener('input',()=>document.querySelector('[data-do="send"]').disabled=!input.value.trim());
input.addEventListener('keydown',e=>{
  if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing&&e.keyCode!==229){e.preventDefault();dispatch('send');}
});
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'&&!dialog.open)closePanel();
  if(e.key==='Enter'&&dialog.open&&e.target.matches('input[type=number]')&&!e.isComposing){e.preventDefault();dispatch('confirm');}
});
dialog.addEventListener('change',()=>{
  if($('mode'))syncEdit();
  else if($('unlimited'))syncBudget();
});
dialog.addEventListener('click',e=>{
  if(e.target!==dialog)return;
  const r=dialog.getBoundingClientRect();
  if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)dialog.close();
});
let last=performance.now();
function advance(){
  const now=performance.now();
  if((dialog.open&&!dialog.dataset.record)||!['running','recover'].includes(t.phase)){last=now;return;}
  if(now-last<1600/speed)return;
  last=now;
  const old=t.phase;
  S.tick(t);
  render(old!==t.phase);
}
reset();
setInterval(advance,100);
