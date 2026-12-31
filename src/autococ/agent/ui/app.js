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
const dialog=$('modal'), flow=$('flow'), input=$('input');
const button=(action,label,cls='ghost',i='')=>`<button type="button" class="${cls}" data-do="${action}">${i?icon(i):''}${esc(label)}</button>`;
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

const token=location.hash.slice(1)||sessionStorage.getItem('session');
sessionStorage.setItem('session',token);
history.replaceState(null,'','/');
const names={gold:'金币',elixir:'圣水',dark_elixir:'黑油',collect:'收集资源',request:'免费求援',train:'检查军队',
  regular:'常规军队 · DeepSeek 战前规划',event:'仅用活动赠兵',prefer_event:'优先赠兵，缺少时用常规军队'};
const statuses={draft:'待确认',running:'执行中',pausing:'暂停中',paused:'已暂停',stopped:'已停止',done:'已结束',budget:'等待预算',blocked:'待处理'};
const resources=['gold','elixir','dark_elixir'], upkeep=['collect','request','train'];
const choices=[
  ['补满三仓','收集、免费求援，每 15 分钟维护',{full:resources,before:upkeep,interval:900}],
  ['连续五场','常规战前计划，输赢都计场',{battles:5}],
  ['主村日常','收集、免费求援、检查军队',{before:upkeep}],
  ['只补黑油','回村后按库存判断',{full:['dark_elixir']}]
];
let current,toastTimer,busy=false,serial=0;
const money=v=>v===null?'不限':'¥'+Number(v.toFixed(6));
const duration=n=>[Math.floor(n/3600),Math.floor(n/60)%60,Math.floor(n)%60].map(n=>String(n).padStart(2,'0')).join(':');
const done=s=>['stopped','done'].includes(s.status);
const presets=full=>choices.map(([title,desc],i)=>'<button data-do="preset-'+i+'">'+icon(presetIcons[i])+'<span>'+title+(full?'<small>'+desc+'</small>':'')+'</span></button>').join('');
$('presets').innerHTML=presets(false);
async function api(op,args={},task=current?.id){
  const response=await fetch('/agent',{method:'POST',headers:{'Content-Type':'application/json','X-AutoCOC':token},
    body:JSON.stringify({op,task,...args})});
  const data=await response.json();
  if(!response.ok)throw Error(data.error||'连接失败');
  return data;
}
function title(p){
  if(!p)return '新建任务';
  return [p.full?.length?'补满'+p.full.map(k=>names[k]).join('、'):'',
    Object.keys(p.targets||{}).length?'定量补库':'',p.battles?'打 '+p.battles+' 场':'',
    p.seconds?duration(p.seconds):'',p.ore?'查矿石':''].filter(Boolean).join(' · ')||'主村日常';
}
function steps(p){
  const list=[['确认主村','核对 MuMu 1、账号、库存和宝石']];
  if(p.before?.length)list.push(['主村维护',p.before.map(k=>names[k]).join('、')+(p.interval?' · 每 '+p.interval/60+' 分钟回村后执行':'')]);
  const goals=[...(p.full||[]).map(k=>names[k]+'满仓'),...Object.entries(p.targets||{}).map(([k,v])=>names[k]+' ≥ '+v)];
  if(goals.length||p.battles||p.seconds){
    const stop=[goals.join(p.any_full?' 或 ':'、'),p.battles?'累计至少 '+p.battles+' 场':'',p.seconds?'运行 '+duration(p.seconds):''].filter(Boolean);
    list.push(['自动战斗',names[p.strategy||'regular']+' · 每搜 1,800 金币']);
    list.push(['结束条件',stop.join(' 且 ')+(p.after?'，达标后再打 '+p.after+' 场':'')+(p.cap?'，最多 '+p.cap+' 场':'')]);
  }
  if(p.ore)list.push(['查矿石','回村后单独盘点三种矿石']);
  if(p.close)list.push(['关闭模拟器','结束后关闭 MuMu 1']);
  return list;
}
function planView(p,editable,s={}){
  const rows=steps(p).map(([name,desc],i)=>{
    const active=(name==='自动战斗'&&['event','regular'].includes(s.action?.kind))||(name==='主村维护'&&upkeep.includes(s.action?.kind));
    return '<li class="step '+(active?'active':'')+'"><span class="index">'+(i+1)+'</span><div><strong>'+esc(name)+'</strong><div class="detail">'+esc(desc)+'</div></div></li>';
  }).join('');
  return '<section class="plan"><div class="plan-head"><h2>'+icon('plan')+'任务计划</h2>'+
    (editable?button('edit','编辑计划','text','edit'):'')+'</div><ol class="steps">'+rows+'</ol></section>';
}
function render(data){
  const changed=data.id!==current?.id;
  current=data;
  const {state:s,events,bill,id,owner,history}=data, p=s.plan;
  const locked=done(s)||!!(owner&&owner!==id), mine=owner===id;
  $('title').textContent=title(p);
  $('phase').textContent=statuses[s.status];
  $('phase').className=s.status;
  setHTML('history',history.map(h=>'<button data-do="history-'+h.id+'" class="'+(h.id===id?'current':'')+'">'+icon('chat')+'<span>'+esc(title(h.plan))+'</span><small>'+statuses[h.status]+'</small></button>').join(''));
  let body=data.messages.map(text=>'<p class="bubble">'+esc(text)+'</p>').join('');
  if(p){
    body+=agent('<p>'+esc(s.action&&s.status==='running'?'当前步骤结束后复核最新目标。':s.phase)+'</p>'+planView(p,!locked&&!s.sealed,s));
    if(done(s)){
      const ores=s.ores?'\n矿石库存 '+['闪亮 '+s.ores.shiny,'辉光 '+s.ores.glowy,'星辉 '+s.ores.starry].join(' / '):'';
      const stock=s.last_home?'\n最后核实库存 '+resources.map(k=>names[k]+' '+s.last_home[k].toLocaleString()).join(' / '):'';
      const pending=s.action&&['regular','event'].includes(s.action.kind)?'\n停止时有战斗尚未核实。请回到主村，新建任务后根据提示核实。':s.action?'\n停止时有步骤尚未核实，请查看运行记录。':'';
      const summary=s.phase+' · '+duration(s.ended-s.started)+'\n完成 '+s.count+' 场 · 确认胜场 '+s.wins+
        ' · 胜负未知 '+(s.unknown_results||0)+' · 搜敌预留 '+s.searches+' 次\n周期维护 '+s.maintenance+
        ' 次 · 异常 '+(s.issues||0)+' 次 · 估费 '+money(bill.cost)+' · 待确认 '+money(bill.pending)+stock+ores+pending;
      body+=agent('<div class="result">'+esc(summary)+'</div>');
    }
  }else body='<div class="welcome">'+avatar+'<h2>今天想让村庄做什么？</h2><p>告诉我目标，或选择常用方案。发送前请先确认本次预算。</p><div class="choices">'+presets(true)+'</div></div>';
  const near=flow.scrollHeight-flow.clientHeight-flow.scrollTop<48;
  setHTML('thread',body);
  if(changed||near)flow.scrollTop=flow.scrollHeight;
  setHTML('resources',resources.map((k,i)=>{
    const v=s.last_home?.[k],cap=s.capacities[k],percent=cap?Math.min(100,Math.floor(100*v/cap)):0;
    return '<div class="resource">'+resourceArt[i]+'<div><div class="metric"><strong>'+names[k]+'</strong><b>'+(cap?percent+'%':'')+'</b></div><div class="track"><span style="width:'+percent+'%;--tone:'+['#f3b325','#d956cf','#685493'][i]+'"></span></div><small>'+(v==null?'未读取':v.toLocaleString()+(cap?' / '+cap.toLocaleString():''))+'</small></div></div>';
  }).join(''));
  $('location').textContent=s.last_home?'上次确认的主村':'等待连接';
  $('policy').textContent=data.development?'开发验收另受合计 50 元限制':'关闭窗口超过 90 秒后，在安全步骤暂停。';
  const seconds=s.started?Math.max(0,(s.ended||Date.now()/1000)-s.started):0;
  setHTML('numbers','<div><span>'+icon('swords')+'已结束实投</span><b>'+s.count+'</b> 场</div><div><span>'+icon('clock')+'用时</span><b>'+duration(seconds)+'</b></div>');
  setHTML('cost','<b>'+money(bill.cost)+'</b><small> / '+money(bill.limit)+' · 估费</small><div class="detail">待确认 '+money(bill.pending)+' · '+bill.calls+' 次请求</div>');
  document.querySelector('[data-do=budget]').disabled=locked;
  let controls='';
  if(locked)controls='<div class="summary">记录只读</div>'+button(owner?'history-'+owner:'new',owner?'返回当前任务':'新建任务','primary');
  else if(mine)controls='<div class="summary" role="status">'+esc(s.phase)+'</div>'+(s.status==='running'?button('pause','暂停','ghost','pause'):s.status==='pausing'?'':button('resume','继续','primary','play'))+button('stop','停止','ghost stop','stop');
  else controls='<div class="summary">预算 '+money(bill.limit)+' · '+(s.started?'请核对现场再继续':'计划确认后操作游戏')+'</div>'+button('edit','手动编辑')+(p?button('start',s.started?'核对并继续':'开始任务','primary','play'):'');
  if(data.review&&!locked&&!mine)controls='<div class="summary">有停止后待核实的战斗</div>'+button('review','核实主村','primary');
  setHTML('controls',controls);
  setHTML('chips',locked?'':(p?['还差多少','再打五场','改成打五场','只补满黑油']:['打一场','收资源再查军队','打五场再查矿石']).map(x=>button('chip',x,'')).join(''));
  input.disabled=locked;
  $('send').disabled=locked||busy||!input.value.trim();
}

const check=(k,label,value)=>'<label><input type="checkbox" id="'+k+'" '+(value?'checked':'')+'>'+esc(label)+'</label>';
const num=(k,label,v)=>'<div class="row"><label for="'+k+'">'+label+'</label><input type="number" id="'+k+'" min="0" value="'+(v||0)+'"></div>';
const read=k=>$(k).valueAsNumber;
const selected=keys=>keys.filter(k=>$(k).checked);
function edit(p){
  const {version}=current.state;
  modal('编辑任务计划','<div class="edit-box">'+num('battles','累计最低场数',p.battles)+
    '<fieldset><legend>补满库存</legend>'+resources.map(k=>check(k,names[k],p.full?.includes(k))).join('')+check('any','任一达标',p.any_full)+'</fieldset>'+
    resources.map(k=>num('target-'+k,names[k]+'定量目标',p.targets?.[k])).join('')+
    '<fieldset><legend>回村维护</legend>'+upkeep.map(k=>check(k,names[k],p.before?.includes(k))).join('')+'</fieldset>'+
    num('interval','间隔（分钟，0 关闭）',p.interval/60)+
    '<div class="row">打法<select id="strategy">'+['regular','event','prefer_event'].map(k=>'<option value="'+k+'" '+(k===p.strategy?'selected':'')+'>'+names[k]+'</option>').join('')+'</select></div>'+
    num('cap','最多场数（0 不限）',p.cap)+num('after','补满后再打',p.after)+num('seconds','运行时长（分钟）',p.seconds/60)+
    '<fieldset><legend>结束后</legend>'+check('ore','查矿石',p.ore)+check('closeVm','关闭 MuMu 1',p.close)+'</fieldset></div>',
    async()=>{
      const targets={};
      for(const k of resources)if(read('target-'+k))targets[k]=read('target-'+k);
      const plan={battles:read('battles'),full:selected(resources),targets,any_full:$('any').checked,
        before:selected(upkeep),interval:Math.round(read('interval')*60),strategy:$('strategy').value,cap:read('cap'),
        after:read('after'),seconds:Math.round(read('seconds')*60),ore:$('ore').checked,close:$('closeVm').checked};
      if([...dialog.querySelectorAll('input[type=number]')].some(x=>!x.checkValidity()||!Number.isFinite(x.valueAsNumber)))throw Error('请输入非负整数');
      preview({plan,preview:plan,action:'set',version},crypto.randomUUID());
    },'查看计划');
}
function preview(r,message,text=''){
  const budget='budget' in r?r.budget:current.bill.limit;
  const args={version:r.version,message,text,mode:r.action,plan:r.plan,preview:r.action==="append"?r.preview:null};
  if('budget' in r)args.budget=r.budget;
  const extra=current.state.started?'确认修改后将在下一安全步骤使用新计划。':'保存后仍需点击「开始任务」。';
  modal('核对计划',planView(r.preview,false)+'<p>本次预算 <b>'+money(budget)+'</b>　'+extra+'</p>'+
    (r.preview.close?'<p>完成后将关闭 MuMu 实例 1。</p>':''),async()=>{
      render(await api('plan',args));input.value='';dialog.close();flow.scrollTop=flow.scrollHeight;
    },current.state.started?'确认修改':'保存计划');
}
function budgetForm(value=current.bill.limit){
  const version=current.state.version;
  modal('设置本次预算','<p>对话规划、战斗和恢复共用额度。已用及预占在暂停或重启后保留。</p><div class="edit-box">'+
    num('amount','金额（元）',value)+check('unlimited','本次不限预算',value===null)+'</div>',async()=>{
      if(!$('unlimited').checked&&(!Number.isFinite(read('amount'))||!$('amount').checkValidity()))throw Error('请输入有效金额');
      const budget=$('unlimited').checked?null:read('amount');
      render(await api('budget',{version,budget}));dialog.close();toast('预算已保存');
    },'确认预算');
  $('amount').step='0.000001';
  $('unlimited').onchange=()=>$('amount').disabled=$('unlimited').checked;
  $('unlimited').onchange();
}
async function send(){
  const text=input.value.trim();
  if(!text||input.disabled)return;
  const message=crypto.randomUUID();
  toast('正在理解任务…');
  const request=serial;
  const r=await api('propose',{text,message});
  if(request!==serial)return;
  render(await api('state'));
  if(r.version!==current.state.version)throw Error('任务状态已变化，请重新发送');
  if(r.preview)return preview(r,message,text);
  if(r.action==='budget')return budgetForm(r.budget);
  if(r.action==='progress'){
    const s=current.state;
    modal('当前进度','<p>'+esc(s.phase)+' · 已打 '+s.count+' 场 · 周期维护 '+s.maintenance+' 次</p>'+
      (s.plan?planView(s.plan,false,s):'')+'<p>估费 '+money(current.bill.cost)+'</p>');return;
  }
  if(['pause','resume','stop'].includes(r.action)){
    const label={pause:'暂停',resume:'继续',stop:'停止'}[r.action];
    return modal('确认'+label,'<p>确定要'+label+'当前任务吗？</p>',()=>control(r.action,r.version),'确认'+label,r.action==='stop');
  }
  toast('请补充具体目标、场数或资源名称。');
}
async function control(op,version=current.state.version){
  if(['resume','start'].includes(op)&&current.state.version!==version)throw Error('计划已更新，请重新核对');
  render(await api(op,{version}));dialog.close();
}
async function dispatch(action,el){
  if(action==='dismiss'){confirmAction=null;return dialog.close();}
  if(action==='close')return closePanel();
  if(action==='menu'||action==='side')return document.body.classList.add(action==='menu'?'nav-open':'side-open');
  if(action==='confirm'){
    const submit=confirmAction;
    if(!submit)return;
    confirmAction=null;
    try{return await submit();}catch(e){confirmAction=submit;throw e;}
  }
  if(action==='budget')return budgetForm();
  if(action==='edit')return edit(current.state.plan||{});
  if(action==='send')return send();
  if(action==='chip'){input.value=el.textContent;input.focus();return;}
  if(action==='review'){
    const expected=current.review,version=current.state.version,id=current.id;
    return modal('核实上次停止的战斗','<p>请先回到原账号主村。仅从 MuMu 1 读取两次画面，核实账号、库存和宝石后确认上次战斗已结束。不会点击游戏、续打或开始新任务。</p>',async()=>{
      render(await api('review',{expected,version},id));dialog.close();toast('已核实回村，新任务仍需确认开始');
    },'只读核实');
  }
  if(action==='stop')return modal('停止任务？','<p>立即停止后续输入和重试。已发出的操作无法撤回。</p>',()=>control('stop'),'确认停止',true);
  if(action==='pause'||action==='resume')return control(action);
  if(action==='start'){
    const version=current.state.version;
    return modal('确认实机执行',planView(current.state.plan,false)+'<p>本次 DeepSeek 预算 '+money(current.bill.limit)+'。仅在 MuMu 1 核实账号后执行，宝石 0。</p>',()=>control('start',version),'确认开始');
  }
  if(action==='manual'){await api('manual');closePanel();return;}
  if(action==='new'||action.startsWith('history-')){
    closePanel();input.value='';
    render(action==='new'?await api('new'):await api('state',{},action.slice(8)));return;
  }
  if(action.startsWith('preset-')){
    closePanel();
    if(current.state.started||done(current.state))render(await api('new'));
    const plan=choices[Number(action.slice(7))][2];
    return preview({plan,preview:plan,action:'set',version:current.state.version},crypto.randomUUID());
  }
  if(action==='log')return modal('运行记录',current.events.map(x=>'<p><b>'+new Date(x.at*1000).toLocaleTimeString()+' · '+esc(x.event)+'</b>　'+esc(x.error||x.reason||x.text||names[x.tool]||x.tool||x.scene||'')+'</p>').join('')||'<p>尚无操作</p>');
  if(action==='help')return modal('使用说明','<p>先设置任务预算。对话会计费，常用方案和手动编辑可直接生成计划。确认后才能开始实机执行。</p><p>发“再打五场”保留补库目标，“改成打五场”按本次累计场数替换。点击暂停会先收尾，Esc 打开停止确认。关窗超过 90 秒会在安全步骤暂停。</p>');
}
async function act(action,el){
  if(!current||busy&&!['pause','stop','confirm','dismiss'].includes(action))return;
  busy=true;serial++;
  try{await dispatch(action,el);}
  catch(e){if(dialog.open)$('error').textContent=e.message;else toast(e.message);}
  finally{busy=false;$('send').disabled=input.disabled||!input.value.trim();}
}
document.addEventListener('click',e=>{const el=e.target.closest('[data-do]');if(el)act(el.dataset.do,el);});
input.oninput=()=>$('send').disabled=!input.value.trim()||busy;
document.addEventListener('keydown',e=>{
  if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing&&e.target===input){e.preventDefault();act('send');}
  if(e.key==='Escape'&&!dialog.open&&current?.owner===current?.id){e.preventDefault();act('stop');}
});
async function refresh(){
  const generation=serial;
  if(!busy)try{
    let data=await api('state');
    if(!data.id)data=await api('new');
    if(!busy&&serial===generation)render(data);
  }catch(e){toast('桌面连接中断，请重新打开任务窗口');}
  setTimeout(refresh,1800);
}
refresh();
