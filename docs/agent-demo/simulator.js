// Pure, deterministic local simulation. Counts money in cents and game time in seconds.
const SIM = (() => {
  const keys = ['金币', '圣水', '黑油'];
  const caps = [24000000, 24000000, 360000];
  const startStock = [19680000, 15120000, 169200];
  const presetTexts = [
    '帮我把三仓刷满，每 15 分钟收一次资源、免费求援，优先用活动赠兵。预算 10 元。',
    '用常规军队打 5 场，然后帮我查一下矿石。',
    '收集资源，免费请求援军，再检查一下军队。',
    '只刷满黑油，先收资源，优先使用活动赠兵。'
  ];
  const labels = ['三仓补满', '打五场查矿石', '主村日常', '黑油补库'];
  const faults = {
    lost:['游戏断线','重新加载游戏，识别画面后接着做。'],
    read:['库存或结算漏读','跳过战报，在主村重新读取库存。'],
    notice:['未知公告','让模拟 Agent 判断弹窗并尝试关闭。'],
    funds:['预算不足','暂时将可用额度置零，演练补预算续跑。']
  };
  const phases = {empty:'未开始',ready:'待开始',running:'运行中',recover:'恢复中',paused:'已暂停',budget:'等预算',done:'已完成',stopped:'已停止'};
  const active = t => ['running','recover','budget','paused'].includes(t.phase);
  const ended = t => ['done','stopped'].includes(t.phase);
  const base = () => ({mode:'stock',targets:[0,1,2],any:false,rounds:5,collect:false,ask:false,army:false,ore:false,gift:false,interval:0,budget:1000});
  const money = cents => cents == null ? '不限' : '¥' + (cents / 100).toFixed(2);
  const time = sec => [Math.floor(sec / 3600),Math.floor(sec / 60) % 60,sec % 60].map(n=>String(n).padStart(2,'0')).join(':');
  const pct = (t,k) => Math.floor(t.stock[k] * 100 / caps[k]);
  function fresh(id,stock=startStock) {
    return {id,stock:[...stock],plan:base(),phase:'empty',messages:[],logs:[],stage:'verify',
      seconds:0,fights:0,cost:0,maintenance:0,lastService:0,serviced:{},deploy:'',fault:null,
      recoveries:0,queued:'',pending:null,shortfall:false,pausedAfter:false,ores:false,info:'等待生成计划',draft:''};
  }
  const hasStock=p=>p.mode==='stock'||p.mode==='both';
  const hasCount=p=>p.mode==='rounds'||p.mode==='both';
  function stockGoal(p) {
    if(p.targets.length===3)return p.any?'任一仓满':'三仓全满';
    return p.targets.map(i=>keys[i]).join(p.any?'或':'、')+'满仓';
  }
  function title(p) {
    if (p.mode==='both') return stockGoal(p)+' · 至少 '+p.rounds+' 场';
    if (p.mode==='rounds') return '战斗 '+p.rounds+' 场'+(p.ore?'与矿石盘点':'');
    if (p.mode==='daily') return [p.collect&&'收集资源',p.ask&&'免费求援',p.army&&'检查军队',p.ore&&'盘点矿石'].filter(Boolean).join('、')||'查看库存';
    const goal=p.targets.length===3?(p.any?'任一仓补满':'三仓补满'):p.targets.map(i=>keys[i]).join(p.any?'或':'、')+'补满';
    return goal+(p.interval?'与日常维护':'');
  }
  const full = (t,p=t.plan) => hasStock(p) && p.targets[p.any?'some':'every'](i=>t.stock[i]>=caps[i]);
  const met = t => (!hasStock(t.plan)||full(t)) && (!hasCount(t.plan)||t.fights>=t.plan.rounds);
  const lines = t => keys.map((k,i)=>k+' '+pct(t,i)+'%').join(' · ');
  function log(t,s) {
    t.info=s;
    t.logs.push({at:time(t.seconds),text:s});
  }
  function say(t,text,role='agent') {t.messages.push({text,role});}
  function steps(p) {
    const list=[['verify','检查主村与库存','确认账号，读取金币、圣水和黑油库存']];
    const chores = [p.collect&&'收集资源',p.ask&&'免费求援',p.army&&'检查军队'].filter(Boolean);
    if (chores.length) list.push(['chores',chores.join('、'),p.ask?'援军已满或仍在冷却时跳过求援':'只执行已选择的主村操作']);
    if (p.mode!=='daily') {
      const name = p.mode==='both'?stockGoal(p)+'且至少完成 '+p.rounds+' 场':p.mode==='rounds'?'完成 '+p.rounds+' 场战斗':'循环战斗，'+(p.targets.length===3?(p.any?'任一仓满即停':'补满三仓'):'补满'+p.targets.map(i=>keys[i]).join(p.any?'或':'、'));
      const style = p.gift?'赠兵优先，用完切换常规军队':'常规军队 · DeepSeek 战前选点';
      list.push(['battle',name,style+(p.interval?' · 每 '+p.interval+' 分钟回村维护':'')]);
    }
    if (p.ore) list.push(['ore','独立盘点矿石','查看铁匠铺中的三种矿石库存']);
    list.push(['report','汇报任务结果',hasStock(p)?'回村核对目标库存，汇总战斗和费用':'汇总本次操作、用时和费用']);
    return list;
  }
  // A small grammar for review scenarios. Never treat this as model output or real input.
  function quantity(n) {
    const digits='零一二三四五六七八九';
    n=n.replaceAll('两','二');
    if(!/^[一二三四五六七八九]?百/.test(n)&&!n.includes('十')) return n.length===1?String(digits.indexOf(n)):n;
    let value=0;
    if(n.includes('百')) {
      const [h,rest]=n.split('百');
      value=(h?digits.indexOf(h):1)*100;
      n=rest.replace(/^零/,'');
    }
    if(n.includes('十')){
      const [t,u]=n.split('十');
      return String(value+(t?digits.indexOf(t):1)*10+(u?digits.indexOf(u):0));
    }
    return String(value+(n?digits.indexOf(n):0));
  }
  function interpret(raw,t) {
    const s=raw.trim().replace(/\s+/g,'')
      .replace(/[零一二两三四五六七八九十百]+(?=场|元|块|分钟|局)/g,quantity)
      .replace(/(检查|查看|查)一下/g,'$1').replace(/金水/g,'金币和圣水');
    if(!s) return {error:'请先输入你想做的事。'};
    if (/^(开始|开始吧|开始任务|执行计划|开始执行)[。！!]*$/.test(s)) return {command:'start'};
    if (/^(暂停|暂停任务|先暂停|先停一下|继续|继续任务|恢复运行|停止|停止任务|结束任务|取消任务)[。！!]*$/.test(s)) {
      return {command:/继续|恢复/.test(s)?'resume':/暂停|停一下/.test(s)?'pause':'stop'};
    }
    if(/升级|购买|充值|换号|造兵|关(闭)?模拟器|捐兵|花宝石|登录|打开游戏|部落竞赛|寻宝|领奖|打部落战|随便点|不打|不要战斗|别打/.test(s)) return {error:'这个组合还没有接入演示。我没有改动计划。可试「打五场，再查矿石」或「收资源并免费求援」。'};
    if(/(?:只|仅)(?:使用|用|打)(?:活动)?(?:赠兵|活动兵)|不(?:用|要)常规(?:军队|配兵)/.test(s)) {
      return {error:'演示支持赠兵优先、用完切换常规军队。暂不支持只用赠兵，计划未变。'};
    }
    if (/还差|进度|多少钱了|多少场了|多久了|^(查|查看|检查)库存|^(现在|目前|看看|看一看).*(资源|库存|多少)/.test(s)) return {query:true};
    const existing=t.phase!=='empty'&&!ended(t);
    const p=existing?{...(t.pending||t.plan)}:base();
    p.budget=t.plan.budget;
    let understood=false;
    const rounds=s.match(/(?:打|战斗|改成|完成|刷|至少|追加|再来|再加|^)(?:个|共|够|至少)?(\d+)(?:场|局)/);
    // Excluded resources and the game-gold spending policy are not stock goals.
    const goal=s.split(/[，,。；;]/).filter(c=>!/不用管|不用刷|不用补|不要管|无所谓|不需要|不考虑|忽略|不要(?:金币|圣水|黑油)|金币不限/.test(c)).join('，');
    const resources=keys.map((k,i)=>goal.includes(k)?i:-1).filter(i=>i>=0);
    const all=/三(种资源|个仓|仓)|刷满(所有|全部)?资源|所有资源|资源(全部|全|都)?(打|刷|补)?满|任(一|意一?)仓/.test(goal)
      || (!resources.length&&/全(部|都)刷满/.test(goal));
    const fill=all||(/满|补库|补|只刷|改成|只要/.test(goal)&&resources.length);
    const fees=s.match(/(?:预算|最多花|限额|费用|上限|花费)(?:改为|改成|调到|设为|设置为|到|为|是|给|最多)?[¥￥]?([-.\d]+)/)
      ||s.match(/([-.\d]+)(?:元|块)/);
    if(fees&&(!/^\d+(?:\.\d{1,2})?$/.test(fees[1])||Number(fees[1])<=0||!Number.isSafeInteger(Math.round(Number(fees[1])*100)))) {
      return {error:'请设置正数预算，最多保留两位小数。也可以明确指定预算不限。'};
    }
    const noCap=!fees&&!/(?:不要|别|不用)(?:改成)?(?:无限|不限)/.test(s)
      && /(?:预算|费用|金额)(?:改成|改为|调到|设为)?(?:不限|不设上限|无上限)|不限(?:制)?(?:预算|费用|金额)|无限预算|^(?:改成|改为)?不限[。！!]*$/.test(s);
    const interval=s.match(/(\d+)分钟/);
    // New compatible goals share the current loop. An explicit replacement drops the previous objective.
    const replace=/(?:改成|改为|换成)(?:打|刷|补|战斗|完成|\d+场)|只(?:要|用|需)?(?:打|刷|补|完成)|只要.+满|不(?:用|再)补库|取消补库|满了就行/.test(s);
    const wasStock=existing&&hasStock(p);
    const wasCount=existing&&hasCount(p);
    if(rounds && (fill||wasStock) && /(?:最多|至多|上限)(?:打|为)?\d+场|先到|先达|满(?:了|仓)?(?:以后|之后|后|[，,。]?再打)|先刷满.*再打/.test(s)){
      return {error:'这里可能有先后顺序或场数上限，计划未改。可选“补满三仓，至少打五场”或“改成打五场”。'};
    }
    if(rounds) {
      const extra=/再(?:打|刷|加)|追加|多打|加打|再来/.test(s);
      const running=active(t);
      const fromNext=running&&(extra||(wasStock&&!replace&&!/总共|一共|累计|至少|共打/.test(s)));
      const confirmed=t.fights+Number(!!t.deploy);
      const prior=extra&&wasCount?p.rounds:0;
      const amount=Number(rounds[1]);
      if(amount<1)return {error:'请指定至少一场战斗。'};
      p.rounds=Math.max(prior,fromNext?confirmed:0)+amount;
      if(!Number.isSafeInteger(p.rounds)||p.rounds>999) return {error:'演示支持 1 到 999 场，请重新指定。'};
      p.mode=fill||(wasStock&&!replace)?'both':'rounds';
      understood=true;
    }
    if(fill) {
      p.mode=rounds||(wasCount&&!replace)?'both':'stock';
      p.targets=all?[0,1,2]:resources;
      p.any=/任一|任意|或/.test(goal);
      understood=true;
    }
    const onlyDaily=!fill&&!rounds&&/只(?:做日常|收(?:集)?资源|查(?:看)?矿石|免费求援|检查军队)/.test(s);
    if(onlyDaily) Object.assign(p,{collect:false,ask:false,army:false,ore:false});
    for (const [k,re,negative] of [
      ['collect',/收取|收集|收(一下|一次|1次)?资源|收菜|采集|日常/,/(不要|不用|不需要|不|取消|别)(再)?(收集|收取|收|采集)/],
      ['ask',/求援|援军|要兵|要援|日常/,/(不要|不用|不需要|不|取消|别)(再)?(免费)?(请求援军|求援|要兵|要援|援军)/],
      ['army',/(检查|查看|查|看看)(军队|配兵)/,/(不要|不用|不需要|不|取消|别)(再)?(检查|查看|查|看看)(军队|配兵)/],
      ['ore',/矿石/,/(不要|不用|不需要|不|取消|别)(再)?(查|查看|检查)?矿石/]
    ]) {
      if(re.test(s)){p[k]=!negative.test(s);understood=true;}
    }
    if (interval||/关闭维护|取消维护|不用维护/.test(s)) {
      p.interval=interval?Number(interval[1]):0;
      if(!Number.isSafeInteger(p.interval)||p.interval>1440) return {error:'维护间隔请填 0 到 1440 分钟。'};
      if(p.interval && !(p.collect||p.ask||p.army)) p.collect=true;
      understood=true;
    }
    if(!p.collect&&!p.ask&&!p.army) p.interval=0;
    if(/活动兵|赠兵|常规军队|常规配兵/.test(s)){
      p.gift=/赠兵|活动兵/.test(s)&&!/(不使用|不用|不要|不需要|取消|别用)(活动赠兵|赠兵|活动兵)|只用常规/.test(s);understood=true;
    }
    if(!fill&&!rounds&&(!existing||onlyDaily)) {
      if(!(p.collect||p.ask||p.army||p.ore)&&!existing){
        if(fees||noCap) return {limit:noCap?null:Math.round(Number(fees[1])*100)};
        return {error:'演示需要一个明确目标，例如「刷满三仓」「打五场」「收资源」或「查看矿石」。'};
      }
      p.mode='daily';
    }
    if(p.mode==='daily')p.interval=0;
    if(fees||noCap){p.budget=noCap?null:Math.round(Number(fees[1])*100);understood=true;}
    if(!understood) return {error:'我还没识别出这个要求。试试「只补满黑油」「打五场」或「还差多少」，也可以直接编辑计划。'};
    return {plan:p};
  }
  function setBudget(t,cents) {
    if(cents!==null&&(!Number.isSafeInteger(cents)||cents<1||cents<t.cost)) return false;
    t.plan.budget=cents;
    if(t.pending)t.pending.budget=cents;
    if(cents===null||cents>=t.cost+(t.fault||t.shortfall?1:3)) {
      t.shortfall=false;
      if(t.phase==='budget') t.phase=t.fault?'recover':'running';
    }
    return true;
  }
  const choreKeys=['collect','ask','army'];
  function activate(t,p) {
    t.plan=p;
    for (const k of choreKeys) if(!p[k])delete t.serviced[k];
    if(!active(t)||t.stage==='verify')return;
    if(choreKeys.some(k=>p[k]&&!t.serviced[k]))t.stage='chores';
    else if(p.mode!=='daily')t.stage='battle';
    else t.stage=p.ore&&!t.ores?'ore':'report';
    // A revised plan may already be complete or may only need a local step.
    if(t.phase==='budget'&&!t.fault&&!t.shortfall)t.phase='running';
  }
  function apply(t,p) {
    if(t.plan.budget!==p.budget&&!setBudget(t,p.budget))return false;
    const deferred=!!t.deploy;
    if(deferred) t.pending=p;
    else activate(t,p);
    if(!active(t)){t.phase='ready';t.stage='verify';}
    log(t,(deferred?'本场回村后生效':'计划已更新')+' · '+title(p)+' · 预算'+money(p.budget)+'。');
    return true;
  }
  function spend(t,fee) {
    if (t.shortfall || (t.plan.budget!==null&&t.cost+fee>t.plan.budget)) {
      t.phase='budget';
      log(t,'剩余额度不足，等待调整预算。已完成的步骤会保留。');
      return false;
    }
    t.cost+=fee;
    return true;
  }
  function start(t) {
    if(t.phase!=='ready')return;
    t.phase='running';
    log(t,'已开始，正在确认主村和账号。');
  }
  function pause(t) {
    if(!['running','recover'].includes(t.phase))return;
    if(t.deploy) {
      t.pausedAfter=!t.pausedAfter;
      log(t,t.pausedAfter?'本场打完回村后暂停。':'已取消暂停，继续完成本场。');
    } else {t.phase='paused';log(t,'已暂停，任务进度已保留。');}
  }
  function resume(t) {
    if(t.phase!=='paused')return;
    t.phase=t.fault?'recover':'running';
    log(t,t.fault?'恢复演练继续，重新确认画面。':'重新确认主村和当前进度，继续任务。');
  }
  function stop(t) {
    t.phase='stopped';t.fault=null;t.queued='';t.pausedAfter=false;t.pending=null;
    log(t,t.deploy?'已停止操作，未结束的战斗未计入场次。':'任务已停止，保留本次记录。');
  }
  function inject(t,key) {
    if(!faults[key]||ended(t)||t.phase==='empty'||t.fault||t.phase==='budget')return;
    if(t.phase==='ready'||t.phase==='paused') {
      t.queued=t.queued===key?'':key;
      log(t,t.queued?'已安排演练「'+faults[key][0]+'」。':'已取消预设异常。');
      return;
    }
    if(t.deploy&&key==='read'){
      t.queued=key;
      log(t,'已安排结算漏读演练，本场结束时触发。');
      return;
    }
    if(key==='funds'){
      if(t.deploy){
        t.queued=key;
        log(t,'已安排预算不足演练，本场回村后生效。');
        return;
      }
      t.shortfall=true;t.phase='budget';
      log(t,'正在模拟额度不足。打开预算设置并保存即可恢复。');
      say(t,'演练中暂时没有可用额度。进度已保留，点「调整预算」保存可用额度后继续。');
      return;
    }
    t.fault={key,n:0};t.phase='recover';
    log(t,'检测到'+faults[key][0]+'，正在处理。');
    say(t,({lost:'连接中断。我会点击重新加载，确认游戏回到哪个画面，再继续当前任务。',read:'读数不完整。我会跳过缺失的数字，回村后用最新库存判断目标。',notice:'出现未知公告。我会模拟请求 DeepSeek 判断，再核对是否能安全关闭。'})[key]);
  }
  function recover(t) {
    const f=t.fault;
    const text={
      lost:['已点击重新加载，等待游戏画面。','正在确认账号与当前游戏界面。'],
      read:['跳过缺失读数，保留本场记录。','重新识别库存，不重复搜敌。'],
      notice:['模拟判断为普通公告，正在核对关闭按钮。','已关闭公告，正在确认画面。']
    };
    if(f.key==='notice'&&f.n===0&&!spend(t,1))return;
    if(f.n<2) {log(t,text[f.key][f.n++]);return;}
    t.fault=null;t.phase='running';t.recoveries++;
    const msg=t.deploy?'已确认仍在第 '+(t.fights+1)+' 场，继续本场，不重复投兵。':'已确认回到原账号主村，继续原计划。';
    say(t,msg);log(t,msg);
  }
  function increase(t,gain) {
    t.stock=t.stock.map((v,i)=>Math.min(caps[i],v+gain[i]));
  }
  function chores(t,periodic) {
    const p=t.plan, actions=[];
    const due=k=>p[k]&&(periodic||!t.serviced[k]);
    if(due('collect')){increase(t,[260000,325000,3800]);actions.push('已收集资源');}
    if(due('ask'))actions.push(periodic?'援军已满，跳过求援':'已免费请求援军');
    if(due('army'))actions.push('军队已就绪');
    if(!actions.length)return;
    for(const k of choreKeys) if(p[k])t.serviced[k]=true;
    t.lastService=t.seconds;
    if(periodic)t.maintenance++;
    log(t,(periodic?'周期维护 · ':'')+actions.join('，')+'。');
  }
  // A tick advances one observable action. In-flight battles always settle once.
  function tick(t) {
    if(!['running','recover'].includes(t.phase)) return;
    t.seconds+=t.deploy&&!t.fault?185:15;
    if(t.queued&&!t.deploy&&!t.fault){const k=t.queued;t.queued='';inject(t,k);return;}
    if(t.fault){recover(t);return;}
    const p=t.plan;
    if(t.stage==='verify'){
      log(t,'已确认账号，当前库存 · '+lines(t));
      t.stage=steps(p)[1][0];return;
    }
    if(t.stage==='chores'){
      chores(t,false);t.stage=p.mode!=='daily'?'battle':p.ore?'ore':'report';return;
    }
    if(t.stage==='battle'){
      if(t.deploy) {
        const n=t.fights++;
        increase(t,[920000+(n%2)*150000,790000+(n%3)*100000,27400+(n%4)*1800]);
        log(t,'第 '+t.fights+' 场已回村 · '+lines(t));
        t.deploy='';
        if(t.pending){
          const q=t.pending;t.pending=null;
          activate(t,q);
          log(t,'变更已生效 · '+title(q));
        }
        if(t.pausedAfter){t.pausedAfter=false;t.phase='paused';log(t,'已回村，任务暂停。');}
        return;
      }
      if(met(t)){
        t.stage=p.ore&&!t.ores?'ore':'report';
        log(t,'目标已经达成，不再搜敌。');return;
      }
      if(p.interval&&(t.seconds-t.lastService)>=p.interval*60&&t.fights>0) {
        chores(t,true);return;
      }
      const gifted=p.gift&&t.fights<2;
      if(!gifted&&!spend(t,3))return;
      t.deploy=gifted?'活动赠兵':'常规军队';
      log(t,'第 '+(t.fights+1)+' 场 · '+t.deploy+(gifted?'一字划':'，已选定进攻方向'));
      return;
    }
    if(t.stage==='ore'){
      t.ores=true;t.stage='report';log(t,'已单独查看铁匠铺，三种矿石读取完成。');return;
    }
    if(!met(t)){t.stage='battle';return;}
    t.phase='done';log(t,'任务已完成，已停止本轮。');
  }
  return {hasStock,hasCount,stockGoal,full,keys,caps,presetTexts,labels,faults,phases,active,ended,money,time,pct,fresh,title,lines,log,say,steps,interpret,setBudget,apply,start,pause,resume,stop,inject,tick};
})();
