'use strict';
const $=id=>document.getElementById(id);
let state={},cfg={},selectedCli='antigravity';
const routeNames={antigravity:'Antigravity',codex:'Codex',deepseek:'DeepSeek',local:'本机模型'};
async function api(name,body){
 const r=await fetch('/api/'+name,body===undefined?{cache:'no-store'}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
 const data=await r.json();
 if(!r.ok)throw new Error(data.error||'设置未保存，请检查本机服务。');
 return data
}
function message(id,value,bad=false){
 const node=$(id);node.textContent=value;node.classList.toggle('bad',bad);node.hidden=!value
}
function fail(err){return err instanceof TypeError?'无法连接知识库。请确认启动程序仍在运行。':err.message}
function showCliTab(choice){
 selectedCli=choice==='codex'?'codex':'antigravity';
 $('agyConfig').hidden=selectedCli!=='antigravity';
 $('codexConfig').hidden=selectedCli!=='codex';
 $('cliAgy').checked=selectedCli==='antigravity';
 $('cliCodex').checked=selectedCli==='codex';
}
function paint(){
 const agy=cfg.antigravity||{};
 const cdx=cfg.codex||{};
 const ds=cfg.deepseek||{};
 const activeCli=cfg.cliProvider||'none';
 const order=(cfg.priority||state.priority||['local']).map(k=>routeNames[k]||k).join(' → ');
 $('routeSummary').textContent='当前生效链路：'+order+'。';

 // Badges on the two CLI radio tiles
 $('agyBadge').textContent=!agy.cliAvailable?'未安装':(activeCli==='antigravity'?(agy.loggedIn===true?'已登录 · 当前首选':'当前首选'):'已安装');
 $('codexBadge').textContent=!cdx.cliAvailable?'未安装':(activeCli==='codex'?(cdx.loggedIn===true?'已登录 · 当前首选':'当前首选'):'已安装');

 // Header tag for Tier 1
 if(activeCli==='antigravity'){
  $('cliPriority').textContent=!agy.cliAvailable?'Antigravity 未安装':(agy.loggedIn===false?'Antigravity 未登录':'Antigravity · 首选');
 }else if(activeCli==='codex'){
  $('cliPriority').textContent=!cdx.cliAvailable?'Codex 未安装':(cdx.loggedIn===false?'Codex 未登录':'Codex · 首选');
 }else{
  $('cliPriority').textContent='已停用';
 }

 // Antigravity status description
 if(!agy.cliAvailable){
  $('agyDesc').textContent='本机未检测到 Antigravity CLI（agy）。安装后重启即可使用，或切换为 Codex CLI。';
 }else if(agy.loggedIn===false){
  $('agyDesc').textContent='已检测到本机 agy（'+agy.cliPath+'），但尚未登录（'+(agy.authMessage||'请先登录反重力客户端或在终端运行 agy login')+'）。';
 }else{
  $('agyDesc').textContent=(agy.authMessage?agy.authMessage+'。':'')+'共享本机反重力账号，无需 API Key。超时或不可用时自动降级。';
 }
 $('agyDisable').hidden=activeCli!=='antigravity';
 $('agyEnable').textContent=activeCli==='antigravity'?'保存 Antigravity 设置':'切换并启用 Antigravity';

 // Codex status description
 if(!cdx.cliAvailable){
  $('codexDesc').textContent='本机未检测到 Codex CLI（codex）。可通过 npm i -g @openai/codex 或 brew install --cask codex 安装并运行 codex login。';
 }else if(cdx.loggedIn===false){
  $('codexDesc').textContent='已检测到本机 codex（'+cdx.cliPath+'），但尚未登录（'+(cdx.authMessage||'请先在终端运行 codex login 或设置 OPENAI_API_KEY')+'）。';
 }else{
  $('codexDesc').textContent=(cdx.authMessage?cdx.authMessage+'。':'')+'共享本机 Codex 登录态或 OPENAI_API_KEY。超时或不可用时自动降级。';
 }
 $('codexDisable').hidden=activeCli!=='codex';
 $('codexEnable').textContent=activeCli==='codex'?'保存 Codex 设置':'切换并启用 Codex';

 // Tier 2: DeepSeek
 const dsSaved=Boolean(ds.saved);
 const dsOn=Boolean(ds.enabled);
 const cliReady=Boolean(agy.ready||cdx.ready);
 $('priority').textContent=dsOn
  ?(cliReady?(dsSaved?'已保存 · 备用':'本次已配置 · 备用'):(dsSaved?'已保存 · 当前主用':'本次已配置 · 当前主用'))
  :(dsSaved?'密钥未启用':'尚未配置');
 $('dsDisable').hidden=!dsOn;
 $('forget').hidden=!dsSaved&&!dsOn;
 $('key').placeholder=dsSaved?'密钥已保存，留空可复用':dsOn?'本次已配置，留空可复用':'输入个人密钥';

 // Tier 3: Local
 $('ready').textContent='Qwen3 4B · 8K'+(state.ready?' 已加载':' 待加载');
 $('unload').disabled=!state.ready;
 $('usage').textContent='离线或在线模型（Antigravity / Codex / DeepSeek）均不可用时自动兜底。统一使用 Qwen3 4B + 完整 8K（8192）上下文，无需 8B。';
}
function fillAgyModels(r){
 const items=Array.isArray(r.items)&&r.items.length?r.items:(r.models||[]).map(m=>({id:m,label:m}));
 $('agyModels').replaceChildren(...items.map(it=>{
  const opt=document.createElement('option');
  opt.value=it.id;
  if(it.label&&it.label!==it.id)opt.label=it.label;
  return opt;
 }));
 return items;
}
async function refresh(init=false){
 state=await api('state');
 cfg=await api(init?'settings?auth=1':'settings');
 if(init){
  if($('cpu4'))$('cpu4').checked=true;
  let detail='auto';
  try{detail=JSON.parse(localStorage.getItem('gpu23-detail-v3'))??'auto'}catch{}
  $(detail==='normal'?'standard':detail==='brief'?'brief':'automatic').checked=true;
  const agy=cfg.antigravity||{};
  $('agyModel').value=agy.model!==undefined?agy.model:'';
  $('agyEffort').value=agy.effort||'';
  if(agy.cliAvailable){
   api('antigravity/models',{}).then(r=>fillAgyModels(r)).catch(()=>{});
  }
  const cdx=cfg.codex||{};
  $('codexModel').value=cdx.model!==undefined?cdx.model:'6.2sol';
  $('codexEffort').value=cdx.effort||'';
  showCliTab(cfg.cliProvider==='codex'?'codex':'antigravity');
  const ds=cfg.deepseek||{};
  $('remote').value=ds.model||cfg.model||'deepseek-flash';
  $('save').checked=Boolean(ds.saved);
 }
 paint();
 $('content').hidden=false
}
$('back').onclick=()=>{
 if(new URLSearchParams(location.search).get('from')==='home'){
  window.close();setTimeout(()=>location.replace('/'),180)
 }else location.replace('/')
};
document.querySelectorAll('[name="cliChoice"]').forEach(el=>el.onchange=()=>{
 showCliTab(el.value);
 message('cliMsg','已切换配置面板，点击下方「切换并启用」保存生效。');
});
async function apply(button,id,fn){
 button.disabled=true;message(id,'正在处理…');
 try{
  const text=await fn();await refresh();message(id,text)
 }catch(e){message(id,fail(e),true)}
 finally{button.disabled=false;paint()}
}
$('unload').onclick=e=>apply(e.currentTarget,'localMsg',async()=>{
 await api('unload',{});return '已释放本机模型内存。'
});
document.querySelectorAll('[name="detail"]').forEach(el=>el.onchange=()=>{
 const detail=$('automatic').checked?'auto':$('brief').checked?'brief':'normal';
 try{
  localStorage.setItem('gpu23-detail-v3',JSON.stringify(detail));
  const text=detail==='auto'?'下一题自动选择解答长度。':detail==='brief'?'下一道单选题使用短答。':'下一题使用普通解答。';
  message('briefMsg','已保存。'+text)
 }catch{message('briefMsg','当前浏览器不允许保存偏好，将沿用自动选择。',true)}
});

// Antigravity CLI actions
for(const id of ['agyEnable','agyTest','agyList','agyDisable'])$(id).onclick=e=>{
 apply(e.currentTarget,'cliMsg',async()=>{
  if(id==='agyDisable'){
   await api('settings',{provider:'cli',choice:'none'});
   return '已停用本机 CLI，后续将按 DeepSeek → 本机模型顺序解答。'
  }
  const d={
   provider:'antigravity',
   enabled:true,
   model:$('agyModel').value.trim(),
   effort:$('agyEffort').value
  };
  if(id==='agyList'){
   const r=await api('antigravity/models',{});
   const items=fillAgyModels(r);
   return items.length?'已从本机 agy 获取 '+items.length+' 个可用模型（可在上方输入框下拉选择或自由修改）：'+items.map(x=>x.id).join('、'):'未获取到模型列表。'
  }
  if(id==='agyTest'){
   const r=await api('antigravity/test',d);
   return 'Antigravity 连接正常，模型返回：'+r.reply
  }
  await api('settings',d);
  return '已选择 Antigravity CLI 作为首选（Codex 已自动关闭）。'
 })
};

// Codex CLI actions
for(const id of ['codexEnable','codexTest','codexList','codexDisable'])$(id).onclick=e=>{
 apply(e.currentTarget,'cliMsg',async()=>{
  if(id==='codexDisable'){
   await api('settings',{provider:'cli',choice:'none'});
   return '已停用本机 CLI，后续将按 DeepSeek → 本机模型顺序解答。'
  }
  const d={
   provider:'codex',
   enabled:true,
   model:$('codexModel').value.trim(),
   effort:$('codexEffort').value
  };
  if(id==='codexList'){
   const r=await api('codex/models',{});
   $('codexModels').replaceChildren(...r.models.map(m=>new Option(m,m)));
   return r.models.length?'Codex 推荐模型　'+r.models.join('、'):'未获取到模型列表。'
  }
  if(id==='codexTest'){
   const r=await api('codex/test',d);
   return 'Codex 连接正常，模型返回：'+r.reply
  }
  await api('settings',d);
  return '已选择 Codex CLI 作为首选（Antigravity 已自动关闭）。'
 })
};

// DeepSeek actions
for(const id of ['enable','test','dsDisable','forget'])$(id).onclick=e=>{
 if(id==='forget'&&!confirm('清除本次使用和此电脑保存的 DeepSeek 密钥？'))return;
 apply(e.currentTarget,'cloudMsg',async()=>{
  if(id==='forget'){
   await api('forget',{provider:'deepseek'});
   $('key').value='';$('consent').checked=false;$('save').checked=false;
   return 'DeepSeek 密钥已清除。'
  }
  if(id==='dsDisable'){
   await api('settings',{provider:'deepseek',enabled:false});
   return '已停用 DeepSeek。'
  }
  const d={provider:'deepseek',model:$('remote').value.trim(),consent:$('consent').checked,saveKey:$('save').checked,key:$('key').value.trim()};
  if(id==='test'){
   const r=await api('models',d);
   $('models').replaceChildren(...r.models.map(m=>new Option(m,m)));
   return r.models.length?'账号可用模型　'+r.models.join('、'):'此账号未返回可用模型。'
  }
  await api('settings',d);$('key').value='';$('consent').checked=false;
  return d.saveKey?'DeepSeek 设置已保存，下次启动时自动作为备用。':'DeepSeek 设置已应用。'
 })
};
window.addEventListener('pagehide',()=>{$('key').value=''});
window.addEventListener('focus',()=>{if(state.version)refresh().catch(e=>message('status',fail(e),true))});
refresh(true).catch(e=>message('status',fail(e),true));
