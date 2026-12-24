'use strict';
const $=id=>document.getElementById(id),all=q=>Array.from(document.querySelectorAll(q)),esc=x=>String(x??'').replace(/[<>&"']/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m])),letter='ABCDEFGH',br=s=>esc(s).replace(/\n/g,'<br>'),pad=x=>String(x).padStart(2,'0'),clock=t=>pad(Math.floor(t/60))+':'+pad(t%60);
const file=location.protocol==='file:', storage={get(k,d){try{return JSON.parse(localStorage.getItem('gpu23-'+k))??d}catch{return d}},put(k,v){try{localStorage.setItem('gpu23-'+k,JSON.stringify(v))}catch{}}};
let meta,questions=[],base=[],record={},historyList=[],active='',kind='',off=0,c=0,last='',mode='search',token=0,idx=0,timer,answer=null,taskId='',focusId='',stack=[],playing='',loading=0;
let saves=storage.get('favorites',[]),wrong=storage.get('wrong',[]),exam=storage.get('exam',null);
function tell(s){$('toast').textContent=s;$('toast').hidden=false;clearTimeout(timer);timer=setTimeout(()=>$('toast').hidden=true,3900)}
window.addEventListener('unhandledrejection',e=>tell(e.reason?.message||'操作没有完成，请重试。'));
function promptOK(t,s,action){$('ctitle').textContent=t;$('cbody').textContent=s;$('yes').onclick=()=>{$('confirm').close();action()};$('confirm').showModal()}
async function api(name,d={},post=false){
 if(file)return backup(name,d);
 const r=await fetch('/api/'+name+(post?'':'?'+new URLSearchParams(d)),post?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(d)}:{});
 const v=await r.json();if(!r.ok){throw Error(v.error||'服务未响应')}return v
}
function backup(name,d){
 if(name==='item'){const v=record[d.id];return {...v,related:(v.links||[]).map(k=>record[k])}}
 if(name==='search'){
  let q=d.q.trim().toLowerCase(),p=q.match(/^(\d+)[：:](\d+)$/),a=base;
  if(p)a=a.filter(v=>v.id==='p'+({10:9,11:10,13:11,14:11,2023:12,2025:13}[+p[1]]||+p[1])+'-'+Number(p[2]));
  else a=a.filter(v=>(!d.c||v.c==d.c)&&(!d.kind||v.kind===d.kind||d.kind==='核对'&&v.warn||d.kind==='专题'&&v.c>=16)&&q.split(/\s+/).every(x=>v.key.includes(x)));
  if(!d.c)a=[...a].sort((a,b)=>Number(b.kind==='考点')-Number(a.kind==='考点'));
  return {items:a.slice(d.offset,d.offset+24),total:a.length}
 }
}
async function localDB(f){
 if(!window.initSqlJs)await new Promise((ok,no)=>{let s=document.createElement('script');s.src='sql-asm.js';s.onload=ok;s.onerror=no;document.head.append(s)});
 let SQL=await initSqlJs(),db=new SQL.Database(new Uint8Array(await f.arrayBuffer()));
 meta=JSON.parse(db.exec('select data from meta')[0].values[0][0]);base=db.exec('select * from items')[0].values.map(([id,kind,c,title,body,source,extra])=>{
 let v={id,kind,c,title,body,source,...JSON.parse(extra)};v.key=[title,body,v.q,v.opts,v.extra,v.pre,v.study_note,source].join(' ').toLowerCase();v.flag=!!v.warn;record[id]=v;return v});
 meta.cards=base.filter(v=>v.kind==='考点').map(({id,kind,c,title,source,multi,negative})=>({id,kind,c,title,source,multi,negative}));
 db.close();$('recovery').hidden=true;await ready();
}
function badge(s,cl=''){return '<span class="tag '+cl+'">'+esc(s)+'</span>'}
function button(id,label,cl='ref'){return '<button class="'+cl+'" data-id="'+esc(id)+'">'+esc(label)+'</button>'}
function tag(v){return badge(v.kind,v.kind==='考点'?'':v.kind==='2025'||v.kind==='2023'?'gold':v.kind==='检索'||v.kind==='录像'?'blue':'gray')}
function refs(vs){return (vs||[]).map(v=>button(v.id,v.kind==='课件'||v.id.startsWith('p')?meta.chapters[v.c].split(' ')[0]+' · P'+v.p:v.title.slice(0,36))).join('')}
function label(v){return v.kind==='检索'?({running:'生成中',waiting:'排队中',done:'已完成',cancelled:'已取消',failed:'未完成'}[v.state]):v.kind==='2025'?'题库摘录 '+v.p:meta.chapters[v.c]+(v.p&&v.id.startsWith('p')?' · P'+v.p:'')}
function pause(){all('video').forEach(v=>v.pause())}
function view(next){
 if(!meta)return;pause();mode=next;for(const el of ['search','videos','calc','practice'])$(el).hidden=el!==next;
 all('[data-mode]').forEach(v=>v.classList.toggle('on',v.dataset.mode===next));
 if(next==='videos')videoHub();
 if(next==='practice')practice();
 if(next==='calc')calculator();
 window.scrollTo(0,0)
}
function tabs(){let types=['','考点','2025','课件','录像','导读','2023','复习','核对','收藏'];if(!file)types.push('检索');
 $('tabs').innerHTML=types.map(k=>'<button data-tab="'+k+'" class="'+(kind===k?'on':'')+'">'+(k||'全部')+'</button>').join('')}
function hit(v){return '<button class="hit '+(active===v.id?'active':'')+'" data-id="'+esc(v.id)+'"><strong>'+esc(v.title)+'</strong>'+tag(v)+'<small>'+esc(label(v))+'</small>'+(v.flag?' '+badge('核对','gold'):'')+'</button>'}
// A tab can opt into bringing its old answers across a live upgrade.
// Read only question and answer text. Do not submit these records as new tasks.
const restored=(()=>{
 if(file)return [];
 try{
  const rows=JSON.parse(sessionStorage.getItem('gpuQA')||'[]');
  if(!Array.isArray(rows))return [];
  return rows.slice(0,100).filter(r=>r?.state==='done'&&typeof r.q==='string'&&typeof r.answer==='string'&&r.answer)
   .map((r,i)=>({id:'old-'+i,q:r.q,answer:r.answer,state:'done'}))
 }catch{return []}
})();
function showList(){
 const matching=historyList.concat(restored).filter(x=>!last||x.q===last||x.q.toLowerCase().includes(last.toLowerCase())||x.answer?.toLowerCase().includes(last.toLowerCase())).map(x=>({id:'@'+x.id,title:x.q,kind:'检索',state:x.state}));
 let a=kind==='检索'?matching:questions.slice();
 if(kind!=='检索'&&off===0&&last&&matching.length){const h=matching.find(x=>x.title===last);if(h)a.splice(Math.min(2,a.length),0,h)}
 $('list').innerHTML=a.map(hit).join('')||'<p class="panel muted">没有匹配项。可缩短题干或清除筛选。</p>';
 if(kind==='检索')$('count').textContent='本次检索 · '+a.length;
 return a
}
let currentGuide=null,guideText='',guideShared='';
function judge(ch,rule,guide,shared=""){
 if(guide?.tool===10&&!guide.template)guide=null;
 currentGuide=guide||null;guideText=last;guideShared=shared;
 const compare=ch?'<details class="compare"><summary>逐项查依据 · 相关资料不代表该项正确</summary><p>'+br(ch.stem)+'</p>'+ch.options.map(x=>'<div class="evidence"><b>'+esc(x.letter+'　'+x.text)+'</b><div>'+(x.refs?.length?refs(x.refs):'<small>请结合题干、单位或代码判断</small>')+'</div></div>').join('')+'</details>':'';
 const el=$('judgment');el.hidden=!ch&&!rule&&!guide;
 el.innerHTML=(ch?'<div class="line">'+badge(ch.selectFalse?'反向题 · 选错误项':'按题意选择',ch.selectFalse?'gold':'blue')+badge(ch.options.length+' 个选项'+(ch.multiple?' · 多选':''),'gray')+'<small>请核对选项和限定词</small></div>'+compare+'':'')+(rule?'<div class="answer"><b>'+esc(rule.mode)+'</b><div>'+br(rule.answer)+'</div>'+(rule.ref?button(rule.ref,'核对考点'):'')+'</div>':'')
 if(guide){
  const crossed=guide.values.filter(x=>x!==null).length;
  const note=rule?'可修改参数复算':guide.template?'已带入可确认的参数，请核对单位':guide.why?'未能唯一匹配选项，请核对题意和单位':crossed?'已识别部分参数，缺失处请补全':'请核对公式假设并填入题干数值';
  el.insertAdjacentHTML('beforeend','<div class="mathhint"><div class="line"><button id="openSheet">带入计算器 · '+esc(guide.name)+' ↗</button><small>'+note+'</small></div>'+(!rule&&guide.why?'<div class="mathproof">'+br(guide.why)+'</div>':'')+'</div>')
 }
}
async function search(reset=true,pinned=''){
 const me=++token;if(reset)off=0;last=$('q').value.trim();c=+$('chapter').value||0;tabs();stack=[];
 const shared=($('sharedCtx')?.value||'').trim();
 let r;
 if(kind==='收藏'){let vs=(await Promise.all(saves.map(id=>api('item',{id}).catch(()=>null)))).filter(x=>x&&(!c||x.c===c)&&(!last||JSON.stringify(x).toLowerCase().includes(last.toLowerCase())));r={total:vs.length,items:vs.slice(off,off+24)}}
 else if(kind==='检索')r={total:0,items:[]};
 else r=await api('search',{q:last,kind,c,offset:off,shared_ctx:shared},!!shared);
 if(me!==token)return;
 questions=r.items;$('count').textContent='匹配资料 · '+r.total;$('range').textContent=r.total?(off+1)+'–'+Math.min(off+24,r.total):'';
 $('prev').disabled=!off;$('next').disabled=off+24>=r.total;$('pages').hidden=r.total<=24;
 judge(r.choice,r.rule,r.guide,shared);let a=showList();$('list').scrollTop=0;
 if(pinned||a.length)await detail(pinned||a[0].id,false);else{active='';$('detail').innerHTML='<h2>换个关键词试试</h2><p>可输入中文、英文、API 名称或周次和页码。查看本次全部模型回答时，请清空输入后选择「检索」。</p>'}
}
async function run(ask,force=false){
 if(!meta)return;
 if(['收藏','检索'].includes(kind)&&ask)kind='';
 let q=$('q').value.trim();if(!q&&kind!=='检索'&&kind!=='收藏'){kind='';$('chapter').value='0'}
 await search();
 if(!file&&q&&ask&&!/^\d+[:：]\d+$/.test(q)){
  const shared_ctx=($('sharedCtx')?.value||'').trim();
  const v=await api('tasks',{q,shared_ctx,c,offline:navigator.onLine===false,force,detail:storage.get('detail-v3','auto')},true);if(v.direct){if(q!==last)return;const sheet=$('judgment').querySelector('.mathhint')?.outerHTML||'';$('judgment').hidden=false;$('judgment').innerHTML=($('judgment').querySelector('.compare')?.outerHTML||'')+'<div class="answer"><b>'+esc(v.direct.mode)+'</b><div>'+br(v.direct.answer)+'</div><div class="line space">'+(v.direct.ref?button(v.direct.ref,'核对考点'):'')+'<button id="forceAsk">另请模型解释</button></div></div>'+sheet;return}taskId=v.item.id;accept(v);if(q===last){$('judgment').hidden=false;$('judgment').insertAdjacentHTML('beforeend','<div class="line tasklink">'+button('@'+taskId,'打开本题模型解答','primary')+'<small>可继续检索，后台解答会保存在本次运行中</small></div>')}tell('已在后台解答，可继续查资料')
 }
}
async function goto(id){
 if(mode!=='search'){view('search');kind='';$('q').value='';$('chapter').value='0';await search(true,id)}
 else await detail(id,true)
}
async function openGroup(group,chapter=0,q=''){
 view('search');kind=group;$('q').value=q;$('chapter').value=String(chapter);await search()
}
function bodytext(s){return '<div class="text">'+esc(s)+'</div>'}
function explanation(v){return '<div class="explain"><b>选择 '+v.answer+'　'+esc([...v.answer].map(k=>v.opts[letter.indexOf(k)]).join('、'))+'</b><div class="para">'+esc(v.body)+'</div></div>'}
function opts(v,picked='',reveal=true,action=false){
 return '<div class="opts">'+v.opts.map((x,i)=>{let l=letter[i],right=v.answer.includes(l),set=picked.includes(l);
 return '<'+(action?'button data-opt="'+l+'" aria-pressed="'+set+'"':'div')+' class="opt '+(reveal?right?'good':set?'miss':'':set?'selected':'')+'"><i>'+l+'</i><span>'+esc(x)+'</span>'+(reveal&&(right||set)?'<em class="'+(right?'ok':'bad')+'">'+(right?(v.negative?'应选 · 错误项':'应选'):'误选')+'</em>':'')+'</'+(action?'button':'div')+'>'}).join('')+'</div>'
}
function videoTag(k,t){return '<video controls preload="metadata" src="../videos/'+k+'.mp4#t='+t+'"></video><small>录像 '+k+'　'+clock(t)+' 起 · 可拖动时间轴</small>'}
function pics(v){return (v.imgs||[]).map(s=>'<img class="preview" alt="'+esc(v.source)+'" src="../media/'+s+'">').join('')}
function related(v){
 let a=v.related||[];return (a.length?'<div class="source"><h3>'+(v.kind==='考点'?'核对原始资料':'相关考点与出处')+'</h3>'+refs(a)+'</div>':'')+(v.urls||[]).map(x=>'<p class="muted">补充资料来源<br>'+esc(x)+'</p>').join('')
}
function renderTex(expr,displayMode){
 const clean=String(expr||'').trim();
 if(!clean)return '';
 if(window.katex){
  try{
   const html=window.katex.renderToString(clean,{displayMode,throwOnError:false,strict:false});
   return displayMode?'<div class="math-block">'+html+'</div>':html
  }catch{}
 }
 return displayMode?'<div class="math-block"><code class="incode">'+esc(clean)+'</code></div>':'<code class="incode">'+esc(clean)+'</code>'
}
function renderRich(raw){
 let src=String(raw||'').replace(/\r\n?/g,'\n');
 if(!src.trim())return '';
 const blocks=[],inlines=[];
 const putBlock=html=>{const i=blocks.length;blocks.push(html);return '\n\u0000BLK'+i+'\u0000\n'};
 const putInline=html=>{const i=inlines.length;inlines.push(html);return '\u0000INL'+i+'\u0000'};
 const makeCode=(lang,code)=>'<div class="codebox"><div class="codebar"><span>'+esc(lang||'code')+'</span><button type="button" class="copycode">复制代码</button></div><pre><code>'+esc(code.replace(/\n$/,''))+'</code></pre></div>';

 // 1. Extract fenced code blocks (closed first, then trailing unclosed block during streaming)
 src=src.replace(/```([a-zA-Z0-9_+#.-]*)[ \t]*\n([\s\S]*?)```/g,(_,lang,code)=>putBlock(makeCode(lang,code)));
 src=src.replace(/```([a-zA-Z0-9_+#.-]*)[ \t]*\n([\s\S]+)$/,(_,lang,code)=>putBlock(makeCode(lang,code)));

 // 2. Extract inline code spans before math parsing so $ inside code is untouched
 src=src.replace(/`([^`\n]+)`/g,(_,code)=>putInline('<code class="incode">'+esc(code)+'</code>'));

 // 3. Extract display LaTeX math ($$...$$ and \[...\])
 src=src.replace(/\$\$([\s\S]+?)\$\$/g,(_,expr)=>putBlock(renderTex(expr,true)));
 src=src.replace(/\\\[([\s\S]+?)\\\]/g,(_,expr)=>putBlock(renderTex(expr,true)));

 // 4. Extract inline LaTeX math (\(...\) and $...$)
 src=src.replace(/\\\((.+?)\\\)/g,(_,expr)=>putInline(renderTex(expr,false)));
 src=src.replace(/(^|[^\\$])\$(?!\s)([^$\n]+?)(?<!\s)\$(?!\$)/g,(_,pre,expr)=>pre+putInline(renderTex(expr,false)));

 const restoreInlines=s=>s.replace(/\u0000INL(\d+)\u0000/g,(_,i)=>inlines[+i]??'');
 const formatInline=line=>{
  let s=esc(line);
  s=s.replace(/\*\*([^\n]+?)\*\*/g,'<strong>$1</strong>');
  s=s.replace(/(^|[^*\w])\*([^\s*](?:[^\n*]*?[^\s*])?)\*(?!\*)/g,'$1<em>$2</em>');
  return restoreInlines(s)
 };

 // 5. Parse block-level Markdown
 const lines=src.split('\n');
 const out=[];
 let i=0;
 const isTableSep=l=>/^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/.test(l);
 const splitRow=l=>l.trim().replace(/^\|/,'').replace(/\|$/,'').split('|').map(x=>x.trim());
 while(i<lines.length){
  const line=lines[i];
  const trim=line.trim();
  if(!trim){i++;continue}
  const bm=trim.match(/^\u0000BLK(\d+)\u0000$/);
  if(bm){out.push(blocks[+bm[1]]);i++;continue}
  const hm=trim.match(/^(#{1,4})\s+(.+)$/);
  if(hm){
   const lvl=Math.min(4,hm[1].length+1);
   out.push('<h'+lvl+' class="md-h">'+formatInline(hm[2])+'</h'+lvl+'>');
   i++;continue
  }
  if(/^(?:---+|___+|\*\*\*+)$/.test(trim)){out.push('<hr class="md-hr">');i++;continue}
  if(line.includes('|')&&i+1<lines.length&&isTableSep(lines[i+1])){
   const head=splitRow(line);i+=2;
   const rows=[];
   while(i<lines.length&&lines[i].trim()&&lines[i].includes('|')&&!/^\u0000BLK\d+\u0000$/.test(lines[i].trim())){
    rows.push(splitRow(lines[i]));i++
   }
   out.push('<div class="md-table-wrap"><table class="md-table"><thead><tr>'+head.map(c=>'<th>'+formatInline(c)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(c=>'<td>'+formatInline(c)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>');
   continue
  }
  if(/^\s*>\s?/.test(line)){
   const qs=[];
   while(i<lines.length&&/^\s*>\s?/.test(lines[i])){qs.push(formatInline(lines[i].replace(/^\s*>\s?/,'')));i++}
   out.push('<blockquote class="md-quote">'+qs.join('<br>')+'</blockquote>');
   continue
  }
  if(/^\s*[-*•]\s+/.test(line)){
   const items=[];
   while(i<lines.length&&/^\s*[-*•]\s+/.test(lines[i])){items.push('<li>'+formatInline(lines[i].replace(/^\s*[-*•]\s+/,''))+'</li>');i++}
   out.push('<ul class="md-list">'+items.join('')+'</ul>');
   continue
  }
  if(/^\s*\d+[.)]\s+/.test(line)){
   const items=[];
   while(i<lines.length&&/^\s*\d+[.)]\s+/.test(lines[i])){items.push('<li>'+formatInline(lines[i].replace(/^\s*\d+[.)]\s+/,''))+'</li>');i++}
   out.push('<ol class="md-list">'+items.join('')+'</ol>');
   continue
  }
  const para=[];
  while(i<lines.length){
   const cur=lines[i],ct=cur.trim();
   if(!ct||/^\u0000BLK\d+\u0000$/.test(ct)||/^(?:#{1,4}\s+|(?:---+|___+|\*\*\*+)$|>\s?|[-*•]\s+|\d+[.)]\s+)/.test(ct)||(cur.includes('|')&&i+1<lines.length&&isTableSep(lines[i+1])))break;
   para.push(formatInline(cur));i++
  }
  if(para.length)out.push('<p class="md-p">'+para.join('<br>')+'</p>');
 }
 return '<div class="md-body">'+out.join('')+'</div>'
}
function finalLine(text){
 let m=text.match(/(?:^|\n)最终答案[ \t：:]*([A-H]+)[ \t。]*$/);
 if(!m)return renderRich(text);
 return renderRich(text.slice(0,m.index).trim())+'<div class="pickline">最终答案 <strong>'+esc(m[1])+'</strong></div>'
}
function routeBadge(route){
 const map={
  antigravity:['Antigravity',''],
  codex:['Codex',''],
  deepseek:['DeepSeek','blue'],
  deepseek_fallback:['DeepSeek · 已回退','gold'],
  online:['在线模型','blue'],
  offline:['本机模型','gray'],
  fallback:['本机模型 · 已回退','gold']
 };
 const hit=map[route];return hit?' '+badge(hit[0],hit[1]):''
}
function runningHint(route){
 return {
  antigravity:'正在通过 Antigravity 生成解答…',
  codex:'正在通过 Codex 生成解答…',
  deepseek:'正在通过 DeepSeek 生成解答…',
  deepseek_fallback:'首选 CLI 不可用，已切换 DeepSeek 解答…',
  fallback:'在线模型不可用，正在载入本机模型回退解答…',
  offline:'正在载入本机模型并读取资料…'
 }[route]||'正在载入模型并读取资料…'
}
function renderAnswer(v){
 if(!v)return;
 $('detail').innerHTML=badge('解答','blue')+routeBadge(v.route)+'<h2>'+esc(v.q)+'</h2>'+finalLine(v.answer||({failed:'未生成答案',cancelled:'已取消',running:runningHint(v.route),waiting:'任务已排队…'}[v.state]||''))+(v.state==='running'||v.state==='waiting'?'<button class="space" data-cancel="'+v.id+'">停止解答</button>':'')+(v.sources||[]).filter(x=>x.study_note).map(x=>'<div class="explain"><b>复习笔记</b>　'+button(x.id,'查看出处')+'<p>'+esc(x.study_note)+'</p></div>').join('')+'<div class="source"><h3>送入模型的资料</h3>'+refs(v.sources)+'<p class="muted">模型读取文字摘录。图题请补充控制流、掩码或代码，遇到矛盾请核对原页。</p></div>'
}
async function detail(id,push=true){
 if(!id)return;let my=++idx;
 if(push&&active&&active!==id)stack.push(active);active=id;pause();
 all('.hit').forEach(e=>e.classList.toggle('active',e.dataset.id===id));
 if(id.startsWith('@old-')){
  const row=restored.find(r=>'@'+r.id===id);
  if(row)$('detail').innerHTML=badge('解答','blue')+'<h2>'+esc(row.q)+'</h2>'+finalLine(row.answer);
  return
 }
 if(id.startsWith('@')){taskId=id.slice(1);let v=await api('tasks',{id:taskId});if(my===idx){accept(v);renderAnswer(v.item)}return}
 let v=await api('item',{id});if(my!==idx)return;
 let actions=(stack.length?'<button id="back">返回</button>':'')+'<button data-star="'+id+'">'+(saves.includes(id)?'★ 已收藏':'☆ 收藏')+'</button>';
 let h='<div class="apart"><div class="line">'+tag(v)+' '+(v.q?badge(v.multi?'多选':'单选','blue')+(v.negative?badge('选错误项','gold'):''):'')+'</div><div class="line tight">'+actions+'</div></div><h2>'+esc(v.title)+'</h2><p class="muted">'+esc(v.source)+'</p>';
 if(v.study_note)h+='<div class="explain"><b>复习笔记</b><p>'+esc(v.study_note)+'</p></div>';
 if(v.q){
  h+='<div class="para"><strong>'+esc(v.q)+'</strong></div>'+opts(v)+explanation(v);
  h+='<div class="line"><button data-fill="'+id+'">将整题放入输入框</button><button data-single="'+id+'">单独练习</button></div><div class="gap"></div>';
  if(v.video)h+=videoTag(v.video,v.sec);
 }else if(v.toc){
  h+=videoTag(v.video,0)+'<h3 class="space">分节提纲 · 点击时间定位</h3>'+v.toc.map(([t,k,s])=>'<div class="source"><button class="ref" data-at="'+clock(t)+'">'+clock(t)+' ▶</button><b>'+esc(k)+'</b><p>'+esc(s)+'</p></div>').join('')+'<button data-watch="'+v.c+'">浏览逐分钟转写</button>';
 }else if(v.kind==='录像'){
  h+=videoTag(v.video,v.sec)+'<h3 class="space">本段自动转写</h3><p class="muted">英语术语与代码可能识别有误，点击时间可回听。</p>';
  h+=v.body.split('\n').filter(Boolean).map(l=>'<p><button class="ref" data-at="'+l.slice(0,5)+'">'+l.slice(0,5)+'</button>'+esc(l.slice(5))+'</p>').join('');
  h+='<div class="line">'+(v.sec>=60?button('v'+v.video+'-'+(v.sec-60),'上一分钟'):'')+(v.sec+60<meta.video[v.video-1].duration?button('v'+v.video+'-'+(v.sec+60),'下一分钟'):'')+'</div>';
 }else if(id.startsWith('p')){
  h+='<div class="line tight">'+(v.p>1?button('p'+v.c+'-'+(v.p-1),'← 上一页'):'')+'<small>'+v.p+' / '+meta.files[v.c].count+'</small>'+(v.p<meta.files[v.c].count?button('p'+v.c+'-'+(v.p+1),'下一页 →'):'')+'<small>点击原图放大</small></div>'+pics(v);
  if(v.c>=12)h+='<p class="muted">往年资料中的批注和答案仅供复核。</p>';
  if(v.body)h+='<details><summary>原页提取文字</summary>'+bodytext(v.body)+'</details>'
 }else{
  if(v.warn)h+='<div class="alert"><b>核对说明</b><br>'+esc(v.warn)+'</div>';
  if(v.variants?.length)h+='<div class="line">'+v.variants.map((x,i)=>'<button data-old="'+v.id+'" data-number="'+i+'">提取'+(/[\u4e00-\u9fff]/.test(x.q)?'中文':'英文')+'题干和选项</button>').join('')+'</div>';
  if(v.pre)h+='<details open><summary>共用题干与参数</summary>'+bodytext(v.pre)+'</details>';
  h+=pics(v)+'<h3 class="space">资料原文</h3><small>保留原资料的解析与字母，未作为标准答案评分。</small>'+bodytext(v.body)
 }
 if(v.extra)h+='<details><summary>图中文字 · '+esc(v.method||'OCR')+'，请核对原图</summary>'+bodytext(v.extra)+'</details>';
 h+=related(v);$('detail').innerHTML=h;
 if($('detail').getBoundingClientRect().top<0||window.innerWidth<=720&&push)$('detail').scrollIntoView({block:'start'})
}
function accept(v){
 historyList=v.history.map(h=>({...h,answer:h.answer||(h.id===v.item?.id?v.item.answer:historyList.find(x=>x.id===h.id)?.answer)}));
 answer=v.item;if(mode==='search'){
 let scroll=$('list').scrollTop;showList();$('list').scrollTop=scroll;
 const go=document.querySelector('.tasklink button');if(go&&v.item&&go.dataset.id==='@'+v.item.id)go.textContent=({done:'查看解答 · 已完成',running:'打开解答 · 生成中',waiting:'打开解答 · 排队中',cancelled:'解答已取消',failed:'查看未完成原因'})[v.item.state]||'打开本题模型解答';
 if(active==='@'+v.item?.id)renderAnswer(v.item)
 }
 $('go').setAttribute('aria-busy',String(historyList.some(x=>['waiting','running'].includes(x.state))));
}
async function poll(){
 if(file||!meta||!historyList.some(x=>['waiting','running'].includes(x.state)))return;
 let seq=taskId;try{let v=await api('tasks',{id:seq});if(seq===taskId)accept(v)}catch{}
}
function videoHub(){
 const grid=meta.topics.map((t,i)=>{
  let c=16+i,v=meta.video[i],a=meta.cards.filter(x=>x.c===c);
  return '<div class="panel box"><div class="apart">'+badge(v?'录像 '+pad(i+1)+'　'+clock(v.duration):'NVIDIA 官方资料','blue')+'</div><h3>'+esc(meta.chapters[c].split(' · ')[1])+'</h3><small>'+esc(v?v.title:'Jetson 系列与 CUDA for Tegra')+'</small><p>'+esc(t)+'</p><div class="line tight"><button class="primary" data-group="'+c+'">看 '+a.length+' 个考点</button><button data-drill="'+c+'">本节练习</button>'+(v?button('guide'+(i+1),'分节提纲','')+'<button data-watch="'+c+'">转写</button>':'')+'</div></div>'
 }).join('');
 $('videos').innerHTML='<div class="lead"><h1>NVIDIA 专题</h1><p>7 段录像 · 逐分钟转写与画面检索 · 59 道录像练习 · 10 道 Jetson 补充题</p><div class="line"><button class="primary" data-drill="nv">练习全部 69 题</button><button data-group="23">Thor / Orin 速查</button><button data-query="GapONet">查 GapONet</button></div></div><div class="grid">'+grid+'</div><p class="muted section">资料包内的章节编号不连续。录像中的 Thor 提示可从 CUDA Tile 32:48 起查看。统一内存细节来自官方资料补充，未把补充内容当作录像原话。时间定位保留原片，自动转写中的术语、数值请回听。</p>'
}
function shuffle(a){a=[...a];for(let i=a.length-1;i>0;i--){let j=Math.floor(Math.random()*(i+1));[a[j],a[i]]=[a[i],a[j]]}return a}
function startQuiz(key){
 if(exam&&!exam.over&&Object.keys(exam.picks).length)return promptOK('开始另一组练习？','当前这组尚未交卷，开始新练习会替换这组进度。错题和收藏保留。',()=>createQuiz(key));
 createQuiz(key)
}
function createQuiz(key){
 let pool=meta.cards,list=[],title='章节练习',mock=key==='mock',single=key==='single',nv=key==='nv';
 if(mock||single){
  if(single)pool=pool.filter(x=>!x.multi);
  let n=Number($('nvCount')?.value??2);
  let main=pool.filter(x=>x.c<16),videos=pool.filter(x=>x.c>=16);
  for(const x of [1,2,3,4,5,6,7,8,9,10,11])list.push(shuffle(main.filter(v=>v.c===x))[0]);
  list.push(...shuffle(main.filter(x=>!list.includes(x))).slice(0,50-n-list.length));
  if(n){let chapters=shuffle([16,17,18,19,20,21,22,23]);if(n>1)chapters=[23,...chapters.filter(c=>c!==23)];for(const c of chapters.slice(0,n))list.push(shuffle(videos.filter(x=>x.c===c))[0]);list.push(...shuffle(videos.filter(v=>!list.includes(v))).slice(0,50-list.length))}
  title=single?'50 题单选模拟':'50 题混合模拟'
 }else if(nv){list=pool.filter(v=>v.c>=16);title='NVIDIA 专项'}
 else if(key==='wrong'){list=pool.filter(v=>wrong.includes(v.id));title='错题重练'}
 else if(key==='stars'){list=pool.filter(v=>saves.includes(v.id));title='收藏练习'}
 else if(key.startsWith('c')){list=pool.filter(v=>v.id===key);title='单题练习'}
 else{list=pool.filter(v=>v.c==key);title=meta.chapters[+key]}
 if(!list.length){tell('暂无可练习的题目');return}
 exam={list:shuffle(list.map(x=>x.id)),title,pos:0,picks:{},marks:[],orders:{},seen:{},mock:mock||single,over:false,start:Date.now()};
 for(const id of exam.list)exam.orders[id]=shuffle([0,1,2,3]);
 saveExam();view('practice')
}
function saveExam(){storage.put('exam',exam)}
function flipped(v){
 let order=exam.orders[v.id];
 return {...v,opts:order.map(x=>v.opts[x]),answer:order.map((x,i)=>v.answer.includes(letter[x])?letter[i]:'').join('')}
}
let pastPos=storage.get('pastPos',0),pastLang=0,pastChosen='',pastReveal=false,oldItem=null;
async function seePast(i,lang=0,retain=false){
 const seq=++loading;if(i<0||i>=meta.past.length)return;
 const r=await api('item',{id:meta.past[i]});
 if(seq!==loading||mode!=='practice')return;
 if(!retain){pastChosen='';pastReveal=false}
 oldItem=r;pastPos=i;storage.put('pastPos',i);pastLang=lang<r.variants.length?lang:0;
 paintPast()
}
function paintPast(){
 const r=oldItem,i=pastPos,n=meta.past.length,x=r.variants[pastLang],l=x.answer.length>1;
 const v={...r,answer:x.answer,q:x.q,opts:x.options,multi:l};
 const body=$('practice');
 const group=r.pre?'<details open><summary>共用条件</summary>'+bodytext(r.pre)+'</details>':'';
 body.innerHTML='<div class="lead apart"><div><h1>2025 原题自测</h1><small>保留原题顺序，仅与资料答案对照，独立于模拟卷评分。</small></div><button id="leavePast">返回练习首页</button></div><div class="panel"><div class="apart"><div class="line">'+badge((i+1)+' / '+n)+badge(l?'多选':'单选','blue')+badge('题库摘录 '+r.p,'gray')+(r.warn?badge('有核对说明','gold'):'')+'</div><div class="line">'+(r.variants.length>1?'<button id="langPast">'+(pastLang?'中文题面':'英文题面')+'</button>':'')+'<select aria-label="跳至原题" id="pastSelect">'+meta.past.map((id,j)=>'<option value="'+j+'" '+(i===j?'selected':'')+'>第 '+(j+1)+' 题</option>').join('')+'</select></div></div>'+group+pics(v)+'<div class="para space"><strong>'+esc(x.q)+'</strong></div>'+opts(v,pastChosen,pastReveal,!pastReveal).replaceAll('data-opt=','data-pastoption=')+
 (pastReveal?'<div class="explain"><b>资料给出的选择为 '+esc(x.answer)+'</b>　'+(pastChosen?(pastChosen===x.answer?'与所选一致':'你选了 '+pastChosen):'')+'<p>'+esc([...x.answer].map(k=>x.options[letter.indexOf(k)]).join('、'))+'</p></div>'+(r.warn?'<div class="alert">'+esc(r.warn)+'</div>':'')+'<details><summary>展开原题和解析</summary>'+bodytext(r.body)+'</details>'+related(r)+'<div class="line">'+button(r.id,'打开原始摘录')+'<button id="retryPast">重做此题</button></div>':'')+
 '<div class="apart foot"><button id="previousPast" '+(i?'':'disabled')+'>← 上一题</button><div class="line">'+(!pastReveal?'<button id="revealPast" class="primary">核对资料答案</button>':'')+'<button id="nextPast">'+(i+1<n?'下一题 →':'回到第 1 题')+'</button></div></div></div>';
 $('leavePast').onclick=()=>{oldItem=null;lobby()};
 const open=i=>{window.scrollTo(0,0);seePast(i,pastLang)};
 $('pastSelect').onchange=e=>open(+e.target.value);
 $('previousPast').onclick=()=>open(i-1);$('nextPast').onclick=()=>open((i+1)%n);
 if($('langPast'))$('langPast').onclick=()=>seePast(i,1-pastLang,true);
 if($('retryPast'))$('retryPast').onclick=()=>seePast(i,pastLang);
 if($('revealPast'))$('revealPast').onclick=()=>{pastReveal=true;paintPast()};
 all('[data-pastoption]').forEach(b=>b.onclick=()=>{const k=b.dataset.pastoption;pastChosen=l?toggle([...pastChosen],k).sort().join(''):k;paintPast()})
}
function lobby(){
 oldItem=null;
 let counts=Array.from(new Set(meta.cards.map(v=>v.c))).sort((a,b)=>a-b);
 $('practice').innerHTML='<div class="lead"><h1>选择题练习</h1><p>自编题库按考点组织，支持单选、多选与反向题。往年原资料单独保留供核对。</p></div><div class="grid"><div class="panel box accents"><h3>50 题模拟</h3><p>覆盖全部 11 份课件。整卷交卷后显示解析，多选题需全部选对。</p><label>NVIDIA 题数　<select id="nvCount">'+[0,1,2,3,4,5,8,10].map(n=>'<option '+(n===2?'selected':'')+' value="'+n+'">'+n+' 题</option>').join('')+'</select></label><div class="line"><button class="primary" data-drill="mock">单选 + 多选</button><button data-drill="single">仅单选</button></div></div><div class="panel box"><h3>错题与收藏</h3><div class="stats">'+wrong.length+' 道错题</div><p>答对后自动移出错题。记录保存在当前浏览器，考试与复习入口各自独立。</p><div class="line"><button data-drill="wrong">重练错题</button><button data-drill="stars">练习已收藏考点</button></div></div><div class="panel box"><h3>NVIDIA 专项</h3><div class="stats">69 题</div><p>覆盖每一段录像和 Jetson 补充材料。分节练习可以逐题查看解析。</p><button data-drill="nv">开始专项练习</button></div><div class="panel box"><h3>2025 原题自测</h3><div class="stats">'+meta.past.length+' 题</div><p>可切换中英文题面，对照资料答案，查看原文和核对说明。</p><button data-past="1">进入原题自测</button></div></div><div class="panel section"><h3>按章练习</h3><div class="line">'+counts.map(n=>'<button data-drill="'+n+'" class="chapter">'+esc(meta.chapters[n])+'　'+meta.cards.filter(x=>x.c===n).length+'</button>').join('')+'</div></div>'
}
async function practice(){
 const me=++loading;if(!exam)return lobby();
 let E=exam,i=E.pos,id=E.list[i],n=E.list.length;
 let v=flipped(await api('item',{id}));if(me!==loading||exam!==E)return;
 let p=E.picks[id]||'',reveal=Boolean(E.over||E.seen[id]),right=p===v.answer;
 let remaining=E.list.filter(k=>!E.picks[k]).length;
 let grid=E.list.map((k,j)=>'<button data-jump="'+j+'" class="num '+(j===i?'on ':'')+(E.marks.includes(k)?'marked ':'')+(E.over||E.seen[k]?(E.seen[k]==='good'?'good':'miss'):E.picks[k]?'done':'')+'">'+(j+1)+'</button>').join('');
 let head='<div class="lead apart"><div><h1>'+esc(E.title)+'</h1><small>'+(E.over?'已交卷 · 用时 '+clock(E.time)+' · '+E.score+' / '+n+' 题正确':'已作答 '+(n-remaining)+' / '+n+'　标记 '+E.marks.length+'　用时 <span id="watch">'+clock(Math.floor((Date.now()-E.start)/1000))+'</span>')+'</small></div><button id="end">'+(E.over?'返回练习首页':'结束本组')+'</button></div>';
 let foot='<div class="apart foot"><button data-jump="'+(i-1)+'" '+(!i?'disabled':'')+'>← 上一题</button><div class="line">'+(!E.mock&&!reveal?'<button class="primary" id="check">查看解析</button>':'')+(i<n-1?'<button data-jump="'+(i+1)+'" class="primary">下一题 →</button>':!E.over?'<button class="primary" id="final">交卷</button>':'')+'</div></div>';
 $('practice').innerHTML=head+'<div class="cols"><aside class="panel"><div class="panel">'+(E.over?'<div class="stats">'+Math.round(E.score*100/n)+' 分</div>':'<b>答题卡</b>')+'<div class="sheet">'+grid+'</div><small>'+(E.over?'绿色为正确，红色为答错或漏答。':'蓝色已作答，橙色边框为标记。')+'</small><div class="line space">'+(E.over?'<button data-drill="wrong">重练错题</button>':'<button id="finish" class="primary">交卷评分</button><button id="todo">找未答</button>')+'</div></div></aside><article class="panel"><div class="apart"><div class="line">'+badge((i+1)+' / '+n)+badge(v.multi?'多选':'单选','blue')+(v.negative?badge('选错误项','gold'):'')+'</div><button id="flag">'+(E.marks.includes(id)?'取消标记':'标记此题')+'</button></div><h2 class="space">'+esc(v.q)+'</h2>'+opts(v,p,reveal,!reveal)+(reveal?'<strong class="'+(right?'ok':'bad')+'">'+(right?'回答正确':p?'你的选择为 '+p:'未作答')+'</strong>'+explanation(v)+'<small>'+esc(v.source)+'</small><div class="line">'+button(id,'打开考点和依据')+'<button data-star="'+id+'">'+(saves.includes(id)?'★ 已收藏':'☆ 收藏')+'</button></div>'+related(v):'')+foot+'</article></div>';
 if($('finish'))$('finish').onclick=finish;
 if($('final'))$('final').onclick=finish;
 if($('todo'))$('todo').onclick=()=>{let j=E.list.findIndex(k=>!E.picks[k]);if(j<0)return tell('已全部作答');jump(j)};
 if($('check'))$('check').onclick=()=>{if(!p)return tell('请先选择答案');mark(id,right);saveExam();practice()};
 $('flag').onclick=()=>{E.marks=toggle(E.marks,id);saveExam();practice()};
 $('end').onclick=()=>{const leave=()=>{exam=null;saveExam();lobby()};E.over?leave():promptOK('结束本组练习？','尚未交卷的答案会被清除。只需暂时离开时，直接点击顶部检索即可保留进度。',leave)}
}
function mark(id,right){exam.seen[id]=right?'good':'miss';wrong=wrong.filter(x=>x!==id);if(!right)wrong.push(id);storage.put('wrong',wrong)}
function toggle(a,id){return a.includes(id)?a.filter(x=>x!==id):[...a,id]}
function jump(n){if(!exam||n<0||n>=exam.list.length)return;exam.pos=n;saveExam();practice()}
function pick(l){if(!exam||exam.over)return;let id=exam.list[exam.pos];if(exam.seen[id])return;
 const v=meta.cards.find(x=>x.id===id);if(!v||!['A','B','C','D'].includes(l))return;
 exam.picks[id]=v.multi?toggle([...(exam.picks[id]||'')],l).sort().join(''):l;saveExam();practice()
}
function finish(){
 const E=exam;if(!E||E.over)return;
 promptOK('确认交卷？','未答 '+E.list.filter(k=>!E.picks[k]).length+' 题，标记 '+E.marks.length+' 题。未答和漏选均计为错误。',async()=>{
  E.time=Math.floor((Date.now()-E.start)/1000);let score=0;
  for(let i=0;i<E.list.length;i+=6){
   const rows=await Promise.all(E.list.slice(i,i+6).map(id=>api('item',{id})));if(exam!==E)return;
   for(const v of rows){let right=flipped(v).answer===E.picks[v.id];mark(v.id,right);if(right)score++}
  }
  E.score=score;E.over=true;E.pos=Math.max(0,E.list.findIndex(x=>E.seen[x]!=='good'));saveExam();practice()
 })
}
function setupHome(){
 $('settings').hidden=file;
 $('summary').textContent='本机资料　'+meta.stats['课件']+' 页课件　·　'+meta.stats['考点']+' 道自编题　·　'+meta.stats['2025']+' 条往年摘录　·　7 段录像';
}
document.addEventListener('click',async e=>{
 let t=e.target.closest('button');if(!t||t.disabled)return;let d=t.dataset;
 if(d.close)return $(d.close).close();
 if(d.mode)return view(d.mode);
 if(d.id)return goto(d.id);
 if(d.query)return openGroup('',0,d.query);
 if(d.tab!==undefined){kind=d.tab;if(kind==='检索'){$('q').value='';$('chapter').value=0}return search()}
 if(d.past)return seePast(Math.min(pastPos,meta.past.length-1));
 if(d.group)return openGroup('考点',d.group);
 if(d.watch)return openGroup('录像',d.watch);
 if(d.drill||d.single)return startQuiz(d.drill||d.single);
 if(d.jump!==undefined)return jump(+d.jump);
 if(d.opt)return pick(d.opt);
 if(d.old){const v=(await api('item',{id:d.old})).variants[+d.number];$('q').value=v.q+'\n'+v.options.map((x,i)=>letter[i]+'. '+x).join('\n');$('q').focus();$('q').rows=5;return}
 if(d.fill){const v=await api('item',{id:d.fill});$('q').value=v.q+'\n'+v.opts.map((x,i)=>letter[i]+'. '+x).join('\n');$('q').focus();$('q').rows=5;return}
 if(d.star){saves=toggle(saves,d.star);storage.put('favorites',saves);t.textContent=saves.includes(d.star)?'★ 已收藏':'☆ 收藏';return}
 if(d.at){let v=document.querySelector('#detail video'),a=d.at.split(':');v.currentTime=+a[0]*60+ +a[1];v.scrollIntoView({block:'center'});return v.play().catch(err=>{if(err.name!=='AbortError')tell('请点播放器的播放按钮继续。')})}
 if(d.cancel){accept(await api('cancel',{id:d.cancel},true));return}
 if(t.id==='openSheet'&&currentGuide){
  if(guideText!==$('q').value.trim()||guideShared!==($('sharedCtx')?.value||'').trim())return tell('题面已更改，请先重新检索。');
  currentCalc=currentGuide.tool;view('calc');fillFromStem(currentGuide);return
 }
 if(t.classList.contains('copycode')){
  const code=t.closest('.codebox')?.querySelector('code')?.textContent||'';
  if(navigator.clipboard?.writeText){navigator.clipboard.writeText(code).then(()=>tell('已复制代码')).catch(()=>tell('复制失败，请手动选中复制'))}
  else{const ta=document.createElement('textarea');ta.value=code;document.body.append(ta);ta.select();document.execCommand('copy');ta.remove();tell('已复制代码')}
  return
 }
 if(t.id==='forceAsk')return run(true,true);
 if(t.id==='back'&&stack.length)return detail(stack.pop(),false);
});
document.addEventListener('click',e=>{if(e.target.matches('.preview')){$('large').classList.remove('full');$('large').src=e.target.src;$('zoom').showModal()}});
$('large').onclick=e=>e.target.classList.toggle('full');
document.addEventListener('keydown',e=>{
 if(e.isComposing||document.querySelector('dialog[open]'))return;
 if(e.target===$('q')&&e.key==='Enter'&&!e.shiftKey){e.preventDefault();run(!e.ctrlKey);return}
 if(/INPUT|TEXTAREA|SELECT/.test(e.target.tagName))return;
 if(e.key==='/'){e.preventDefault();view('search');$('q').focus();$('q').select()}
 if(mode==='practice'&&!exam&&oldItem&&!e.ctrlKey&&!e.altKey){
  if(letter.includes(e.key.toUpperCase()))document.querySelector('[data-pastoption="'+e.key.toUpperCase()+'"]')?.click();
  if(e.key==='ArrowRight')$('nextPast')?.click();if(e.key==='ArrowLeft')$('previousPast')?.click()
 }
 if(mode==='practice'&&exam&&!e.ctrlKey&&!e.altKey){
  if(['A','B','C','D'].includes(e.key.toUpperCase()))pick(e.key.toUpperCase());
  if(e.key==='ArrowRight')jump(exam.pos+1);if(e.key==='ArrowLeft')jump(exam.pos-1)
 }
});
$('q').addEventListener('input',()=>{$('q').rows=Math.max(2,Math.min(7,$('q').value.split('\n').length))});
function syncCtxBadge(){
 const el=$('sharedCtx'),st=$('ctxStat');if(!el||!st)return;
 const n=el.value.trim().length;st.hidden=!n;if(n)st.textContent='已挂载 '+n+' 字 · KV复用';
}
if($('sharedCtx'))$('sharedCtx').addEventListener('input',syncCtxBadge);
if($('clearCtx'))$('clearCtx').onclick=()=>{if($('sharedCtx')){$('sharedCtx').value='';syncCtxBadge();tell('已清空公共代码上下文')}};
$('go').onclick=e=>run(!e.ctrlKey);$('chapter').onchange=()=>search();$('prev').onclick=()=>{off=Math.max(0,off-24);search(false)};$('next').onclick=()=>{off+=24;search(false)};
$('stop').onclick=()=>promptOK('退出知识库服务？','本次后台检索记录将清空，已保存的练习进度和错题不受影响。',async()=>{await api('stop',{},true);try{sessionStorage.removeItem('gpuQA')}catch{}document.body.innerHTML='<main class="wrap lead"><div class="panel"><h2>服务已退出</h2>可以关闭本页。再次使用时，请重新双击启动程序。</div></main>';meta=null});
async function ready(){
 $('search').hidden=false;$('chapter').innerHTML=meta.chapters.map((x,i)=>'<option value="'+i+'">'+esc(x||'全部章节')+'</option>').join('');
 setupHome();if(!file){
  const r=await api('tasks');historyList=r.history;taskId=r.item?.id||'';
  if(r.item){$('q').value=r.item.q;accept(r)}else if(restored.length){kind='检索'}
 }
 await search();
 if(exam&&exam.list.some(x=>!meta.cards.find(v=>v.id===x)))exam=null;
}
async function boot(){
 if(file){
  $('stop').hidden=$('search').hidden=true;$('go').title='检索本地资料';$('recovery').hidden=false;
  $('pick').onchange=e=>{if(e.target.files[0])localDB(e.target.files[0]).catch(()=>tell('请选择便携包内的 knowledge.sqlite3'))};return
 }
 meta=(await api('info')).meta;await ready();setInterval(poll,1100)
}
setInterval(()=>{if(exam&&$('watch')&&!exam.over)$('watch').textContent=clock(Math.floor((Date.now()-exam.start)/1000))},1000);
boot();
