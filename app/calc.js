'use strict';
let currentCalc=0;
const ceil=Math.ceil,floor=Math.floor,min=Math.min,max=Math.max,round4=n=>Number(n.toFixed(4));
function gcd(a,b){return b?gcd(b,a%b):a}
function requireValid(v,m){if(!v)throw Error(m)}
function picture(w,h,bx,by,ws){
 requireValid(bx*by<=1024&&ws<=128,'块内线程数最多 1024，warp 宽度请填 1–128。');
 const nx=ceil(w/bx),ny=ceil(h/by),wp=ceil(bx*by/ws);
 let div=0,off=0,mixed=[],rw=w%bx,rh=h%by;
 for(let [x,n] of [[bx,nx-(rw?1:0)],[rw,rw?1:0]])for(let [y,m] of [[by,ny-(rh?1:0)],[rh,rh?1:0]]){
  if(!m||!n)continue;
  let d=0,skip=0;
  for(let i=0;i<bx*by;i+=ws){
   let yes=0,no=0;
   for(let j=i;j<min(bx*by,i+ws);j++){if(j%bx<x&&floor(j/bx)<y)yes++;else no++}
   if(yes&&no)d++;
   if(!yes)skip++
  }
  div+=d*m*n;off+=skip*m*n;
  mixed.push('有效区域 '+x+'×'+y+' 的块有 '+(m*n)+' 个，每块混合 '+d+' 组')
 }
 return ['分歧 '+div+' 个 warp　·　总计 '+nx*ny*wp+' 个','Grid = ('+nx+', '+ny+')，每块 '+wp+' 组，总线程 '+nx*ny*bx*by+'，越界 '+(nx*ny*bx*by-w*h)+'。',...mixed,'全无效 '+off+' 组，全有效 '+(nx*ny*wp-div-off)+' 组。末组未分配的 lane 不算分支。']
}
const toolsList=[
 ['二维边界与分歧','仅判断 x < W 且 y < H，x 为最快变化维。按块内真实线程枚举，区分全假和混合。',[['图像宽 W',600],['图像高 H',799],['块宽 Bx',16],['块高 By',16],['Warp 宽度',32]],picture],
 ['SM 驻留与占用率','按整块和整 warp 分配，忽略寄存器及共享内存的硬件分配粒度。没有使用某项资源时该项填 0。',[['每块线程',256],['SM 最大线程',2048],['SM 块上限',32],['SM warp 上限',64],['每线程寄存器个数',60,0],['SM 寄存器个数',65536],['每块共享内存 B',0,0],['SM 共享内存 KiB',96],['SM 个数',80],['Warp 宽度',32]],(t,T,B,W,r,R,s,S,n,w)=>{
  requireValid(t<=1024,'请先核对每块最大线程数，当前限制 1024。');
  let wp=ceil(t/w),caps={'块数':B,'线程':floor(T/t),'warp':floor(W/wp),'寄存器':r?floor(R/(r*t)):Infinity,'共享内存':s?floor(1024*S/s):Infinity};
  let b=min(...Object.values(caps));
  return ['每 SM '+b+' 块　·　'+b*t+' 个线程　·　'+b*wp+' 个 warp','每块 '+wp+' warp，寄存器 '+r*t+' 个，shared '+s+' B。',Object.entries(caps).map(([k,v])=>k+'允许 '+(isFinite(v)?v+' 块':'不限')).join('，'),'最紧限制为 '+Object.keys(caps).filter(k=>caps[k]===b).join('、')+'。','按 warp 占用率 '+round4(100*b*wp/W)+'%，按课件的线程数口径 '+round4(100*b*t/T)+'%。','全部 SM 同时填满这些槽位共需 '+n*b+' 块。实际还需考虑其他资源和分配粒度。']
 }],
 ['向量与 Warp','每线程负责一个元素，按最小 grid 启动。末块的有效线程从块内 0 开始。',[['元素数 N',2000],['每块线程 B',512],['Warp 宽度',32]],(n,b,w)=>{
  requireValid(b<=1024&&w<=128,'检查块和 warp 大小。');
  let blocks=ceil(n/b),last=n-(blocks-1)*b,idle=ceil(b/w)*w-b;
  return [blocks+' 块，启动 '+blocks*b+' 个线程，分歧 '+Number(!!(last%w)&&last<b)+' 组','块数 = ceil('+n+'/'+b+') = '+blocks+'。','总 warp = '+blocks+' × ceil('+b+'/'+w+') = '+blocks*ceil(b/w)+'。','每块末 warp 分配 '+(w-idle)+' 个线程，空闲槽位 '+w+' − '+(w-idle)+' = '+idle+' 个。','末块有效 '+last+'，已启动但越界的线程 '+(b-last)+' 个。']
 }],
 ['卷积与 Halo','奇数掩码，等长补零，步长 1，无膨胀，各维等长。输入 tile 包含 halo。',[['维度 D (1–3)',2],['输入边长 N',10],['掩码边长 M',5],['输出 tile 边长 T',12]],(d,n,m,t)=>{
  requireValid(d<=3&&m%2===1&&n>=floor(m/2),'D 取 1–3，M 为奇数且半径不大于 N。');
  let r=floor(m/2),b=t+m-1,a=BigInt(n)*BigInt(m),c=a-BigInt(r)*BigInt(r+1),D=BigInt(d);
  return ['输入 tile 边长 '+b+'　·　平均复用 '+round4((t*m/b)**d)+' 次','半径 r = '+r+'。整张输入外扩的 halo 格数 = (N+2r)ᴰ − Nᴰ = '+(BigInt(n+2*r)**D-BigInt(n)**D)+'。','含补零乘法 = (NM)ᴰ = '+a**D+'。跳过越界后 = [NM−r(r+1)]ᴰ = '+c**D+'。','单独考虑一个内部 tile，输入量 = (T+M−1)ᴰ = '+BigInt(b)**D+'，输出访问量 = (TM)ᴰ = '+(BigInt(t)*BigInt(m))**D+'。','整幅输入和 tile 是两个独立算例。']
 }],
 ['一维卷积逐项计算','输入逗号或空格分隔的数字。默认按课件从左到右、不翻转掩码，越界补零。',[['输入数组','4,1,3,2,3'],['掩码','2,1,4'],['下标 i',0,0],['翻转掩码 0 / 1',0,0]],(a,m,i,f)=>{
  let parse=s=>s.trim().split(/[,，\s]+/).map(x=>{let b=x.split('/').map(Number);return b.length===2?b[0]/b[1]:Number(x)});
  a=parse(a);m=parse(m);
  requireValid(a.every(Number.isFinite)&&m.every(Number.isFinite)&&m.length%2&&i<a.length&&m.length<=101&&a.length<=500&&f<=1,'请输入有限数字，掩码长度须为奇数，检查下标和翻转开关。');
  if(f)m.reverse();let r=floor(m.length/2),out=a.map((_,j)=>m.reduce((s,w,k)=>s+(a[j+k-r]??0)*w,0));
  return ['P['+i+'] = '+round4(out[i]),m.map((x,k)=>'('+(a[i+k-r]??0)+') × ('+round4(x)+')').join(' + '),'输出数组　['+out.map(round4).join(', ')+']']
 }],
 ['Roofline','按十进制 TFLOP/s 和 GB/s。读和写都要计入。可填读写总次数和每次字节数。若只知总字节数，按 1 组填写总量。',[['每线程 FLOP',36],['读写总次数 / 组数',7],['每次 / 每组字节数',4],['峰值 TFLOP/s',4,0.001,true],['峰值 GB/s',600,0.001,true]],(f,n,b,p,g)=>{
  let a=f/(n*b),t=1000*p/g;return [a===t?'位于平衡点':a<t?'内存带宽受限':'计算吞吐受限','算术强度 = '+f+' / ('+n+' × '+b+') = '+round4(a)+' FLOP/B。','机器平衡点 = '+(1000*p)+' / '+g+' = '+round4(t)+' FLOP/B。','性能上界 = min(峰值算力, 强度 × 带宽) = '+round4(min(p*1000,a*g))+' GFLOP/s。']
 }],
 ['Bank 冲突','同一条指令每个 lane 读取一个 32 位字，单端口，每 bank 4 B，同地址读可广播。',[['Bank 数',32],['活跃 lane 数',32],['步长（字）',32,0],['起始字下标',0,0]],(b,w,s,t)=>{
  requireValid(w<=1024&&b<=1024,'lane 与 bank 数不能超过 1024。');
  let seen=Array.from({length:b},()=>new Set()),seq=[];
  for(let i=0;i<w;i++){let a=t+i*s;seen[a%b].add(a);seq.push(a%b)}
  return ['最少服务 '+max(...seen.map(x=>x.size))+' 轮','用到 '+seen.filter(x=>x.size).length+' 个 bank。bank = (起点 + lane × 步长) mod '+b+'。','映射序列　'+seq.slice(0,64).join(' ')+(w>64?' …':''),s===0?'同址读广播。':w===b?'满组时 gcd('+s+', '+b+') = '+gcd(s,b)+'。':'按每个 bank 的不同地址数量取最大值。']
 }],
 ['Burst 与跨段','仅计算固定长度对齐段被覆盖的数量，忽略缓存。段大小使用题设值。',[['连续读取元素数',1024],['每元素字节 B',4],['段长 B',128],['相对段首偏移 B',0,0]],(n,b,s,o)=>{
  requireValid(o<s,'偏移应小于段长。');
  let end=o+n*b-1,c=floor(end/s)+1;return ['覆盖 '+c+' 段，有效载荷 '+n*b+' B','访问区间 ['+o+', '+end+']，段数 = floor('+end+'/'+s+') + 1。','传输 '+c*s+' B，利用率 '+round4(n*b/(c*s)*100)+'%。']
 }],
 ['行列主序与索引','零起算。此处按连续存储计算。若行跨度以字节给出，请使用「Pitch 行跨度与字节偏移」。',[['行数',5],['列数',8],['行号',2,0],['列号',3,0],['每元素字节 B',4]],(m,n,i,j,b)=>{
  requireValid(i<m&&j<n,'下标不能越界。');return ['行主序 '+(i*n+j)+'　·　列主序 '+(j*m+i),'行优先 (行号 × 列数 + 列号) × 元素大小 = '+((i*n+j)*b)+' B。','列优先 (列号 × 行数 + 行号) × 元素大小 = '+((j*m+i)*b)+' B。']
 }],
 ['Triton 与分块','按每 program 一个数据块，向量加允许尾部 mask。单行 Softmax 另按 2 的幂整体覆盖。',[['元素数 / 列数',1000],['BLOCK_SIZE',256],['num_warps',4],['Warp 宽度',32]],(n,b,w,d)=>['向量加启动 '+ceil(n/b)+' 个 program','每个实例 '+w*d+' 个线程。平均每线程负责 '+round4(b/(w*d))+' 个块内位置。','最后一块有效 '+(n-(ceil(n/b)-1)*b)+'，屏蔽 '+(ceil(n/b)*b-n)+' 个。','单块覆盖一行的 Softmax 取 next_power_of_2('+n+') = '+2**ceil(Math.log2(n))+'，越界读补 −∞。']],
 ['矩阵乘法 GEMM','A 为 M×K，B 为 K×N。每块负责 TM×TN 输出，K 每轮推进 TK。',[['M',256],['N',384],['K',256],['TM',128],['TN',128],['TK',64],['输入元素字节数',2]],(m,n,k,a,b,t,z)=>['输出块 '+ceil(m/a)*ceil(n/b)+' 个，K 循环 '+ceil(k/t)+' 轮','Grid(x,y) = ('+ceil(n/b)+', '+ceil(m/a)+')。','每阶段完整 A、B tile 共 ('+a+'×'+t+' + '+t+'×'+b+')×'+z+' = '+(BigInt(a+b)*BigInt(t)*BigInt(z))+' B（'+round4((a+b)*t*z/1024)+' KiB），未算 padding 和双缓冲。',...(a===b&&m%a===0&&n%b===0&&k%t===0?['只计 A、B 输入元素，忽略输出和缓存时，分块读取量是朴素方法的 1/'+a+'。']:[]),'分块独立加载时，A 中每个元素加载 '+ceil(n/b)+' 次，B 中每个元素加载 '+ceil(m/a)+' 次。','按一次 FMA 计 2 FLOP，工作量约 '+(2n*BigInt(m)*BigInt(n)*BigInt(k))+' FLOP。']],
 ['连续寻址归约与分歧','按一维线程块、if (tid < s) 和本轮开始时所有线程均参与判断计算。只统计分支条件不同的 warp。',[['每块线程',1024],['本轮步长 s',16,0],['Warp 宽度',32]],(t,s,w)=>{
  requireValid(t<=1024&&w<=128&&2*s<=t,'请核对块大小、warp 宽度和步长。每轮需要至少 2s 个输入位置。');
  const full=floor(s/w),tail=s%w;
  return ['分歧 '+(tail?1:0)+' 个 warp','满足条件的线程有 '+s+' 个，共 '+full+' 个完整 warp，余 '+tail+' 个线程。',tail?'仅编号 '+full+' 的 warp 有 '+tail+' 个真和 '+(min(w,t-full*w)-tail)+' 个假。':'分界与 warp 边界重合，各组条件一致。']
 }],
 ['三维线程块线性编号','块内从 0 编号，x 变化最快，其次是 y，最后是 z。',[['blockDim.x',16],['blockDim.y',8],['blockDim.z',4],['threadIdx.x',5,0],['threadIdx.y',3,0],['threadIdx.z',2,0]],(a,b,c,x,y,z)=>{
  requireValid(a*b*c<=1024&&c<=64,'请检查线程块大小和 z 维上限。');
  requireValid(x<a&&y<b&&z<c,'线程坐标必须小于对应维度的块大小。');
  return ['块内线性编号 '+(x+a*(y+b*z)),'每层 '+a*b+' 个线程，共 '+a*b*c+' 个线程。',x+' + '+a+' × ('+y+' + '+b+' × '+z+') = '+(x+a*(y+b*z))+'。']
 }],
 ['突发传输与带宽上限','按题目明确给出的传输次数计算。连续访问仅给出段首偏移时，请使用「Burst 与跨段」。',[['活跃线程数',32],['每线程有效字节',4],['一次突发字节',256],['每组独占传输次数',1],['峰值 GB/s',600,0.001,true]],(n,z,b,k,speed)=>{
  const useful=n*z,total=b*k;
  requireValid(useful<=total,'请检查每次传输的长度、传输次数和有效数据量。');
  return ['利用率 '+round4(100*useful/total)+'%　·　有效带宽上限 '+round4(speed*useful/total)+' GB/s','有效数据 '+n+'×'+z+' = '+useful+' B。实际传输 '+k+'×'+b+' = '+total+' B。','带宽上限 '+speed+' × '+useful+' / '+total+' = '+round4(speed*useful/total)+' GB/s。']
 }],
 ['Pitch 行跨度与字节偏移','按行存储，行号与列号都从 0 开始。请确认坐标位于逻辑数组内，行尾填充不能当作有效数据。',[['Pitch（字节）',256],['行号',3,0],['列号',5,0],['每元素字节数',4]],(p,i,j,z)=>{
  requireValid((j+1)*z<=p,'所选元素超出该行的物理跨度，请核对列号和元素大小。');
  return ['字节偏移 '+(i*p+j*z)+' B','行偏移 '+i+' × '+p+' = '+i*p+' B。','列偏移 '+j+' × '+z+' = '+j*z+' B。','Pitch 本身的单位已是字节，仅列号需要乘每元素字节数。']
 }]
];
// A question can ask about the full image OR a tile. Unknown, unrelated
// parameters stay blank while every independently defined result remains live.
function partialResult(i,v){
 let lines=[];
 const [a,b,c,d,e,f,g]=v;
 if(i===3){
  if(!a||a>3||!c||c%2===0)return [];
  const r=(c-1)/2;
  if(b&&b>=r){
   let n=BigInt(b)*BigInt(c),D=BigInt(a);
   lines.push('跳过越界后共 '+(n-BigInt(r)*BigInt(r+1))**D+' 次乘法',
    '计入补零乘法 '+n**D+' 次，整张输入的 halo 元素数为 '+(BigInt(b+2*r)**D-BigInt(b)**D)+'。')
  }
  if(d){const size=d+c-1;lines.push('输入 tile 尺寸 '+Array(a).fill(size).join('×')+'，共 '+BigInt(size)**BigInt(a)+' 个元素。','平均复用 '+round4((d*c/size)**a)+' 次。')}
 }
 if(i===1&&a&&a<=1024&&d&&e!=null&&(!e||f)&&g!=null&&(!g||v[7])&&v[9]){
  const wp=ceil(a/v[9]),caps=[floor(d/wp)];
  if(b)caps.push(floor(b/a));if(c)caps.push(c);
  if(e)caps.push(floor(f/(a*e)));if(g)caps.push(floor(v[7]*1024/g));
  const n=min(...caps);
  lines.push('仅计已填资源，每 SM 最多驻留 '+n+' 块，warp 占用率 '+round4(n*wp*100/d)+'%。');
  if(b)lines.push('线程占用率 '+round4(n*a*100/b)+'%。');
  if(v[8])lines.push('假设未列出的资源没有额外限制，全部 '+v[8]+' 个 SM 同时达到此上限需 '+v[8]*n+' 块。')
 }
 if(i===5&&a&&b&&c){
  lines.push('算术强度 '+round4(a/(b*c))+' FLOP/B，读写共 '+(b*c)+' B。')
 }
 if(i===8&&a&&b&&c!=null&&c<a&&d!=null&&d<b){
  lines.push('行主序下标 '+(c*b+d)+'，列主序下标 '+(d*a+c)+'。')
 }
 if(i===9){
  if(a&&!b)lines.push('Softmax 单块覆盖一行，块长至少取 '+2**ceil(Math.log2(a))+'。')
  if(a&&b)lines.push('分块向量加需要 '+ceil(a/b)+' 个 program。','末块有效 '+(a-(ceil(a/b)-1)*b)+' 个元素，屏蔽 '+(ceil(a/b)*b-a)+' 个。')
  if(c&&d)lines.push('每个实例 '+c*d+' 个线程。'+(b?'平均每线程负责 '+round4(b/(c*d))+' 个块内位置。':''))
 }
 if(i===10){
  if(a&&b&&d&&e)lines.push('输出块数 '+ceil(a/d)*ceil(b/e)+'，grid(x,y) = ('+ceil(b/e)+', '+ceil(a/d)+')。')
  if(c&&f)lines.push('K 循环 '+ceil(c/f)+' 轮。')
  if(d&&e&&f&&g)lines.push('单阶段 A、B 输入 tile 共 '+BigInt(d+e)*BigInt(f)*BigInt(g)+' B，不计 padding 或双缓冲。')
  if(a&&b&&d&&e)lines.push('分块独立加载时，A 中每个元素加载 '+ceil(b/e)+' 次，B 中每个元素加载 '+ceil(a/d)+' 次。')
  if(a&&b&&c)lines.push('按一次 FMA 计 2 FLOP，工作量约 '+(2n*BigInt(a)*BigInt(b)*BigInt(c))+' FLOP。')
 }
 return lines
}
function calculator(){
 let [title,desc,fields,fn]=toolsList[currentCalc],box=document.getElementById('calc');
 box.innerHTML='<div class="lead"><h1>公式计算</h1><p>直接改条件即可复算，全程在本机执行。</p></div><div class="cols"><aside class="panel">'+toolsList.map((x,i)=>'<button data-tool="'+i+'" class="hit '+(i===currentCalc?'active':'')+'">'+pad(i+1)+'　'+x[0]+'</button>').join('')+'</aside><article class="panel"><h2>'+title+'</h2><p class="muted">'+desc+'</p><div class="fields">'+fields.map(([name,d,m=1,float])=>'<label>'+name+'<input maxlength="1200" '+(typeof d==='number'?'type="number" min="'+m+'" step="'+(float?'any':1)+'"':'type="text"')+' value="'+d+'"></label>').join('')+'</div><div class="line"><button class="primary" id="calculate">立即复算</button><button id="reset">恢复示例</button></div><div id="result" class="explain"></div></article></div>';
 const render=()=>{let el=document.getElementById('result');try{
  const missing=Array.from(box.querySelectorAll('input')).filter(x=>!x.value.trim());
  let a=Array.from(box.querySelectorAll('input')).map((x,i)=>{
   if(!x.value.trim())return null;
   if(x.type==='text'){requireValid(x.value.trim()!=='','请补全数组。');return x.value;}
   let v=Number(x.value);requireValid(x.value!==''&&Number.isFinite(v)&&v>=(fields[i][2]??1)&&v<=10000000&&(fields[i][3]||Number.isSafeInteger(v)),'请检查输入数字及范围。');return v});
  let out=missing.length?partialResult(currentCalc,a):fn(...a);
  if(missing.length){
   let fields=missing.map(x=>x.parentElement.firstChild.textContent).join('、');
   out.push((out.length?'要计算其余指标，请补充　':'请补充或确认以下字段后复算　')+fields)
  }
  el.innerHTML='<h3>'+esc(out[0])+'</h3>'+out.slice(1).map(x=>'<p>'+esc(x)+'</p>').join('')
 }catch(e){el.textContent=e.message}};
 box.querySelectorAll('[data-tool]').forEach(v=>v.onclick=()=>{currentCalc=+v.dataset.tool;calculator()});
 box.querySelectorAll('input').forEach(x=>x.oninput=render);document.getElementById('reset').onclick=calculator;document.getElementById('calculate').onclick=render;render()
}

function fillFromStem(guide){
 const box=document.getElementById('calc');
 const values=guide.values;
 box.querySelectorAll('.fields input').forEach((field,i)=>{
  const x=values[i];
  field.value=x??'';
  if(x===null||x===undefined){field.placeholder='待补充';field.classList.add('needed')}
  field.addEventListener('input',()=>field.classList.toggle('needed',!field.value.trim()))
 });
 const article=box.querySelector('article');
 const banner=document.createElement('div');banner.className='sheetIntro';
 banner.innerHTML='<div class="line"><button id="sheetBack">← 返回题面</button><b>已按题干带入，请核对假设和单位</b></div>'+
 (guide.why?'<div class="mathproof"><small>原题计算</small>　'+br(guide.why)+'</div>':'')+
 '<small>未识别的字段留空。恢复示例会换回计算器的示例数值。</small>';
 article.insertBefore(banner,article.firstChild);
 document.getElementById('sheetBack').onclick=()=>view('search');
 box.querySelector('#calculate').click();
}
