"""Weighted local retrieval over the independent SQLite collection."""
import sqlite3, collections, json, re, unicodedata, math, functools
from pathlib import Path
import arithmetic, grid_size, cuda_arguments, quant, choice_output
import cuda_trace,gemm_tool
def flat(s):return ' '.join(s.split())
def fold(s):
 s=unicodedata.normalize('NFKC',s).lower().replace('×','x').replace('−','-')
 return re.sub(r'\s+','',s)
def canon(s):
 s=re.sub(r'^\s*(?:\d+(?:\.\d+)*[、.．]\s*|[【\[(（]?(?:单选题?|多选题?)[】\])）]?\s*)','',s)
 return fold(s).strip('.,?!。！？;:')
negative=re.compile(r'不正确|错误的|选错项|不准确|不适用|不对的是|不可能|不一致的是|有误的是|以外|哪一项为假|不包含|错误项|哪.{0,6}错误|不成立|不属于|不符合|不恰当|有误|不合适|不包括|不合理|有问题|可能破坏|哪.{0,4}不能|\b(?:false|incorrect|except|wrong|invalid|not\s+(?:(?:a|an)\s+)?(?:true|correct|valid|appropriate))\b',re.I)
# Select a consecutive answer suffix. Earlier source labels stay in the stem.
_token=r'(?:\(([A-Ha-h])\)|\[([A-Ha-h])\]|([A-Ha-h])[.、:)\]])[ \t]*'
_rows=re.compile(r'^[ \t]*'+_token,re.M)
_inline=re.compile(r'(?:^|(?<=[\s?:;。]))'+_token,re.M)
_tight=re.compile(_token.replace('A-Ha-h','A-H'))
_code=re.compile(r'(?:if|while|switch|for)\s*\(|else\b|[{}]|(?:goto|return)\b|[A-Za-z_]\w*(?:\[[^]\n]+\])?\s*(?:[+*/-]?=[^=]|\+\+|--)[^\n]*;',re.I)
def parse(q):
 s=unicodedata.normalize('NFKC',q)
 for pat in (_rows,_inline,_tight):
  found=list(pat.finditer(s))[-8:]
  def letter(m):return (m[1] or m[2] or m[3]).upper()
  start=next((j for j in range(len(found)-1,-1,-1) if letter(found[j])=='A'),None)
  if start is None:continue
  matches=found[start:]
  if len(matches)<2 or ''.join(map(letter,matches))!='ABCDEFGH'[:len(matches)]:continue
  st=s[:matches[0].start()].strip()
  if not st:continue
  opts=[]
  for i,m in enumerate(matches):
   text=s[m.end():matches[i+1].start() if i+1<len(matches) else len(s)].strip()
   if not text or (m[0].rstrip().endswith(':') and _code.match(text)):break
   opts.append(dict(letter=letter(m),text=text))
  if len(opts)!=len(matches):continue
  return dict(stem=st,options=opts,selectFalse=bool(negative.search(st)),multiple=not bool(re.search('单选|单项选择|只有一个正确|single[- ]choice|choose one',st,re.I)) and bool(re.search('多选|多项选择|哪些|(?:正确|错误|符合要求)的有|不定项|所有正确|全部正确选项|choose all|select all|multiple (?:answers|selections)|all that apply',st,re.I)))
 return None
synonyms="""warp warps 线程束 线程组
block blocks 线程块 cta threadblock
grid 网格 ndrange
simt 单指令多线程
occupancy 占用率 驻留率
divergence divergent 分歧 发散 分叉
coalesced coalescing 合并访问 合并访存
sharedmemory 共享内存 共享存储器
globalmemory 全局内存 全局存储器
localmemory 局部内存 本地内存
unifiedmemory 统一内存 托管内存 managedmemory cudamallocmanaged
pinned 锁页 页锁定 page-locked
bankconflict 存储体冲突 银行冲突
stream 流 stream流
prefetch 预取 cudamemprefetchasync
jetson tegra thor orin 嵌入式
roofline 算术强度 计算强度 计算密度
memorybound 带宽受限 访存受限
tile tiled 瓦片 分块
halo 光环 幽灵单元
convolution 卷积
mask 掩码
burst 突发
reduction 归约 规约
rowmajor 行主序 行优先
columnmajor 列主序 列优先
scoreboard 记分板 计分板
operandcollector 操作数收集器
postdominator post-dominator 后支配
sharedmemory sharedmem shared 共享内存
image 图像 图片 像素 picturekernel
自旋锁 spinlock spin-lock
fma 融合乘加
ftz 非正规数 subnormal
privatememory 线程私有
访存合并 合并访存 合并访问 coalescing
reconvergence 重汇聚 重收敛
寄存器 register registers
scratchpad 暂存存储器
缓存 cache 高速缓存
ulps ulp 舍入误差
sim2real 仿真差距 虚实差距 realitygap
teleoperate 遥操作 摇操
gap〇net gaponet 残差补偿
具身智能 embodiedai
nvidia 英伟达
softmax 软最大
triton 特里顿
matrixmultiplication 矩阵乘法 矩阵乘 gemm
threadidx 线程索引
带宽 bandwidth
"""
common=set('a b c d e for by on is the this that and to which we when are of in as an i x y z will on the if it what does with may can our from how many have statements following should at do which 下列 以下 哪一 哪个 哪些 正确 错误 说法 描述 关于 一个 是否 什么 可以 计算 多少 线程 其中 每个 用于 哪项 题目 选择 答案 解析 所有 进行 下面 情况'.split())
def terms(s):
 s=unicodedata.normalize('NFKC',s.lower())
 tokens=[]
 for t in re.findall(r'[\u4e00-\u9fff]+|[a-z_][a-z0-9_]*|\d+(?:\.\d+)?',s):
  if '\u4e00'<=t[0]<='\u9fff':
   tokens.extend(t[i:i+2] for i in range(len(t)-1))
   if len(t)==1 and t in '流核栈锁块行列':tokens.append(t)
  else:
   t=t.strip('_')
   if t:tokens.append(t)
 return [t for t in tokens if t not in common]
def clipped(v):
 return {k:v[k] for k in ('id','kind','title','source','c','p','sec','video','multi','negative','study_note') if k in v}|{'flag':bool(v.get('warn'))}
def init(path):
 global code_items,course_counts,oldvariants,order,records,meta,counts,index,full,items,quiz,exact,limit,page_topics
 with sqlite3.connect(path) as conn:
  meta=json.loads(conn.execute('select data from meta').fetchone()[0]);records={}
  for id,k,c,t,b,s,info in conn.execute('select * from items'):
   records[id]=dict(id=id,kind=k,c=c,title=t,body=b,source=s,**json.loads(info))
 conn.close()
 oldvariants=collections.defaultdict(list);index=collections.defaultdict(list);full={};items=list(records.values());quiz=[];exact={};limit=len(items)
 for i,v in enumerate(items):
  stem=v.get('q','');s=stem+' '+v['body']+' '+' '.join(v.get('opts',[]))
  extra=v.get('extra','')+' '+v.get('pre','')+' '+v.get('study_note','')
  full[v['id']]=(fold(v['title']),fold(s),fold(extra))
  t=collections.Counter(terms(v['title']+' '+stem));body=collections.Counter(terms(s));ocr=set(terms(extra))
  for x in set(t)|set(body)|ocr:
   index[x].append((i,(min(1,t[x])*1.25+min(1.55,body[x]**.38)+.4*(x in ocr))/(1+len(s)/2700)))
  for vs in v.get('variants',[]):oldvariants[canon(vs['q'])].append((v,vs))
  if v['kind']=='考点':
   quiz.append(v);exact[canon(v['q'])]=v
 counts={x:math.log(1+limit/(1+len(y))) for x,y in index.items()}
 # Keep course-only IDF independent of how many code templates are installed.
 code_items={i for i,v in enumerate(items) if 'cuda_card' in v or 'cann_card' in v}
 course_counts={}
 for term,postings in index.items():
  df=sum(i not in code_items for i,_ in postings)
  if df:course_counts[term]=math.log(1+(limit-len(code_items))/(1+df))
 order={v['id']:i for i,v in enumerate(items)}
 page_topics=sorted((v['topic_order'],v['id'],v['topics']) for v in items if v.get('topics'))
 find.cache_clear()
 meta['cards']=[clipped(v) for v in quiz]
 meta['totals']={str(c):sum(x['c']==c for x in items) for c in range(1,24)}
def alias(q):
 t=fold(q);w=set()
 for s in synonyms.splitlines():
  group=s.split()
  if any((len(a)>=2 and a in t) or t==a for a in group):
   for word in group:w.update(terms(word))
 return w
def allowed(v,kind,c):
 if c and v['c']!=c:return False
 if kind=='专题':return v['c']>=16
 if kind=='核对':return bool(v.get('warn'))
 return not kind or v['kind']==kind
def course_pages(stem,q):
 # Match a complete set of related terms in the stem or in one option. Do not combine
 # unrelated words from different distractors to manufacture an apparent match.
 head=fold(stem)
 ch=parse(q)
 parts=[head+fold(x['text']) for x in ch['options']] if ch else []
 matching=[]
 for rank,key,groups in page_topics:
  def fits(s):return any(all(token in s for token in tokens) for tokens in groups)
  if fits(head):matching.append((0,rank,key))
  elif any(fits(part) for part in parts):matching.append((1,rank,key))
 return [key for _,_,key in sorted(matching)]
def topic_groups(stem):
 t=fold(stem)
 out=[]
 def add(*keys):out.append(keys)
 if re.search('gaponet|sim-?to-?real|sim2real|仿真差距',t):
  if 'gaponet' in t:add('c5-35','c5-34','c5-36')
  if re.search('系统辨识|误差|测量|差距',t):add('c5-32','guide4','c5-28')
 if re.search('cudagetlasterror|cudapeekatlasterror|异步.{0,8}错误|核函数.{0,5}(?:异步|启动).{0,8}(?:检查|错误)|启动错误|执行期错误',t):add('c1-24','p6-58')
 elif re.search('函数限定符|函数执行空间|functionqualifier|__global__|__host__|核函数.{0,6}返回|__device__',t) and not re.search('动态并行|dynamicparallelism',t):add('c1-25','p4-46')
 if re.search('分歧|发散|diverg',t) and re.search('图像|图片|像素|边界|宽.{0,16}高|picturekernel|image|二维|[0-9]x[0-9]',t):
  if not re.search('归约|规约|reduction|卷积|convolution',t):add('c2-3','c2-4','c2-2','c2-5','c2-1')
 if re.search(r'操作数收集|operandcollector|operandcollection',t):add('c3-29','p9-113','p3-53','c3-27')
 if re.search('localmemory|局部内存|本地内存',t) and not re.search('opencl|workgroup|work-group',t):
  add('c1-35','p3-99','p3-94')
 if 'opencl' in t and re.search('local|private|局部|私有|共享',t):add('c2-39','c1-35','c2-40')
 if re.search('后支配|post-?dominat|ipdom|重汇聚|reconverg',t):add('c3-17','c3-18','p9-25')
 if re.search('行主序|行优先|row-?major|列主序|列优先|column-?major',t) and not re.search('cublas|cusolver',t):add('c1-30','c2-9','c2-10','c1-29')
 if re.search('合并访存|合并访问|coalesc',t) and re.search('向量加|vectoradd|每个?线程.{0,8}元素',t):add('c2-10','c2-9')
 if re.search('cudamalloc(?!managed|host|async|pitch)',t):add('c1-22','p4-17','p4-18')
 if re.search('roofline|算术强度|计算强度',t):add('c4-16','p13-18')
 if re.search('softmax|next_power_of_2',t):add('c3-4','c3-3','p8-14')
 if re.search('spin-?lock|自旋锁',t):add('c3-20','c3-18')
 if 'tf32' in t and re.search('fp16|bf16|fp32|指数|尾数|精度|位宽',t):
  add('c1-20','p3-75','p3-77')
 elif re.search('bf16|bfloat16',t) and not re.search('roofline|算术强度|flop/',t):
  add('p3-75','c2-22','c2-23')
 elif re.search('浮点|精度|floatingpoint|fma',t) and not re.search('roofline|算术强度|flop/',t):add('c2-24','c2-22','c2-23')
 if 'sm' in t and re.search('驻留|occupancy|占用率|寄存器数|resident',t):add('c1-40','c1-39','c3-6','p4-118')
 if re.search('卷积|convolution|halo|光环',t):
  if re.search('跳过|忽略|无效|越界|乘法|multiplication',t):add(*(['c2-15','c2-14'] if re.search('二维|2d',t) else ['c2-14','c2-15']))
  if re.search('输入块|输入tile|inputtile|输入瓦片',t):add('c2-16','c2-17','c2-19')
 if re.search('bank|存储体',t) and re.search('冲突|共享|步长|conflict',t) and not re.search('寄存器|register',t):add('c4-2','c4-4','c4-3')
 if re.search('跨段|偏移|offset|对齐段',t) and re.search('段|burst|字节段|segment',t):add('c2-8','c2-7')
 if re.search('thor|orin|jetson|tegra|嵌入式',t) and re.search('托管|内存|memory|缓存|prefetch|预取|dram|managedaccess',t):
  if re.search(r'(?:cma|concurrentmanagedaccess)(?:为|=|是)?0|streamattach',t):add('c6-20','c6-21','c6-19')
  elif re.search(r'(?:cma|concurrentmanagedaccess)(?:为|=|是)?1|uvm',t):add('c6-22','c6-19','c6-23')
  elif re.search('pinned|零拷贝|锁页|zero-?copy',t):add('c6-24','c6-23','c6-19')
  elif re.search('一致性|coheren',t):add('c6-18','c6-23','c6-19')
  else:add('c6-19','c6-18','c6-25')
 return out
@functools.lru_cache(220)
def find(q,kind='',c=0,course_only=False):
 weights_by_term=course_counts if course_only else counts
 q=q.strip()
 p=re.fullmatch(r'(?:第)?(01?|0?[1-9]|10|11|13|14|2023|2025)(?:周)?\s*[:：pP页]\s*(\d{1,3})',q)
 if p:
  n=int(p[1]);n={10:9,11:10,13:11,14:11,2023:12,2025:13}.get(n,n)
  k='p%d-%d'%(n,int(p[2]));return [k] if k in records else []
 if not q:
  out=[v for i,v in enumerate(items) if (not course_only or i not in code_items) and allowed(v,kind,c)]
  if not c:
   popular=['c6-19','c6-20','c6-22','c2-4','c1-22','c3-5','c4-2','c1-41','c2-16','c3-20','c6-6','c5-36']
   out.sort(key=lambda v:popular.index(v['id']) if v['id'] in popular else (30 if v['kind']=='考点' else 40))
  return [v['id'] for v in out]
 ch=parse(q);stem=ch['stem'] if ch else q
 t=canon(stem);a=set(terms(stem));opts=set(terms(q))-a;related=alias(q)-a-opts
 weights={**dict.fromkeys(related,.27),**dict.fromkeys(opts,.54),**dict.fromkeys(a,1)}
 scores=collections.defaultdict(float)
 for x,wt in sorted(weights.items(),key=lambda kv:(-weights_by_term.get(kv[0],0)*kv[1],kv[0]))[:110]:
  if x not in weights_by_term:continue
  w=wt*weights_by_term[x]
  for i,b in index[x]:scores[i]+=b*w
 for i,v in enumerate(items):
  if (course_only and i in code_items) or not allowed(v,kind,c):scores.pop(i,None);continue
  title,body,extra=full[v['id']]
  boost=(34 if t in title else 25 if t in body else 17 if t in extra else 0) if t else 0
  if not boost and i not in scores:continue
  scores[i]=(scores[i]+boost)*{'考点':1.36,'2025':(.80 if ch else 1.03),'录像':.90}.get(v['kind'],1)
  if v.get('q') and canon(v['q'])==t:scores[i]+=10000
  if v['kind']=='2025' and any(canon(x['q'])==t for x in v.get('variants',[])):scores[i]+=3000
  if v['kind']=='2025' and len(t)>16 and t in body:scores[i]+=500
  if v['c']>=16 and re.search('英伟达|nvidia|录像|视频|thor|orin|jetson|tegra|嵌入式',q,re.I):scores[i]*=1.5
 # Promote direct course concepts and bilingual topic matches.
 topics=[('warpdivergence|controldivergence|分支发散|线程束分歧|分支分歧',['c2-2','c2-3','c2-4','c3-18']),('统一内存|unifiedmemory|managedmemory',['c2-30','c2-31']),('嵌入式|thor|orin|jetson|tegra',['c6-19','c6-25','c6-20','c6-22']),('occupancy|占用率',['c1-40','c3-6','w1067']),('^simt$|^simt栈$',['c3-18','c3-20']),('bankconflict|bank冲突|存储体冲突',['c4-2','c4-3','c4-4']),('卷积|convolution',['c2-11','c2-14','c2-16']),('opencllocal',['c2-39']),('triton',['c3-1','c3-4','c3-5']),('roofline|算术强度|计算强度',['c4-16'])]
 for pattern,keys in topics:
  if re.search(pattern,t):
   for pos,key in enumerate(keys):
    i=order[key]
    if allowed(items[i],kind,c):scores[i]+=max(5,20-3*pos) if len(t)<45 else 4

 # Combine independent concept matches. Questions with long stems would otherwise
 # drown out a fixed additive boost. Exact stem hits retain their higher priority.
 strength=min(190,max(38,max((x for x in scores.values() if x<450),default=32)*.90))
 groups=topic_groups(stem)
 for pos,k in enumerate(course_pages(stem,q)):
  i=order[k]
  if allowed(items[i],kind,c):scores[i]+=strength*max(.5,1.2-pos*.1)
 for keys in groups:
  for pos,k in enumerate(keys):
   if k not in order:continue
   i=order[k]
   if allowed(items[i],kind,c):scores[i]+=strength*max(.4,1-.12*pos)
 if groups and re.search('图像|图片|像素|picturekernel|二维边界|\\d+x\\d+',t) and re.search('分歧|发散|diverg',t) and not re.search('归约|规约|reduction',t):
  for i in list(scores):
   if scores[i]<450 and re.search('归约|规约|reduction',full[items[i]['id']][0]):scores[i]*=.18
 if not scores:return []
 top=max(scores.values());threshold=min(top*.09,5.0)
 return [items[i]['id'] for i in sorted(scores,key=lambda i:(-scores[i],i)) if scores[i]>=threshold]
def query(d):
 q=d.get('q','');c=int(d.get('c',0));kind=d.get('kind','');off=max(0,int(d.get('offset',0)))
 hits=find(q,kind,c);ch=parse(q)
 if ch:
  for x in ch['options']:
   text=x['text'];tokens=set(terms(text))
   if not any(len(t)>1 and not t.isnumeric() for t in tokens):continue
   def useful(k):
    v=records[k]
    return v['kind'] not in ('2023','2025') and (not v.get('q') or canon(v['q'])!=canon(ch['stem']))
   suggested=[k for k in find(text,'',c)[:30] if useful(k)]
   priority=[k for k in suggested if k in hits[:25]]
   options=list(dict.fromkeys(priority+suggested))
   if options:
    first=records[options[0]]
    x['refs']=[clipped(first)]
    nxt=next((k for k in first.get('links',[]) if records[k]['kind'] in ('课件','录像')),None)
    if not nxt and len(options)>1:nxt=options[1]
    if nxt:x['refs'].append(clipped(records[nxt]))
 rule=solve(ch,hits) if ch else None
 guide=quant.describe(ch['stem'] if ch else q)[0] if q and not (rule and rule.get('code')) else None
 return dict(guide=guide,total=len(hits),items=[clipped(records[x]) for x in hits[off:off+24]],choice=ch,rule=rule)
def literal(x):return re.sub(r'\s+','',unicodedata.normalize('NFKC',x).replace('×','x')).rstrip(';。')
def solve(ch,hits):
 if not ch:return
 v=exact.get(canon(ch['stem']))
 if v:
  opts=[literal(x) for x in v['opts']];given=[literal(x['text']) for x in ch['options']]
  if sorted(given)==sorted(opts) and len(set(opts))==len(opts):
   pick=''.join('ABCDEFGH'[i] for i,x in enumerate(given) if 'ABCDEFGH'[opts.index(x)] in v['answer'])
   return dict(pick=pick,mode='同题核对 · 已按选项内容重排',answer='建议选择 '+pick+'\n'+v['body'],ref=v['id'])
 for reference,vs in oldvariants.get(canon(ch['stem']),[]):
  opts=list(map(literal,vs['options']));given=[literal(x['text']) for x in ch['options']]
  if sorted(opts)==sorted(given) and len(set(opts))==len(opts):
   pick=''.join('ABCDE'[i] for i,x in enumerate(given) if 'ABCDE'[opts.index(x)] in vs['answer'])
   names='、'.join(o['text'] for o in ch['options'] if o['letter'] in pick)
   reminder=reference.get('warn') or '请核对共用条件与原解析。'
   return dict(mode='2025 原题匹配 · 资料答案，按本次选项重排',pick=pick,answer='资料对应 '+pick+'　'+names+'\n'+reminder,ref=reference['id'])
 checked=cuda_trace.check(ch)
 if checked:return checked
 guide,computed=quant.analyze(ch['stem'],ch)
 if computed:return computed
 # Do not bypass strong unit and scope guards with a less specific numeric fallback.
 if guide and guide['tool'] in (0,1,3,4,5,6,7,8,9,10,11,12,13,14):
  if guide['tool']==1 and not re.search('寄存器|共享内存|register|shared',ch['stem'],re.I) and not guide.get('why'):
   r=grid_size.check(ch)
   if r and r.get('pick') and (ch['multiple'] or len(r['pick'])==1):return r
  if guide['tool']==7 and '利用率' in ch['stem']:return
  if guide['tool'] not in (3,7,8):return
  if not ch['multiple'] and not ch['selectFalse'] and not re.search('偏移量为|偏移量是|元素偏移|行号|多个|对齐|输入块(?:的)?边长',ch['stem']):return
 if guide and guide['tool']==2 and re.search('空闲槽|末尾?个?(?:warp|线程束)|最后(?:一|1)?个?(?:warp|线程束)',fold(ch['stem'])):return
 if guide and guide['tool']==2 and (ch['selectFalse'] or ch['multiple']):
  if all(re.fullmatch(r'[0-9,.]+(?:个?(?:warp|组|线程|块))?',fold(v['text'])) for v in ch['options']):return
 r=arithmetic.evaluate(ch) or grid_size.check(ch) or cuda_arguments.check(ch,[dict(text=records[k]['body']) for k in ('note1','p13-1')])
 if not r and re.search(r'what size|字节数',ch['stem'],re.I) and re.search(r'cudaMalloc\b',ch['stem']) and not re.search(r'first|第一个',ch['stem'],re.I):
  r=cuda_arguments.check({**ch,'stem':ch['stem']+' second argument'},[dict(text=records['note1']['body'])])
 if r and (not r.get('pick') or not ch['multiple'] and len(r['pick'])!=1):return
 if r:
  if r.get('math'):r['answer']+='\n'+r['math']
  return r
def material(v,q,coding=False):
 if coding and v['id'].startswith('cann'):return v['body']
 if v.get('study_note') and (v.get('topics') or parse(q) or v['id'] in ('c2-27','c4-3','c4-4','c4-2','c2-10','c1-32','c4-16','c2-39','c2-32','c1-35')):return v['study_note']
 if v['kind']=='考点':
  facts=[t for l,t in zip('ABCD',v['opts']) if (l in v['answer'])!=v['negative']]
  # Only show true statements from validated cards. No answer letters from example questions.
  return v['title']+'。'+(('例题条件：'+v['q']+' ') if re.search(r'\d',v['body']) and not re.search('cma|jetson|tegra|orin|thor',v['title'],re.I) else '')+v['body']+(' 要点：'+'，'.join(facts)+'。' if facts and not v['negative'] else '')
 if v.get('warn'):return '旧题核对说明：'+v['warn']
 s=flat(v['body'])
 if v['kind'] in ('2025','复习'):
  s='往年题条件，仅供对照。'+re.split(r'答案[：:]',s,1)[0]
 if v['kind']=='录像':s='自动转写需核对。'+s
 if len(s)<45:s+=' 识图文字需复核：'+flat(v['extra'])
 if len(s)>320:
  keys=set(terms(q));ix=max(range(0,len(s),160),key=lambda i:sum(counts.get(x,0) for x in set(terms(s[i:i+245]))&keys))
  s=s[max(0,ix-30):]
 return s
def context(q,c=0,brief=False,max_refs=5):
 hits=find(q,'',c) or find(q)
 ch=parse(q);rule=solve(ch,hits);chosen=[]
 coding=bool(choice_output.explicit_coding(q) or (not ch and choice_output.is_coding(q)))
 multi=bool(ch and ch['multiple'] and not coding)
 brief=bool(brief and ch and not rule and not multi and not coding)
 def take(k):
  if k in records and k not in chosen and (k in hits or not c or c==records[k]['c'] or rule and rule.get('ref')==k):chosen.append(k)
 sheet,calc=quant.describe(ch['stem'] if ch else q)
 if rule:take(rule.get('ref'))
 elif calc and sheet.get('why') and not (ch and ch['selectFalse']):take(calc[3])
 # Keep the tool result separate from untrusted snippets and from the direct answer shortcut.
 gemm=gemm_tool.run(q,ch) if not rule else None
 if gemm:
  for key in gemm['refs']:take(key)
 if coding and re.search(r'cann|ascendc|昇腾|aclnn|aicore|tque|tpipe|datacopypad|aclrt|npu',fold(q)):
  take('cann5');take('cann2');take('cann3');take('cann4')
 if not rule:
  for key in course_pages(ch['stem'] if ch else q,q):take(key)
 # Look at the option topics as well when several concepts share one stem.
 text=fold(q)
 # Cross-topic questions can hinge on a short clause in just one option.
 if ch:
  if re.search('sharedmemory|共享内存',text) and re.search('bank|存储体',text):
   if re.search('same(?:32-bit|32bit)?(?:word|address|location)|同一(?:个)?(?:字|地址)|同址|广播|broadcast',text):
    take('c4-4')
    if re.search('padding|填充',text):take('c4-3')
    if re.search('合并|coalesc',text):take('c2-10')
  if re.search('缓存行|cacheline',text) and re.search('扇区|sector',text) and 'l2' in text:take('p11-82')
  if re.search('皮尔逊|pearson',text) and re.search('偏置|偏移|bias|相关',text):take('c5-29')
  if 'usd' in text and re.search('物理|场景|碰撞|physics',text):take('v2-1440')
  if 'lerobot' in text:
   if re.search('训练清单|导出|去重',text):take('c5-43')
   if re.search('rrf|倒数排名',text):take('c5-42')
   if 'parquet' in text:take('c5-39')
 if ch and ch['multiple']:
  if re.search(r'bank|存储体',text) and re.search(r'padding|填充',text):
   take('c4-3');take('c4-2')
   if re.search('分块|gemm|合并访存',text):take('c2-10')
  if re.search('cuobjdump|nvdisasm',text) and re.search('cudagetlasterror|异步.{0,12}错误',text):
   take('c1-24');take('c4-18');take('c1-10')
 if not ch or coding:
  if 'opencl' in text and 'cuda' in text and re.search(r'local|private|共享|私有|内存模型',text):
   take('c2-39');take('c1-35')
  if 'cudamemcpy' in text and re.search('默认流|defaultstream',text):take('c2-27')
  if re.search('bank|存储体',text) and re.search('广播|broadcast',text):
   take('c4-2');take('c4-4');take('c4-3')
 for k in hits[:2]:take(k)
 # Keep the first two retrieval hits. Reserve room for the most relevant
 # teaching material before pulling in tangential option-only matches.
 stem=ch['stem'] if ch else q
 for group in topic_groups(stem):
  for k in group[:3]:
   if k in hits[:18]:take(k)
 if ch:
  for o in ch['options']:
   if len(terms(o['text']))<2:continue
   extra=find(o['text'],'',c)
   if extra and extra[0] in hits[:12] and records[extra[0]]['kind']!='2025':take(extra[0])
 for k in hits[:6]:
  if records[k]['kind']=='考点':take(k)
 for k in hits[:6]:
  v=records[k]
  if v['kind']=='考点' and v.get('links') and c in (0,v['c']):
   dest=next((a for a in v['links'] if a in hits[:25]),v['links'][0])
   if c in (0,records[dest]['c']):take(dest)
   break
 for k in hits[:15]:take(k)
 refs=[];ctx=[]
 if coding:
  budget=7500;cap=max(max_refs,8);seg_max=4500
 elif multi:
  budget=4800;cap=max(max_refs,10);seg_max=680
 else:
  budget=3600;cap=max(max_refs,8);seg_max=600
 old_count=0;seen=set()
 if rule:
  prefix='本题按选项核对或公式验算得到结果。'+rule['answer'][:370]
  ctx.append(prefix);budget-=len(prefix)+1
 elif sheet and calc and sheet.get('why') and not (ch and ch['selectFalse']):
  prefix='【本机公式参考】'+sheet['why'][:370]+' 仅为题干参数验算，未唯一确定选项。请核对单位、适用假设和每个选项的全部条件。'
  ctx.append(prefix);budget-=len(prefix)+1
 for k in chosen:
  if budget<45 or len(refs)>=cap:break
  v=records[k];old=v['kind']=='2025'
  if old and old_count:continue
  text=material(v,q,coding=coding)
  tag='['+str(len(refs)+1)+'] '
  length=min(seg_max,budget-len(tag)-1)
  if len(text)>length:
   frag=text[:length-1]
   boundary=max(frag.rfind(p) for p in ('\n','。','！','？','. '))
   text=frag[:boundary+1] if boundary>length*.55 else frag+'…'
  if len(text)<12 or fold(text) in seen:continue
  seen.add(fold(text));piece=tag+text
  ctx.append(piece);budget-=len(piece)+1;refs.append(clipped(v))
  if old:old_count+=1
 if ch:
  directive=('多选，逐个核对所有选项，不要漏选。' if ch['multiple'] else '单选，只选最恰当的一项。')+('反向题，要选错误或不符合要求的项。' if ch['selectFalse'] else '按题干要求选择。')
 else:directive='普通提问，直接说明结论、条件和易错点，无需选项字母。'
 spec=dict(labels=''.join(o['letter'] for o in ch['options']),multi=ch['multiple'],negative=ch['selectFalse']) if ch else {}
 return dict(spec=spec,brief=brief,gemm=gemm,context='\n'.join(ctx),sources=refs,rule=rule,directive=directive)
