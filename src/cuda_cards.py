"""Course CUDA code retrieval. Never run the submitted program."""
import re,unicodedata
from functools import lru_cache
import search
from cann_reason import number

def norm(s):
    return unicodedata.normalize('NFKC',s).replace('−','-').replace('`','')
def parts(q,shared):
    ch=search.parse(q)
    stem=norm(ch['stem'] if ch else q)
    rows=[x for x in stem.splitlines() if re.search('[\u4e00-\u9fff]',x) and not x.strip().startswith('//')]
    focus=stem if shared or len(stem)<340 else (rows[-1] if rows else stem[-280:])
    return ch,norm(shared)+'\n'+stem,focus.strip()
def enabled(q,shared=''):
    s=(shared+'\n'+q)[:24000]
    if re.search(r'Ascend\s*C|__aicore__|GM_ADDR|GetBlockIdx|DataCopy|TQue|TBuf|aclnn|aclrt|__vector__|@triton|tl\.program_id|__kernel\s+void|#pragma\s+(?:omp|acc)',s,re.I):return False
    if re.search(r'(?:threadIdx|blockIdx|blockDim|gridDim)\.[xyz]|__global__|__syncthreads|__shfl_|__shared__|<<<[^>\n]+>>>',s):return True
    return bool(re.search(r'CUDA|cuBLAS|cuFFT|cuSOLVER|thrust|WMMA|atomicAdd|cuda\w+|__device__|nvcc|nvcuda',s,re.I) and re.search(r'代码|示例|编程|写出|编写|实现|语法|调用|参数|函数|模板|板子|补全|填空|片段|怎么用|如何用|程序|API|[a-zA-Z_]\w*\s*\(',s,re.I))
def hint(q,shared):
    ch,src,focus=parts(q,shared)
    return 'CUDA '+focus[:430]+'\n'+(' '.join(v['text'] for v in ch['options'])[:260] if ch else '')+'\n'+src[:390]+'\n'+src[-280:]

# Topic cues steer search only, never encode option letters or fixed exam outcomes.
cues=[
('ceil','线程块数|块数量|多少个块|最少启动|最小网格'),
('corner','角块|多少个线程.*(?:写|有效)|块.*有效线程|右下角|实际写回'),
('count','每个线程.*写入|共执行几次|循环次数|每线程.*次数'),
('id','全局编号|全局线程号|块内编号'),
('stride','网格步长|下标序列|最后一次|线程承担|工作量|处理多少项'),
('static','占多少字节|共享内存.*(?:大小|容量|占用)|共享数组.*字节'),
('warp','几个warp|多少个warp|warp数量|空槽'),
('diverge','分歧|发散|真假|混合warp'),('pad','填充列|填充一列|去掉填充'),
('pitch','行距|行跨度|pitch|填充区'),('diff','相邻.*列|相邻.*地址|地址差'),
('transpose','转置后|转置矩阵|一维下标'),('roi','裁剪|翻转|镜像'),
('stridebank','冲突度|bank冲突|几路冲突'),
('loadA','真正从|装入a|装载a|有效读取|有效装入|从a读取'),
('gemmloop','乘法次数|多少次乘法|补零项|最后一轮|公共维'),
('reduce','归约循环|归约.*加法|加法次数|多少次.*加法'),
('reducediv','做加法|归约分歧|活跃warp|归约循环的执行'),
('partial','部分和|part前|part的|part\\['),('pair','两个输入元素|读取两项|读取了两个'),
('histglobal','全局.*atomicadd|全局原子|非空桶'),('hist','hist\\[|桶值|直方图'),
('histshared','两次.*同步|局部桶|局部直方图'),
('haloload','装入循环|共享位置|输入窗口|第二次写'),('halo','halo|补零|被写成0|光环'),
('barrier','屏障|同步点|块级同步|syncthreads'),
('timeline','毫秒|最早|最短时间|多久返回|时间线|耗时'),
('events','事件|流间|等待|跨流'),('graphread','仍能保证|改变顺序|变更|移到|去掉等待'),
('occupancy','占用率|occupancy'),('resident','驻留|资源限制'),
('layout','行主序|列主序|字节偏移|下标换算'),('alloc','cudamalloc|申请设备|分配设备'),
('memcpy','cudamemcpy|拷贝方向|拷回'),('async','异步拷贝|memcpyasync'),
('lda','cublas|lda|gemm参数'),('blas','saxpy|sdot|gemv|blas级别'),('fft','cufft|r2c'),
('wmma','wmma|fragment'),('mma','mma_sync'),('fma','fmaf|融合乘加'),('peer','peeraccess|对等访问'),
('managed','托管内存|统一内存'),('graph','cudagraph'),('dyn','子网格|动态并行'),('scan','前缀和|前缀扫描'),
('coalesce','合并访问|合并读取'),('segments','跨段|多少.*扇区|事务数'),('roof','roofline|算术强度'),
('host','主机端|完整程序|host.*代码')]
def rank(q,shared,hits,c):
    ch,src,f=parts(q,shared)
    compact=lambda s:re.sub(r'\s+','',s.lower())
    f=compact(f)
    opt=compact(' '.join(z['text'] for z in ch['options'])) if ch else ''
    s=compact(src)[:14000]
    writing=not ch and bool(re.search('编写|写出|写一|实现|补全|填空|模板|示例|代码|编程|板子|完整程序|主机端',f))
    boost={}
    def bump(key,n):
        boost[key]=boost.get(key,0)+n
    for k,pat in cues:
        if re.search(pat,f):bump(k,39)
        elif re.search(pat,opt):bump(k,15)
    topics=[
      ('atomicadd','atomic histshared'),('atomicadd.*%|%.*atomicadd','hist histglobal histshared'),
      ('(?:pitch|\\.left|\\.width)','pitch roi xy corner'),
      ('(?:t[il]*e|buf|s)\\[\\w+\\]\\[\\w+\\+1\\]|transpose','transwarp transpose pad'),
      ('(?:>>=1|/=2)','reduce reducediv partial pair'),('(?:2\\*r|halo|smooth|filter1)','halo haloload conv1'),
      ('cudastreamwaitevent','events timeline sync graphread'),
      ('gemm|matmul|sa\\[.*sb\\[','loadA gemmloop reuseAB reuse'),
      ('griddim.x','stride counter'),('dim3','xy corner'),('threadidx.y','rows xy')]
    for pat,keys in topics:
        if re.search(pat,s):
            for k in keys.split():bump(k,12)
    if 'atomicadd' in s and ('局部' in f or 'local' in f):bump('histshared',24)
    if 'griddim.x' in s and re.search('覆盖|步长|不重叠|各写|重复写',f+opt):bump('stride',48)
    if 'events' in boost:bump('sync',13)
    if 'atomicadd' in f and '局部' in f:bump('histshared',25)
    if '转置' in f and '填充' in f:bump('pad',35)
    if 'syncthreads' in f and '两次' in f:bump('reuse',44)
    if 'transwarp' in boost and 'count' in boost:bump('transwarp',40)
    if 'pitch' in boost and '相邻' in f:bump('diff',30)
    if '块数' in f and 'dim3' in s:bump('xy',48)
    if '归约循环' in f and '执行情况' in f:bump('reducediv',28)
    if ch and ch['multiple']:bump('review',14)
    base={v:max(0,15-j*.65) for j,v in enumerate(hits[:24])}
    vals=[]
    for k,v in search.records.items():
        d=v.get('cuda_card')
        if not d or (c and v['c']!=c):continue
        key=k[7:]
        kern=key.startswith('kernel_')
        if (kern or key=='host') and not writing:continue
        tags=[compact(x) for x in d['tags'] if x.lower() not in ('cuda','gpu','代码','api')]
        def points(t):return sum(min(len(a),9) for a in tags if a in t)
        score=boost.get(key,0)+base.get(k,0)+min(33,points(f)*2)+min(12,points(opt))+min(11,points(s))
        if writing and kern and points(f):
            if max((len(a) for a in tags if a in f),default=0)>=3:score+=45
            else:score+=18
        if writing and key=='event_pair' and re.search('两.*流|双流|事件',f):score+=48
        if writing and key=='kernel_add' and '向量加' in f:score+=45
        if writing and key=='kernel_gemm' and '矩阵乘' in f and '朴素' not in f:score+=45
        if writing and key=='kernel_transpose' and '转置' in f:score+=35
        if key=='dyn' and 'child' not in s and not re.search('子网格|动态并行|父网格|子块|dynamicparallelism',s):continue
        if key=='kernel_blur' and re.search('高斯|带权|权重',f):continue
        if key=='host' and not re.search('主机|host|完整程序|拷贝|调用',f):continue
        if writing and key=='host' and '完整程序' in f:score+=60
        if score>6 and (points(s+opt) or boost.get(key) or key.startswith(('kernel_','event_pair','host')) and score>25 or base.get(k,0)>11):vals.append((score,k))
    return [k for _,k in sorted(vals,reverse=True)],writing

# Constant expressions are evaluated by a bounded integer AST reader, never eval/exec.
def literal(s,env):
    return number(re.sub(r'(\w+)\.(\w+)',r'\1_\2',s),env)
def bindings(src):
    env={};dims={};sizes={}
    for name,body in re.findall(r'\bstruct\s+(\w+)\s*\{([^{}]+)\}',src):
        sizes[name]=re.findall(r'\b(?!int\b|unsigned\b|float\b)\w+',body)
    for line in re.sub(r'//[^\n]*','',src).splitlines():
        line=line.strip().rstrip(';')
        m=re.fullmatch(r'(\w+)\s+(\w+)\s*=\s*\{([^{}]+)\}',line)
        if m and m[1] in sizes:
            for k,v in zip(sizes[m[1]],m[3].split(',')):
                x=literal(v,env)
                if x is not None:env[m[2]+'_'+k]=x
        if line.startswith('dim3 '):
            for name,args in re.findall(r'(\w+)\s*\(([^()]+)\)',line):
                values=[literal(z,env) for z in args.split(',')]
                if len(values)==2 and all(values):
                    dims[name]=tuple(values)
                    env[name+'_x'],env[name+'_y']=values
        m=re.fullmatch(r'(?:(?:constexpr|const|static)\s+)*(?:int|unsigned|size_t|uint32_t)\s+(.+)',line)
        if m:
            for decl in m[1].split(','):
                a=re.fullmatch(r'\s*(\w+)\s*=\s*(.+)',decl)
                if not a:continue
                n=literal(a[2],env)
                if n is not None:env[a[1]]=n
    return env,dims
def stride_coverage(s,env,args,G,B):
    """Prove coverage for one unconditional write in a canonical grid-stride loop."""
    s=s[s.find('__global__'):s.rfind('}')+1]
    if s.count('for(')!=1 or any(x in s for x in ('if(','return;','while(','?','break;','continue;','atomic')):return []
    if s.count(']=')!=1 or s.count('__global__')!=1:return []
    m=re.search(r'for\(int(\w+)=(\w+);\1<(\w+);\1\+=(\w+)\)\{?(\w+)\[\1\]=',s)
    if not m:return []
    j,t,lim,inc,y=m.groups()
    if t+'=blockIdx.x*blockDim.x+threadIdx.x;' not in s:return []
    if not any(inc+'='+expr+';' in s for expr in ('blockDim.x*gridDim.x','gridDim.x*blockDim.x')):return []
    if any(len(re.findall(r'(?:^|[;{(,]|int)'+v+r'[+*/-]?=(?!=)',s))!=1 for v in (t,inc)):return []
    if not s.count('int'+lim+'){')==1:return []
    n=literal(args.split(',')[-1],env)
    if not n or n+G*B>=2**31:return []
    T=G*B
    full,extra=divmod(n,T)
    detail=(f'编号 0 至 {extra-1} 各运行 {full+1} 次，剩余线程各 {full} 次。' if extra else f'全部线程各运行 {full} 次。')
    return [f'合法全局线程号只有 0 到 {T-1}，没有编号 {T} 的线程。{n}={full}×{T}+{extra}，{detail}',
            f'写入覆盖证明：每个有效下标 {j} 只有唯一线程 {t}={j}%{T}，对应轮号为 {j} 整除 {T}。所以数组 {y} 的 [0,{n}) 全部恰好各写一次，没有重叠和遗漏。']

def safeint(s):
    return int(s) if s.isdigit() and len(s)<10 else None
@lru_cache(96)
def trace(raw,focus):
    if len(raw)>15000 or len(focus)>1200 or re.search(r'\d{16,}',raw):return (),None
    if re.search('假定改|更换|变为|假设把|改写|不包括|不含|只计|若|如果|假如|修改|改为|改变|去掉|删除|移到|改成|改用|替换|假设改',focus):return (),None
    source=re.sub(r'/\*.*?\*/|//[^\n]*','',raw,flags=re.S)
    env,dims=bindings(source)
    s=re.sub(r'\s+','',source)
    facts=[];picks=[]
    if re.search(r'\b(?:\w+\.\w+)\s*[+*/-]?=(?!=)',source):return (),None
    if re.search(r'(?<!\w)(?:goto|break|continue|switch)\b|#if',source):return (),None
    launches=re.findall(r'<<<(\w+),(\w+)>>>\(([^();]+)\)',s)
    if len(launches)==1:
        g,b,args=launches[0]
        if g in dims and b in dims:
            nx,ny=dims[g];bx,by=dims[b]
            facts.append(f'启动 {nx}×{ny}={nx*ny} 个线程块，每块 {bx}×{by}={bx*by} 个线程。整数表达式 (n+B-1)/B 已完成向上取整。')
            if re.search('本次启动的线程块数|线程块总数|网格.*多少个线程块|启动了多少个线程块',focus):picks.append(nx*ny)
            roi=re.search(r'if\((\w+)>=(\w+)\.width\|\|(\w+)>=\2\.height\)\{?return;',s)
            xy=re.search(r'块\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)',focus)
            if roi:
                a,box,y=roi.groups()
                W,H=env.get(box+'_width'),env.get(box+'_height')
                if W and H and a+'=blockIdx.x*blockDim.x+threadIdx.x;' in s and y+'=blockIdx.y*blockDim.y+threadIdx.y;' in s:
                    facts.append(f'有效宽×高={W}×{H}。每个输出行只写列 0 至 {W-1}。')
                    if xy and all(len(t)<8 for t in xy.groups()):
                        u,v=map(int,xy.groups())
                        if u<nx and v<ny:
                            C=max(0,min(bx,W-u*bx));R=max(0,min(by,H-v*by))
                            facts.append(f'块原点 ({u*bx},{v*by})，有效列 {C}，有效行 {R}，通过条件 {C}×{R}={C*R} 个线程。')
                            if '写入' in focus and not re.search('字节|每个线程|每个warp|每行|每列',focus,re.I) and s.count('if(')==1 and 'for(' not in s and s.count(']=')==1 and s.count('return;')==1 and 'return;' in roi[0]:picks.append(C*R)
        G,B=literal(g,env),literal(b,env)
        if G and B and G*B<=2**31:
            if 'gridDim.x*blockDim.x' in s or 'blockDim.x*gridDim.x' in s:
                facts.append(f'网格总线程数及一维网格步长为 {G}×{B}={G*B}。')
                facts.extend(stride_coverage(s,env,args,G,B))
            hist=re.search(r'(\w+)=(\w+)\[(\w+)\]%(\w+);atomicAdd\(&(\w+)\[\1\],1u?\);',s)
            if hist:
                _,x,pos,k,local=hist.groups()
                K=literal(k,env);N=literal(args.split(',')[-1],env)
                seq=re.search(r'\b'+x+r'\[i\]\s*(?:等于|=|为)\s*i\s*[。.,，\n]',raw)
                flush=re.search(r'if\((\w+)<'+k+r'\)\{unsigned(\w+)='+local+r'\[\1\];if\(\2!=0\)\{atomicAdd\(&(\w+)\[\1\],\2\);',s)
                if K and N and K<=B and N>=G*B and seq and flush and s.count('__syncthreads();')==2 and s.count('for(')==1 and s.count('if(')==3 and s.count('atomicAdd(')==2 and 'gridDim.x*blockDim.x' in s and 'blockIdx.x*blockDim.x+' in s and 'threadIdx.x' in s:
                    out=flush[3]
                    loop=re.search(r'for\(int'+pos+r'=(\w+);'+pos+r'<(\w+);'+pos+r'\+=(\w+)\)',s)
                    tid=flush[1]
                    zero='if('+tid+'<'+k+'){'+local+'['+tid+']=0;}'
                    if (loop and 'cudaMemset('+out+',0,'+k+'*sizeof(unsigned))' in s and zero in s
                            and tid+'=threadIdx.x;' in s and loop[1]+'=blockIdx.x*blockDim.x+'+tid+';' in s
                            and loop[3]+'=gridDim.x*blockDim.x;' in s and 'int'+loop[2]+'){' in s
                            and 'return;' not in s and s.count(']=')==1):
                        facts.append(f'输入下标 0 至 {N-1} 按模 {K} 分桶，每桶有 {N//K} 项，前 {N%K} 桶各多一项。每块首轮至少覆盖一轮完整余数。若每块每个非空桶更新一次，全局原子次数={G}×{K}={G*K}。')
                        idx=re.search(r'\b'+out+r'\[(\d+)\]',focus)
                        if idx and safeint(idx[1]) is not None and int(idx[1])<K and '值' in focus:picks.append(N//K+(int(idx[1])<N%K))
                        if '全局' in focus and 'atomicAdd' in focus and '多少次' in focus and not re.search('每个块|单个|每块|每线程|每个线程|每个桶|单个桶|第.+块',focus):picks.append(G*K)
    for m in re.finditer(r'for\(int(\w+)=(\w+)/2;\1>0;\1>>=1\)\{if\((\w+)<\1\)\{?(\w+)\[\3\]\+=\4\[\3\+\1\];',s):
        B=literal(m[2],env)
        if B and B<=1024 and not B&(B-1) and s.count('for(')==1 and 'return;' not in s and s.count('+=')<=2:
            ds=[B>>j for j in range(1,B.bit_length())]
            facts.append('若每块有 '+str(B)+' 个线程且块内编号唯一，折半循环每轮做加法的线程数为 '+str(ds)+'，共 '+str(len(ds))+' 轮，整个块加法总数为 '+str(sum(ds))+'。')
            if re.search('每个块|每块|一个块',focus) and '加法' in focus and '归约循环' in focus and '轮' not in focus and len(launches)==1 and launches[0][1]==m[2] and m[3]+'=threadIdx.x;' in s:picks.append(sum(ds))
    if ('转置' in raw or 'transpose' in s) and len(re.findall(r'\bfor\s*\(',source))==2:
        writes=re.findall(r'for\(int(\w+)=0;\1<(\w+);\1\+=(\w+)\)\{([^{}]{1,240})\}',s)
        for j,end,inc,body in writes:
            stop=literal(end,env);step=literal(inc,env)
            w=re.search(r'(\w+)\[\w+\]=\w+\[\w+\]\[\w+\+'+j+r'\];',body)
            if stop and step and w and 'if(' not in body:
                count=(stop+step-1)//step
                facts.append(f'写 {w[1]} 的循环从 0 开始，每次加 {step}，小于 {stop}，每线程每轮写一次，共写 {count} 项。')
                if '每个线程' in focus and '写入' in focus and re.search(r'\b'+w[1]+r'\b',focus) and 'if(' not in s and s.count(w[1]+'[')==1 and 'return;' not in s:picks.append(count)
    # No direct numeric selection on multiple launch sites, alternate control flow
    # or extra state updates outside the supported classroom patterns.
    if re.search(r'\b(?:while|else|switch|break|goto)\b|#(?:define|if)|\+\+[^;]*\[',source):return tuple(facts),None
    if re.search(r'\b(?:grid|block)\.[xyz]\s*[-+*/]?=(?!=)',source):return (),None
    if len(launches)!=1 or s.count('<<<')!=1 or len(picks)!=1 or re.search(r'至少|至多|最大|最少|除去|只考虑|差值|相对|个字节|倍数|每轮|可能|最多|有效线程块|某个|不执行',focus):
        return tuple(facts),None
    return tuple(facts),picks[0]

def analyze(q,shared=''):
    ch,src,f=parts(q,shared)
    if not enabled(q,shared):return [],''
    try:facts,v=trace(src,f)
    except (ValueError,ArithmeticError,TypeError,RecursionError):return [],''
    if re.search(r'每次|其中|翻倍|改动|变更|假如|减少|增加|替换|改成|改为|删去|移除|取代|假设.*改|调换|反过来|不考虑|减半',f):return facts,''
    if v is None or not ch or ch['multiple'] or ch['selectFalse'] or not facts:return facts,''
    options=[norm(o['text']).strip() for o in ch['options']]
    if any(safeint(x) is None for x in options) or options.count(str(v))!=1:return facts,''
    return facts,ch['options'][options.index(str(v))]['letter']


def related(q,shared,hits,c=0):
    ch,src,focus=parts(q,shared)
    # Leave existing formula & MCQ handling in place for text-only questions.
    if ch and not shared and not re.search(r'<<<|__global__|__shared__|threadIdx\.|blockIdx\.|[;{}]',src):return None
    ranked,writing=rank(q,shared,hits,c)
    if not ranked:return None
    facts,_=analyze(q,shared)
    limit=4300 if writing else (1880 if ch and ch['multiple'] else 1500)
    intro=['【CUDA 代码阅读】以本题代码为准。先区分每线程、每块与全网格，再按实际循环、谓词、下标和单位核对。模板只提供方法，不可照搬常量。']
    if facts:intro.append('【代码可核对量】'+' '.join(facts))
    refs=[];used=set()
    def take(k):
        v=search.records.get(k)
        if not v or k in used or (c and c!=v['c']):return
        d=v.get('cuda_card')
        if d:
            text=d['title']+'。'+d['rule']+' '+d['check']+'\n'+d['style']+'：'+d['code']
        elif v['kind']=='考点' and v.get('study_note'):
            text=v['title']+'。'+v['study_note'][:420]
        else:return
        line=f'[{len(refs)+1}] '+text
        if len('\n'.join(intro))+len(line)+1>limit:return
        refs.append(search.clipped(v));intro.append(line);used.add(k)
    for k in ranked[:(6 if writing else (5 if ch and ch['multiple'] else 3))]:take(k)
    if not refs:return None
    for k in ranked[:2]:take(search.records[k]['cuda_card']['ref'])
    spec=dict(labels=''.join(o['letter'] for o in ch['options']),multi=ch['multiple'],negative=ch['selectFalse']) if ch else {}
    return dict(spec=spec,brief=False,gemm=None,context='\n'.join(intro),sources=refs,rule=None,directive='按当前小题的对象和单位作答。')
