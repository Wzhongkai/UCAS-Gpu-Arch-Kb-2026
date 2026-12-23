"""Ascend C course cards. Only read code as text; no user code is run."""
import ast,operator,re,unicodedata
import search
MARK=re.compile(r'Ascend\s*C|\bCANN\b|昇腾|__aicore__|__gm__|__vector__|__cube__|GM_ADDR|TPosition::|QuePosition::|\b(?:TQue|TBuf|TPipe|DataCopy(?:Pad)?|GlobalTensor|LocalTensor|GetBlockIdx|GetBlockNum|SetGlobalBuffer|InitBuffer|DeQue|EnQue|AllocTensor|FreeTensor|aclnn\w*|aclrt\w*|torch_npu|msopgen|MatmulType|TILING_DATA_FIELD_DEF|GET_TILING_DATA|ReduceSum|ReduceMax|ReduceMin|DataCopyExtParams|DataCopyParams|PipeBarrier|TilingFunc|OP_ADD|aclCreateTensor|aclDestroyTensor|SetAtomicAdd|MTE[123])\b',re.I)
def normalized(s):
    return unicodedata.normalize('NFKC',s).replace('−','-').replace('`','')
def enabled(q,shared=''):
    return bool(MARK.search(shared+'\n'+q))
def split(q,shared=''):
    ch=search.parse(q)
    stem=normalized(ch['stem'] if ch else q)
    code=normalized(shared)+'\n'+stem
    lines=[s for s in stem.splitlines() if re.search('[\u4e00-\u9fff]',s) and not s.strip().startswith('//')]
    focus=stem if shared or len(stem)<350 else '\n'.join(lines[-2:])[-320:]
    return ch,code,focus
def tagscore(tags,s):
    s=s.lower().replace(' ','')
    return sum(min(7,len(t)) for t in tags if t.lower().replace(' ','') in s)
signals=[
 ('ub',r'合计分配|总.{0,6}(?:缓冲|字节)|(?:片上|UB|队列|缓冲).{0,18}(?:占用|占多少|字节|容量|大小|空间|分配多少)'),
 ('global',r'全局.{0,6}(?:偏移|下标|起点|位置)|相对原数组|全局起始'),
 ('inverse',r'属于哪个|哪个.{0,3}块负责|整体.*位置|哪个逻辑块'),
 ('bytes',r'字节偏移|相对.{0,8}字节|偏移多少字节'),
 ('trace',r'\w+\[\d+\].{0,8}值|求输出|输出值|最终结果'),
 ('traffic',r'读取.{0,6}(字节|B)|搬运量|传输量|读写量|流量|搬运.{0,6}字节'),
 ('depth',r'队列深度|深度.{0,8}缓冲|连续入队|double.?buffer'),
 ('loop',r'循环.{0,8}(次数|几次|多少次|与搬运)|多少轮|迭代次数'),
 ('lifetime',r'生命周期|释放时机|归还缓冲|何时释放'),
 ('doubleoffset',r'重复偏移|(?:再|还要).{0,7}加.{0,6}(?:start|偏移|基址)|二次偏移'),
 ('capacity',r'最多.{0,10}(?:元素|片长)|最大.{0,6}片长|反求.*UB'),
 ('padin',r'非对齐|DataCopyPad|不足32'),
 ('padout',r'非对齐.{0,8}(?:回写|写回|搬出)|尾片写回'),
 ('phase1',r'GetWorkspaceSize|第一阶段|获取执行器'),('phase2',r'第二阶段|零工作空间|workspace.{0,6}(?:为|=)\s*0'),
 ('full',r'完整.{0,6}(?:代码|核函数|kernel)|编程题|实现.{0,8}核函数|编写.{0,7}算子'),
 ('compute',r'补全.{0,12}Compute|Compute.{0,12}填空|计算阶段'),
 ('modify',r'若改|如果改|若删|去掉|删除|假设改'),
 ('chain',r'复合表达式|先乘后加|\)\s*\*'),('fill',r'填空|横线|补全|填入|缺失'),
 ('tiledef',r'tileNum.{0,16}BUFFER_NUM|BUFFER_NUM.{0,12}tileNum'),
 ('copy',r'DataCopy.{0,12}(?:参数|单位|方向)'),
 ('pitch',r'行跨度|行间距|pitch|填充区'),
 ('tail',r'尾片|最后一片|尾段长度'),('cyclic',r'轮转|循环分配'),
 ('bound',r'按片分配|整片切分|不可整除'),
 ('rem',r'商余|前缀偏移|有余数|余数分配'),('floor',r'floor|起始行'),
 ('mat',r'MatmulType|REGIST_MATMUL_OBJ'),('mmall',r'IterateAll'),
 ('output',r'CopyOut|搬出阶段'),('input',r'CopyIn|搬入阶段'),
 ('scratch',r'\bTBuf\b|暂存区'),('scope',r'哪些|多选')]
def rank(q,shared,hits=(),option='',c=0):
    ch,code,focus=split(q,shared)
    focus+=' '+option
    opts=' '.join(o['text'] for o in ch['options']) if ch else ''
    picks={}
    for name,pat in signals:
        if re.search(pat,focus,re.I):picks[name]=38 if name!='scope' else 18
        elif re.search(pat,opts,re.I):picks[name]=21
    if 'doubleoffset' in picks:picks['doubleoffset']=45
    if 'InitBuffer' in code and 'lifetime' in picks:picks['depth']=21
    if 'global' in picks or 'trace' in picks:picks['inverse']=max(13,picks.get('inverse',0))
    if 'lifetime' in picks:picks['output']=max(15,picks.get('output',0))
    if ('ub' in picks or 'loop' in picks) and 'InitBuffer' in code:picks['depth']=max(14,picks.get('depth',0))
    if re.search(r'(?:编程题|实现|编写)',focus) and not ch:
        for name in ('input','compute','output','equal'):picks.setdefault(name,13)
    base={s:10-i*.4 for i,s in enumerate(hits[:24])}
    scored=[]
    for k,v in search.records.items():
        d=v.get('cann_card')
        if not d or (c and v['c']!=c):continue
        key=k[6:]
        if key=='full' and (ch or 'full' not in picks): continue
        ts=d['tags']
        f=tagscore(ts,focus)
        natural=min(10,tagscore(ts,code))*0.52+min(14,tagscore(ts,opts))*.6
        boost=picks.get(key,0)
        if key.startswith(('vec_','scalar_')) and re.search(r'\b'+key.split('_')[1]+r'\b',focus,re.I):boost+=22
        if key.startswith(('vec_','scalar_')) and re.search(r'\b'+key.split('_')[1]+r'\s*[(<]',code):natural+=11
        if key=='scope' and not (ch and ch['multiple']): continue
        score=boost+min(f,27)+natural+base.get(k,0)
        if (boost or f or natural>0 or base.get(k,0)>=9) and score>3:scored.append((score,k))
    return [k for _,k in sorted(scored,reverse=True)]
# Read bounded, nonnegative integer constants in straightforward C++ examples.
WIDTH={'float':4,'half':2,'int':4,'double':8,'uint8_t':1,'int8_t':1,'uint32_t':4,'int32_t':4,'uint16_t':2,'int16_t':2,'bfloat16_t':2}
def number(raw,env):
    if len(raw)>140:return None
    s=re.sub(r'sizeof\s*\(\s*(\w+)\s*\)',lambda m:str(WIDTH.get(m[1],'unknown')),raw)
    s=re.sub(r'(?<=\d)[uUlL]+\b','',s).strip()
    if not re.fullmatch(r'[\w\s()+*/%\-]+',s) or '**' in s or '//' in s:return None
    def walk(n,depth=0):
        if depth>12:raise ValueError
        if isinstance(n,ast.Constant) and type(n.value)==int:v=n.value
        elif isinstance(n,ast.Name):v=env[n.id]
        elif isinstance(n,ast.BinOp):
            a,b=walk(n.left,depth+1),walk(n.right,depth+1)
            v={ast.Mult:operator.mul,ast.Add:operator.add,ast.Sub:operator.sub,ast.Div:operator.floordiv,ast.Mod:operator.mod}[type(n.op)](a,b)
        else:raise ValueError
        if not 0<=v<=2**40:raise ValueError
        return v
    try:return walk(ast.parse(s,mode='eval').body)
    except (ValueError,SyntaxError,KeyError,ZeroDivisionError,RecursionError,OverflowError):return None
def constants(code):
    env={};seen=set()
    for m in re.finditer(r'\b(?:uint(?:32|64)_t|int(?:32|64)_t|int|unsigned|auto|size_t)\s+([^;{}\n]{1,240});',code):
        for part in m[1].split(','):
            a=re.fullmatch(r'\s*(\w+)\s*=\s*(.+)',part)
            if not a:continue
            name=a[1];v=number(a[2],env)
            if name in seen or v is None:env.pop(name,None)
            else:env[name]=v
            seen.add(name)
    for name in tuple(env):
        if len(re.findall(r'\b'+re.escape(name)+r'\s*(?:[*/+-]?=(?!=)|\+\+|--)',code))!=1:env.pop(name)
    return env
def buffers(code,env):
    calls=re.findall(r'\bInitBuffer\s*\(([^;\n]{1,180})\)\s*;',code)
    if not calls or len(calls)>30 or len(calls)!=len(re.findall(r'\bInitBuffer\s*\(',code)):return None
    entries={}
    for call in calls:
        p=[x.strip() for x in call.split(',')]
        if len(p) not in (2,3) or not re.fullmatch(r'\w+',p[0]) or p[0] in entries:return None
        qty=number(p[1],env) if len(p)==3 else 1
        n=number(p[-1],env)
        if not qty or not n or qty>128:return None
        entries[p[0]]=(qty,n)
    return entries
def unique(pat,text):
    vals=set(int(x) for x in re.findall(pat,text,re.I) if len(x)<13)
    return vals.pop() if len(vals)==1 else None
def arithmetic(code,focus):
    """Collect checkable facts only for matched straight-line course idioms."""
    code=re.sub(r'/\*.*?\*/|//[^\n]*','',code[:18000],flags=re.S)
    facts=[];candidates=[]
    env=constants(code);buf=buffers(code,env)
    if buf:
        total=sum(a*b for a,b in buf.values())
        breakdown=' + '.join(f'{k}({a}×{b})' for k,(a,b) in buf.items())
        facts.append('按列出的 InitBuffer 全部各执行一次，单块显式申请 '+breakdown+f' = {total} B，未计额外对齐。')
        if re.search(r'合计|总共|总计|总大小|总字节|一共|总量',focus) and re.search(r'缓冲|队列|UB',focus,re.I) and not re.search(r'全部逻辑块|所有块|整次启动|仅输入|仅输出|总流量|只计|所有核',focus):
            qcount=unique(r'(\d+)\s*个队列',focus)
            scoped=re.search(r'只.{0,4}队列|队列.{0,4}合计',focus) and len(re.findall(r'\bInitBuffer\s*\(\s*\w+\s*,\s*[^,;]+\);',code))
            if not scoped and all(n%32==0 for _,n in buf.values()) and (not qcount or qcount==len(buf)) and not re.search(r'\b(?:for|if|while)\s*\(',code[:code.rfind('InitBuffer')]):
                candidates.append((total,'B'))
    ps=re.findall(r'(\d{1,9})\s*个?逻辑(?:块|核)',code)+re.findall(r'<<<\s*(\d{1,9})\s*,',code)
    p=int(ps[0]) if len(set(ps))==1 else 0
    m=re.search(r'\b(\w+)\s*=\s*(\w+)\s*/\s*(?:AscendC::)?GetBlockNum\(\)\s*;',code)
    if m and p and m[2] in env and len(re.findall(r'GetBlockNum\s*\(',code))==1:
        n=env[m[2]];L=n//p;var=m[1]
        if not L or n%p or len(re.findall(r'\b'+var+r'\s*[*/+\-]?=(?!=)',code))!=1:return facts,candidates
        facts.append(f'连续均分每块 L={n}÷{p}={L} 个元素，全部块覆盖 [0,{n})。')
        loop=re.search(r'for\s*\(\s*(?:\w+\s+)?(\w+)\s*=\s*0\s*;\s*\1\s*<\s*'+re.escape(var)+r'\s*;\s*\1\s*\+=\s*(\w+)\s*\)',code)
        if not loop or len(re.findall(r'\bfor\s*\(',code))!=1:return facts,candidates
        i=loop[1];tile=number(loop[2],env)
        if not tile or L%tile or re.search(r'\b(?:break|continue)\s*;',code):return facts,candidates
        facts.append(f'循环 {i} 是元素偏移，每块 {L}÷{tile}={L//tile} 轮。')
        if re.search(r'每(?:个)?(?:逻辑)?块.{0,12}(?:循环|迭代).{0,5}(?:多少次|几次|次数)',focus):candidates.append((L//tile,'次'))
        start=re.search(r'\b(\w+)\s*=\s*(?:(?:AscendC::)?GetBlockIdx\(\)\s*\*\s*'+var+r'|'+var+r'\s*\*\s*(?:AscendC::)?GetBlockIdx\(\))\s*;',code)
        if not start or len(re.findall(r'\b'+start[1]+r'\s*[*/+\-]?=(?!=)',code))!=1:return facts,candidates
        views=re.findall(r'(\w+)\.SetGlobalBuffer\(\s*\(__gm__\s+(\w+)\s*\*\)\s*(\w+)\s*\+\s*'+start[1]+r'\s*,\s*'+var+r'\s*\)',code)
        gm={v:(t,x) for v,t,x in views}
        if not gm or len(gm)!=len(views) or len(views)!=code.count('SetGlobalBuffer'):return facts,candidates
        out=re.findall(r'DataCopy\(\s*(\w+)\[\s*'+i+r'\s*\]\s*,\s*(\w+)\s*,\s*'+loop[2]+r'\s*\)',code)
        if len(out)!=1 or out[0][0] not in gm:return facts,candidates
        gout,w=out[0];typ,dest=gm[gout]
        facts.append(f'{gout}[0] 已含 {start[1]}，{gout}[{i}] 的原数组下标是 b×{L}+{i}，重复加块起点会偏移两次。')
        b=unique(r'(?:逻辑)?块(?:号|编号|索引)?\s*(?:为|是|=)?\s*(\d+)',focus)
        off=unique(r'\b'+i+r'\s*(?:为|是|=)\s*(\d+)',focus)
        if b is not None and b<p and off is not None and off<L and off%tile==0:
            val=b*L+off
            facts.append(f'指定块起点={b}×{L}={b*L}，本轮全局起始={b*L}+{off}={val} 个元素，覆盖 [{val},{val+tile})。')
            if re.search(r'全局.{0,9}(?:起始|下标|起点)|输出片.{0,9}起点',focus) and not re.search('最后|末尾|上界|相对|结束|末元素',focus):
                if '字节' in focus and typ in WIDTH:candidates.append((val*WIDTH[typ],'B'))
                elif '字节' not in focus:candidates.append((val,''))
        ins=re.findall(r'DataCopy\(\s*(\w+)\s*,\s*(\w+)\[\s*'+i+r'\s*\]\s*,\s*'+loop[2]+r'\s*\)',code)
        if ins and all(g in gm and gm[g][0] in WIDTH for a,g in ins):
            read=sum(WIDTH[gm[g][0]]*tile for a,g in ins)
            facts.append(f'每轮上述输入读 {read} B。输出 {dest} 每块写 {L} 项。')
        idx=unique(r'\b'+re.escape(dest)+r'\s*\[\s*(\d+)\s*\]',focus)
        if idx is not None and idx<n:
            facts.append(f'全局 {dest}[{idx}] 属于块 {idx//L}，块内下标 {idx%L}。同位搬入时用原下标 {idx} 代入输入公式。')
            if typ=='float':pointwise(code,gm,ins,w,idx,loop[2],facts,candidates,focus)
    return facts,candidates


def pointwise(code,gm,ins,w,j,count,facts,candidates,focus):
    # Follow the queue edges. No guessing from names of buffers.
    if len(ins)!=2 or len(re.findall(r'\bDataCopy\s*\(',code))!=3:return
    s=re.sub(r'\s+','',code)
    def match(p):
        m=re.findall(p,s)
        return m[0] if len(m)==1 else None
    def value(name):
        rhs=re.findall(r'\b'+name+r'\s*\[i\]\s*(?:=|等于|为)\s*i\s*(?:(?:%|对)\s*(\d{1,6})\s*(?:取余|的余数)?)?\s*(?=[,。.;\n]|$)',code)
        if len(rhs)!=1 or (rhs[0] and not int(rhs[0])):return
        return j%int(rhs[0]) if rhs[0] else j
    vals={}
    for local,g in ins:
        if g not in gm:return
        typ,x=gm[g]
        if typ!='float':return
        v=value(x)
        if v is None:return
        q=match(r'(\w+)\.EnQue\('+local+r'\);')
        if not q:return
        u=match(r'auto(\w+)='+q+r'\.DeQue<float>\(\);')
        if not u or not match(r'auto'+local+r'=('+q+r')\.AllocTensor<float>\(\);'):return
        vals[u]=(x,v)
    oq=match(r'auto'+w+r'=(\w+)\.DeQue<float>\(\);')
    if not oq:return
    z=match(oq+r'\.EnQue\((\w+)\);')
    if not z or not match(r'auto'+z+r'=('+oq+r')\.AllocTensor<float>\(\);'):return
    calc=match(r'(Sub|Add|Mul|Max|Min)\('+z+r',(\w+),(\w+),'+count+r'\);')
    if not calc:return
    op,u,v=calc
    if u not in vals or v not in vals:return
    if len([fn for fn in re.findall(r"(?<![.\w])(?:AscendC::)?([A-Z]\w*)\s*\(",code) if fn not in ("GetBlockIdx","GetBlockNum")])!=4:return
    if re.search(r'(?<!\w)(?:'+u+'|'+v+'|'+z+r')\s*(?:\[|\.SetValue)',code):return
    x,a=vals[u];y,b=vals[v]
    out={'Add':a+b,'Sub':a-b,'Mul':a*b,'Max':max(a,b),'Min':min(a,b)}[op]
    if max(abs(out),a,b)>2**24:return
    facts.append(f'{x}[{j}]={a}，{y}[{j}]={b}，{op}({a},{b})={out}。')
    if re.search(r'值|结果|等于',focus) and '地址' not in focus:candidates.append((out,''))
def analyze(q,shared=''):
    ch,code,focus=split(q,shared)
    if not enabled(q,shared) or len(code)>18000 or not re.search(r"InitBuffer|SetGlobalBuffer|GetBlockNum",code):return [],''
    if re.search(r'若|假设.{0,8}(改|替换)|删除|改为|改成|替换|如果|去掉|假如|变为|增加|改用|修改|省去|改写|改动',focus):return [],''
    if any(len(word)>18 for word in re.findall(r'\d+',code)):return [],''
    try:
        facts,candidates=arithmetic(code,focus)
    except (ValueError,IndexError,OverflowError,RecursionError,re.error):
        return [],''
    if not ch or ch['multiple'] or ch['selectFalse'] or len(candidates)!=1:return facts,''
    if re.search(r'字节偏移|输入队列合计|输出队列合计|乘积|平均|增加|差多少|最多|至少|相比|第几|额外|剩余容量|除了|仅计|其中一|不算|不含|只考虑|不计入|省略|修改后|\b(?:if|switch|while|goto|return)\b|#if|[?].*[:]',re.sub(r'//[^\n]*','',code)):return facts,''
    v,unit=candidates[0]
    pick=[]
    for opt in ch['options']:
        s=normalized(opt['text']).strip()
        m=re.fullmatch(r'(-?\d{1,14})\s*(字节|B|次|KiB|个元素)?',s)
        if not m:return facts,''
        u=m[2] or ''
        if u and not (unit==u or (unit=='B' and u in ('字节','KiB')) or (not unit and u=='个元素')):return facts,''
        if int(m[1])*(1024 if u=='KiB' else 1)==v:pick.append(opt['letter'])
    return facts,pick[0] if len(pick)==1 else ''
def related(q,shared,hits,c=0):
    if c not in (0,15) or not enabled(q,shared):return None
    ch,code,focus=split(q,shared)
    if not re.search(r'代码|编程|函数|轮转|片号|取模|余数|分块|填空|补全|实现|入队|队列|搬运|语法|接口|算子|矩阵乘|切分|张量|缓冲|片长|逻辑块|工作空间|调用|归约|分片|偏移|尾片|MTE|[A-Za-z_]{3,}\s*[(<]|[.]\w+|__\w+__|aclnn|aclrt|TBuf|TQue|InitBuffer|GlobalTensor|CopyIn|CopyOut|DataCopy|Softmax|Matmul|GetBlock|API|Reduce|Maxs|Mins|Divs|Muls|Adds|Duplicate|RoundMode|ReinterpretCast|Cast|EnQue|DeQue|FreeTensor|Sub|GetValue|SetValue|PipeBarrier|aclCreateTensor|aclDestroyTensor|op_kernel|op_host|torch_npu|Tiling|AscendC::',code,re.I):return None
    ranked=rank(q,shared,hits,c=c)
    if not ranked:return None
    long=not ch and bool(re.search('实现|编程题|完整|补全|编写',focus))
    facts,_=analyze(q,shared)
    ctx=['【CANN 解题模板】以本题代码、条件和单位为准，示例变量只用来识别操作。']
    if facts:ctx.append('【当前代码可核对的量】'+' '.join(facts))
    if ch and ch['multiple']:
        ctx.append('逐项检查主张和理由是否同向。若视图已加基址，判断选项有没有要求重复加。' if 'SetGlobalBuffer' in code and '偏移' in q else '逐项检查主张和理由是否同向。')
    sources=[];used=set()
    def add(k,budget):
        if k in used or k not in search.records:return
        v=search.records[k];d=v.get('cann_card')
        if d:
            snippet=d['title']+'。'+d['rule']+' '+d['check']
            if not (ch and len(code)>500 and d['style']!='片段'):
                snippet+='\n'+d['style']+'：'+d['code']
        else:
            snippet=v.get('study_note') or v.get('body','')[:450]
        line='['+str(len(sources)+1)+'] '+snippet
        if len('\n'.join(ctx))+len(line)+1>budget:return
        ctx.append(line);sources.append(search.clipped(v));used.add(k)
    budget=4350 if long else (1900 if ch and ch['multiple'] else 1450)
    for k in ranked[:(8 if long else (5 if ch and ch['multiple'] else 3))]:add(k,budget)
    if not sources:return None
    for k in hits:
        if k.startswith('cann') and k[4:].isdigit():
            add(k,budget);break
    spec=dict(labels=''.join(o['letter'] for o in ch['options']),multi=ch['multiple'],negative=ch['selectFalse']) if ch else {}
    return dict(spec=spec,brief=False,gemm=None,context='\n'.join(ctx),sources=sources,rule=None,directive='按小题要求作答。')
def query_hint(q,shared):
    ch,code,focus=split(q,shared)
    return 'Ascend C '+focus[:450]+'\n'+(' '.join(x['text'] for x in ch['options'])[:320] if ch else '')+'\n'+code[:580]
