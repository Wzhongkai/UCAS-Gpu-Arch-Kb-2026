"""Check narrow CUDA examples as data. Decline unfamiliar syntax and control flow."""
import ast
import operator
import re

def choose(ch,parsed,value,why,ref):
    if any(x is None for x in parsed):return
    letters=[o['letter'] for o,x in zip(ch['options'],parsed) if x==value]
    if len(letters)!=1:return
    return dict(mode='本机代码验算',pick=letters[0],ref=ref,code=True,math=why,
                answer='建议选择 '+letters[0]+'\n'+why)

def polynomial(expr,symbols,bindings=None):
    """Read a small index expression as a sum of products. Never run user code."""
    if len(expr)>160 or not re.fullmatch(r'[a-zA-Z0-9_.+*()]+',expr):return
    try:
        tree=ast.parse(expr,mode='eval')
        if sum(1 for _ in ast.walk(tree))>60:return
        def visit(node):
            if isinstance(node,ast.Constant) and type(node.value)==int and 0<=node.value<=65536:
                return {():node.value}
            if isinstance(node,ast.Name):name=node.id
            elif isinstance(node,ast.Attribute) and isinstance(node.value,ast.Name):
                name=node.value.id+'.'+node.attr
            elif isinstance(node,ast.BinOp) and isinstance(node.op,(ast.Add,ast.Mult)):
                a,b=visit(node.left),visit(node.right)
                if isinstance(node.op,ast.Add):
                    return {k:a.get(k,0)+b.get(k,0) for k in a.keys()|b.keys()}
                out={}
                for i,x in a.items():
                    for j,y in b.items():
                        if len(i)+len(j)>3:raise ValueError
                        term=tuple(sorted(i+j))
                        out[term]=out.get(term,0)+x*y
                return out
            else:raise ValueError
            if name in symbols:return {(name,):1}
            if bindings and name in bindings:return bindings[name]
            raise ValueError
        return {k:v for k,v in visit(tree.body).items() if v}
    except (SyntaxError,ValueError,RecursionError):return

def two_elements(ch):
    s=re.sub(r'\s+','',ch['stem'].lower())
    if not (re.search(r'向量加|vectoradd',s) and re.search(r'合并|coalesc',s) and
            re.search(r'每个?线程(?:负责)?(?:计算|处理|负责|读取|访问)?(?:2|两)个?元素',s)):return
    if re.search(r'向量化|向量加载|float[24]|double[24]|int[24]|half2|二维|共享内存|最差|不合并|未合并|转置|步长|重复|对齐|循环|边界|越界',s):return
    block,size,lane,grid='blockIdx.x','blockDim.x','threadIdx.x','gridDim.x'
    names={block,size,lane,grid}
    segment=tuple(sorted((block,size)))
    stride=tuple(sorted((grid,size)))
    def analyze(o):
        lines=re.sub(r'\s+','',o).rstrip(';').split(';')
        if len(lines) not in (2,3):return
        m=re.fullmatch(r'(?:unsignedint|int|size_t)?([A-Za-z_]\w*)=(.+)',lines[0])
        if not m:return
        binding=polynomial(m[2],names)
        if binding is None:return
        indices=[];arrays=None
        for line in lines[1:]:
            v=re.fullmatch(r'([a-zA-Z_]\w*)\[([^]]+)\]=([a-zA-Z_]\w*)\[([^]]+)\]\+([a-zA-Z_]\w*)\[([^]]+)\]',line)
            if not v:return
            current=(v[1],frozenset([v[3],v[5]]))
            if len({v[1],v[3],v[5]})!=3 or arrays and current!=arrays:return
            arrays=current
            ix=[polynomial(v[k],names,{m[1]:binding}) for k in (2,4,6)]
            if None in ix:return
            if not ix[0]==ix[1]==ix[2]:return False
            indices.append(ix[0])
        if len(indices)!=2:return False
        # The two rounds must cover distinct adjacent tiles of the block or grid.
        for coeff,gap in ((2,(size,)),(1,stride)):
            first={segment:coeff,(lane,):1}
            second={**first,gap:1}
            if indices in ([first,second],[second,first]):return gap
        if indices[0]==indices[1] or any(x.get((lane,))!=1 or any(lane in k and len(k)>1 for k in x) for x in indices):return False
        if any(x.get(segment)==1 and (size,) in x and stride not in x for x in indices):return False
        # An unfamiliar scalar loop or offset may be valid in a different mapping.
        return None
    parsed=[analyze(o['text']) for o in ch['options']]
    hits=[v for v in parsed if v]
    if len(hits)!=1:return
    why='逐条标量指令比较同一 warp 内的相邻线程。两次访问的下标都要随 threadIdx.x 增加 1，并覆盖两个不重叠的区间。'
    if hits[0]==(size,):
        why+='令 B=blockDim.x。每块起点为 2×blockIdx.x×B，第二段相对第一段平移 B 个元素。'
    else:why+='第二段平移整个网格的线程数 gridDim.x×blockDim.x。'
    why+='把全局线程编号乘 2 会让相邻线程在同一次访问中相隔 2 个元素。'
    return choose(ch,parsed,hits[0],why,'c2-10')

def coalescing(ch):
    s=re.sub(r'\s+','',ch['stem'].lower()).replace('×','x')
    row=bool(re.search('行主序|row-?major|行优先',s))
    col=bool(re.search('列主序|column-?major|列优先',s))
    if row==col or not re.search('合并|coalesc',s) or not re.search('hxw|heightxwidth',s):return
    if re.search(r'转置|pitch|子矩阵|跨步|偏移|向量化|每线程.{0,4}(?:多个|[2-9])|避免合并|不合并|未合并|最差|不连续',s):return
    if re.search(r'threadidx\.y变化最快|y维变化最快|threadidx\.x变化最慢',s):return
    if re.search(r'\[(?:row|col)\*(?:w|h|width|height)\+(?:row|col)\]',s):
        addr=r'\[row\*(?:w|width)\+col\]' if row else r'\[col\*(?:h|height)\+row\]'
        if not re.search(addr,s):return
    if not re.search(r'二维|2d',s) or not re.search(r'相邻线程|连续线程|adjacentthreads',s):return
    def analyze(o):
        code=re.sub(r'\s+','',o).rstrip(';')
        lines=code.split(';')
        if len(lines)==2 and re.fullmatch(r'(?:int)?idx=threadIdx\.y\*blockDim\.x\+threadIdx\.x',lines[0]):
            # A block-local offset cannot cover the given 2-D grid.
            if re.fullmatch(r'(?:float\w+=)?\w+\[idx\*(?:W|H|width|height)\]',lines[1]):return False
        if len(lines)!=3:return
        axes={}
        for line in lines[:2]:
            m=re.fullmatch(r'(?:int|unsignedint|size_t)?(row|col)=blockIdx\.([xy])\*blockDim\.\2\+threadIdx\.\2',line)
            if not m or m[1] in axes:return
            axes[m[1]]=m[2]
        m=re.fullmatch(r'(?:(?:float|int|auto|double)\w+=)?\w+\[([a-zA-Z+*()]+)\]',lines[2])
        if not m:return
        # Check both logical dimensions, even when a wrong index has unit stride.
        major,spans,minor=('row',('W','width'),'col') if row else ('col',('H','height'),'row')
        expr=polynomial(m[1],{'row','col','W','H','width','height'})
        if expr is None:return
        for outer in ('row','col'):
            for span in ('W','H','width','height'):
                product=tuple(sorted([outer,span]))
                if expr=={product:1}:return False  # missing the second coordinate
                for inner in ('row','col'):
                    if expr=={product:1,(inner,):1}:
                        return (outer==major and span in spans and inner==minor and
                                axes[minor]=='x' and axes[major]=='y')
    values=[analyze(v['text']) for v in ch['options']]
    why='线程在线程块内按 x 最快编号。'
    why+=('行主序偏移为 row×W+col，令 col 取全局 x、row 取全局 y。' if row else
          '列主序偏移为 col×H+row，令 row 取全局 x、col 取全局 y。')
    why+='下标要包含两维坐标。同一行或列内相邻的 threadIdx.x 使偏移增加 1。实际事务数还受对齐和块宽影响。'
    return choose(ch,values,True,why,'c2-10')

# A structured outer if containing an inner if/else, followed by one statement
# at each join point. Restrict bodies to simple assignments, with no exits.
statement=r'([A-Z]):([a-zA-Z_]\w*)=[a-zA-Z0-9_]+(?:[-+*/][a-zA-Z0-9_]+)?;'
cond=r'([a-zA-Z_]\w*|threadIdx\.x)(?:%([1-9]\d{0,4}))?(<=|>=|==|!=|<|>)(\d{1,5})'
nested=re.compile(r'([A-Z]):if\('+cond+r'\)\{([A-Z]):if\('+cond+r'\)\{'+statement+
                  r'\}else\{'+statement+r'\}'+statement+r'\}'+statement)
ops={'<':operator.lt,'>':operator.gt,'<=':operator.le,'>=':operator.ge,'==':operator.eq,'!=':operator.ne}
def mask_trace(ch):
    s=ch['stem']
    if not re.search(r'掩码|activemask',s,re.I) or not re.search('重聚|重汇聚|reconvergen',s,re.I):return
    start=re.search(r'^[ \t]*[A-Z]:\s*if\s*\(',s,re.M)
    if not start:return
    intro=re.sub(r'\s+','',s[:start.start()])
    tail=re.sub(r'\s+','',s[start.start():])
    code,sep,question=tail.rpartition(';')
    if not sep or not (m:=nested.fullmatch(code+';')):return
    outer,var,mod1,op1,rhs1,inner,var2,mod2,op2,rhs2,yes,a,no,b,inside,c,after,d=m.groups()
    if var2!=var or var in (a,b,c,d) or len({outer,inner,yes,no,inside,after})<6:return
    if not (init:=re.search(r'初始(?:活跃|活动)?掩码(?:为|=|:)([01]{2,64})(?!\d)',intro)):return
    if not (w:=re.search(r'(?:warp|线程束)(?:的)?(?:大小|宽度)(?:为|=|:)?(\d+)',intro,re.I)):return
    width=int(w[1])
    if width!=len(init[1]) or not re.search(r'从左到右|由左至右',intro):return
    order=re.search(r'(?:从左到右|由左至右)(?:依次)?(?:表示|对应|为|是)?lane(\d+)',intro,re.I)
    if not order or int(order[1]) not in (0,width-1):return
    reverse=int(order[1])!=0
    explicit=re.match(r'(?:[,、](?:lane)?\d+)+',intro[order.end():],re.I)
    if explicit:
        labels=[int(order[1])]+[int(x) for x in re.findall(r'\d+',explicit[0])]
        if labels!=list(range(width))[::-1 if reverse else 1]:return
    if not re.search(r'lane0(?:至|到|~|-)lane'+str(width-1)+r'(?!\d)',intro,re.I) and not re.search(r'lane0(?:至|到|~|-)'+str(width-1)+r'(?!\d)',intro,re.I):return
    if var!='threadIdx.x' and not re.search(re.escape(var)+r'=threadIdx\.x(?![a-zA-Z0-9_.+\-*/%])',intro):return
    assignment=re.search(r'threadIdx\.x分别为(\d+(?:[,、]\d+)+)',intro)
    if assignment and list(map(int,re.split('[,、]',assignment[1])))!=list(range(width)):return
    if re.search(r'第\d+个warp|提前退出|已退出|梯度|不活跃线程掩码',question,re.I):return
    targets=re.findall(r'指令([A-Z])(?:执行|处|的)',question)
    if not 1<=len(targets)<=2 or len(set(targets))!=len(targets) or question.count('指令')!=len(targets):return
    if len(re.findall(r'(?:内层|外层)if',question,re.I))!=1:return
    if not (level:=re.search(r'(外层|内层)if',question,re.I)):return
    query_cond=re.search(r'(?:外层|内层)if\('+cond+r'\)',question)
    if query_cond and query_cond.groups()!=((var,mod1,op1,rhs1) if level[1]=='外层' else (var2,mod2,op2,rhs2)):return
    pc=after if level[1]=='外层' else inside
    def fmt(active):
        seq=reversed(range(width)) if reverse else range(width)
        return ''.join('1' if lane in active else '0' for lane in seq)
    def branch(group,mod,op,rhs):
        return {x for x in group if ops[op](x%int(mod) if mod else x,int(rhs))}
    active={i for i,b0 in enumerate(init[1][::-1] if reverse else init[1]) if b0=='1'}
    live=branch(active,mod1,op1,rhs1)
    taken=branch(live,mod2,op2,rhs2)
    paths={outer:active,inner:live,yes:taken,no:live-taken,inside:live,after:active}
    if not all(paths.get(k) for k in targets):return
    results=tuple(fmt(paths[k]) for k in targets)
    detail='，'.join(k+' 的掩码为 '+v for k,v in zip(targets,results))
    why=(f'外层条件从 {fmt(active)} 筛出 {fmt(live)}。内层只在这部分线程中判断，'
         f'真分支 {yes} 为 {fmt(taken)}，假分支 {no} 为 {fmt(live-taken)}。'
         f'因此 {detail}。内层在 {inside} 重聚，外层在跳出整个分支后的 {after} 重聚。')
    def option(text):
        parts=re.split(r'与|和|,|、|及',re.sub(r'\s+','',text).strip('()。'))
        if len(parts)!=len(targets)+1 or not re.fullmatch('[A-Z]',parts[-1]):return
        if all(len(v)==width and re.fullmatch('[01]+',v) for v in parts[:-1]):return tuple(parts)
    return choose(ch,[option(v['text']) for v in ch['options']],(*results,pc),why,'c3-17')

def first_reduction(ch):
    s=re.sub(r'\s+','',ch['stem'].lower())
    if not re.search(r'归约|规约|reduction',s) or not re.search('第(?:1|一)轮|首轮',s):return
    if not re.search(r'分支分歧|分歧warp|发散',s) or not re.search('分别',s):return
    if not re.search(r'写法一:for\(ints=1;s<blockdim\.x;s\*=2\)\{if\(tid%\(2\*s\)==0\)',s):return
    if not re.search(r'写法二:for\(ints=blockdim\.x/2;s>0;s>>=1\)\{if\(tid<s\)',s):return
    if s.count('if(')!=2 or re.search(r'退出|掩码|break|return|continue|除外|不发生|无分歧',s):return
    ts=re.search(r'(?:block|线程块)(\d{1,4})个?线程',s)
    size=re.search(r'(?:warp|线程束)(?:大小|宽度)(?:为|=)?(\d{1,3})',s)
    if not ts or not size:return
    threads,width=int(ts[1]),int(size[1])
    if not (0<threads<=1024 and 1<width<=128 and threads%2==0):return
    steps=re.findall('写法[一二]s=(\\d+)',s)
    if steps and [int(x) for x in steps]!=[1,threads//2]:return
    def mixed(test):
        return sum(len({test(i) for i in range(a,min(a+width,threads))})==2 for a in range(0,threads,width))
    one=mixed(lambda i:i%2==0)
    two=mixed(lambda i:i<threads//2)
    def pair(o):
        text=re.sub(r'\s+','',o.lower()).strip('。')
        m=re.fullmatch(r'写法一有(\d+)个分歧warp[;,、]写法二有(\d+)个分歧warp',text)
        if m:return int(m[1]),int(m[2])
        m=re.fullmatch(r'写法一和写法二均有(\d+)个分歧warp',text)
        if m:return int(m[1]),int(m[1])
        m=re.fullmatch(r'(\d+)(?:个)?[,、;和与](\d+)(?:个)?',text)
        if m:return int(m[1]),int(m[2])
    why=(f'按每 {width} 个线程一组逐组判断。首轮写法一只有偶数 tid 参与，组内真假混合的有 {one} 组。'
         f'写法二首轮条件为 tid < {threads//2}，仅有 {two} 个 warp 同时包含真假两类线程。')
    return choose(ch,[pair(o['text']) for o in ch['options']],(one,two),why,'c4-17')

def dynamic_launch(ch):
    s=re.sub(r'\s+','',ch['stem'].lower())
    if not ('动态并行' in s and '父网格' in s and '子网格' in s):return
    if s.count('<<<')!=1 or re.search(r'条件分支|递归|if\(|只有|仅|循环|每个?父块|部分|实际执行|按c\+\+|整数除法|整除语义',s):return
    parent=re.search(r'父网格(?:启动了?|包含|有)(\d{1,6})个含(\d{1,4})个?线程的线程块',s)
    kernel=re.search(r'每个?父线程都?无条件(?:执行|调用)(?:一|1)次[a-z_]\w*<<<ceil\((\d{1,8})/(\d{1,4})\),(\d{1,4})>>>\(\)',s)
    if not parent or not kernel:return
    if not re.search(r'多少次子网格.{0,18}启动.{0,12}每次.{0,15}多少个?子线程块',s):return
    blocks,threads=map(int,parent.groups())
    n,denom,b=map(int,kernel.groups())
    if not (0<threads<=1024 and blocks and n and denom==b and 0<b<=1024):return
    launches=blocks*threads
    rounded=(n+b-1)//b
    def parse(text):
        m=re.fullmatch(r'(\d{1,12})次(?:子网格)?启动[,、;]每次(\d{1,9})个?子线程块',re.sub(r'\s+','',text).strip('。'))
        if m:return tuple(map(int,m.groups()))
    values=[parse(v['text']) for v in ch['options']]
    mathematical=(launches,rounded)
    literal=(launches,n//b)
    why=(f'{blocks} 个父块各有 {threads} 个父线程，每个父线程启动一次，共 {launches} 次。'
         f'按覆盖全部元素的数学上取整，每次需要 ⌈{n}/{b}⌉={rounded} 个子块。')
    if mathematical!=literal:
        why+=f'注意，按 CUDA C++ 字面写法，两个整数先相除得 {n//b}，再 ceil 仍为 {n//b}。实现上取整可写 ({n}+{b}-1)/{b}。'
        if literal in values:
            if mathematical in values:return
            return choose(ch,values,literal,why+'此处按代码实际求值。','c2-32')
        why+='选项中没有代码字面结果，建议按出题意图选择数学上取整的结果。'
    return choose(ch,values,mathematical,why,'c2-32')

def reduction_claims(ch):
    s=re.sub(r'\s+','',ch['stem'].lower())
    if not re.search('连续寻址(?:并行)?(?:归约|规约)',s):return
    if 'if(tid<s)' not in s or s.count('if(')!=1 or not re.search('说法|描述|选项',s):return
    if re.search('提前|退出|掩码|交错|屏蔽|二维|三维|编译|谓词|部分线程|tid=|&&|[|%]',s):return
    t=re.search(r'单(?:block|线程块)(\d{1,4})个?线程',s)
    w=re.search(r'warp(?:大小|宽度)(?:为|=)?(\d{1,3})',s)
    if not t or not w:return
    threads,width=int(t[1]),int(w[1])
    if not (0<threads<=1024 and 1<width<=128 and threads%width==0):return
    if ch['selectFalse']:
        if not re.search('错误的是|不正确的是|有误的是',s):return
    elif not re.search('正确的是|正确的选项',s):return
    facts=[];values=[]
    for o in ch['options']:
        line=re.sub(r'\s+','',o['text'].lower()).strip('。')
        m=re.fullmatch(r'当?s=(\d{1,4})时?,?(?:(?:前(\d+)个warp|第(0)个warp)全真[、,](?:后|其余)(\d+)个warp全假[,、])?有?(\d+)个warp(?:同时)?发生(?:分支)?分歧',line)
        if not m:return
        step=int(m[1])
        if not 0<step<=threads//2:return
        true,rem=divmod(step,width)
        mixed=int(rem!=0)
        false=threads//width-true-mixed
        ok=int(m[5])==mixed
        if m[2] or m[3]:ok=ok and true==(int(m[2]) if m[2] else 1) and int(m[4])==false
        values.append(ok)
        facts.append(f's={step} 时全真 {true} 组、全假 {false} 组、分歧 {mixed} 组')
    why=f'条件 tid < s 把线程分成两段。若 s 是 {width} 的倍数，分界正好在 warp 之间，否则只有跨过分界的那一组分歧。\n'+'。\n'.join(facts)+'。'
    return choose(ch,values,not ch['selectFalse'],why,'c4-17')

def check(ch):
    if not ch or ch['multiple']:return
    checked=reduction_claims(ch)
    if checked or ch['selectFalse']:return checked
    if '动态并行' in ch['stem']:return dynamic_launch(ch)
    return coalescing(ch) or two_elements(ch) or mask_trace(ch) or first_reduction(ch)

