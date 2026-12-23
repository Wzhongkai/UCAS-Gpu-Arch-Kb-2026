"""Bounded GEMM calculations for the answer engine. No program evaluation or I/O."""
from fractions import Fraction
import json
import re
from quant import norm

def number(v, limit=10000000):
    if type(v) is not int or not 1<=v<=limit:
        raise ValueError('维度需为正整数且在范围内')
    return v

def scalar(x):
    if type(x) not in (int,float) or not re.fullmatch(r'-?\d{1,9}(?:\.\d{1,8})?',str(x)):
        raise ValueError('矩阵元素无效')
    return Fraction(str(x))

def rectangular(a):
    if not isinstance(a,list) or not 1<=len(a)<=12 or not isinstance(a[0],list) or not 1<=len(a[0])<=12:
        raise ValueError('仅接受非空小矩阵')
    if any(not isinstance(row,list) or len(row)!=len(a[0]) for row in a):
        raise ValueError('行长度不一致')
    return [[scalar(x) for x in row] for row in a]

def multiply(a,b):
    a,b=rectangular(a),rectangular(b)
    if len(a[0])!=len(b):
        raise ValueError('A 的列数与 B 的行数不同，乘积未定义')
    return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]

def show(v):
    return '['+','.join(map(show,v))+']' if isinstance(v,list) else str(v)

def tile(tm,tn,tk,size=4):
    tm,tn,tk=map(number,(tm,tn,tk))
    if number(size) not in (1,2,4,8,16):raise ValueError('输入标量字节数不明确')
    loads=(tm+tn)*tk
    ops=2*tm*tn*tk
    return (f'TM={tm}、TN={tn}、TK={tk}，每个完整阶段读取 A、B 共 {loads} 个标量（{loads*size} B），'
            f'{ops} FLOP ÷ {loads} = {Fraction(ops,loads)} FLOP/次加载，{Fraction(ops,loads*size)} FLOP/B。')

def access(stage='basic',axis='col',a='row',b='row'):
    # One row segment of the warp. All strides below are in elements.
    if stage not in ('basic','load') or any(k not in ('row','col') for k in (axis,a,b)):
        raise ValueError('未知布局或阶段')
    if stage=='load' and axis!='col':raise ValueError('需要明确协作加载时的映射')
    da,db=(('1' if a=='row' else 'M'),('1' if b=='row' else 'K')) if stage=='load' else (
          ('0',('1' if b=='row' else 'K')) if axis=='col' else (('K' if a=='row' else '1'),'0'))
    def explain(x,d):
        return f'矩阵 {x} 步长 {d}，'+('同址' if d=='0' else '连续递增' if d=='1' else '跨步')
    layout=lambda t:'行主序' if t=='row' else '列主序'
    how='协作装入全局输入，A[row,k₀+tx]、B[k₀+ty,col]' if stage=='load' else '固定内积下标 i，读取 A[row,i]、B[i,col]'
    label='列' if axis=='col' else '行'
    proof=(f'A {layout(a)}、B {layout(b)}，同一段线程沿输出{label}递增。{how}。'
           +explain('A',da)+'，'+explain('B',db)+'。按课件的连续递增判据判断。')
    if '0' in (da,db):proof+='同址读可共用事务，不能据此推断有 32 次独立访存。'
    return (da=='1',db=='1'),proof

def blocks(rows,cols,depth):
    r,c,d=map(number,(rows,cols,depth))
    return f'输出覆盖 {r} 行、{c} 列且为完整矩形，K 维共 {d} 块，不同输入块为 ({r}+{c})×{d}={(r+c)*d}。'

def invoke(op,**args):
    """Narrow arithmetic interface usable by both backends. Untrusted calls are evidence only."""
    if op=='multiply':return '按普通矩阵乘法，A×B='+show(multiply(**args))
    if op=='tile':return '只计两块输入，1 FMA=2 FLOP。'+tile(**args)
    if op=='access':return access(**args)[1]
    if op=='blocks':return blocks(**args)
    raise ValueError('不支持的矩阵运算')

def request(text):
    raw=text.strip()
    if not raw.startswith('GEMM '):return None
    try:
        if len(raw)>1500:raise ValueError
        args=json.loads(raw[5:])
        if not isinstance(args,dict):raise ValueError
        proof=invoke(**args)
        if len(proof)>600:raise ValueError
        return proof
    except (KeyError,TypeError,ValueError,OverflowError,RecursionError):
        return '参数或维度无法验算，请核对题目。不要据此断言选项。'

def message(tool):
    if not tool:return ''
    if tool['pick']:
        return '本机矩阵工具已按原选项逐项验算。用它解释结论，字母必须按本题对应关系给出。矩阵名称不代表选项字母。'
    if tool['proof']:
        return '本机矩阵工具提供了有条件的验算。只用于符合条件的部分，其余独立核对，不要把矩阵名当成选项字母。'
    return ('矩阵乘法需要运算时先请求一次工具，第一轮只输出 GEMM 加一个空格和 JSON，不写判断或答案。第二轮由工具返回结果后再回答。'
            'op 可为 multiply（a,b 为二维数字数组）、tile（tm,tn,tk,size 为正整数，size 为标量字节数）、'
            'blocks（rows,cols,depth 为输出覆盖行块数、列块数和 K 分块数）、access（stage=basic 或 load，axis 为输出变化维度，a,b 为布局，后三者取 row 或 col）。'
            '示例 GEMM {"op":"tile","tm":8,"tn":8,"tk":8,"size":4}。参数须来自题目。无需计算就直接答题。')

def clean(s):
    return norm(s.replace(chr(96),'')).rstrip('.,。')

def coalesced(x):
    x=re.sub('输入矩阵|矩阵|的?(?:全局内存)?(?:访存|访问|读取|地址)|可以|能够|实现|是|的','',x)
    x=x.replace('不连续递增','不合并').replace('连续递增','合并').replace('不连续','不合并').replace('连续','合并')
    m=re.fullmatch(r'([ab])(?:、|,|与|和|及|/)([ab])(?:两者)?(?:都|均|皆|全)(不?)合并',x)
    if m and m[1]!=m[2]:return (not m[3],)*2
    m=re.fullmatch(r'(?:仅有?|只有?|唯有)([ab])合并',x)
    if m:return (m[1]=='a',m[1]=='b')
    m=re.fullmatch(r'([ab])(不?)合并(?:,|、|;|而|且)?([ab])(不?)合并',x)
    if m and m[1]!=m[3]:
        d={m[1]:not m[2],m[3]:not m[4]}
        return d['a'],d['b']

def choice(ch,truths):
    if not ch or not truths or any(t is None for t in truths):return ''
    if len(set(clean(x['text']) for x in ch['options']))!=len(truths):return ''
    if re.search('(?:不|并非)都|最准确|不能直接|说法不对|不是|不可能|有几个|几项|数量|多少项',ch['stem']):return ''
    letters=''.join(x['letter'] for x,v in zip(ch['options'],truths) if v!=ch['selectFalse'])
    if not ch['multiple'] and len(letters)!=1:return ''
    return letters

WIDTH=r'(?:tile_?width|分块边长|tile边长|块宽|t)(?:取值)?(?:=|为|取|:)([1-9]\d{0,4})(?![\d.])'
LOAD=r'每(?:次|个)(?:全局内存)?(?:float|fp32|浮点数|标量|输入元素)?(?:全局)?(?:加载|读取|读入)(?:一个?float)?'
COUNT=r'(?:大约|约)?(?:对应|可执行|能执行|可进行|进行|相当于|有|为|是|=)(?:大约|约)?'
UNIT=r'(?:次|个)?(?:浮点(?:运算|操作)|flops?(?:/load)?)'

def reuse_statement(x):
    compare=re.search(r'[,;](前者|后者)(?:的)?(?:数据)?复用(?:率|度|程度)?(更高|更低|相同)$',x)
    if compare:x=x[:compare.start()]
    clauses=re.split(r'[,;]',x)
    if not 1<=len(clauses)<=2 or compare and len(clauses)!=2:return None,[]
    ts=[];correct=True
    for i,c in enumerate(clauses):
        m=re.fullmatch(WIDTH+r'(?:时|下)?('+LOAD+r')?'+COUNT+r'(\d{1,8})('+UNIT+r'|次|个)?',c)
        if not m or (i==0 and (not m[2] or m[4] in (None,'次','个'))):return None,[]
        t=int(m[1])
        if t>32:return None,[]
        ts.append(t)
        correct &= int(m[3])==t
    if compare:
        diff=(ts[1]-ts[0])*(1 if compare[1]=='后者' else -1)
        correct &= {'更高':diff>0,'更低':diff<0,'相同':diff==0}[compare[2]]
    return correct,ts

def tile_statement(x):
    # Full matches prevent a recognized clause from deciding a compound option with an unknown tail.
    scope=r'(?:整个)?(threadblock|block|线程块|grid|网格|application|应用程序|thread|线程)'
    m=re.fullmatch(r'(?:__shared__|共享内存)(?:变量)?的?作用域(?:为|是|在)'+scope+r'[,、;]生命周期(?:为|是|是整个|与)'+scope+r'(?:相同|一致)?',x)
    if m:
        return all(y in ('block','threadblock','线程块') for y in m.groups()),'共享变量的作用域和生命周期均为线程块。',[]
    if re.fullmatch(r'(?:每个|每一|每)?(?:phase|阶段)(?:中)?(?:先)?(?:使用|用)?__syncthreads\(\)(?:确保|保证)tile(?:已)?(?:全部|完全)?(?:装入|载入|加载到)共享内存[,;]计算后(?:再|再次)同步(?:[,;](?:确保|保证)所有线程(?:消费完|读完)当前tile才进入下一(?:phase|阶段)覆盖共享内存)?',x):
        return True,'装入后同步，计算后再同步以防提前覆盖。',[]
    m=re.fullmatch(r'(?:每个|每一|每)(?:phase|阶段)(?:都)?(?:只)?(?:需要|需|调用|执行)([一二两12])次(?:块内同步|同步|__syncthreads\(\))',x)
    if m:return m[1] in '二两2','标准协作分块每阶段装入后、覆盖前各同步一次。',[]
    m=re.fullmatch(r'(?:处理任意尺寸矩阵时,)?越界(?:加载|读取)?的?输入元素(?:应|需要)?(?:置为?|补|填充为)([01])(?:[;,]加载(?:m、n|a、b|输入)元素的条件与(?:计算、)?写回输出(?:p|c)?元素的条件(可以不同|可以不相同|必须相同|必须一致))?',x)
    if m:return m[1]=='0' and m[2] not in ('必须相同','必须一致'),'越界输入补零，装入和写回可用不同条件。',[]
    result,widths=reuse_statement(x)
    return result,'',widths

def candidate(q):
    return bool(re.search(r'矩阵(?:乘|相乘|相互乘)|矩阵的?乘积|gemm|matmul|matrixmultiplication|tile_?width',norm(q)) or re.search(r'a=\[\[.*b=\[\[',norm(q)))

def run(q,ch=None):
    stem=ch['stem'] if ch else q
    if not candidate(stem):return None
    s=clean(stem)
    if re.search(r'卷积|convolution|哈达玛|hadamard|逐元素相乘|按元素|矩阵相加|另有|除外|除去|不包括|不考虑合并|下列不|未必|不一定|不属于|都不对|均不|最不|可能错误|非正确|除了|不成立以外|不满足|不符合|不具备|无法|不合理|哪项有误|不可能|不支持|不恰当|不成立的除外|反例|假设不',s):return None
    opts=[clean(x['text']) for x in ch['options']] if ch else []
    def finding(proof='',truths=None,refs=()):
        pick=choice(ch,truths)
        if truths and any(x is not None for x in truths):
            decisions='，'.join(v['letter']+('待判断' if t is None else '正确' if t else '错误') for v,t in zip(ch['options'],truths))
            proof+=('\n'+decisions+'。')
        if pick:proof+='按题意选择 '+pick+'。'
        return dict(proof=proof,pick=pick,refs=list(refs))
    if re.search(r'转置|transpose|[ab]\^t|[ab][ᵀ′\']|stride|padding|偏移|间隔|向量化|pitch|稀疏|split[-_]?k|批量|batch|wmma|tensorcore|fp8|双缓冲|异步|流水线|寄存器分块|混合精度|忽略乘法|仅算乘法|(?:一次|1次)?(?:乘加|fma)(?:只)?(?:算|计|记|作|视为|按)(?:为|作)?(?:一|1)(?!\d)',s):
        return None
    if re.search(r'合并|连续递增|coalesc',s):
        if re.search(r'列主序|列优先|columnmajor|column-major|线程跨|跨行|行号变化|行号递增|threadidx|blockdim|同一列|不同列号间隔|事务|共享内存访问|共享内存的访问|bank|跨步|[ab]\[|内积迭代之间|沿行|不连续|步长|交换|互换|重排|映射|不同的?行|自定义|不满足|不能|不合并|不正确以外',s):return None
        basic=bool(re.search('非分块|未分块|不分块|基础|朴素|naive|basic',s))
        tiled=bool(re.search('分块|tiled',re.sub('非分块|未分块|不分块','',s)))
        if basic==tiled or tiled and not re.search('协作|装入|加载|读入',s):return None
        if tiled and re.search('内积|乘加|计算阶段',s):return None
        if not re.search('warp|线程束|相邻线程|相邻的线程|列号连续',s):return None
        pair,proof=access('load' if tiled else 'basic')
        patterns=[coalesced(x) for x in opts]
        truths=[p==pair if p is not None else None for p in patterns]
        if len(set(patterns))<len(patterns):truths=None
        return finding(proof,truths,('p5-40','p5-41') if tiled else ('p5-37','p5-38','p5-39'))
    if re.search('groupedordering|分组顺序|分组排序',s):
        shape=re.search(r'(\d{1,5})x(\d{1,5})(?:个)?(?:输出)?块(?:的?矩形|区域|分组)',s)
        depth=re.search(r'k(?:维|方向)?(?:有|分为|=|共)(\d{1,5})块',s)
        if shape and depth and all(map(int,(*shape.groups(),depth[1]))):
            return finding(blocks(int(shape[1]),int(shape[2]),int(depth[1])),refs=('p8-27',))
        n=re.search(r'行主序.*?前(\d{1,5})个输出块.*?加载(\d{1,7})个块',s)
        size=re.search(r'(\d{1,5})x(\d{1,5})块的矩阵乘法',s)
        if n and size and int(n[1])==int(size[1])==int(size[2]) and int(n[1])>0 and 'triton' in s:
            k=int(n[1]);side=int(k**0.5)
            if side*side==k and (1+k)*k==int(n[2]):
                return finding('若沿用教材的方形分组示意，'+blocks(side,side,k)+'实际数目取决于分组形状。',refs=('p8-27',))
        return finding()
    if re.search('分块|tiled|tile_?width|(?:tm|tn)=',s) and not re.search('非分块|未分块|无分块|不分块|朴素|全局写|计入写|含写回|包括输出|单个输入矩阵|仅加载|只读[ab]|边界块|缓存命中|flop/byte|flop/b|每字节|(?:double|half|fp16|fp64)|自定义',s):
        refs=('p4-117','p4-107','p4-130','p4-83')
        widths=re.findall(WIDTH,s)
        dims=[re.findall(r'(?<![a-z_])'+name+r'(?:=|为)([1-9]\d{0,5})(?![\d.])',s) for name in ('tm','tn','tk')]
        if re.search(LOAD,s) and re.search(r'浮点运算|浮点操作|flop',s):
            if len(widths)==1 and not any(dims):
                a=b=t=int(widths[0])
            elif not widths and all(len(v)==1 for v in dims):
                a,b,t=(int(v[0]) for v in dims)
            else:return finding()
            v=Fraction(2*a*b,a+b)
            truths=[]
            for x in opts:
                m=re.fullmatch(r'(\d{1,9}(?:\.\d{1,8})?)(?:'+UNIT+r'|次|个)?',x)
                truths.append(Fraction(m[1])==v if m else None)
            return finding('按完整分块和 FP32 输入计算，1 FMA 计 2 FLOP，不计写回。'+tile(a,b,t),truths,refs)
        if not any(dims) and not widths and opts:
            values=[];details=[];ts=[]
            for x in opts:
                valid,note,ws=tile_statement(x)
                values.append(valid)
                if note and note not in details:details.append(note)
                ts.extend(ws)
            if any(x is not None for x in values):
                proof=''.join(details)
                if ts:
                    proof+='每个完整阶段读 2T² 个 float、做 2T³ FLOP，1 次乘加计 2 FLOP。'
                    for t in list(dict.fromkeys(ts))[:4]:
                        proof+=f'T={t} 时 {2*t**3}/{2*t*t}={t} FLOP/次加载。'
                return finding(proof,values,refs)
    if s.count('a=[[')==s.count('b=[[')==1 and not re.search(r'b(?:x|\*|@)?a(?:的|第|乘积|=)|取模|mod|余数|舍入|取整|饱和|溢出|复数|量化|求逆',s):
        try:
            def data(x):return json.JSONDecoder().raw_decode(s.split(x+'=',1)[1])[0]
            left,right=data('a'),data('b')
            mat=multiply(left,right)
            proof='按普通矩阵乘法，A×B='+show(mat)
            coords=re.findall(r'第([1-9]\d?)行第([1-9]\d?)列',s)
            if len(coords)==1 and re.search(r'(?:乘积|ab|axb|a\*b|a@b)(?:的)?第\d+行第\d+列(?:元素|的值|的元素)?(?:为|等于|是)?(?:多少|\(\))?[?。]?$',s) and not re.search(r'从0|下标|平方|加上|减去|[+*/]c|[+-]bias|之和|行列式|累加|初值',s):
                i,j=map(int,coords[0])
                if i<=len(mat) and j<=len(mat[0]):
                    v=mat[i-1][j-1]
                    dot=' + '.join('('+str(x)+')×('+str(y[j-1])+')' for x,y in zip(left[i-1],right))
                    truths=[Fraction(o)==v if re.fullmatch(r'-?\d{1,18}(?:\.\d{1,12})?',o) else None for o in opts]
                    return finding(f'取 A 第 {i} 行与 B 第 {j} 列点积，{dot} = {v}。',truths)
            if len(proof)<=550:return finding(proof)
        except (KeyError,TypeError,ValueError,OverflowError,RecursionError):pass
    if re.search(r'带宽|性能峰值|roofline|gflops|wmma|tensorcore',s):return None
    return finding()
