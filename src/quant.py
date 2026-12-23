"""Conservative choice verification. Extract parameters only from the stem.
Unknown parameters remain blank in the corresponding interactive calculator.
No input is evaluated as Python, code, or expressions.
"""
import math
import re
import unicodedata
from fractions import Fraction
from functools import lru_cache

N = r'(\d{1,8})(?![\d.])'
D = r'(\d{1,8}(?:\.\d{1,6})?)(?![\d.])'
IS = r'(?:等于|取值为|为|是|=|:|of|is)?'
UNIT = r'(?:字节|bytes?|b)'
WARPS = r'(?:warp(?:s)?|线程束)'
BLOCK = r'(?:线程块|块|blocks?|cta)'
DIMS = r'(?<![\d.])(\d{1,6})[x*](\d{1,6})(?![\d.])'
SCALAR = r'([+-]?\d{1,17}(?:\.\d{1,8})?)(?![\d.])'
NAMES = ['二维边界与分歧','SM 驻留与占用率','向量与 Warp','卷积与 Halo','一维卷积逐项计算',
         'Roofline','Bank 冲突','Burst 与跨段','行列主序与索引','Triton 与分块','矩阵乘法 GEMM','连续寻址归约与分歧','三维线程块线性编号','突发传输与带宽上限','Pitch 行跨度与字节偏移']
REFS = ['c2-2','c1-40','c1-32','c2-16','c2-11','c4-16','c4-2','c2-8','c1-30','c3-4','c1-41','c4-17','c1-26','c2-8','c1-30']

def norm(x):
    s=unicodedata.normalize('NFKC',x).lower().replace('×','x').replace('−','-').replace('✕','x')
    return re.sub(r'\s+','',s).strip('。;!?')
def get(s,*patterns):
    vals={int(m[1]) for pat in patterns for m in re.finditer(pat,s)}
    return vals.pop() if len(vals)==1 else None
def pair(s,*patterns):
    vals={(int(m[1]),int(m[2])) for pat in patterns for m in re.finditer(pat,s)}
    return vals.pop() if len(vals)==1 else (None,None)
def ceil(a,b):
    return (a+b-1)//b
def fmt(x):
    return f'{float(x):.6f}'.rstrip('0').rstrip('.')
def numeric(o,unit=''):
    x=re.sub(r'(?<=\d),(?=\d{3}(?:,|\D|$))','',o)
    m=re.fullmatch(SCALAR+(r'(?:个?(?:'+unit+'))?' if unit else ''),x)
    if m:return Fraction(m[1])
def exact(value,why,unit='',ref=None):
    return value,why,lambda o:numeric(o,unit),ref
def pick(ch,calc):
    if not calc or not ch or ch['selectFalse'] or ch['multiple']:return
    val,why,reader,ref=calc
    pairs=[(v['letter'],reader(norm(v['text']))) for v in ch['options']]
    if any(x is None for _,x in pairs):return
    chosen=[l for l,x in pairs if val==x]
    if len(chosen)!=1:return
    return dict(mode='本机公式验算',answer='建议选择 '+chosen[0]+'\n'+why,pick=chosen[0],
                ref=ref,calculator=True,math=why)
def width(s):
    # num_warps is the number of groups in a program, not the group width.
    s=re.sub(r'num_?warps','组数',s)
    pat=WARPS+r'(?:的)?(?:大小|宽度|宽|size|width|包含|含有|含|有|=)'+IS+N
    widths=(pat,N+r'个?线程(?:组成|构成)一个'+WARPS,
            r'每个?'+WARPS+IS+N+r'个?线程',WARPS+r'为'+N+r'个?线程')
    if re.search(WARPS+r'(?:的)?(?:大小|宽度|宽|size|width)(?:为|是|=)?(?:未知|不确定|可变|未给出|不固定|未指定|不详|unknown)',s):return None
    if not any(re.search(p,s) for p in widths):return 32
    return get(s,*widths) or None
def pixels(w,h,bx,by,ws):
    gx,gy=ceil(w,bx),ceil(h,by)
    mix=empty=0;details=[]
    for ex,nx in ((bx,w//bx),(w%bx,int(w%bx!=0))):
        for ey,ny in ((by,h//by),(h%by,int(h%by!=0))):
            if not nx*ny:continue
            count=0
            for i in range(0,bx*by,ws):
                lanes=min(ws,bx*by-i)
                valid=sum(l%bx<ex and l//bx<ey for l in range(i,i+lanes))
                if 0<valid<lanes:count+=1
                if valid==0:empty+=nx*ny
            if count:details.append(f'{nx*ny}×{count}')
            mix+=count*nx*ny
    total=gx*gy*ceil(bx*by,ws)
    terms=' + '.join(details) or '0'
    explain=(f'按 x 最快、每线程一像素、仅做矩形边界检查，grid 为 {gx}×{gy}，每块 {ceil(bx*by,ws)} 个 warp。'
             f'按每组实际线程逐个检查，组内既有界内又有越界才分歧。分歧 {terms} = {mix} 组，全越界 {empty} 组，共 {total} 组。')
    return mix,total,empty,explain
def image(s):
    # A warp's width and a block's width are not the pixel dimensions.
    dims=re.sub(WARPS+r'(?:的)?(?:宽度?|大小|size|width)'+IS+N,';',s)
    dims=re.sub(BLOCK+r'(?:的)?(?:宽度?|高度?|width|height)'+IS+N,';',dims)
    w=get(dims,r'(?:宽度?|width|w=)w?'+IS+N)
    h=get(dims,r'(?:高度?|height|h=)h?'+IS+N)
    if not (w or h):
        w,h=pair(s,r'(?:图像|图片|image|矩阵|picture)(?:的)?(?:尺寸|大小|分辨率)?'+IS+DIMS,
                     DIMS+r'(?:像素)?的?(?:二维)?(?:图像|图片|image|矩阵)')
    bx,by=pair(s,r'(?:线程块|块|block)(?:的)?(?:形状|大小|尺寸|size)?'+IS+DIMS,
                  DIMS+'的?(?:线程块|块|block)')
    if not bx:
        bx=get(s,r'(?:bx|blockdim.x|块宽)'+IS+N);by=get(s,r'(?:by|blockdim.y|块高)'+IS+N)
    ws=width(s);fields=[w,h,bx,by,ws]
    if not all(fields) or bx*by>1024 or ws>128:return fields,None
    if re.search(r'转置|内层|多重|交换|对调|每个?线程.{0,6}(?:两个|[2-9]|多个)|(?:列|y)(?:为|是)?(?:最)?快|行列互换|归约|卷积|tile|或条件|\|\||<=|奇偶|if.*if|[/%]|threadidx\.z|blockdim\.z',s):return fields,None
    if 'if(' in s and not (('&&' in s or 'and' in s) and s.count('<')==2):return fields,None
    m,t,e,ex=pixels(*fields)
    ask=s.split('问')[-1]
    if re.search(r'[,。;](?:总|一)?共(?:有)?多少个?'+WARPS+r'.{0,10}(?:分歧|发散)',s):
        ask=re.split('[,。;]',s)[-1]
    if re.search('无分歧|不发生|非分歧|不会发生|不分歧|全有效|越界线程|只看|右下角|每块.{0,12}分歧|只有.{0,10}分歧|仅在|全无效|无效warp|全部越界',ask):return fields,None
    if not re.search('分歧|发散|diverg',ask) or not re.search('warp|线程束',ask):return fields,None
    return fields,exact(m,ex,'组|warp[s]?|线程束')

def residency(s):
    # Track the scope of each quantity. Per-thread register counts and per-block
    # shared memory must not accidentally be read as SM resource ceilings.
    s=s.replace('threadblock','block').replace('个','').replace('每一','每')
    t=get(s,r'每'+BLOCK+r'(?:中|内)?(?:有|分配|为|含有|含|用|使用|包含|=|大小为|配置|启动)?'+N+'(?:线程(?!块)|threads?)',
          N+r'(?:线程|threads?)/(?:块|block)',r'(?:blocksize|块大小)'+IS+N)
    r=get(s,r'每(?:一)?线程(?:需要|消耗|占用|使用|分配|分得|用|有|=|需)?'+N+r'(?:寄存器|registers?)',
          N+r'(?:寄存器|registers?)/(?:线程|thread)')
    def memory(n,u):return int(n)*(1024 if u in ['kb','kib'] else 1)
    ms=r'(\d{1,8})(kib|kb|b|字节|bytes?)'
    each=r'每'+BLOCK+r'(?:中|内)?(?:需|需要|消耗|使用|用|分配|占用|共享内存为|共享内存=|有|为|=)?'+ms
    alloc={memory(*p) for p in re.findall(each,s)}
    if len(alloc)!=1:sh=None
    else:sh=alloc.pop()
    # A warp count immediately after per-block threads is not an SM limit.
    if t and width(s):
        note=r'(?<!\d)'+str(t)+r'线程\((?:共|即|合计)?(\d+)warps?\)'
        if any(int(x)!=ceil(t,width(s)) for x in re.findall(note,s)):return [t],None
        s=re.sub(note,str(t)+'线程',s)
    base=re.sub(each+r'(?:的)?(?:共享内存|共享存储器|sharedmemory)?','',s)
    base=re.sub(r'每'+BLOCK+r'(?:中|内)?(?:有|分配|为|含有|含|用|使用|包含|=|大小为|配置|启动)?'+N+r'(?:线程(?!块)|threads?)','',base)
    base=re.sub(r'每线程(?:需要|消耗|占用|使用|分配|分得|用|有|=|需)?'+N+r'(?:寄存器|registers?)','',base)
    T=get(base,N+r'(?:线程(?!块|/)|threads?(?!/))',r'(?:线程上限|最大线程数)'+IS+N)
    B=get(base,N+r'(?:线程块|块|blocks?|cta)',r'(?:块上限|最大块数)'+IS+N)
    R=get(base,N+r'(?:寄存器|registers?)(?!/)',r'(?:寄存器总数|寄存器上限)'+IS+N)
    W=get(base,N+r'warp(?:s)?(?!大小|宽度)',r'warp上限'+IS+N)
    capacities={memory(*p) for p in re.findall(ms,base)}
    S=capacities.pop() if len(capacities)==1 else None
    ws=width(s)
    sm_count=get(s,N+r'sm(?!上)',r'sm(?:总数|数量|个数)'+IS+N)
    count=sm_count if sm_count is not None else 1
    fleet=bool(re.search(r'(?:全部|所有|全体)(?:\d+)?sm|整(?:张)?(?:gpu|显卡)|全卡',s))
    asks_total=bool(re.search(r'(?:至少|最少|总共|总计|一共|共计|合计|共需|总数|总块数).{0,12}(?:启动|驻留|需要|块|block)',s))
    W0=W or (T//ws if T and ws else None)
    fields=[t,T,B,W0,r or 0,R,sh or 0,S/1024 if S else None,count,ws]
    explicitly_full=fleet and bool(re.search('占满|满载|饱和|最大驻留|满驻留',s))
    if not t or not ws or not W0 or t>1024 or ws>128:return fields,None
    if not (T and B):
        # With an explicit saturation question use only given ceilings, never invent a block limit.
        if not (explicitly_full and W and r and R and (T or not re.search(r'线程上限|最大线程数|\d+线程(?!块)',base))):return fields,None
        if B is None and re.search(r'块上限|最大块数|\d+(?:线程块|块|blocks?)',base):return fields,None
        if B==0 or T==0:return fields,None
    if 'num_warps' in s and get(s,'num_warps'+IS+N)!=ceil(t,ws):return fields,None
    if re.search('分配粒度为|向上取整到|按.{1,6}粒度分配|多个核函数|并发kernel|不同大小|几张|每sm中每|每块寄存器|每线程共享内存|寄存器/块',s):return fields,None
    if '寄存器' in s or 'register' in s:
        if not (r is not None and R) and not re.search('忽略寄存器|不考虑寄存器',s):return fields,None
    if '共享' in s or 'shared' in s or re.search(ms,s):
        if not (sh is not None and S) and not re.search('忽略共享|不考虑共享',s):return fields,None
    if not (explicitly_full or '驻留' in s or 'occupancy' in s or '占用率' in s or 'resident' in s or '常驻' in s):return fields,None
    limits={}
    if B:limits['块上限']=B
    if T:limits['线程']=T//t
    limits['warp']=W0//ceil(t,ws)
    if r and R:limits['寄存器']=R//(t*r)
    if sh and S:limits['共享内存']=S//sh
    b=min(limits.values())
    thread=Fraction(100*b*t,T) if T else None
    warps=Fraction(100*b*ceil(t,ws),W0)
    why='按题中资源上限，忽略分配粒度。每 SM 可驻留块数取最小值。'+'，'.join(k+' '+str(v) for k,v in limits.items())+f'，取 {b} 块。'
    if not B or not T:why+=' 未列出的资源假设不构成额外限制。'
    if T:why+=f'线程占用率 {b}×{t}/{T} = {fmt(thread)}%，'
    why+=f'warp 占用率 {b}×{ceil(t,ws)}/{W0} = {fmt(warps)}%。'
    if r:why+=f' 每块用 {t*r} 个寄存器。'
    if sh:why+=f' 每块使用 {sh} B 共享内存。'
    if fleet or (asks_total and re.search(r'\d+sm|sm总数|sm数量|sm个数',s)):
        # Only a simultaneous maximum over all SMs is count × b.
        if not (sm_count and b and asks_total and re.search(r'占满|满载|饱和|最大驻留|满驻留|驻留上限|驻留达到最大|最多同时驻留|同时最多驻留',s)):return fields,None
        if not re.search(r'多少(?:线程)?块|几(?:线程)?块|总块数',s) or re.search('占用率|每sm.{0,9}(?:多少|几)(?:线程)?块|只用|部分sm|分批|分轮|预留|空闲',s):return fields,None
        why+=f' 全部 {sm_count} 个 SM 同时达到最大驻留需 {sm_count}×{b} = {sm_count*b} 块。'
        return fields,exact(sm_count*b,why,'个|块|线程块|blocks?')
    if re.search('瓶颈|限制资源|受限于',s):
        tags=[k for k,v in limits.items() if v==b]
        if len(tags)!=1 or not re.search('多少(?:线程)?块|几(?:线程)?块|块数',s):return fields,None
        def resource(o):
            m=re.fullmatch(N+r'(?:个?(?:线程块|块|blocks?))?[,、;](?:受限于|受|瓶颈(?:是|为)?|限制因素是)?(?:最大|可驻留)?(共享内存|共享存储器|寄存器|线程块|线程|块|warp|线程束)(?:数量|数|上限|容量)?(?:限制)?',o)
            if m:return int(m[1]),{'块':'块上限','线程块':'块上限','线程束':'warp','共享存储器':'共享内存'}.get(m[2],m[2])
        return fields,((b,tags[0]),why+' 唯一最紧的资源限制为'+tags[0]+'。',resource,None)
    occ=warps if 'warp占用' in s else thread
    if warps!=thread and not re.search('线程占用|warp占用',s) and re.search('占用|occupancy',s):return fields,None
    def read(o):
        m=re.fullmatch(r'(\d+)(?:个?(?:线程块|块|blocks?))?(?:,|、|和|与|对应|及|占用率)+(\d+(?:\.\d+)?)%',o)
        if m:return int(m[1]),Fraction(m[2])
    if re.search('占用率|occupancy',s):
        if re.search('多少.{0,4}(?:块|block)|块数|几个?(?:线程)?块',s):
            return fields,((b,occ),why,read,None)
        def pct(o):
            if o.endswith('%'):return numeric(o[:-1])
        return fields,(occ,why,pct,None)
    if re.search('多少.{0,4}(?:块|block)|块数|几个?(?:线程)?块',s):
        return fields,exact(b,why,'块|线程块|blocks?')
    return fields,None


def conv(s):
    d=3 if re.search('3d|三维|立方',s) else 2 if re.search('2d|二维|方阵|矩阵|[0-9]x[0-9]',s) else 1
    mp=r'(?:卷积核|掩码|滤波器|模板|mask|filter|kernel)'
    op=r'(?:输出|output)(?:的)?(?:tile|块|瓦片|分块)?'
    ip=r'(?:(?:二维|2d)?(?:输入(?:数组|矩阵|方阵|信号|图像)?|数组|图像|矩阵|方阵|input))'
    size=r'(?:的)?(?:宽度|长度|边长|大小|尺寸|宽|size|为)?'+IS
    a,b=pair(s,op+size+DIMS,DIMS+r'的?'+op)
    m,k=pair(s,mp+size+DIMS,DIMS+r'的?'+mp)
    n,z=pair(s,ip+size+DIMS,DIMS+r'的?'+ip)
    if not m:m=get(s,mp+'(?:m)?'+size+N+r'(?![x*])',r'(?:长度|宽度|边长|大小|尺寸)'+IS+N+'的?'+mp,r'(?<![a-z_])m='+N)
    if not n:n=get(s,ip+size+N+r'(?![x*])',r'(?:长度|宽度|边长)'+IS+N+r'的?(?:一维)?'+ip,r'(?<![a-z_])n='+N)
    if not a:a=get(s,op+size+N+r'(?![x*])')
    fields=[d,n,m,a]
    if not m or re.search('多通道|转置|不补零|不填充|无补零|反卷积|因果|非零填充|valid|步长(?:为|=|是)?[2-9]|膨胀(?:率)?(?:为|是|=)?[2-9]|stride(?:=|is)?[2-9]|dilation[=:]?[2-9]|分离卷积|镜像|循环填充|周期边界',s):return fields,None
    steps=re.findall(r'(?:步长|stride|膨胀率|dilation)'+IS+N,s)
    if steps and any(int(x)!=1 for x in steps):return fields,None
    if d==3 and re.search(r'\d[x*]\d+[x*]',s):
        # The linked calculator assumes a cube. Do not silently drop the z extent.
        triples=re.findall(r'(?<!\d)(\d+)[x*](\d+)[x*](\d+)(?!\d)',s)
        if re.search(r'\d[x*]\d+[x*]\d+[x*]|分组卷积|深度可分离',s):return fields,None
        if not a or len(triples)!=2 or any(x!=y or y!=z for x,y,z in triples):return fields,None
        if sorted(int(t[0]) for t in triples)!=sorted([a,m]):return fields,None
        if re.search(r'通道|channels?|膨胀|dilat',re.sub('单输入通道|单通道|无膨胀|膨胀率为1','',s)):return fields,None
        if not re.search('单通道|单输入通道|halo|光环',s):return fields,None
    if not (m%2) or (k and k!=m) or (b and b!=a) or (z and z!=n):return fields,None
    if a and re.search('输入.*(?:宽|边长|尺寸|大小|元素|tile|块)|inputtile',s) and not re.search('平均|访问次数|分歧|输出元素|复用|加载次数|线程数|字节|乘法',s):
        v=a+m-1
        explain=f'步长 1、无膨胀时，每维输入范围为输出长度加卷积核长度减 1。{a}+{m}−1={v}。'
        if d==3:explain+=f'按单通道计，含 halo 加载 {v}×{v}×{v}，共 {v**3} 个元素。'
        if d==2:explain+=f'含 halo 加载 {v}×{v}，共 {v*v} 个元素。'
        if re.search('多少个?(?:输入)?元素|元素(?:总)?数|多少个?数|多少个?像素',s):return fields,exact(v**d,explain,'元素|个|像素')
        if d==2:
            def read(o):
                match=re.fullmatch(DIMS,o)
                if match:return (int(match[1]),int(match[2]))
                if re.search('边长|宽度',s):
                    x=numeric(o,'像素|元素')
                    if x is not None:return (x,x)
            return fields,((v,v),explain,read,None)
        if d==1:return fields,exact(v,explain,'元素|像素')
    if not n or n<m//2 or a or not re.search('乘法|乘运算|multiplicat|乘了|乘几次',s):return fields,None
    if not re.search('等长|same|补零|补0|边界|光环|halo|越界',s):return fields,None
    skip=re.search('跳过|不计|不执行|不做|忽略|省略|不参与|不进行|skip|不含|排除',s)
    include=re.search('也(?:要|参与|计|做)|仍(?:要|执行|计|做)|包含补零|包括补零|计入|全都参与',s)
    if bool(skip)==bool(include):return fields,None
    r=m//2;per=n*m-r*(r+1)
    total=(n*m)**d;used=per**d
    value=used if skip else total
    if re.search('少(?:做|执行|算|了)|减少|省去|节省|省下|避免了|跳过了多少',s):value=total-used
    why=(f'等长输出，半径 r={r}。每维两端合计排除 r(r+1)={r*(r+1)} 次，'
         f'每维有效配对 {n}×{m}−{r}×{r+1}={per}。{d} 维跳过越界共 {per}^{d}={used} 次，计入补零共 {total} 次，差 {total-used} 次。')
    return fields,exact(value,why,'次(?:乘法)?|次乘法运算', 'c2-14' if d==1 else 'c2-15')

def convolution_values(s):
    term=r'([+-]?\d{1,6}(?:\.\d{1,6})?(?:/[1-9]\d{0,4})?(?:,[+-]?\d{1,6}(?:\.\d{1,6})?(?:/[1-9]\d{0,4})?){0,99})'
    arrs=re.findall(r'[\[{]'+term+r'[\]}]',s)
    i=get(s,r'(?:p|y|out|output)\['+N+r'\]',r'(?:下标|输出位置)'+IS+N)
    direct=re.search('不翻转|不反转|互相关|从左到右|按课件',s)
    rev=0 if direct else int(bool(re.search('翻转|反转|逆序',s)))
    arrs=[seq for seq in arrs if ',' in seq]
    fields=[*(arrs+[None,None])[:2],i,rev]
    if len(arrs)!=2 or i is None or not re.search('越界补零|补0|补零|zeropad',s):return fields,None
    a,m=([Fraction(v) for v in seq.split(',')] for seq in arrs)
    if not (len(m)%2 and i<len(a)) or not (direct or rev):return fields,None
    if rev:m.reverse()
    z=sum((a[i+j-len(m)//2] if 0<=i+j-len(m)//2<len(a) else 0)*x for j,x in enumerate(m))
    return fields,exact(z,f'下标从零起算，按指定方向将掩码与输入对齐，越界用零。位置 {i} 的输出为 {z}。')

def padding_access(s):
    # A change of pitch is safe only for an explicit final column read.
    changes=list(re.finditer('改为|改成|调整为',s))
    if len(changes)!=1:return
    last=s[changes[0].end():]
    if not re.search('按列|逐列|列读',last) or not re.search('填充|padding|pad',last):return
    if re.search('写入|写操作|半个?warp|部分|屏蔽|非连续|除外|增加几轮|比原|之前|是否|交换|对比|冲突的bank|多少个?bank|同时|改前|先后',last):return
    shape=pair(last,r'\['+N+r'\]\['+N+r'\]')
    pitch=get(last,r'(?:字步长|步长|stride)(?:变为|变成|为|=|是)'+N+r'(?!字节|bytes?|b)')
    if not pitch or pitch!=shape[1] or not shape[0]:return
    if not re.search('warp|线程束',s) or not re.search('float|32位|4字节',s):return
    if re.search(r'半个?warp|部分线程|半线程束|double|float[24]|64位|16位|8位|双端口|多端口',s):return
    count=get(s,N+r'个?(?:存储体|banks?)(?!宽)')
    lanes=width(s)
    unit=get(s,r'(?:bank|存储体)(?:的)?(?:宽度|宽|大小)'+IS+N+UNIT)
    if not (count and lanes and unit==4 and lanes<=shape[0]):return
    return f'{count}个bank每bank宽4字节{lanes}个线程按列读取float步长为{pitch}个字,几路冲突'

def banks(s):
    b=get(s,N+r'个?(?:存储体|banks?)(?!宽)',r'(?:bank数|bank数量|存储体数)'+IS+N)
    w=get(s,N+r'个?(?:相邻|活跃|连续)?(?:线程(?!块)|lanes?)')
    if not w and re.search('一个warp|每个?warp|满warp|整(?:个)?warp|全warp',s):w=width(s)
    word=get(s,r'(?:bank|存储体)(?:的)?(?:宽度|宽|大小)'+IS+N+UNIT)
    stride=get(s,r'(?:步长|stride)'+IS+N+r'(?!字节|bytes?|b)',r'\[(?:lane(?:id)?|tid|threadidx\.x|i)\*'+N+r'(?:\+\d+)?\]',r'\['+N+r'\*(?:lane(?:id)?|tid|threadidx\.x|i)(?:\+\d+)?\]')
    start=get(s,r'\[(?:lane(?:id)?|tid|threadidx\.x|i)\*\d+\+'+N+r'\]') or 0
    if stride is None and re.search(r'(?:同一地址|相同地址|所有.*读取\w+\[0\])',s):stride=0
    byte_pattern=r'(?:步长|stride)'+IS+N+r'(?:个)?'+UNIT+r'(?!it)'
    byte_steps={int(m[1]) for m in re.finditer(byte_pattern,s)}
    conversion=''
    if byte_steps or re.search('字节步长|bytestride',s):
        unknown=[b,w,None,start]
        if not (len(byte_steps)==1 and word==4):return unknown,None
        raw=byte_steps.pop()
        if raw%4 or not re.search(r'32位|float(?!\d)|int32|(?:每(?:个)?元素|每个?线程(?:读取)?|读(?:取)?(?:一个)?)(?:为|占)?4'+UNIT,s):return unknown,None
        # Compare independent word/array strides with the converted byte quantity.
        words={int(m[1]) for m in re.finditer(r'(?<!\d)'+N+r'个?(?:32位)?字(?!节)',s)}
        if (stride is not None and stride!=raw//4) or (words and words!={raw//4}):return unknown,None
        if re.search('非对齐|未对齐|错位|不对齐|向量化|每线程读取(?:两个|多个)',s):return unknown,None
        stride=raw//4
        conversion=f'每字 4 B，字节步长 {raw} B 换算为 {raw}÷4={stride} 个字。'
        s=re.sub(byte_pattern,'字步长'+str(stride),s)
    if '][' in s:
        unknown=[b,w,None,0]
        # Only one declared 32-bit scalar tile and one matching, in-bounds read.
        decl=re.search(r'__shared__(?:float(?!\d)|(?:unsigned)?int(?:32_t)?(?!\d))([a-z_]\w*?)\['+N+r'\]\['+N+r'\]',s)
        if 'warp' in s and (width(s) is None or re.search(r'完整|满warp|全部线程',s) and width(s)!=w):return unknown,None
        if not decl or not w or word!=4 or s.count('][')!=2 or s.count('__shared__')!=1:return unknown,None
        if re.search(r'按块|半个?|部分|掩码|屏蔽|分支|写|转置|比较|分别|向量化|二维线程块|blockdim|threadidx\.[yz]|float[234]|int[24](?!\d)',s):return unknown,None
        if not re.search('读取|读|访问|load',s) or re.search(r'\]\s*=(?!=)',s):return unknown,None
        name,rows,cols=decl[1],int(decl[2]),int(decl[3])
        access=re.search(r'(?<![a-z0-9_])'+re.escape(name)+r'\[(threadidx\.x|\d+)\]\[(threadidx\.x|\d+)\]',s[decl.end():])
        if not access or (access[1]=='threadidx.x')==(access[2]=='threadidx.x'):return unknown,None
        by_col=access[1]=='threadidx.x'
        fixed=int(access[2] if by_col else access[1])
        if w>(rows if by_col else cols) or fixed>=(cols if by_col else rows):return unknown,None
        if re.search('按行|逐行' if by_col else '按列|逐列',s):return unknown,None
        step=cols if by_col else 1
        if stride not in (None,step) or re.search(r'(?:步长|stride)',s) and stride is None:return unknown,None
        stride=step
        start=fixed if by_col else fixed*cols
        conversion+=(f'数组每行 {cols} 个字。固定列 {fixed}，threadIdx.x 每加 1 跨过一行，步长 {cols} 个字。' if by_col else
                     f'固定行 {fixed}，threadIdx.x 对应相邻列，步长为 1 个字。')
    fields=[b,w,stride,start]
    if not (b and w and b<=1024 and w<=1024 and stride is not None):return fields,None
    if word not in (None,4) or re.search('双端口|多端口|分两|原子|写入|写操作|double|float[24]|64位|16位|8位|非连续|间隔活跃|步长.{0,5}(?:字节|bytes)|半个warp|半warp|\\bhalf\\b',s):return fields,None
    if not re.search('32位|4字节|4b|float|int|步长.{0,4}字|stride.{0,6}word',s):return fields,None
    if not re.search('冲突|几轮|多少轮|几路|conflict',s):return fields,None
    if re.search('多少个?bank|几个?bank|冲突的bank数|不同bank|多少个?线程',s):return fields,None
    slots={}
    for i in range(w):
        a=start+stride*i;slots.setdefault(a%b,set()).add(a)
    count=max(map(len,slots.values()))
    def read(o):
        o=re.sub(r'^仍(?:是|为)','',o)
        proof=re.fullmatch(r'(.+?)\((\d+)轮,(?:因为|因)?gcd\((\d+),(\d+)\)=(\d+)\)',o)
        if proof:
            if (int(proof[2])!=int(proof[5]) or
                {int(proof[3]),int(proof[4])}!={stride,b} or math.gcd(stride,b)!=int(proof[5])):return
            o=proof[1]+'('+proof[2]+'轮)'
        m=re.fullmatch(r'(无冲突|无bank冲突|不冲突|没有冲突|无|\d+)(?:路|轮|次|way|-way)?(?:bank)?(?:冲突)?(?:\((\d+)(?:轮|路|次)\))?',o)
        if not m:return
        num=int(m[1]) if m[1].isdigit() else 1
        if m[2] and int(m[2])!=num:return
        return num
    if stride==0:
        why='各 lane 读取同一地址，可广播，只需 1 轮。'
    elif w==b:
        why=f'按 4 B 字、单端口 bank 和满组访问，bank=(起点+lane×{stride}) mod {b}。gcd({stride},{b})={count}，使用 {len(slots)} 个 bank，需 {count} 轮。'
    else:why=f'按 4 B 字和单端口，逐 lane 取地址模 {b}，每个 bank 的不同地址数最大为 {count}，需 {count} 轮。'
    return fields,(count,conversion+why,read,None)

def transfer(s):
    # Return the number of units, bytes per unit and an optional breakdown.
    # A single combined count and a read count followed by a write count are distinct.
    if re.search(r'命中率|另有|缓存复用|tbps.*gb/s|压缩率|不计写|忽略写|额外.{0,6}流量|加上',s):
        return None,None,''
    amount=r'(?:总(?:流量|字节数|访存量)|(?:合计|总计|共计|共|一共)(?:访问|访存|传输|流量|读写|读写量|读写流量)?|(?:读写|访存|传输)(?:合计|总量|共|总计)?)'+IS+N+UNIT+r'(?!/|ps)'
    totals={int(m[1]) for m in re.finditer(amount,s)}
    if len(totals)>1:return None,None,''
    total=next(iter(totals),None)
    sizes={'float':4,'fp32':4,'单精度':4,'双精度':8,'fp64':8,'fp16':2,'double':8,'half':2,'32位':4,'64位':8,'16位':2}
    kind=r'(?:float(?!\d)|double|half|fp(?:16|32|64)|[单双]精度|(?:16|32|64)位)'
    common=get(s,r'(?:每次|每个|每元素|每次访问|每次传输|每个元素|均为)(?:访问|传输|占|为)?'+N+UNIT)
    def part(t):
        m=re.match(r'(?:了|出|回|入)?(?:共|各|到全局内存|至全局内存)?'+IS+N+r'(个|次)?(.*)',t)
        if not m:return None
        n,unit,rest=int(m[1]),m[2],m[3]
        if not unit and re.match(UNIT+r'(?!/|ps)',rest):return (1,n)
        size=re.match(N+UNIT,rest)
        typ=re.match(kind,rest)
        b=int(size[1]) if size else sizes[typ[0]] if typ else common if unit else None
        if not b or not n or (common and b!=common):return None
        if size:
            typ=re.match(kind,rest[size.end():])
            if typ and sizes[typ[0]]!=b:return None
        return n,b
    # Strip explicit totals only for counting component transfers.
    body=re.sub(amount,';',s)
    both=re.search('(?:读写各|读取和写回各|读取和写入各|读和写各)',body)
    split=bool(re.search(r'读(?!写)|载入|加载|load',body) and re.search('写|存回|存储到|store',body))
    if both or split:
        if both:
            parts=[part(body[both.end():])]*2
        else:
            verbs=list(re.finditer(r'读取|读入|读出|载入|加载|load|读(?!写)|写入|写回|存回|存储到|store|(?<!读)写',body))
            parts=[part(body[m.end():]) for m in verbs]
        if len(parts)>=2 and all(parts):
            real=sum(n*b for n,b in parts)
            if total is not None and total!=real:return None,None,''
            uniform=len({z for _,z in parts})==1
            count,size=(sum(n for n,_ in parts),parts[0][1]) if uniform else (1,real)
            return count,size,'读写流量 '+' + '.join(f'{n}×{b}' for n,b in parts)+f' = {real} B。'
        if not total:return None,None,''
    if total is not None:
        return 1,total,f'题干给出读写合计 {total} B，以总量为一组。'
    if re.search('分别|另.{0,4}写|再写|各自|以及.{0,8}(?:读取|写回)',s):return None,None,''
    nb=get(s,N+r'个?(?:次)?(?:\d+字节|32位|64位|float|double|单精度|双精度|访存|内存访问)',N+r'次(?:全局内存|访存)')
    size=get(s,r'(?:每次|每个|每元素|个|次)(?:访问|传输|占)?'+N+UNIT)
    if not size:
        known={sizes[m[0]] for m in re.finditer(kind,s)}
        size=known.pop() if len(known)==1 else None
    return nb,size,''

def roof(s):
    def measure(pattern):
        seq={Fraction(m[1])*(1000 if m[2]=='t' else 1) for m in re.finditer(pattern,s)}
        return seq.pop() if len(seq)==1 else None
    peak=measure(D+r'([tg])flops?(?:/s)?')
    bw=measure(D+r'([tg])b(?:/s|ps|每秒)')
    f=get(s,N+r'次?(?:浮点(?:运算|操作|计算)|flops?(?![a-z/]))')
    nb,size,reason=transfer(s)
    fields=[f,nb,size,float(peak/1000) if peak else None,float(bw) if bw else None]
    if not (f and nb and size):return fields,None
    rate=Fraction(f,nb*size)
    why=reason+f'算术强度 {f}/({nb}×{size})={fmt(rate)} FLOP/B。'
    if not (peak and bw):
        if re.search('算术强度|计算强度',s) and not re.search('瓶颈|受限|平衡点|区间|bound|上界',s):
            return fields,exact(rate,why,'flops?/(?:b|byte|字节)')
        return fields,None
    ridge=peak/bw
    labels=('内存带宽受限','平衡点','计算受限')
    key=0 if rate<ridge else 1 if rate==ridge else 2
    why+=f'平衡点 {fmt(peak)}/{fmt(bw)}={fmt(ridge)} FLOP/B。结论为{labels[key]}，性能上界 {fmt(min(peak,rate*bw))} GFLOP/s。'

    # Validate all fields, not only the first number in a compound answer.
    if re.search('(?:算术|计算)强度',s) and re.search('瓶颈|受限|bound',s) and re.search('性能上界|性能上限|理论性能|最高性能|峰值性能|最大吞吐量',s):
        top=min(peak,rate*bw)
        def triple(o):
            m=re.fullmatch(D+r'flops?/(?:b|byte|字节)[,、;](内存带宽受限|内存受限|带宽受限|访存受限|存储受限|memory-?bound|bandwidth-?bound|平衡点?|balanced|计算受限|算力受限|compute-?bound)[,、;](?:上限|上界|最高|性能上限|性能上界|最高性能|理论最高性能)?'+IS+D+r'([gt])flops?(?:/s)?',o)
            if not m:return
            tag=2 if re.match('计算|算力|compute',m[2]) else 1 if re.match('平衡|balanced',m[2]) else 0
            return Fraction(m[1]),tag,Fraction(m[3])*(1000 if m[4]=='t' else 1)
        why+=f' min({fmt(peak)}, {fmt(rate)}×{fmt(bw)}) = {fmt(top)} GFLOP/s = {fmt(top/1000)} TFLOP/s。'
        return fields,((rate,key,top),why,triple,None)
    if re.search('性能上界|性能上限|理论性能|理论最高性能|最大吞吐量',s) and not re.search('提高|降低|加速比|差值|变化|百分比|优化后|占峰值|效率|算术强度及|算术强度和',s):
        def performance(o):
            m=re.fullmatch(D+r'([gt])flops?(?:/s)?',o)
            if m:return Fraction(m[1])*(1000 if m[2]=='t' else 1)
        return fields,(min(peak,rate*bw),why+f' 取 min({fmt(peak)}, {fmt(rate)}×{fmt(bw)})。',performance,None)
    def read(o):
        if re.search('不|非|未|或|而|均|都|无关|无法|不足|以上|flops?/(?:kb|mb|bit)',o):return
        tags=[i for i,pat in enumerate((r'内存受限|带宽受限|访存受限|存储受限|memory-?bound|bandwidth-?bound',r'平衡点|平衡|balanced',r'计算受限|算力受限|计算吞吐受限|compute-?bound')) if re.search(pat,o)]
        if len(tags)!=1:return
        numbers=re.findall(SCALAR,o)
        if len(numbers)>1:return
        return (Fraction(numbers[0]) if numbers else None,tags[0])
    if not re.search('受限|瓶颈|区间|bound|属于|类型|制约|限制',s):
        if re.search('算术强度|计算强度',s) and not re.search('平衡点|上界|峰值性能是多少',s):
            return fields,exact(rate,why,'flops?/(?:b|byte|字节)')
        return fields,None
    expected=rate if re.search('强度.{0,6}(?:以及|和|与|及|,)|强度和|强度及',s) else None
    return fields,((expected,key),why,read,None)

def fixed_burst(s):
    # The number of transfers is stated. Geometry cannot be inferred from a stride.
    n=get(s,N+r'个?线程(?!块)',WARPS+r'(?:大小|宽度)'+IS+N)
    size=get(s,r'每个?线程(?:读取|读|访问|取|写入)?'+IS+r'(?:1个|一个)?'+N+UNIT)
    seg=get(s,r'(?:每次|固定|每次固定|突发|burst)(?:传输|读取|传送|大小|长度)'+IS+N+UNIT,
             N+UNIT+r'(?:的)?(?:dram)?(?:突发|burst)')
    count=get(s,r'(?:独占|需要|占用|产生|触发了?)'+IS+N+r'次(?:(?:完整|独立)的?)?(?:\d+'+UNIT+')?(?:的)?(?:dram)?(?:突发|burst)')
    peak=get(s,r'(?:峰值带宽|带宽峰值|带宽上限)'+IS+N+'gb/s')
    fields=[n,size,seg,count,peak]
    if not all(fields) or n>128 or size*n>count*seg:return fields,None
    if not re.search(r'(?:每个?|一个完整)'+WARPS,s) or not re.search('利用率',s) or not re.search('有效吞吐量|有效带宽',s):return fields,None
    if re.search('不同warp|额外|部分活跃|未满|半个?warp|多次访问|多条指令',s):return fields,None
    if re.search('独立',s) and not re.search(r'次独立的?'+N+UNIT+r'(?:的)?(?:dram)?(?:突发|burst)',s):return fields,None
    if re.search('命中|交错|多个元素|重复|压缩|平均|加上|额外|读写各|写回|(?:其他|其余)warp共享|部分线程',s):return fields,None
    if re.search('非连续|间隔',s) and not re.search('独占|完整的?',s):return fields,None
    if '复用' in s and not re.search('未.{0,10}复用|忽略.{0,6}复用|不.{0,6}复用|无(?:缓存)?复用',s):return fields,None
    if re.search(r'float(?![0-9])|32位',s) and size!=4:return fields,None
    if re.search(r'double|64位',s) and size!=8:return fields,None
    if re.search(r'half|16位',s) and size!=2:return fields,None
    if re.search(r'每个?线程.{0,6}(?:[2-9]|[1-9]\d+)个',s):return fields,None
    useful=n*size;sent=count*seg
    util=Fraction(useful,sent);speed=peak*util
    why=(f'按题设每个 warp 传输 {count} 次，每次 {seg} B，共 {sent} B。有效数据 {n}×{size}={useful} B。'
         f'利用率 {useful}/{sent}={fmt(100*util)}%，有效带宽上限 {peak}×{fmt(util)}={fmt(speed)} GB/s。')
    def read(o):
        m=re.fullmatch(D+r'%(?:,|、|和|与|;)'+D+r'([gt])b/s',o)
        if m:return Fraction(m[1]),Fraction(m[2])*(1000 if m[3]=='t' else 1)
    return fields,((100*util,speed),why,read,None)

def burst(s):
    n=get(s,N+r'个?(?:相邻|连续|活跃)?线程(?!块)',r'连续(?:读|读取|访问|写入)'+N+'个?(?:元素|float|double)')
    size=get(s,r'每个?线程(?:读取|读|访问|写入|取|写)?'+IS+N+UNIT,r'每个?元素(?:大小|占)?'+IS+N+UNIT)
    if not size and re.search('float|32位|单精度',s):size=4
    seg=get(s,N+UNIT+r'(?:的)?(?:对齐)?(?:段|分段|突发|burst|segment)',r'(?:段长|段大小|突发大小|burstsize)'+IS+N+UNIT)
    off=get(s,r'(?:偏移|错开|偏离|offset)(?:量|了|为|是|=|:|of)?'+N+UNIT)
    offsets={int(m[1]) for m in re.finditer(r'(?:偏移|错开|偏离|offset)(?:量)?'+IS+N,s)}
    if re.search('从段首|起始地址对齐|首地址对齐|从对齐地址|段首对齐',s):offsets.add(0)
    if len(offsets)>1 or re.search(r'未对齐|不对齐|偏移(?:量)?(?:为|=)?\d+个?元素',s):return [n,size,seg,None],None
    if off is None and offsets=={0}:off=0
    if off is None and len(offsets)==1:
        off=get(s,r'偏移量'+IS+N+UNIT)
    fields=[n,size,seg,off]
    if not (n and size and seg and off is not None) or off>=seg:return fields,None
    if not re.search('连续|相邻|contiguous',s) or not re.search('几|多少|howmany|段数',s):return fields,None
    if re.search('跨步|步长|间隔|稀疏|非连续|不连续|发散|合并后|至少还|多出|增加|命中率|多读|多余|多少字节|哪一段|几个线程|几个字节',s):return fields,None
    end=off+n*size;count=ceil(end,seg)
    if '利用率' in s:
        if not re.search(r'(?:带宽|突发(?:传输)?|传输|访存|总线|有效)的?利用率',s):return fields,None
        if re.search('线程利用率|warp利用率|提高|降低|缓存命中|复用后|同时写入|分别|读写各|两次|且写|写回|实际带宽',s):return fields,None
        if not re.search('连续(?:读取|读|访问|写入)|连续的?(?:地址|区域|数据)|连续存放|连续线程|连续元素',s):return fields,None
        totals={int(m[1]) for m in re.finditer(r'共'+N+UNIT,s)}
        if totals and totals!={n*size}:return fields,None
        rate=Fraction(100*n*size,count*seg)
        why=(f'有效载荷 {n}×{size}={n*size} B，区间 [{off}, {end}) 覆盖 {count} 个段。'
             f'按整段传输 {count}×{seg}={count*seg} B，利用率 {n*size}/{count*seg}={fmt(rate)}%。')
        return fields,(rate,why,lambda o:numeric(o[:-1]) if o.endswith('%') else None,None)
    return fields,exact(count,f'访问区间 [{off}, {end})，共 {n}×{size}={n*size} B。末字节下标 {end-1}，覆盖 ⌊{end-1}/{seg}⌋+1={count} 个对齐段。','段|突发|次|segments?')


def vector(s):
    n=get(s,r'(?:向量|数组|vector)(?:的)?(?:长度|length|大小)'+IS+N,r'\bn='+N)
    b=get(s,r'每个?'+BLOCK+r'(?:中|内)?(?:有|含有|含|包含|分配|配置|大小为|=|为|启动)?'+N+'个?线程',
          BLOCK+r'(?:size|大小)'+IS+N,N+'个?线程/(?:块|block)')
    nb=get(s,N+r'个?(?:线程块|块|blocks?)(?!大小|内|中)')
    ws=width(s)
    fields=[n or (nb*b if not n and b and nb else None),b,ws]
    if not ws or ws>128 or not b or not 0<b<=1024:return fields,None
    if re.search('至少有|不等|以外|不算|不计|跨步|grid[-_]?stride|每个?sm|多于|[0-9]x[0-9]|每个?线程(?!块).{0,5}(?:[2-9]|两|多)个',s):return fields,None
    if nb and not n and re.search('最后(?:一|1)?个?|末尾?|尾部',s) and re.search(WARPS,s):
        # A partially populated warp is local to its block, even for a full grid.
        per=ceil(b,ws);vacant=per*ws-b;used=ws-vacant
        last=r'每个?'+BLOCK+r'(?:中|内)?的?(?:最后(?:一|1)?个?|末尾?个?|尾部)'+WARPS
        tail=re.search(last,s)
        if not tail or re.search(r'全体线程块|合起来|加起来|各块合计|多余|越界|屏蔽|掩码|分支|分歧|利用率|执行|条件|数组|向量|有效元素|非活跃|未活跃|无效线程|不活跃|不同|各不相同',s):return fields,None
        ask=s[tail.end():]
        idle=r'(?:空闲|空余|未使用|未分配|空置)(?:的)?(?:槽位|槽|位置|lane[s]?)|空位'
        valid=r'(?:有效|活跃|实际)(?:的)?(?:线程|lane[s]?)'
        has_idle,has_used=bool(re.search(idle,ask)),bool(re.search(valid,ask))
        if has_idle==has_used or not re.search('多少|几个|几条|数量',ask):return fields,None
        why=(f'每块单独划分，ceil({b}/{ws})={per} 个 warp。网格共 {nb}×{per}={nb*per} 个 warp。'
             f'每块末 warp 实际分配 {b}−{per-1}×{ws}={used} 个线程，空闲槽位 {ws}−{used}={vacant} 个。')
        value,unit=(vacant,idle) if has_idle else (used,valid)
        before=s[:tail.start()]
        if re.search(r'(?:共|总|整|合计|一共|网格|grid).{0,14}(?:多少个?|几个?|总)'+WARPS+'|总warp数',before):
            return fields,((nb*per,value),why,lambda o:paired_values(o,'个?'+WARPS,'个?(?:'+unit+')'),None)
        if not re.search('多少|几|数量|共计|分别',before):return fields,exact(value,why,unit)
        return fields,None
    if n and re.search('每个?线程(?:只)?(?:负责|计算|处理|产生)(?:一|1)个?(?:输出)?元素',s):
        blocks=ceil(n,b);unused=blocks*b-n;warps=blocks*ceil(b,ws)
        why=f'每块独立分组。最小网格 {blocks} 块，共启动 {blocks*b} 线程，{warps} 个 warp，越界 {unused} 个线程。'
        if re.search('分歧|发散|部分|活跃|有效|利用',s):return fields,None
        if re.search('越界|空闲|多余',s) and 'warp' not in s:return fields,exact(unused,why,'线程','c1-27')
        if re.search(r'多少个?(?:线程块|块|block)|块数为多少',s):return fields,exact(blocks,why,'线程块|块|blocks?','c1-27')
        if re.search(r'多少个?(?:warp|线程束)|总warp数',s):return fields,exact(warps,why,'warp[s]?|线程束|组')
        if re.search(r'(?:网格|grid|启动).{0,12}多少个?线程(?!块)|总线程数',s):return fields,exact(blocks*b,why,'线程|threads?','c1-27')
    if nb and not n and re.search('总共|合计|一共|总计|共需|共分配|总warp',s) and re.search(r'多少个?(?:warp|线程束)|几个?(?:warp|线程束)|总warp数',s):
        if not re.search('分歧|发散|部分|活跃|有效|利用|未满|最后|空位|装满|半warp|warp组|wavefront|amd|可变|diverg',s):
            val=nb*ceil(b,ws)
            return fields,exact(val,f'每块独立划分。{nb} × ceil({b}/{ws}) = {val} 个 warp。','warp[s]?|线程束|组')
    return fields,None

def pitched(s):
    # pitch already denotes bytes. Only the column is scaled by the element width.
    pitch=get(s,r'(?:pitch|行跨度|行间距)'+IS+N+UNIT)
    i,j=pair(s,r'第'+N+r'行[,、]?第'+N+'列',r'(?:元素|坐标|下标|访问|位置|a)\('+N+','+N+r'\)',r'\['+N+r'\]\['+N+r'\]')
    z=get(s,r'每个?元素(?:占|大小)?'+IS+N+UNIT)
    sizes={n for n,t in ((8,r'double|fp64|双精度'),(4,r'float(?!\d)|fp32|单精度'),(2,r'half(?!\d)|fp16|半精度')) if re.search(t,s)}
    if z is not None:sizes.add(z)
    z=sizes.pop() if len(sizes)==1 else None
    fields=[pitch,i,j,z]
    if not pitch or i is None or j is None or not z or (j+1)*z>pitch:return fields,None
    if not re.search('行主序|行优先|row-?major',s) or not re.search('零起算|0起算|从0开始|从零开始|零基|0基|zero-based',s):return fields,None
    if not re.search('字节偏移|byteoffset|偏移.{0,4}字节',s):return fields,None
    if re.search('列主序|列优先|column-?major|从1|从一|三维|3d|子矩阵|转置|相差|负|额外|向量化|(?:double|float|half)[234]|元素偏移|相对于?第|总共|偏移后|行内偏移|元素个数',s):return fields,None
    rows,cols=pair(s,N+r'行'+N+r'列',DIMS+'的?(?:矩阵|数组)')
    if rows is not None and (i>=rows or j>=cols or cols*z>pitch):return fields,None
    val=i*pitch+j*z
    why=f'行跨度 pitch 已按字节给出。零起算，行偏移 {i}×{pitch}={i*pitch} B，列偏移 {j}×{z}={j*z} B。合计 {val} B。'
    return fields,exact(val,why,UNIT)

def indexing(s):
    rows,cols=pair(s,N+r'行'+N+'列',r'(?:矩阵|matrix)(?:的)?(?:尺寸|大小)?'+IS+DIMS)
    if not rows:rows,cols=pair(s,DIMS+r'的?(?:矩阵|matrix)')
    i,j=pair(s,r'(?:元素|下标|坐标|位置|访问|a|m|索引)(?:为|是|=)?[\[(]'+N+','+N+r'[\])]',r'\['+N+r'\]\['+N+r'\]')
    if i is None:
        i=get(s,r'行号'+IS+N);j=get(s,r'列号'+IS+N)
    z=get(s,r'(?:每个?元素|每个|元素)(?:占|大小为)?'+N+UNIT)
    if not z and re.search('float|32位|单精度',s):z=4
    fields=[rows,cols,i,j,z]
    if i is None or j is None or not rows or not cols or i>=rows or j>=cols:return fields,None
    if re.search('pitch|lda|填充|转置|偏移基址|负|从1开始',s) or not re.search('零起算|0起算|从0开始|从零开始|零基|0基|zero-based',s):return fields,None
    row=bool(re.search('行主序|行优先|row-?major',s));col=bool(re.search('列主序|列优先|column-?major',s))
    if row==col:return fields,None
    x,y,n=(i,j,cols) if row else (j,i,rows);val=x*n+y
    why=f'零起算，线性下标 {x}×{n}+{y}={val}。'
    if re.search('字节偏移|byteoffset|偏移.{0,4}字节',s):
        if z:return fields,exact(val*z,why+f'乘每元素 {z} B 得 {val*z} B。',UNIT)
    elif re.search('元素偏移|线性下标|一维下标|一维索引',s):return fields,exact(val,why,'元素')
    return fields,None

def paired_values(o,first,second):
    raw=o.strip('。.')
    if raw.startswith('(') and raw.endswith(')'):raw=raw[1:-1]
    m=re.fullmatch(N+'(?:'+first+r')?(?:[,、;]|以及|和|与)'+N+'(?:'+second+')?',raw)
    if m:return int(m[1]),int(m[2])

def triton(s):
    n=get(s,r'(?:列数|n_cols|n_elements|行长|每行有|元素数|向量长度|n=)'+IS+N,N+'列')
    b=get(s,r'(?:block_size|块长|每块)'+IS+N)
    w=get(s,'num_warps'+IS+N)
    ws=width(s)
    fields=[n,b,w,ws]
    if n and b and w and ws and w*ws<=1024 and ws<=128 and re.search(r'1dvector|一维向量',s):
        if re.search(r'howmany(?:triton)?program(?:instances|s).{0,60}howmany(?:hardware)?threads.{0,18}(?:each|per)program',s) and not re.search('stride|persistent|multipleblocks|overlap|cluster|amd|wavefront|tileper|twotiles|multitile',s):
            count=ceil(n,b);threads=w*ws
            why=f'按每个 program 处理一块，需 ceil({n}/{b})={count} 个 program。每个 program 有 {w} 个 warp，共 {w}×{ws}={threads} 个硬件线程。'
            return fields,((count,threads),why,lambda o:paired_values(o,r'programs?|programinstances?',r'(?:hardware)?threads?(?:perprogram(?:instance)?)?'),'c3-5')
    if w and ws and b and re.search('每个?program|单个program|一个program|每个?实例|(?:per|each|one)(?:triton)?program',s):
        threads=w*ws
        ask=re.search(r'多少个?(?:硬件)?线程(?!块)|(?:硬件)?线程数|howmany(?:hardware)?threads',s)
        avg=re.search(r'平均每个?线程.{0,12}(?:多少|几)个?(?:位置|元素)|howmanyelements.{0,25}(?:each|per)(?:hardware)?thread|elementsperthread',s)
        if ask and threads<=1024 and ws<=128 and not re.search('多块|尾块|最后|部分|向量化|掩码|屏蔽|有效|分片|多维|多行|矩阵|warp专门化|warp_specialize|amd|wavefront|总共|合计',s):
            ratio=Fraction(b,threads)
            why=(f'单个 program 有 {w} 个 warp，每个 warp 有 {ws} 个线程，共 {w}×{ws}={threads} 个线程。'
                 f'块内平均每线程分摊 {b}/{threads}={fmt(ratio)} 个元素，实际映射由编译器决定。')
            if avg and ask.start()<avg.start():
                def per_program(o):
                    en=re.fullmatch(N+r'(?:hardware)?threads?[,;]'+D+r'elements?per(?:hardware)?thread',o)
                    if en:return int(en[1]),Fraction(en[2])
                    m=re.fullmatch(N+r'(?:个?(?:硬件)?线程)?(?:,|、|和|与)(?:平均)?(?:每个?线程)?(?:负责|处理|分摊)?'+D+r'(?:个?(?:元素|位置))?',o.strip('()'))
                    if m:return int(m[1]),Fraction(m[2])
                return fields,((threads,ratio),why,per_program,'c3-5')
            if not re.search(r'平均|多少个?元素|每个?线程|几个?元素',s):
                return fields,exact(threads,why,'(?:硬件)?线程','c3-5')
    if not n or re.search('多块|两块|多个block|每块处理多行|按行分片|分片|notpower|每个program.{0,8}(?:两个|多|[2-9])个?块|二维网格',s):return fields,None
    if re.search('softmax|next_power_of_2|triton.*单行',s) and re.search('块长|block_size|最小.*2的幂',s) and not re.search('多少个?warp|线程数|程序数|块数',s):
        val=1<<(n-1).bit_length()
        fields[1]=b or val
        if not b:
            return fields,exact(val,f'单个块覆盖整行，最小覆盖 {n} 列的 2 的幂是 {val}。softmax 求最大值时，越界位置补 −∞，写回也要用掩码。','元素')
    if b and re.search('向量|vector',s) and not re.search('softmax|矩阵|掩码错误|重复覆盖|重叠',s):
        blocks=ceil(n,b);tail=n-(blocks-1)*b
        ask_blocks=re.search('多少个?program|program(?:数量|数|个数)|几个?program|几块|多少个?块|块数|多少个?程序',s)
        ask_tail=re.search(r'(?:最后|尾部|尾块|末块|末尾|末个)[^,。;!?]{0,42}(?:有效|未被屏蔽|屏蔽掉|无效|越界)',s)
        why=f'一块一个 program，需 ceil({n}/{b}) = {blocks} 个。末块有效 {n}−({blocks}−1)×{b} = {tail} 个元素，屏蔽 {b-tail} 个。'
        if ask_tail and 'tl.program_id' in s:
            if not (re.search(r'pid=tl\.program_id\((?:axis=)?0\)',s) and 'offsets=pid*block_size+tl.arange(0,block_size)' in s
                    and 'mask=offsets<n_elements' in s and re.search(r'tl\.load\(\w+\+offsets,mask=mask\)',s)):return fields,None
            last=get(s,r'最后一个program\(pid='+N)
            if last!=blocks-1 or not ask_blocks or re.search('屏蔽掉多少|无效加载|多少个?无效',s):return fields,None
            def program_tail(o):
                m=re.fullmatch(r'(?:共需)?(\d+)个program,pid=(\d+)中有(\d+)个有效元素,其余(\d+)个越界位置被mask屏蔽',o)
                if m:return tuple(map(int,m.groups()))
                m=re.fullmatch(r'(?:共需)?(\d+)个program,pid=(\d+)不会启动',o)
                if m:return (int(m[1]),int(m[2]),'not launched')
                m=re.fullmatch(r'(?:共需)?(\d+)个program,每个program只处理(\d+)个元素',o)
                if m and b>1:return (int(m[1]),'uniform',int(m[2]))
                simple=paired_values(o,r'个?program',r'个?有效元素')
                if simple:return simple[0],simple[0]-1,simple[1],b-simple[1]
            if 'pid=' in s:return fields,((blocks,last,tail,b-tail),why,program_tail,'c3-2')
        if ask_tail:
            excluded=bool(re.search('无效|越界|屏蔽掉',ask_tail[0][-4:])) and not ask_tail[0].endswith('未被屏蔽')
            expected=b-tail if excluded else tail
            if ask_blocks and ask_blocks.start()<ask_tail.start():
                word='无效|越界|被屏蔽' if excluded else '有效|未被屏蔽'
                return fields,((blocks,expected),why,lambda o:paired_values(o,r'个?(?:programs?|块|程序)',r'个?(?:(?:'+word+r')?元素)?'),None)
            if not ask_blocks:
                return fields,exact(expected,why,'(?:有效|无效)?元素')
        elif ask_blocks:return fields,exact(blocks,why,'programs?','c3-1')
    return fields,None

def gemm(s):
    original=s
    vals=[get(s,r'(?<![a-z_])'+name+r'[=:]'+N) for name in ('m','n','k','tm','tn','tk')]
    z=get(s,r'(?:输入元素|每个?元素)(?:占|大小为|占用)?'+N+UNIT)
    fields=vals+[z]
    if re.search('批次|batch|split[-_]?k|转置|persistent|持久|每个?块.{0,6}多个|稀疏|卷积',s):return fields,None
    # Keep dimension roles. In C=A@B the last A dimension is the first B dimension.
    def shape(name):
        return pair(s,r'(?<![a-z_])'+name+r'(?:矩阵)?(?:的?尺寸|大小|形状)?'+IS+r'[(\[]?'+DIMS+r'[)\]]?')
    m,n,k,a,b,t=vals
    am,ak=shape('a');bk,bn=shape('b')
    if any((am,bn)):
        if not (am and bn and ak and bk and ak==bk):return fields,None
        if any(v is not None and v!=x for v,x in zip((m,n,k),(am,bn,ak))):return fields,None
        m,n,k=am,bn,ak
    if re.search('方阵|正方形矩阵',s):
        # A type annotation may separate a square dimension from the noun.
        s=re.sub(r'(?<=\d)(?:的)?(?:半精度|单精度|双精度)?(?:浮点(?:数)?|float|double|half)(?:\((?:float|double|half),\d+字节\))?(?=方阵|正方形矩阵)','',s)
        sides=pair(s,DIMS+r'(?:的)?(?:两个)?(?:方阵|正方形矩阵)',r'(?:方阵|正方形矩阵)(?:的)?(?:大小|尺寸)?'+IS+DIMS)
        if sides[0] and sides[0]==sides[1] and all(x in (None,sides[0]) for x in (m,n,k)):
            m=n=k=sides[0]
    if not a and not b:
        s=re.sub(r'(?<=\d)的?(?:共享内存|共享存储器)?分块','的tile',s)
        x,y=pair(s,r'(?:tile(?:\))?|瓦片|分块)(?:的)?(?:大小|尺寸|形状)?'+IS+DIMS,DIMS+r'的?(?:tile|瓦片)')
        if x and x==y:a=b=x;t=t or x
    # Only infer bytes from an unambiguous input type.
    dtype={2:('fp16','float16','half','bf16','半精度'),4:('fp32','float32','单精度'),8:('fp64','float64','double')}
    widths={v for v,names in dtype.items() if any(name in original for name in names)}
    widths.update(int(z[1]) for z in re.finditer(r'(?:float|double|half|半精度|单精度|双精度)[,(]'+N+UNIT,original))
    if len(widths)>1:return fields,None
    if not z and len(widths)==1:z=next(iter(widths))
    elif z and widths and z not in widths:return fields,None
    fields=[m,n,k,a,b,t,z]
    avoid=re.sub(r'(?:不计|不含|忽略|无需|不考虑|无)(?:额外)?(?:padding|填充|双缓冲|doublebuffer)(?:(?:和|和额外|与|、|及|或)(?:padding|填充|双缓冲|doublebuffer))?', '',s)
    if re.search(r'padding|填充|双缓冲|doublebuffer|多阶段|流水级数|总共读取字节',avoid):
        fields[-1]=None
        return fields,None
    if m and n and a and b and re.search('每个?元素|每个?输入元素',s) and re.search('重复加载|加载多少次|读取多少次|重复读取',s):
        if re.search('缓存命中|l2|l1|输出矩阵|总共|总加载|字节总',s):return fields,None
        ra,rb=ceil(n,b),ceil(m,a)
        if ra!=rb:return fields,None
        why=f'每个输出块独立加载输入。A 的每个元素分给 ceil({n}/{b}) 个列块，B 的每个元素分给 ceil({m}/{a}) 个行块，均为 {ra} 次。'
        return fields,exact(ra,why,r'次')
    if re.search('减少倍数|减少为.{0,10}几分之一|减少多少倍|降低多少倍',s) and '共享内存' in s:
        if not (m and m==n==k and a and a==b==t and z and m%a==0):return fields,None
        if not re.search('朴素|无共享内存|未分块',s) or not re.search(r'一块a.{0,10}一块b|a和b|a与b|两个输入',s):return fields,None
        if re.search('包含写|计入写|计算写|缓存命中|写回|包括输出|算上c|缓存c|多阶段|只有一个|只存|多个输出',s):return fields,None
        amt=(a+b)*t*z
        why=(f'按两块输入、单缓冲且忽略输出写回的课程模型，{a}×{b} 个输出每轮复用输入。'
             f'朴素读取 {2*a*b*t} 个输入，分块只读 {2*a*t} 个，输入读取量降为 1/{a}。'
             f'A、B 两块占 2×{a}×{t}×{z}={amt} B={fmt(Fraction(amt,1024))} KiB。')
        def combined(o):
            m=re.fullmatch(r'(?:减少|降低|缩减|约)?'+N+r'倍[,、;](?:每个?(?:线程)?块)?(?:需|需要|用|占用)?'+D+r'(kib|字节|b)(?:的?共享内存)?',o)
            if m:return int(m[1]),Fraction(m[2])*(1024 if m[3]=='kib' else 1)
        return fields,((a,amt),why,combined,'c2-10')
    ask_k=re.search('(?:每个?(?:线程)?块(?:需要)?(?:执行|进行)?(?:多少|几)轮分块循环)|k.{0,16}(?:多少轮|循环次数|几轮|迭代次数|轮数|循环几次)',s)
    ask_shared=re.search('(?:共享内存|输入tile|两块tile).{0,20}(?:多少字节|多少个?b|字节数|占用多少|需要多大)|多少字节(?:的)?共享内存|共享内存用量',s)
    if m and n and a and b and re.search('多少个?输出(?:块|tile)|输出(?:块|tile)(?:的)?(?:数量|数)',s):
        if ask_k or ask_shared:return fields,None
        return fields,exact(ceil(m,a)*ceil(n,b),f'每块输出 {a}×{b}，块数 ceil({m}/{a}) × ceil({n}/{b}) = {ceil(m,a)*ceil(n,b)}。','输出块|块|tile[s]?')
    if ask_k and not (k and t):return fields,None
    loops=ceil(k,t) if k and t else None
    why=f'沿 K 每轮推进 {t}，共 ceil({k}/{t}) = {loops} 轮。' if loops else ''
    if ask_shared:
        if not (a and b and t and z) or re.search('包括输出|仅a|仅b|只存|算上c|累积流量|所有轮|总流量',s):return fields,None
        amount=(a*t+t*b)*z
        why+=f'单阶段 A 和 B 占用 ({a}×{t}+{t}×{b})×{z} = {amount} B，不含 padding 或多缓冲。'
        if ask_k:
            def read(o):
                p=paired_values(o,'轮|次',r'字节|bytes?|b|kib')
                if p and 'kib' in o:p=(p[0],p[1]*1024)
                return p
            return fields,((loops,amount),why,read,None)
        return fields,exact(amount,why,'字节|bytes?|b')
    if ask_k:return fields,exact(loops,why,'轮|次')
    return fields,None


def reduction(s):
    t=get(s,BLOCK+r'(?:的)?(?:大小|尺寸|size)'+IS+N,r'每个?'+BLOCK+r'(?:有|含|包含)?'+N+r'个?线程')
    step=get(s,r'(?<![a-z_])s(?:为|=|是|:|取)'+N+r'(?![x*/+])')
    ws=width(s)
    fields=[t,step,ws]
    if not t or t>1024 or not ws or ws>128 or step is None or step*2>t:return fields,None
    if not re.search(r'if\((?:tid|threadidx\.x)<s\)',s):return fields,None
    if not re.search(r'(?:多少|几)个?'+WARPS+r'.{0,12}(?:分歧|发散)',s):return fields,None
    if re.search(r'不发生|不会|没有|无分歧|无发散|未发生|总计|所有轮|交错|屏蔽|退出|掩码|编译|谓词化|predicat|提前|多块|多个块|合计|>=|&&|\|\||%|二维|三维|[0-9]x[0-9]',s) or s.count('if(')!=1:return fields,None
    group,tail=divmod(step,ws)
    count=int(tail!=0 and step<t)
    explanation=(f'按 if (tid < s) 的条件判断，只有同一 warp 内同时有真和假才算分歧。'
                 f'前 {step} 个线程参与，{step}÷{ws} 的商为 {group}，余数为 {tail}。')
    if count:
        explanation+=f'仅第 {group} 号 warp（从 0 编号）有 {tail} 个真、{min(ws,t-group*ws)-tail} 个假，分歧 1 组。'
    else:explanation+='分界落在 warp 边界上，分歧 0 组。'
    return fields,exact(count,explanation,'个|组|warps?|线程束')

def thread_index(s):
    def triple(tag):
        xyz=r'\('+N+','+N+','+N+r'\)'
        values={tuple(map(int,m.groups())) for m in re.finditer(tag+IS+xyz,s)}
        return values.pop() if len(values)==1 else (None,None,None)
    dx,dy,dz=triple(r'(?:blockdim|线程块(?:的)?(?:尺寸|大小)?)')
    x,y,z=triple('threadidx')
    fields=[dx,dy,dz,x,y,z]
    if not (dx and dy and dz and dx*dy*dz<=1024 and dz<=64):return fields,None
    if x is None or x>=dx or y>=dy or z>=dz:return fields,None
    if not re.search('x(?:为|是|方向)?(?:变化)?最快',s) or not re.search('从0|从零|零起算|0起算|零基|0基',s):return fields,None
    if re.search('全局|整网格|blockidx|griddim|偏移|字节|反向|倒序|先z|z次之|y最慢|y变化最慢|z最快|y最快|非标准|不按|不是|并非|第几|warp|线程束',s):return fields,None
    if not re.search('线性(?:下标|编号|索引)|一维(?:下标|编号|索引)',s):return fields,None
    value=x+dx*(y+dy*z)
    why=(f'块内从 0 编号，x 最快、y 次之、z 最慢。每行 {dx} 个线程，每层 {dx}×{dy}={dx*dy} 个。'
         f'下标 x + blockDim.x × (y + blockDim.y × z) = {x} + {dx}×({y} + {dy}×{z}) = {value}。')
    return fields,exact(value,why,'号')

def identify(s):
    if 'threadidx' in s and re.search('blockdim|三维线程块',s) and re.search(r'threadidx(?:为|=|是|:)?\(\d+,\d+,\d+\)',s) and re.search('线性|一维',s):return 12,thread_index
    if re.search('归约|规约|reduction',s) and re.search(r'if\((?:tid|threadidx\.x)<s\)',s) and re.search('分歧|发散',s) and re.search(r's(?:为|=|是|:|取)\d',s):return 11,reduction
    if re.search(r'卷积|convolution|halo|光环|滤波器|卷积核',s):
        if re.search(r'[\[{]-?[\d.]+,',s):return 4,convolution_values
        return 3,conv
    if re.search('分歧|发散|diverg|picturekernel',s) and re.search('边界|图像|图片|\\d[x*]\\d|宽.*高|picturekernel|image',s):return 0,image
    if ('bank' in s or '存储体' in s) and re.search('冲突|访问|步长|conflict|lane',s) and not re.search('寄存器|register|operand|dram',s):return 6,banks
    if re.search('roofline|算术强度|计算强度|机器平衡点|flop.*gb/s|gb/s.*flop',s):return 5,roof
    if 'sm' in s and re.search('驻留|占用率|occupancy|常驻|resident|共享内存.{0,8}块数|占满|满载|饱和',s):return 1,residency
    if re.search('突发|burst',s) and '利用率' in s and 'gb/s' in s and re.search('独占|次完整|固定传输|占用',s):return 13,fixed_burst
    if re.search('对齐段|跨段|偏移|段长|burst|突发',s) and re.search('段|突发|burst|segment',s):return 7,burst
    if re.search('gemm|矩阵乘|matmul',s) and re.search(r'tm[=:]|tn[=:]|tk[=:]|输出块|循环次数|分块|tile|瓦片|共享内存',s):return 10,gemm
    if re.search('softmax|next_power_of_2|triton|block_size',s):return 9,triton
    if 'pitch' in s and re.search('偏移|offset',s):return 14,pitched
    if re.search('行主序|列主序|行优先|列优先|row-?major|column-?major',s):return 8,indexing
    if re.search('向量|vector|warp|线程束|线程块',s) and re.search(r'\d',s):return 2,vector
    return None,None

@lru_cache(128)
def describe(stem):
    s=norm(stem)
    # Preserve order, scope and units while accepting common natural-language qualifiers.
    for name in ('threadidx','blockdim'):
        s=s.replace(f'({name}.x,{name}.y,{name}.z)',name)
    s=re.sub(r'(?<=\d)的?(?:二维|2d)(?=线程块|块|block)','的',s)
    s=re.sub(r'(?<=\d)的?(?:三维|3d)(?=卷积核|输出瓦片|输出tile|输出块)','的',s)
    s=re.sub(r'(?<=\d)的?奇数(?:大小的?)?(?=卷积核|掩码|模板)','的',s)
    s=re.sub(r'(?<=\d)(个)?(?:并发|常驻|并行)(?=线程|块|blocks?|warps?)',r'\1',s)
    s=re.sub(r'(?<=\d)个32-?(?:bit|位)(?=寄存器|registers?)','个',s)
    i,fn=identify(s)
    if i==10:s=s.replace('原来的几分之一','原值的几分之一')
    if fn is None:return None,None
    if i==6 and re.search('改为|改成|调整为',s):
        s=padding_access(s)
        if s is None:return dict(tool=i,name=NAMES[i],values=[],why=''),None
    if re.search(r'\d{9,}|(?<![a-z0-9])0[xb][a-f0-9]{2,}|负\d|-\d|(?:改为|改成|调整为|原来|如果把|不超过|最多不|最少不|除外|无效配置)',s):
        return dict(tool=i,name=NAMES[i],values=[],why=''),None
    try:fields,cal=fn(s)
    except (ValueError,OverflowError,ZeroDivisionError):return dict(tool=i,name=NAMES[i],values=[],why=''),None
    if i!=4 and (re.search(r'\d\.\d',s) and i!=5):cal=None
    if i==5 and re.search(r'\d\.\d+(?![\d.])(?!(?:[gt](?:flop|b)))',s):cal=None
    if cal and cal[-1] is None:cal=(*cal[:-1],REFS[i])
    return dict(tool=i,name=NAMES[i],values=fields,why=cal[1] if cal else ''),cal

def analyze(stem,ch=None):
    sheet,calc=describe(stem)
    return sheet,pick(ch,calc) if ch else None
