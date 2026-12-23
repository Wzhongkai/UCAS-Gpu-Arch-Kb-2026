import os,sys,subprocess,socket,json,http.client,threading,time,secrets,atexit,re,shutil,platform
from pathlib import Path
import providers,choice_output,gemm_tool
root=Path(sys.executable).parent if getattr(sys,'frozen',False) else Path(__file__).resolve().parents[1]
host='127.0.0.1'
models={'4B':('Qwen3-4B-Instruct-2507-Q4_K_M.gguf',2497281120),'8B':('Qwen3-8B-Q4_K_M.gguf',5027783488)}
choice=root/'配置'/'本机模型.txt'
size='4B'
try:
 v=choice.read_text(encoding='utf8').strip()
 if v in models:size=v
except OSError:pass
weights=root/'models'/models[size][0]
active_size=''
CTX_SIZE=int(os.environ.get('GPU_KB_CTX','8192'))
def has_model(name):
 if name not in models:return False
 f=root/'models'/models[name][0]
 return f.is_file() and f.stat().st_size==models[name][1]
def select(name):
 global size,weights
 if name not in models:raise ValueError('请选择内置模型。')
 f=root/'models'/models[name][0]
 if not f.is_file() or f.stat().st_size!=models[name][1]:raise ValueError('所选模型文件缺失或不完整。')
 if not lock.acquire(False):raise ValueError('请先等待当前题目完成，或停止生成后切换。')
 try:
  choice.parent.mkdir(exist_ok=True)
  choice.write_text(name,encoding='utf8')
  if active_size and active_size!=name:close()
  size=name;weights=f
  return dict(size=size)
 finally:lock.release()
proc=None
port=0
token=secrets.token_hex(24)
lock=threading.Lock()
threads=min(6,max(2,(os.cpu_count() or 8)//2))
def close():
 global proc,active_size
 if proc and proc.poll() is None:
  proc.terminate()
  try:proc.wait(5)
  except subprocess.TimeoutExpired:proc.kill()
 proc=None
 active_size=''
atexit.register(close)
def call(p,path,data=None,timeout=240):
 h=http.client.HTTPConnection(host,int(p),timeout=timeout)
 try:
  h.request('POST' if data else 'GET',path,json.dumps(data,ensure_ascii=False).encode() if data else None,{'Content-Type':'application/json',**({'Authorization':'Bearer '+token} if p==port else {})})
  r=h.getresponse();b=r.read(16000000)
  if r.status!=200:raise RuntimeError('本地接口返回 HTTP '+str(r.status)+'，请检查模型名称、上下文长度和服务状态。')
  return json.loads(b)
 finally:h.close()
def find_llama_server():
 env_path=os.environ.get('LLAMA_SERVER_PATH','').strip()
 if env_path and Path(env_path).is_file():return Path(env_path)
 if sys.platform=='win32':
  p=root/'models/runtime/llama-server.exe'
  return p if p.is_file() else None
 candidates=[
  root/'models/runtime/llama-server',
  Path('/opt/homebrew/bin/llama-server'),
  Path('/usr/local/bin/llama-server'),
 ]
 for p in candidates:
  if p.is_file():return p
 found=shutil.which('llama-server')
 return Path(found) if found else None

def start(target_size=None):
 global proc,port,active_size
 want=target_size if (target_size in models and has_model(target_size)) else size
 target_weights=root/'models'/models[want][0]
 if proc and proc.poll() is None and active_size!=want:
  close()
 if not proc or proc.poll()!=None:
  exe=find_llama_server()
  if exe is None or not exe.exists():
   if sys.platform=='darwin':
    raise RuntimeError('未找到本机 llama-server，请在终端执行 brew install llama.cpp 后重试（在线 CLI/DeepSeek 无需安装）。')
   raise RuntimeError('未找到本机 llama-server，请确认已完整解压 models/runtime 或将 llama-server 加入 PATH。')
  if not target_weights.exists() or target_weights.stat().st_size!=models[want][1]:raise RuntimeError(want+' 模型文件缺失或不完整，请检查 models 文件夹。')
  with socket.socket() as s:
   s.bind((host,0));port=s.getsockname()[1]
  ngl='99' if (sys.platform=='darwin' and platform.machine().lower() in ('arm64','aarch64')) else '0'
  env=os.environ.copy()
  env.setdefault('LLAMA_ARG_CACHE_RAM','512')
  if sys.platform.startswith('linux'):
   ld=env.get('LD_LIBRARY_PATH','')
   env['LD_LIBRARY_PATH']=(str(exe.parent)+':'+ld) if ld else str(exe.parent)
  popen_kw=dict(stdin=subprocess.DEVNULL,cwd=exe.parent,env=env)
  if sys.platform=='win32':popen_kw['creationflags']=0x08000000
  kv_args=['-fa','on','-ctk','q8_0','-ctv','q8_0'] if CTX_SIZE>8192 else []
  with open(os.devnull,'wb') as f:
   proc=subprocess.Popen([str(exe),'--host',host,'--port',str(port),'--api-key',token,'--no-webui','-m',str(target_weights.resolve()),'-ngl',ngl,'-c',str(CTX_SIZE),*kv_args,'-np','1','-t',str(threads),'-tb',str(min(8,threads+2))],stdout=f,stderr=f,**popen_kw)
  active_size=want
 for _ in range(600):
  if not proc or proc.poll()!=None:raise RuntimeError(want+' 引擎已退出，请检查模型文件和可用内存，或切换 4B。')
  try:call(port,'/health',timeout=1);return want
  except Exception:time.sleep(.2)
 raise RuntimeError('模型首次加载超时，请关闭占内存的程序重试。')
def streamed(data,notify):
 h=http.client.HTTPConnection(host,port,timeout=240)
 try:
  data['stream']=True
  h.request('POST','/completion',json.dumps(data,ensure_ascii=False).encode(),{'Content-Type':'application/json','Authorization':'Bearer '+token})
  r=h.getresponse()
  if r.status!=200:raise RuntimeError('模型未能接收题目，请缩短题目再试。')
  text='';last='';limited=False
  for line in r:
   if not line.startswith(b'data:'):continue
   obj=line[5:].strip()
   if obj==b'[DONE]':break
   part=json.loads(obj);text+=part.get('content','')
   clean=text.split('</think>')[-1].split('<think>')[0].strip()
   if clean!=last and len(clean)>=5 and '<' not in clean[-8:]:
    last=clean;notify(dict(partial=clean))
   if part.get('stop'):
    limited=part.get('stop_type')=='limit' or bool(part.get('stopped_limit'))
    break
  return {'content':text,'stopped_limit':limited}
 finally:h.close()
def format_result(reply):
 return choice_output.normalize(reply,None)

def repair_choice(body,spec,txt,data):
 # One bounded local formatting retry. Never select the first of several letters.
 # Use only the model's own reasoning and the original options.
 if not body or '待核对' in body:return None
 end='仅重新核对选项字母。'+('选出全部符合要求的项。' if spec.multi else '只能写一个字母。')+('注意本题选错误项。' if spec.negative else '')
 hint=body.strip()[:320]+'<|im_end|>\n<|im_start|>user\n'+end+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n最终答案 '
 extra=dict(data,n_predict=14,stream=False,prompt=txt+hint,stop=['\n','<|im_end|>','<|im_start|>'])
 try:
  if len(extra['prompt'].encode())+50>CTX_SIZE and len(call(port,'/tokenize',dict(content=extra['prompt'],add_special=True))['tokens'])+50>CTX_SIZE:return None
  raw=call(port,'/completion',extra)['content'].strip()
  if not re.fullmatch(r'[A-H](?:[ ,、，和与]*[A-H])*[。.]?',raw):return None
  val,err=choice_output.normalize(body+'\n（选项已由本机复核，请对照原题。）\n最终答案 '+raw,spec)
  if not err:return val
 except (RuntimeError,OSError,ValueError,KeyError,http.client.HTTPException):pass
 return None

def generate(d,q,context,notify=None,conf=None):
 if not lock.acquire(False):raise RuntimeError('上一题还在生成中，请稍候。')
 try:
  if not context:raise ValueError('未找到对应资料，请缩短题干或更换关键词。')
  brief=bool(d.get('brief'))
  spec=choice_output.question(q,d.get('spec'))
  choice=bool(spec)
  brief=brief and choice
  tool=d.get('gemm')
  proof=tool.get('proof','') if tool else ''
  verified=tool.get('pick','') if tool else ''
  requested=False
  def instructions():
   main,hint=choice_output.messages(spec,brief,q)
   return main+gemm_tool.message(tool),hint
  prompt,directive=instructions()
  # A tool-only first turn is kept private. No provisional wrong letter reaches the UI.
  emit=notify
  if tool and notify:
   def emit(event):
    if 'partial' not in event:notify(event)
   if proof:notify(dict(partial='矩阵乘法已验算，正在核对题意和选项。'))
  def use_request(text):
   nonlocal proof,requested,prompt
   if not tool or proof or requested:return False
   result=gemm_tool.request(text.split('</think>')[-1].strip())
   if result is None:return False
   proof='按你提取的参数计算，需与原题核对。'+result
   prompt=choice_output.messages(spec,brief,q)[0]+'已调用本机矩阵工具，不再请求工具，请依据计算结果完成回答。'
   requested=True
   return True
  def user_text(material):
   checked=('\n【本机矩阵工具】\n'+proof) if proof else ''
   return ('资料\n'+material+'\n题目\n'+q+checked+'\n'+directive).replace('<|','〈|').replace('<think>','')
  user=user_text(context)
  conf=conf or providers.current()
  reply=''
  d['route']='offline'
  cli_failed=False
  ds_failed=False
  used_local=False

  # Tier 1 (exclusive choice): Antigravity CLI (agy) OR OpenAI Codex CLI (codex)
  if conf.has_antigravity:
   try:
    if notify:notify(dict(route='antigravity'))
    reply=providers.chat_antigravity(conf,prompt,user,emit)
    if isinstance(reply,str) and use_request(reply):
     reply=providers.chat_antigravity(conf,prompt,user_text(context),emit)
    if tool and isinstance(reply,str) and reply.strip().startswith('GEMM '):raise RuntimeError('工具请求后未生成答案')
    if not isinstance(reply,str) or not reply.split("</think>")[-1].split("<think>")[0].strip():raise RuntimeError('未收到正文')
    d['route']='antigravity'
   except (RuntimeError,ValueError,OSError,http.client.HTTPException) as exc:
    print(f'[CLI] Antigravity 调用失败，自动降级：{exc}',file=sys.stderr,flush=True)
    reply=''
    cli_failed=True
  elif conf.has_codex:
   try:
    if notify:notify(dict(route='codex'))
    reply=providers.chat_codex(conf,prompt,user,emit)
    if isinstance(reply,str) and use_request(reply):
     reply=providers.chat_codex(conf,prompt,user_text(context),emit)
    if tool and isinstance(reply,str) and reply.strip().startswith('GEMM '):raise RuntimeError('工具请求后未生成答案')
    if not isinstance(reply,str) or not reply.split("</think>")[-1].split("<think>")[0].strip():raise RuntimeError('未收到正文')
    d['route']='codex'
   except (RuntimeError,ValueError,OSError,http.client.HTTPException) as exc:
    print(f'[CLI] Codex 调用失败，自动降级：{exc}',file=sys.stderr,flush=True)
    reply=''
    cli_failed=True

  # Tier 2: DeepSeek online API (fallback when Tier 1 CLI is unavailable or fails)
  if not reply and conf.has_deepseek:
   try:
    ds_route='deepseek_fallback' if cli_failed else 'deepseek'
    if notify:notify(dict(route=ds_route))
    reply=providers.chat_deepseek(conf,prompt,user_text(context),emit)
    if isinstance(reply,str) and use_request(reply):
     reply=providers.chat_deepseek(conf,prompt,user_text(context),emit)
    if tool and isinstance(reply,str) and reply.strip().startswith('GEMM '):raise RuntimeError('工具请求后未生成答案')
    if not isinstance(reply,str) or not reply.split("</think>")[-1].split("<think>")[0].strip():raise RuntimeError('未收到正文')
    d['route']=ds_route
   except (RuntimeError,ValueError,OSError,http.client.HTTPException) as exc:
    print(f'[API] DeepSeek 调用失败，自动降级：{exc}',file=sys.stderr,flush=True)
    reply=''
    ds_failed=True

  # Tier 3: Local Qwen3 model via llama-server (final offline fallback)
  if not reply:
   used_local=True
   d['route']='fallback' if (cli_failed or ds_failed) else 'offline'
   if notify:notify(dict(route=d['route']))
   local=d.get('fallback')
   if local:
    brief=local['brief'] and choice and not (spec and spec.multi)
    context=local['context']
    prompt,directive=instructions()
    if requested:prompt=choice_output.messages(spec,brief,q)[0]+'已有本机工具结果，直接作答。'
    user=user_text(context)
    if notify:notify(dict(sources=local['sources']))
   coding=bool(not choice and choice_output.is_coding(q))
   want_size=size
   run_size=start(want_size) or want_size
   def template(message):
    t='<|im_start|>system\n'+prompt+'<|im_end|>\n<|im_start|>user\n'+message+'<|im_end|>\n<|im_start|>assistant\n'
    return t+('<think>\n\n</think>\n\n' if run_size=='8B' else '')
   limit=-1
   def infer():
    nonlocal context
    txt=template(user_text(context))
    reserve=1024 if coding else 768
    if len(txt.encode())+reserve>CTX_SIZE:
     while len(call(port,'/tokenize',dict(content=txt,add_special=True))['tokens'])+reserve>CTX_SIZE:
      if len(context)<125:break
      context=context[:max(120,len(context)-250)]
      txt=template(user_text(context))
    data=dict(prompt=txt,n_predict=limit,temperature=0,cache_prompt=True,stop=['<|im_end|>','<|im_start|>'])
    out=streamed(data,emit) if emit else call(port,'/completion',data)
    return txt,data,out,out['content']
   txt,data,out,reply=infer()
   if use_request(reply):txt,data,out,reply=infer()
   if out.get('stopped_limit') or out.get('stop_type')=='limit':
    # Reserve a short, local answer-only pass if the explanation exhausted its budget.
    tail=''
    if choice and not re.search(r'最终答案[：:\s*]*[A-H]',reply):
     try:
      extra=dict(data,prompt=txt+reply.rstrip()+'\n\n最终答案 ',n_predict=16,stream=False,stop=['\n','<|im_end|>','<|im_start|>'])
      result=call(port,'/completion',extra)['content'].strip()
      if re.fullmatch(r'[A-H](?:[ ,、，和与]*[A-H])*[。.]?',result):tail='\n最终答案 '+result
     except (RuntimeError,OSError,ValueError,KeyError,http.client.HTTPException):pass
    reply+=('\n（解释已截短，以下选项由本机补全，请核对。）'+tail if tail else '\n（已达本机输出上限，回答可能不完整，请核对原页或使用公式计算。）')
  if '</think>' in reply:reply=reply.split('</think>')[-1]
  reply=reply.split('<think>')[0].strip()
  if tool and reply.startswith('GEMM '):return '矩阵工具未得到可核实的完整答复，请核对题意。'+('\n最终答案 待核对' if choice else '')
  if not reply and not verified:raise ValueError('模型没有生成完整答案，请缩短题干或查看下方资料。')
  if not choice:return choice_output.open_answer(reply,q)
  result,error=choice_output.normalize(reply,spec)
  if verified:
   # Only a complete parse from the original question may correct a final choice.
   # A model-selected set of tool arguments is never used for this decision.
   if error or not result.endswith('最终答案 '+verified):
    return '矩阵验算已校正模型选项。\n'+proof+'\n最终答案 '+verified
   if '步长' in proof or 'FLOP/' in proof:
    return proof+'\n最终答案 '+verified
  if not error:return result
  if used_local and not (out.get('stopped_limit') or out.get('stop_type')=='limit'):
   checked=repair_choice(result,spec,txt,data)
   if checked:return checked
  return (result+'\n（'+error+'，请核对题干和选项。）\n最终答案 待核对').strip()
 finally:lock.release()
