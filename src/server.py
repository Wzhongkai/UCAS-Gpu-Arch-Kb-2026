from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import os,sys,threading,secrets,socket,hashlib,re,json,ctypes,subprocess,webbrowser
from urllib.parse import urlsplit,parse_qs
from pathlib import Path
import search,engine,providers,answers,choice_output
root=engine.root
host=engine.host
instance=''
app='gpu-local-course'
version=21
static={'/settings':('settings.html','text/html'),'/settings.js':('settings.js','text/javascript'),'/settings.css':('settings.css','text/css'),'/':('index.html','text/html'),'/main.js':('main.js','text/javascript'),'/style.css':('style.css','text/css'),'/calc.js':('calc.js','text/javascript'),'/sql-asm.js':('sql-asm.js','text/javascript'),'/katex/katex.min.js':('katex/katex.min.js','text/javascript'),'/katex/katex.min.css':('katex/katex.min.css','text/css')}
def question_context(q,c,shared='',**kwargs):
 if shared and hasattr(search,'context_shared'):
  return search.context_shared(q,shared,c,**kwargs)
 return search.context(q,c,**kwargs)

class Handler(BaseHTTPRequestHandler):
 def log_message(self,*a):pass
 def send(self,b,mime='application/json',status=200):
  if isinstance(b,dict):b=json.dumps(b,ensure_ascii=False).encode()
  self.send_response(status);self.send_header('Content-Type',mime+('; charset=utf-8' if mime.startswith(('text/','application/json')) else ''));self.send_header('Cache-Control','no-store')
  self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob:; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
  self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
 def do_GET(self):
  try:
   if self.headers.get('Host') not in [host+':'+str(self.server.server_port),'localhost:'+str(self.server.server_port)]:return self.send({},status=403)
   if self.headers.get('Origin','http://'+self.headers['Host'])!='http://'+self.headers['Host'] or self.headers.get('Sec-Fetch-Site')=='cross-site':return self.send({},status=403)
   url=urlsplit(self.path);path=url.path
   if self.command=='POST':
    n=int(self.headers.get('Content-Length',0))
    if not 0<n<2000000 or not self.headers.get('Content-Type','').startswith('application/json'):return self.send({},status=400)
    d=json.loads(self.rfile.read(n))
   else:d={k:v[0] for k,v in parse_qs(url.query).items()}
   if path=='/favicon.ico':return self.send(b'','image/x-icon',204)
   if path in static:
    f,m=static[path];return self.send((root/'app'/f).read_bytes(),m)
   if path.startswith('/katex/fonts/') and re.fullmatch(r'/katex/fonts/[A-Za-z0-9_-]+\.woff2',path):
    return self.send((root/'app'/path[1:]).read_bytes(),'font/woff2')
   if path=='/api/state':
    cfg=providers.current()
    return self.send(dict(version=version,online=cfg.online_ready,cliProvider=cfg.cli_provider,antigravity=cfg.has_antigravity,codex=cfg.has_codex,deepseek=cfg.has_deepseek,priority=cfg.priority_order,size=engine.size,ready=bool(engine.proc and engine.proc.poll() is None)))
   if path=='/api/info':
    cfg=providers.current()
    return self.send(dict(app=app,instance=instance,version=version,size=engine.size,online=cfg.online_ready,cliProvider=cfg.cli_provider,antigravity=cfg.has_antigravity,codex=cfg.has_codex,deepseek=cfg.has_deepseek,priority=cfg.priority_order,ready=bool(engine.proc and engine.proc.poll()==None),model=engine.weights.is_file(),meta=search.meta))
   if path.startswith('/media/') and re.fullmatch(r'/media/(?:[0-9]{2}-[0-9]{3}|d[12]-[0-9]+)\.jpg',path):
    return self.send((root/path[1:]).read_bytes(),'image/jpeg')
   if path.startswith('/videos/') and re.fullmatch(r'/videos/[1-7]\.mp4',path):
    return self.video(root/path[1:])
   if path=='/api/search':return self.send(search.query(d))
   if path=='/api/item':
    v=search.records[d['id']]
    return self.send({**v,'related':[search.clipped(search.records[k]) for k in v.get('links',[])]})
   if path=='/api/context':return self.send(question_context(d['q'],int(d.get('c',0)),str(d.get('shared_ctx','')).strip()))
   if path=='/api/tasks' and self.command=='GET':return self.send(answers.snapshot(d.get('id','')))
   if path in ('/api/settings','/api/forget','/api/models','/api/antigravity/test','/api/antigravity/models','/api/codex/test','/api/codex/models'):
    if path=='/api/settings' and self.command=='GET':return self.send(providers.current().public(check_auth=d.get('auth')=='1'))
    if self.command!='POST':return self.send({},status=405)
    if path=='/api/models':return self.send(dict(models=providers.models(d)))
    if path=='/api/antigravity/models':
     items=providers.antigravity_client.list_models_detailed()
     return self.send(dict(models=[x['id'] for x in items],items=items))
    if path=='/api/antigravity/test':return self.send(dict(ok=True,reply=providers.test_antigravity(d)))
    if path=='/api/codex/models':return self.send(dict(models=providers.codex_models()))
    if path=='/api/codex/test':return self.send(dict(ok=True,reply=providers.test_codex(d)))
    return self.send(providers.clear(d.get('provider')) if path=='/api/forget' else providers.configure(d))
   if self.command=='POST':
    if path=='/api/stop':
     self.send(dict(ok=True));threading.Thread(target=self.server.shutdown).start();return
    if path=='/api/select':return self.send(engine.select(d.get('size','')))
    if path=='/api/cancel':return self.send(answers.cancel(d.get('id','')))
    if path=='/api/tasks':
     q=d.get('q','').strip();c=int(d.get('c',0));shared_ctx=str(d.get('shared_ctx','')).strip()
     if not q:raise ValueError('请输入题目。')
     # Choose per submission. When the device is offline, avoid even a DNS lookup.
     # A network failure after submission is handled in engine.generate.
     selection=providers.offline_settings() if d.get('offline') is True or d.get('online') is False else providers.current()
     style=d.get('detail','auto' if 'brief' not in d else ('brief' if d['brief'] is True else 'normal'))
     if style not in ('auto','brief','normal'):raise ValueError('未知解答长度，请重新打开设置。')
     force=d.get('force') is True or bool(shared_ctx) or choice_output.explicit_coding(q)
     online_ok=selection.online_ready
     short=not force and style=='brief'
     ctx=question_context(q,c,shared_ctx,brief=short,max_refs=10)
     if shared_ctx:ctx['shared_ctx']=shared_ctx
     if ctx['rule'] and not force:
      return self.send(dict(direct=ctx['rule']))
     if not ctx['context']:ctx['context']='未检索到直接依据，请标明不确定。'
     if online_ok and style=='auto' and ctx['spec'] and not force:
      is_multi=bool(ctx['spec'].get('multi'))
      local=search.context(q,c,brief=False,max_refs=10 if is_multi else 8)
      if not local['context']:local['context']=ctx['context']
      ctx['fallback']=local
     return self.send(answers.add(q,ctx,c,selection))
    if path=='/api/unload':
     if engine.lock.locked():raise ValueError('尚有题目在生成，请先停止任务。')
     engine.close();return self.send(dict(ok=True))
   return self.send({},status=404)
  except (BrokenPipeError,ConnectionAbortedError,ConnectionResetError):pass
  except (ValueError,RuntimeError) as exc:self.send(dict(error=str(exc)[:160]),status=400)
  except Exception:self.send(dict(error='读取失败，请确认已完整解压。'),status=400)
 do_POST=do_GET
 def video(self,f):
  length=f.stat().st_size;a,b=0,length-1
  hdr=self.headers.get('Range')
  if hdr:
   match=re.fullmatch(r'bytes=(\d*)-(\d*)',hdr)
   if not match:return self.send({},status=416)
   if match[1]:
    a=int(match[1])
    if match[2]:b=min(b,int(match[2]))
   elif match[2]:a=max(0,length-int(match[2]))
   if a>b:return self.send({},status=416)
  self.send_response(206 if hdr else 200)
  self.send_header('Content-Type','video/mp4')
  self.send_header('Content-Length',str(b-a+1))
  self.send_header('Accept-Ranges','bytes')
  if hdr:self.send_header('Content-Range',f'bytes {a}-{b}/{length}')
  self.end_headers()
  with f.open('rb') as r:
   r.seek(a);left=b-a+1
   while left:
    buf=r.read(min(256*1024,left))
    if not buf:break
    self.wfile.write(buf);left-=len(buf)
class AppServer(ThreadingHTTPServer):
 allow_reuse_address=(sys.platform!='win32')
 def server_bind(self):
  if sys.platform=='win32' and hasattr(socket,'SO_EXCLUSIVEADDRUSE'):
   self.socket.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
  super().server_bind()

def open_page(p):
 if '--no-browser' in sys.argv:return
 url='http://%s:%s/'%(host,p)
 if sys.platform=='win32':os.startfile(url)
 elif sys.platform=='darwin':subprocess.Popen(['open',url],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 else:webbrowser.open(url)
def run():
 global instance
 providers.load_settings()
 instance=hashlib.sha256(os.path.normcase(str(root.resolve())).encode()).hexdigest()[:20]
 first=17640
 ports=[int(sys.argv[sys.argv.index('--port')+1])] if '--port' in sys.argv else range(first,first+10)
 available=[]
 for p in ports:
  try:
   with socket.socket() as sock:
    if sys.platform=='win32' and hasattr(socket,'SO_EXCLUSIVEADDRUSE'):
     sock.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
    try:sock.bind((host,p));busy=False
    except OSError:busy=True
   if not busy:
    available.append(p)
    continue
   data=engine.call(p,'/api/info',timeout=.7)
   if data.get('instance')==instance and data.get('version')==version:
    open_page(p)
    return
  except Exception:continue
 for p in available:
  try:server=AppServer((host,p),Handler)
  except OSError:continue
  try:
   db_file=(root/'data'/'knowledge.sqlite3') if (root/'data'/'knowledge.sqlite3').is_file() else (root/'knowledge.sqlite3')
   search.init(db_file)
   answers.restore_upgrade()
   open_page(p)
   server.serve_forever()
  finally:engine.close();server.server_close()
  return
 raise RuntimeError('本机端口已占用。')
def launch():
 try:run()
 except Exception as exc:
  if '--no-browser' in sys.argv:raise
  if sys.platform=='win32' and hasattr(ctypes,'windll'):
   ctypes.windll.user32.MessageBoxW(0,'请完整解压便携包。'+str(exc)[:180],'GPU 架构与编程',16)
  else:
   print('启动失败：'+str(exc),file=sys.stderr)
   raise
if __name__=='__main__':launch()
