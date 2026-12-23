"""Run-scoped knowledge records. SQLite stores the questions and replies in RAM only."""
import json
import queue
import secrets
import sqlite3
import threading
import time
import unicodedata
import antigravity_client, codex_client, engine, providers

guard=threading.RLock()
db=sqlite3.connect(':memory:',check_same_thread=False,isolation_level=None)
db.row_factory=sqlite3.Row
db.executescript("""
PRAGMA temp_store=MEMORY;
CREATE TABLE replies(
 sequence INTEGER PRIMARY KEY,
 task TEXT UNIQUE NOT NULL,
 record_id INTEGER UNIQUE NOT NULL,
 title TEXT NOT NULL,
 body TEXT NOT NULL DEFAULT '',
 state TEXT NOT NULL,
 sources TEXT NOT NULL,
 chapter INTEGER NOT NULL,
 route TEXT NOT NULL DEFAULT '',
 started REAL DEFAULT 0,
 seconds REAL DEFAULT 0
);
""")
work=queue.Queue()
busy=('waiting','running')
class Cancelled(Exception):
    pass

def normalize(text):
    return ''.join(unicodedata.normalize('NFKC',text).casefold().split())

def as_record(row):
    return dict(id=row['record_id'],kind='答',title=row['title'],body=row['body'],
                c=row['chapter'],p='',status='本次问答',preview=0,notes='',caption='',ocr='',
                choices=[],keywords='',meta=dict(task=row['task'],state=row['state'],
                sources=json.loads(row['sources'])))

def item(record_id):
    with guard:
        row=db.execute("SELECT * FROM replies WHERE record_id=?",(record_id,)).fetchone()
        if row is None:
            raise ValueError('本次问答已结束，请重新查询。')
        return as_record(row)

def matches(d):
    if d.get('kind','') not in ('','答'):
        return []
    query=d.get('q','').strip()
    q=normalize(query)
    keys=[normalize(w) for w in query.split()]
    chapter=int(d.get('c',-1))
    exact=[]; title=[]; body=[]
    with guard:
        rows=db.execute("SELECT * FROM replies WHERE state IN ('waiting','running','done') ORDER BY sequence DESC").fetchall()
    for row in rows:
        if chapter>=0 and row['chapter']!=chapter and not any(x.get('c')==chapter for x in json.loads(row['sources'])):
            continue
        t=normalize(row['title'])
        if not q or q==t:
            exact.append(as_record(row))
        elif q in t or all(k in t for k in keys):
            title.append(as_record(row))
        else:
            b=normalize(row['body'])
            if q in b or all(k in t or k in b for k in keys):
                body.append(as_record(row))
    return exact+title+body

def snapshot(selected=''):
    with guard:
        row=db.execute('SELECT * FROM replies WHERE task=?',(selected,)).fetchone()
        if row is None:
            row=db.execute('SELECT * FROM replies ORDER BY sequence DESC LIMIT 1').fetchone()
        if row is None:
            return dict(history=[],item=None)
        recent=db.execute('SELECT task id,title q,state,record_id recordId,body answer FROM replies ORDER BY sequence DESC LIMIT 100')
        info=dict(id=row['task'],recordId=row['record_id'],q=row['title'],state=row['state'],
                  route=row['route'],answer=row['body'],seconds=row['seconds'],sources=json.loads(row['sources']))
        if row['state']=='running':
            info['seconds']=round(time.monotonic()-row['started'],1)
        if row['state']=='failed':
            info['error']='本次解答未完成，请重试或查看课件依据。'
        return dict(history=[dict(r) for r in recent],item=info)

def add(q,ctx,chapter=-1,selection=None):
    if not ctx['context']:
        raise ValueError("未找到可用资料，请缩短题干。")
    sources=json.dumps(ctx['sources'],ensure_ascii=False)
    with guard:
        active=db.execute("SELECT * FROM replies WHERE state IN ('waiting','running')").fetchall()
        for row in active:
            if row['title']==q and row['sources']==sources and row['chapter']==chapter:
                return snapshot(row['task'])
        if len(active)>=5:
            raise ValueError('还有 5 道题在处理中，请稍后再提交。')
        key=secrets.token_hex(12)
        # Permanent records have positive ids. Use a browser-safe, run-unique negative id.
        rid=-(secrets.randbits(51)+1)
        db.execute("INSERT INTO replies(task,record_id,title,state,sources,chapter) VALUES(?,?,?,'waiting',?,?)",
                   (key,rid,q,sources,chapter))
        work.put((key,ctx,selection or providers.current()))
        return snapshot(key)

def cancel(key):
    with guard:
        row=db.execute("SELECT * FROM replies WHERE task=?",(key,)).fetchone()
        if row and row['state'] in busy:
            db.execute("UPDATE replies SET state='cancelled',body='' WHERE task=?",(key,))
            if row['state']=='running' and row['route'] in ('offline','fallback'):
                engine.close()
            elif row['state']=='running' and row['route']=='antigravity':
                antigravity_client.cancel_active()
            elif row['state']=='running' and row['route']=='codex':
                codex_client.cancel_active()
        return snapshot(key)

def process(key,ctx,selection):
    start=time.monotonic()
    with guard:
        row=db.execute("SELECT title FROM replies WHERE task=? AND state='waiting'",(key,)).fetchone()
        if not row:return
        db.execute("UPDATE replies SET state='running', started=? WHERE task=?",(start,key))
    def update(event):
        with guard:
            if db.execute('SELECT state FROM replies WHERE task=?',(key,)).fetchone()[0]!='running':
                raise Cancelled()
            if 'sources' in event:
                db.execute("UPDATE replies SET sources=? WHERE task=?",(json.dumps(event['sources'],ensure_ascii=False),key))
            if event.get('route'):
                db.execute("UPDATE replies SET route=?,body='' WHERE task=?",(event['route'],key))
            if 'partial' in event:
                db.execute("UPDATE replies SET body=? WHERE task=?",(event['partial'],key))
    try:
        d={k:ctx[k] for k in ('directive','brief','spec','fallback','gemm','shared_ctx') if k in ctx}
        conf=selection if selection==providers.current() else providers.offline_settings()
        result=engine.generate(d,row['title'],ctx['context'],update,conf=conf)
        with guard:
            db.execute("UPDATE replies SET state='done', body=?,route=?,seconds=? WHERE task=? AND state='running'",
                       (result,d['route'],round(time.monotonic()-start,1),key))
    except Cancelled:
        pass
    except Exception as exc:
        msg=str(exc)[:150] if isinstance(exc,(ValueError,RuntimeError)) else '请检查可用内存、模型或题目长度。'
        with guard:
            db.execute("UPDATE replies SET state='failed',body=? WHERE task=? AND state='running'",(msg,key))

def worker():
    while True:
        job=work.get()
        try:process(*job)
        finally:
            del job
            work.task_done()

threading.Thread(target=worker,daemon=True,name='answers').start()


def restore_upgrade():
    """Accept a one-time in-memory handover from the local Windows updater."""
    import os, re
    name=os.environ.pop('GPU_COURSE_TRANSFER', '')
    if not re.fullmatch(r'gpu-course-[a-f0-9]{32}',name):return
    import mmap
    with mmap.mmap(-1,8*1024*1024,tagname=name,access=mmap.ACCESS_READ) as transfer:
        length=int.from_bytes(transfer.read(4),'little')
        if not 0<length<=len(transfer)-4:raise ValueError('无法读取本次问答。')
        rows=json.loads(transfer.read(length))
    if not isinstance(rows,list) or len(rows)>100:raise ValueError('本次问答过多。')
    entries=[]
    for v in reversed(rows):
        if v['state'] not in ('done','cancelled','failed') or not re.fullmatch(r'[a-f0-9]{24}',v['id']):
            raise ValueError('有未完成的任务。')
        entries.append((v['id'],v['recordId'],v['q'],v['answer'],v['state'],
                        json.dumps(v['sources'],ensure_ascii=False),v.get('chapter',0),v['route'],v['seconds']))
    with guard:
        db.executemany('INSERT INTO replies(task,record_id,title,body,state,sources,chapter,route,seconds) VALUES(?,?,?,?,?,?,?,?,?)',entries)
