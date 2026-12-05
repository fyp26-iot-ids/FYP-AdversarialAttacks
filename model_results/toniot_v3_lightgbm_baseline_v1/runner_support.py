"""Transactional artifacts, exact disk metrics and Windows process ownership."""
from pathlib import Path
import os,json,uuid,hashlib,time,ctypes,sqlite3,math

def require(ok,message):
    if not ok: raise RuntimeError(message)

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def sync(p):
    with Path(p).open('r+b') as f: os.fsync(f.fileno())
def save(p,obj):
    p=Path(p); tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
    with tmp.open('x',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,allow_nan=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,p)
def publish(tmp,dst):
    require(not Path(dst).exists(),f'Refusing artifact overwrite: {dst}')
    sync(tmp); os.replace(tmp,dst)

REQUIRED=('model.txt','metrics.json','confusion_matrix.json','predictions.npy')
def identity(directory):
    d=Path(directory);cfg=read(d/'configuration.json')
    return dict(configuration_sha256=sha(d/'configuration.json'),assignment_sha256=cfg['assignment_sha256'],
                code_sha256={n:sha(d/n) for n in ('runner.py','runner_support.py','monitoring.py','portable_paths.py')})
def seal(d,ident,fold):
    d=Path(d)
    require(not (d/'completion.json').exists(),'Already sealed')
    entries={n:dict(bytes=(d/n).stat().st_size,sha256=sha(d/n)) for n in REQUIRED}
    require(all(v['bytes']>0 for v in entries.values()),'Empty artifact')
    save(d/'completion.json',dict(schema=2,fold=fold,identity=ident,artifacts=entries))
def verified(d,ident,fold):
    try:
        m=read(Path(d)/'completion.json')
        require(m['schema']==2 and m['fold']==fold and m['identity']==ident,'Completion identity mismatch')
        require(set(m['artifacts'])==set(REQUIRED),'Incomplete artifact manifest')
        for n,v in m['artifacts'].items():
            p=Path(d)/n
            require(p.stat().st_size==v['bytes'] and sha(p)==v['sha256'],f'Corrupt artifact {n}')
        return True,'verified'
    except (OSError,ValueError,KeyError,RuntimeError,TypeError) as e: return False,str(e)
def archive(d,root,reason):
    d=Path(d);root=Path(root);root.mkdir(exist_ok=True)
    target=root/(d.name+'_'+uuid.uuid4().hex)
    os.rename(d,target)  # Same volume; preserve every old file.
    save(target/'archive_reason.json',dict(reason=reason,utc=time.time()))
    return target

class RunLock:
    """OS-held byte lock, never unlink: process death releases ownership safely."""
    def __init__(self,root): self.root=Path(root);self.file=None;self.previous=None
    def __enter__(self):
        import msvcrt,psutil
        self.file=(self.root/'supervisor.lock').open('a+b')
        self.file.seek(0,2)
        if self.file.tell()==0: self.file.write(b'0');self.file.flush()
        self.file.seek(0)
        try: msvcrt.locking(self.file.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            self.file.close();self.file=None;raise RuntimeError('Supervisor lock is actively held; refusing duplicate run')
        try:
            meta=self.root/'lock_owner.json'
            if meta.exists():
                self.previous=read(meta)
                if self.previous.get('state')=='running':
                    pid=self.previous['pid'];born=self.previous['created']
                    try: alive=psutil.Process(pid).create_time()==born
                    except psutil.NoSuchProcess: alive=False
                    # AccessDenied or uncertain ownership fails closed.
                    require(not alive,'Metadata names a live owner despite unlocked lock; manual review required')
            self.owner=dict(pid=os.getpid(),created=psutil.Process().create_time(),token=uuid.uuid4().hex,state='running')
            save(meta,self.owner)
            return self
        except BaseException:
            self.release();raise
    def release(self):
        if self.file:
            import msvcrt
            self.file.seek(0);msvcrt.locking(self.file.fileno(),msvcrt.LK_UNLCK,1);self.file.close();self.file=None
    def __exit__(self,*args):
        try: save(self.root/'lock_owner.json',dict(self.owner,state='released'))
        finally: self.release()

class KillJob:
    """KILL_ON_JOB_CLOSE only, NOT an OS memory limit. Windows fail-closed."""
    def __init__(self):
        from ctypes import wintypes as w
        require(os.name=='nt','This lifecycle implementation requires Windows')
        class BASIC(ctypes.Structure):
            _fields_=[('ProcessTime',ctypes.c_int64),('JobTime',ctypes.c_int64),('Flags',w.DWORD),('MinWS',ctypes.c_size_t),('MaxWS',ctypes.c_size_t),('Active',w.DWORD),('Affinity',ctypes.c_size_t),('Priority',w.DWORD),('Scheduling',w.DWORD)]
        class IO(ctypes.Structure): _fields_=[(n,ctypes.c_uint64) for n in ['ro','wo','oo','rt','wt','ot']]
        class EXT(ctypes.Structure): _fields_=[('Basic',BASIC),('IO',IO),('ProcessMem',ctypes.c_size_t),('JobMem',ctypes.c_size_t),('PeakProcess',ctypes.c_size_t),('PeakJob',ctypes.c_size_t)]
        self.api=ctypes.WinDLL('kernel32',use_last_error=True)
        self.api.CreateJobObjectW.argtypes=[ctypes.c_void_p,w.LPCWSTR];self.api.CreateJobObjectW.restype=w.HANDLE
        self.api.SetInformationJobObject.argtypes=[w.HANDLE,ctypes.c_int,ctypes.c_void_p,w.DWORD];self.api.SetInformationJobObject.restype=w.BOOL
        self.api.AssignProcessToJobObject.argtypes=[w.HANDLE,w.HANDLE];self.api.AssignProcessToJobObject.restype=w.BOOL
        self.api.CloseHandle.argtypes=[w.HANDLE];self.api.CloseHandle.restype=w.BOOL
        self.handle=self.api.CreateJobObjectW(None,None)
        if not self.handle: raise ctypes.WinError(ctypes.get_last_error())
        info=EXT();info.Basic.Flags=0x2000
        if not self.api.SetInformationJobObject(self.handle,9,ctypes.byref(info),ctypes.sizeof(info)):
            error=ctypes.get_last_error();self.close();raise ctypes.WinError(error)
    def attach(self,child):
        if not self.api.AssignProcessToJobObject(self.handle,int(child._handle)): raise ctypes.WinError(ctypes.get_last_error())
    def close(self):
        if self.handle:self.api.CloseHandle(self.handle);self.handle=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

def exact_auc(predictions,db_path,check=lambda:None):
    """Exact float64 score ties; no bins/approximation. Disk index, bounded cache."""
    import numpy as np
    require(not Path(db_path).exists(),'AUC scratch already exists')
    con=sqlite3.connect(db_path)
    try:
        con.execute('PRAGMA cache_size=-8192');con.execute('PRAGMA temp_store=FILE');con.execute('PRAGMA mmap_size=0')
        # Single connection/process: route SQLite sort scratch onto monitored experiment drive.
        scratch=str(Path(db_path).resolve().parent).replace("'","''")
        con.execute("PRAGMA temp_store_directory='"+scratch+"'")
        require(con.execute('PRAGMA temp_store_directory').fetchone()[0]==str(Path(db_path).resolve().parent),'SQLite scratch routing unavailable')
        con.execute('CREATE TABLE scores(score REAL NOT NULL, label INTEGER NOT NULL)')
        con.set_progress_handler(lambda:(check() or 0),100000)
        p=np.load(predictions,mmap_mode='r');pos=neg=0
        try:
            for a in range(0,len(p),20000):
                check();part=p[a:a+20000]
                require(np.isfinite(part['probability']).all(),'Nonfinite probability')
                con.executemany('INSERT INTO scores VALUES (?,?)',((float(s),int(y)) for s,y in zip(part['probability'],part['label'])))
                pos+=int(part['label'].sum());neg+=len(part)-int(part['label'].sum());con.commit()
        finally:p._mmap.close()
        require(pos>0 and neg>0,'Both classes required for AUC')
        con.execute('CREATE INDEX score_order ON scores(score DESC)');con.commit()
        tp=fp=0;twice_wins=0;ap=0.;correction=0.
        for score,positive,total in con.execute('SELECT score,SUM(label),COUNT(*) FROM scores GROUP BY score ORDER BY score DESC'):
            negative=total-positive
            # Integer pair counting avoids ROC accumulation error, ties get half credit.
            twice_wins+=positive*(2*(neg-fp-negative)+negative)
            tp+=positive;fp+=negative
            term=(positive/pos)*(tp/(tp+fp));adjusted=term-correction;new=ap+adjusted;correction=(new-ap)-adjusted;ap=new
        check();return dict(roc_auc=twice_wins/(2*pos*neg),pr_auc=ap)
    finally:con.close()

def confusion_metrics(cm):
    tn,fp,fn,tp=map(int,[cm[0][0],cm[0][1],cm[1][0],cm[1][1]])
    div=lambda a,b:a/b if b else 0.
    nr=div(tn,tn+fp);ar=div(tp,tp+fn);af=div(2*tp,2*tp+fp+fn);nf=div(2*tn,2*tn+fp+fn)
    return dict(accuracy=div(tp+tn,tp+tn+fp+fn),balanced_accuracy=(nr+ar)/2,normal_recall=nr,attack_recall=ar,precision=div(tp,tp+fp),macro_f1=(nf+af)/2,attack_f1=af)


def inspect_status(root):
    """Read-only liveness reconciliation; PID creation time protects against reuse."""
    import psutil
    root=Path(root);status=read(root/'status.json')
    if status.get('state') not in ('running','preflight'):return status
    try:
        owner=read(root/'lock_owner.json')
        try:alive=psutil.Process(owner['pid']).create_time()==owner['created']
        except psutil.NoSuchProcess:alive=False
        if not alive:return dict(status,state='abandoned',persisted_state=status['state'],reason='Recorded supervisor no longer exists; no completion inferred')
        return dict(status,liveness='recorded supervisor alive',pid=owner['pid'])
    except (OSError,ValueError,KeyError,psutil.AccessDenied):
        return dict(status,liveness='unknown; inspect logs and process ownership')

