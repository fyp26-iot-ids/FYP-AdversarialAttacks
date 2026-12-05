"""Read-only process-tree sampling and append-only telemetry. No model imports."""
import os,json,time,datetime
from pathlib import Path
import psutil
RSS_LIMIT_MIB=1000

def append_event(path,**fields):
    event=dict(unix_time=time.time(),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),monotonic=time.monotonic(),**fields)
    with Path(path).open('a',encoding='utf-8') as f:
        f.write(json.dumps(event,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
    return event

def process_identity(pid=None):
    p=psutil.Process(pid);return dict(pid=p.pid,created=p.create_time())

def stage_event(directory,stage,**fields):
    p=psutil.Process();m=p.memory_info()
    return append_event(Path(directory)/'stages.jsonl',stage=stage,pid=p.pid,created=p.create_time(),rss_mib=m.rss/2**20,peak_working_set_mib=getattr(m,'peak_wset',m.rss)/2**20,**fields)

class ProcessTreeMonitor:
    def __init__(self,pid):
        self.root=process_identity(pid);self.known={pid:self.root['created']};self.worker=None
    def sample(self):
        # Retain identities of discovered descendants even after a launcher exits.
        for pid,born in list(self.known.items()):
            try:
                p=psutil.Process(pid)
                if p.create_time()!=born:continue
                for c in p.children(recursive=True):
                    try:self.known[c.pid]=c.create_time()
                    except psutil.NoSuchProcess:pass
            except psutil.NoSuchProcess:pass
            # AccessDenied propagates: never silently call an unobservable worker safe.
        result=[]
        for pid,born in list(self.known.items()):
            try:
                p=psutil.Process(pid)
                if p.create_time()!=born:continue
                m=p.memory_info()
                result.append(dict(pid=pid,created=born,name=p.name(),rss_mib=m.rss/2**20,peak_working_set_mib=getattr(m,'peak_wset',m.rss)/2**20))
            except psutil.NoSuchProcess:pass
        worker=next((p for p in result if self.worker and p['pid']==self.worker['pid'] and p['created']==self.worker['created']),None)
        return dict(processes=result,worker=worker,tree_rss_mib=sum(p['rss_mib'] for p in result),largest_process_peak_mib=max((p['peak_working_set_mib'] for p in result),default=0.))
    def register_worker(self,record,token):
        if record.get('token')!=token:raise RuntimeError('Worker identity token mismatch')
        snap=self.sample()
        if not any(p['pid']==record['pid'] and p['created']==record['created'] for p in snap['processes']):raise RuntimeError('Interpreter identity is not a live member of launched process tree')
        self.worker=dict(pid=record['pid'],created=record['created'])
    def stop_tree(self):
        # Refresh first; kill only pinned PID/create-time identities, never reused PIDs.
        self.sample()
        for pid,born in reversed(list(self.known.items())):
            try:
                p=psutil.Process(pid)
                if p.create_time()==born:p.kill()
            except psutil.NoSuchProcess:pass

def memory_breach(snapshot,limit_mib=RSS_LIMIT_MIB):
    return [p for p in snapshot['processes'] if max(p['rss_mib'],p['peak_working_set_mib'])>limit_mib]


def shutdown_actions(primary_reason, actions):
    """Attempt every cleanup/report action; never replace the first failure."""
    secondary=[]
    for name,action in actions:
        try:action()
        except BaseException as exc:
            detail=f'{name}: {type(exc).__name__}: {exc}'
            secondary.append(detail)
            if primary_reason is None:primary_reason=detail
    return primary_reason,secondary
