"""Prepared TON_IoT v3 baseline. Default is preflight only; --run is explicit."""
from pathlib import Path
import os,sys,json,time,hashlib,subprocess,threading,traceback,shutil,csv,gc,uuid
from monitoring import ProcessTreeMonitor, memory_breach, stage_event, append_event, process_identity, shutdown_actions
from portable_paths import verify_input
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
V3=ROOT/'model_results/group_aware_folds_v3'
BASE=ROOT/'model_results/full_fold_preparation_v1'
sys.path.insert(0,str(ROOT))
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,o):
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(o,indent=2),encoding='utf-8');os.replace(t,p)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def guard(start=False):
 import psutil
 if (OUT/'STOP_REQUESTED').exists():raise RuntimeError('Cooperative stop requested')
 a=psutil.virtual_memory().available/2**20;r=psutil.Process().memory_info().rss/2**20
 if a<(2000 if start else 800) or r>1000 or shutil.disk_usage(OUT).free<20*2**30:raise RuntimeError(f'Resource safeguard: available={a:.1f} MiB RSS={r:.1f} MiB; 20 GiB disk reserve required')
def phase(k,stage,**kw):
 stage_event(ATTEMPT,stage,fold=k,**kw)
 save(ATTEMPT/'status.json',dict(fold=k,stage=stage,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw))
def verify_inputs(full=True):
 guard(True)
 cfg=read(OUT/'configuration.json')
 import importlib.metadata as im,platform
 assert platform.python_version()==cfg['python'], 'Python version changed'
 for name,version in cfg['versions'].items():assert im.version(name)==version, f'Library version changed: {name}'
 for name,v in cfg['inputs'].items():
  # Transfers may change timestamps; verify content on EVERY check.
  verify_input(ROOT,name,v)
 import numpy as np,joblib
 from pre_processing.preprocess import FEATURE_COLUMNS
 from pre_processing.preprocess_shared import LOG_COLUMNS
 val=read(V3/'validation_report.json');h=val['output_sha256']['fold_assignments.npy']
 assert h==cfg['assignment_sha256']
 for k in range(1,6):
  d=V3/f'post_preprocessing_overlap/fold_{k}';c=read(d/'config.json');p=joblib.load(d/'preprocessor.joblib')
  assert c['feature_order']==FEATURE_COLUMNS==cfg['features']
  assert c['fold_assignment_sha256']==h and c['model_dtype']=='float32' and c['log1p_columns']==LOG_COLUMNS
  assert c['training_rows']==int(p.scaler.n_samples_seen_)==val['per_fold'][k-1]['training_rows']
  assert c['mappings']==p.mappings and np.array_equal(c['medians'],p.medians)
  for n,a in [('scaler_mean','mean_'),('scaler_scale','scale_'),('scaler_var','var_')]:assert np.array_equal(c[n],getattr(p.scaler,a))
 assert [read(V3/f'post_preprocessing_overlap/fold_{k}/overlap.json')['unique_matching_vectors'] for k in range(1,6)]==[5,0,1,0,0]
 assert len(read(V3/'new_collisions.json'))==6
 return cfg

def cache_chunks():
 import numpy as np
 folds=np.load(V3/'fold_assignments.npy',mmap_mode='r');labels=np.load(BASE/'labels.npy',mmap_mode='r');hdr=np.load(BASE/'clean_storage.npy',mmap_mode='r')
 assert hdr.shape==(len(folds),23) and hdr.dtype==np.dtype('float64');offset=hdr.offset;hdr._mmap.close()
 with (BASE/'clean_storage.npy').open('rb') as f:
  f.seek(offset)
  for a in range(0,len(folds),20000):
   guard();b=min(a+20000,len(folds));x=np.fromfile(f,dtype='<f8',count=(b-a)*23).reshape(-1,23)
   yield a,x,np.array(folds[a:b]),np.array(labels[a:b])
 folds._mmap.close();labels._mmap.close()

def transform(p,x,storage):
 import numpy as np,pandas as pd
 from pre_processing.preprocess import NUMERICAL_COLUMNS,FEATURE_COLUMNS
 ni=[FEATURE_COLUMNS.index(c) for c in NUMERICAL_COLUMNS]
 z=np.array(x,dtype='<f4',order='C');z[:,ni]=p.scaler.transform(p.numeric_before_scaling(pd.DataFrame(x[:,ni],columns=NUMERICAL_COLUMNS)))
 for c,vocab in storage.items():
  lookup=np.ones(len(vocab),dtype='int32');lookup[vocab['']]=0
  for v,code in p.mappings[c].items():lookup[vocab[v]]=code
  j=FEATURE_COLUMNS.index(c);z[:,j]=lookup[x[:,j].astype('int64')]
 assert np.isfinite(z).all();z[z==0]=0
 return z

def native_parameters(cfg):
 import lightgbm as lgb
 # Use the installed sklearn wrapper's own conversion, without fitting a model.
 fresh=lgb.LGBMClassifier(**cfg['historical_parameters']);fresh._n_classes=2
 p=fresh._process_params(stage='fit')
 assert p==cfg['native_parameters'], 'Installed wrapper parameter conversion changed'
 return p


from runner_support import save,read,sha,require,publish,seal,verified,archive,identity,RunLock,KillJob,exact_auc,confusion_metrics,inspect_status
ATTEMPT=None
PRED_DTYPE=[('row','<i8'),('probability','<f8'),('label','i1')]

def validate_artifacts(d,k,cfg,staged=False):
    """Bounded semantic checks; no prediction or training. Run before sealing."""
    import numpy as np,lightgbm as lgb
    file=lambda name:d/(name+'.tmp' if staged else name)
    model=lgb.Booster(model_file=str(file('model.txt')))
    require(model.feature_name()==cfg['features'] and 0<model.current_iteration()<=cfg['historical_parameters']['n_estimators'],'Invalid saved model')
    del model;gc.collect();guard()
    m=read(file('metrics.json'));c=read(file('confusion_matrix.json'))
    expected=read(V3/'validation_report.json')['per_fold'][k-1]
    require(m['fold']==k and m['validation_class_counts']==[expected['normal'],expected['attack']],'Wrong fold metrics')
    require(m['training_class_counts']==[expected['training_normal'],expected['training_attack']],'Wrong training counts')
    require(c['labels']==[0,1] and c['rows']=='true' and c['columns']=='predicted','Wrong confusion axes')
    require(set(m['metrics'])==set(confusion_metrics([[1,1],[1,1]]))|{'roc_auc','pr_auc'},'Incomplete metrics')
    require(all(isinstance(v,(int,float)) and np.isfinite(v) and 0<=v<=1 for v in m['metrics'].values()),'Invalid metrics')
    p=np.load(file('predictions.npy'),mmap_mode='r');f=np.load(V3/'fold_assignments.npy',mmap_mode='r');y=np.load(BASE/'labels.npy',mmap_mode='r')
    try:
        require(p.dtype==np.dtype(PRED_DTYPE) and p.shape==(expected['rows'],),'Wrong prediction shape or schema')
        cm=np.zeros((2,2),dtype='int64');last=-1
        for a in range(0,len(p),20000):
            guard();part=p[a:a+20000];ids=part['row'];prob=part['probability']
            require(len(ids)>0 and ids[0]>last and np.all(np.diff(ids)>0) and ids[-1]<len(f),'Duplicate/out-of-range/unsorted prediction row')
            require(np.all(f[ids]==k) and np.array_equal(y[ids],part['label']),'Prediction row identity mismatch')
            require(np.isfinite(prob).all() and np.all((prob>=0)&(prob<=1)),'Invalid probabilities')
            cm+=np.bincount(part['label']*2+(prob>=.5),minlength=4).reshape(2,2);last=int(ids[-1])
        require(cm.tolist()==m['confusion_matrix']==c['matrix'],'Confusion matrix differs from prediction output')
        for n,v in confusion_metrics(cm).items():require(abs(v-m['metrics'][n])<1e-12,f'Metric mismatch: {n}')
    finally:
        for a in (p,f,y):a._mmap.close()

def worker(k,d):
    import numpy as np,joblib,lightgbm as lgb
    global ATTEMPT
    ATTEMPT=d
    cfg=verify_inputs(False);native=native_parameters(cfg);ident=identity(OUT)
    require(cfg['threshold']==.5 and cfg['positive_class']==1,'Unexpected classification protocol')
    phase(k,'materializing_training');begin=time.perf_counter()
    p=joblib.load(V3/f'post_preprocessing_overlap/fold_{k}/preprocessor.joblib');signature=joblib.hash(p)
    storage=read(BASE/'reconstruction.json')['storage_vocabularies'];expected=read(V3/'validation_report.json')['per_fold'][k-1]
    traincount=np.zeros(2,dtype='int64');validcount=traincount.copy()
    with (d/'training.f32').open('xb') as xf,(d/'labels.i8').open('xb') as yf:
        for a,x,f,y in cache_chunks():
            require(np.isin(f,[1,2,3,4,5]).all() and np.isin(y,[0,1]).all(),'Invalid fold or label')
            mask=f!=k;z=transform(p,x[mask],storage);z.tofile(xf);y[mask].astype('int8').tofile(yf)
            traincount+=np.bincount(y[mask],minlength=2);validcount+=np.bincount(y[~mask],minlength=2)
            if a%1000000==0:phase(k,'materializing_training',source_rows_scanned=a+len(x))
    del x,z,f,y,mask;gc.collect()
    require(traincount.tolist()==[expected['training_normal'],expected['training_attack']],'Training counts mismatch')
    require(validcount.tolist()==[expected['normal'],expected['attack']],'Validation counts mismatch')
    n=int(traincount.sum());require((d/'training.f32').stat().st_size==n*92 and (d/'labels.i8').stat().st_size==n,'Materialization incomplete')
    materialization=time.perf_counter()-begin
    class DiskRows(lgb.Sequence):
        batch_size=4096
        def __init__(self):self.f=(d/'training.f32').open('rb')
        def __len__(self):return n
        def __getitem__(self,index):
            guard()
            if isinstance(index,(int,np.integer)):
                require(0<=index<n,'Sequence index');self.f.seek(int(index)*92);return np.frombuffer(self.f.read(92),dtype='<f4').astype('float64')
            if isinstance(index,slice):
                start,stop,step=index.indices(n);require(step==1 and stop-start<=4096,'Unexpected oversized Sequence batch')
                self.f.seek(start*92);return np.frombuffer(self.f.read((stop-start)*92),dtype='<f4').reshape(-1,23).astype('float64')
            raise TypeError('Unexpected Sequence request')
    seq=DiskRows();y=np.fromfile(d/'labels.i8',dtype='int8');weights=np.empty(n,dtype='float32')
    for a in range(0,n,20000):weights[a:a+20000]=n/(2*traincount[y[a:a+20000]])
    phase(k,'constructing_lightgbm_dataset');t=time.perf_counter()
    try:
        data=lgb.Dataset(seq,label=y,weight=weights,feature_name=cfg['features'],categorical_feature=[],params=native,free_raw_data=True)
        data.construct()
    finally:seq.f.close()
    construction=time.perf_counter()-t;del seq,weights,y;gc.collect();guard()
    phase(k,'training',iteration=0);t=time.perf_counter()
    def progress(env):
        guard()
        if (env.iteration+1)%5==0:phase(k,'training',iteration=env.iteration+1,total_iterations=cfg['historical_parameters']['n_estimators'])
    model=lgb.train(native,data,num_boost_round=cfg['historical_parameters']['n_estimators'],callbacks=[progress])
    training=time.perf_counter()-t
    model.save_model(str(d/'model.txt.tmp'));model.free_dataset();del data;gc.collect();guard()
    phase(k,'predicting_validation');t=time.perf_counter();cm=np.zeros((2,2),dtype='int64');nv=0
    predfile=d/'predictions.npy.tmp'
    out=np.lib.format.open_memmap(predfile,mode='w+',dtype=PRED_DTYPE,shape=(expected['rows'],))
    try:
        for a,x,f,y in cache_chunks():
            mask=f==k
            if not mask.any():continue
            z=transform(p,x[mask],storage);score=model.predict(z,num_threads=native['num_threads']);ids=a+np.flatnonzero(mask)
            require(np.isfinite(score).all() and np.all((score>=0)&(score<=1)),'Invalid model scores')
            out['row'][nv:nv+len(ids)]=ids;out['probability'][nv:nv+len(ids)]=score;out['label'][nv:nv+len(ids)]=y[mask]
            cm+=np.bincount(y[mask]*2+(score>=.5),minlength=4).reshape(2,2);nv+=len(ids)
            if a%1000000==0:phase(k,'predicting_validation',rows_written=nv)
        out.flush()
    finally:out._mmap.close()
    require(nv==expected['rows'] and joblib.hash(p)==signature,'Incomplete prediction or mutated preprocessor')
    prediction=time.perf_counter()-t
    del model,p,out,x,f,y,z,score;gc.collect();guard()
    # Native buffers released before disk-backed exact metrics.
    phase(k,'calculating_metrics');t=time.perf_counter()
    values=confusion_metrics(cm);values.update(exact_auc(predfile,d/'auc.sqlite',guard))
    metric_time=time.perf_counter()-t
    save(d/'confusion_matrix.json.tmp',dict(labels=[0,1],rows='true',columns='predicted',matrix=cm.tolist()))
    save(d/'metrics.json.tmp',dict(fold=k,metrics=values,confusion_matrix=cm.tolist(),training_class_counts=traincount.tolist(),validation_class_counts=validcount.tolist(),materialization_seconds=materialization,dataset_construction_seconds=construction,training_seconds=training,prediction_seconds=prediction,metric_seconds=metric_time,wall_seconds=time.perf_counter()-begin))
    # All files remain inside an uncommitted attempt directory until semantic validation.
    # Validate all temporary artifacts before their atomic file renames.
    phase(k,'validating_artifacts')
    validate_artifacts(d,k,cfg,staged=True)
    for name in ('model.txt','metrics.json','confusion_matrix.json','predictions.npy'):
        publish(d/(name+'.tmp'),d/name)
    require(identity(OUT)==ident,'Configuration/code changed while training')
    # Verify consumed inputs again before authorizing a durable completion marker.
    verify_inputs(True)
    for name in ('training.f32','labels.i8','auc.sqlite'):(d/name).unlink()
    phase(k,'artifacts_verified')
    # Supervisor writes completion manifest only after successful monitored worker exit.
    save(d/'ready.json',dict(identity=ident,fold=k))

def parent_gate(d,parent_pid,parent_created,token):
    import psutil
    def parent_alive():
        try:return psutil.Process(parent_pid).create_time()==parent_created
        except psutil.NoSuchProcess:return False
    require(bool(token),'Missing monitor identity token')
    save(d/'interpreter.json',dict(**process_identity(),token=token))
    stage_event(d,'awaiting_monitor_admission')
    deadline=time.monotonic()+60
    while not (d/'gate.json').exists():
        require(parent_alive(),'Supervisor exited before worker admission')
        require(time.monotonic()<deadline,'Supervisor admission timed out')
        time.sleep(.1)
    require(parent_alive(),'Supervisor exited')
    # Job ownership is primary; this is defense in depth for the startup interval.
    def watch():
        while True:
            try:
                if not parent_alive():
                    try:
                        stage_event(d,'abandoned',reason='Supervisor disappeared')
                        save(d/'status.json',dict(stage='abandoned',reason='Supervisor disappeared'))
                    finally:os._exit(2)
            except BaseException:os._exit(2)
            time.sleep(.5)
    threading.Thread(target=watch,daemon=True).start()

def monitor_worker(k,d):
    import psutil
    parent=psutil.Process();peak=0.;tree_peak=0.;minimum=None;maxdisk=0;violation=None;code=None
    token=uuid.uuid4().hex;monitor=None
    with (d/'stdout.log').open('x') as log,(d/'stderr.log').open('x') as err,(d/'resources.csv').open('x',newline='') as rf,KillJob() as job:
        w=csv.writer(rf);w.writerow(['unix_time','worker_rss_mib','worker_peak_working_set_mib','tree_rss_mib','supervisor_rss_mib','available_mib','free_disk_gib','attempt_bytes'])
        child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'--worker',str(k),'--attempt',str(d),'--parent',str(os.getpid()),'--parent-created',str(parent.create_time()),'--monitor-token',token],stdout=log,stderr=err,cwd=ROOT)
        try:
            monitor=ProcessTreeMonitor(child.pid)
            save(d/'launcher.json',monitor.root)
            job.attach(child)
            deadline=time.monotonic()+60
            while child.poll() is None:
                if monitor.worker is None and (d/'interpreter.json').exists():
                    monitor.register_worker(read(d/'interpreter.json'),token)
                    save(d/'worker.json',monitor.worker)
                    save(d/'gate.json',dict(parent=os.getpid(),worker=monitor.worker,token=token))
                snap=monitor.sample();worker=snap['worker']
                if worker:peak=max(peak,worker['rss_mib'],worker['peak_working_set_mib'])
                tree_peak=max(tree_peak,snap['tree_rss_mib'])
                avail=psutil.virtual_memory().available/2**20;free=shutil.disk_usage(OUT).free/2**30
                minimum=avail if minimum is None else min(minimum,avail)
                usage=0
                for item in d.rglob('*'):
                    try:
                        if item.is_file():usage+=item.stat().st_size
                    except FileNotFoundError:pass
                maxdisk=max(maxdisk,usage)
                stage=read(d/'status.json').get('stage') if (d/'status.json').exists() else 'awaiting_monitor_admission'
                append_event(d/'resources.jsonl',stage=stage,**snap,available_mib=avail,free_disk_gib=free,attempt_bytes=usage,supervisor_rss_mib=parent.memory_info().rss/2**20)
                w.writerow([time.time(),worker['rss_mib'] if worker else None,worker['peak_working_set_mib'] if worker else None,snap['tree_rss_mib'],parent.memory_info().rss/2**20,avail,free,usage]);rf.flush()
                offenders=memory_breach(snap)
                if offenders or avail<800 or free<20 or (OUT/'STOP_REQUESTED').exists():
                    violation=f'Stop condition: process RSS/peak offenders={offenders}; available={avail:.1f} MiB disk={free:.2f} GiB or stop request'
                    monitor.stop_tree();break
                require(monitor.worker is not None or time.monotonic()<deadline,'Interpreter handshake timed out')
                time.sleep(.5)
            code=child.wait()
            if violation is None:
                require(code==0,f'Fold {k} worker failed: exit {code}; see {d}/stderr.log')
                require(monitor.worker is not None,'Worker interpreter never identified')
                remaining=monitor.sample()['processes']
                require(not remaining,'Launcher exited with live process-tree members')
        except BaseException as e:
            violation=violation or str(e)
        finally:
            def stop_launcher():
                if child.poll() is None:child.kill()
                child.wait(timeout=10)
            violation,cleanup_errors=shutdown_actions(violation,[
                ('stop process tree',lambda: monitor.stop_tree() if monitor else None),
                ('wait for launcher',stop_launcher)])
            def report_resources():
                save(d/'resources.json',dict(peak_observed_worker_mib=peak,peak_observed_tree_mib=tree_peak,minimum_available_mib=minimum,max_observed_attempt_bytes=maxdisk,exit_code=child.returncode,reason=violation,cleanup_errors=cleanup_errors,sampling_seconds=.5,hard_os_memory_limit=False,rss_limit_mib=1000,limit_scope='each observed process; tree sum recorded separately'))
            violation,report_errors=shutdown_actions(violation,[
                ('write monitor event',lambda: append_event(d/'monitor_events.jsonl',stage='monitor_finished',reason=violation,cleanup_errors=cleanup_errors,exit_code=child.returncode)),
                ('write resource summary',report_resources)])
            for detail in cleanup_errors+report_errors:print('Secondary shutdown/report diagnostic: '+detail,file=sys.stderr,flush=True)
    require(code==0 and violation is None,violation or f'Fold {k} worker failed: exit {code}; see {d}/stderr.log')


def recover_attempts(ident,run_dir):
    for d in sorted((OUT/'attempts').glob('fold_*_*')):
        if not d.is_dir():continue
        if (d/'worker.json').exists():
            import psutil
            old=read(d/'worker.json')
            try:alive=psutil.Process(old['pid']).create_time()==old['created']
            except psutil.NoSuchProcess:alive=False
            require(not alive,'Old attempt worker is still alive; refusing recovery')
        # Only manifests produced after a successful monitored exit are recoverable.
        try:k=int(d.name.split('_')[1])
        except ValueError:raise RuntimeError(f'Unexpected attempt directory: {d}')
        ok,reason=verified(d,ident,k)
        final=OUT/f'fold_{k}'
        if ok and not final.exists():
            os.rename(d,final)
            save(run_dir/f'recovered_{k}.json',dict(source=str(d),destination=str(final)))
        else:archive(d,OUT/'archive','Abandoned attempt: '+reason+'; committed fold exists' if final.exists() else 'Abandoned attempt: '+reason)

def supervise(mode,k,run_id):
    import numpy as np
    completed=[];run_dir=OUT/'runs'/run_id;run_dir.mkdir(parents=True,exist_ok=False)
    # The OS lock remains held through preflight, workers, commit and aggregate output.
    with RunLock(OUT) as lock:
        try:
            if (OUT/'status.json').exists():save(run_dir/'previous_status.json',read(OUT/'status.json'))
            save(OUT/'status.json',dict(state='preflight',run_id=run_id,mode=mode))
            if lock.previous:save(run_dir/'previous_owner.json',lock.previous)
            # Preserve old status/logs elsewhere via per-run status from this revision onward.
            cfg=verify_inputs(True);native_parameters(cfg);ident=identity(OUT)
            (OUT/'attempts').mkdir(exist_ok=True);(OUT/'archive').mkdir(exist_ok=True)
            recover_attempts(ident,run_dir)
            requested=[k] if mode=='pilot' else list(range(1,6))
            for fold in requested:
                final=OUT/f'fold_{fold}'
                if final.exists():
                    ok,reason=verified(final,ident,fold)
                    if ok:
                        completed.append(fold);save(run_dir/f'resume_{fold}.json',dict(action='skip_verified_complete',identity=ident));continue
                    archive(final,OUT/'archive','Invalid completion; rerun authorized by recovery protocol: '+reason)
                guard(True)
                d=OUT/'attempts'/f'fold_{fold}_{uuid.uuid4().hex}';d.mkdir()
                save(OUT/'status.json',dict(state='running',run_id=run_id,mode=mode,current_fold=fold,attempt=str(d),completed_folds=completed))
                monitor_worker(fold,d)
                require(read(d/'ready.json')==dict(identity=ident,fold=fold),'Missing or mismatched readiness record')
                require(identity(OUT)==ident,'Input protocol changed')
                seal(d,ident,fold)
                ok,reason=verified(d,ident,fold);require(ok,reason)
                # No final directory is ever overwritten. Only valid complete attempts are promoted.
                require(not final.exists(),'Final directory appeared during commit')
                os.rename(d,final);completed.append(fold)
            if mode=='run':
                results=[read(OUT/f'fold_{i}/metrics.json') for i in range(1,6)]
                # Each verified file has exact sorted fold row IDs and expected cardinality.
                # The five disjoint assignment IDs therefore cover all development rows once.
                aggregate={n:dict(mean=float(np.mean([r['metrics'][n] for r in results])),std_population_ddof0=float(np.std([r['metrics'][n] for r in results]))) for n in results[0]['metrics']}
                save(run_dir/'aggregate_metrics.json',aggregate)
                save(run_dir/'oof_index.json',dict(identity=ident,prediction_files=[str(OUT/f'fold_{i}/predictions.npy') for i in range(1,6)],rows=cfg['rows'],threshold=.5))
                save(run_dir/'aggregate_report.json',dict(metrics=aggregate,limitations='Six preprocessing-induced overlap occurrences: fold 1=5, fold 3=1, all Attack, no conflicting labels. Not zero-overlap evaluation.',prediction_layout='Per-fold row-indexed float64 probabilities; no shared mutable OOF file.'))
            state='pilot_complete_awaiting_review' if mode=='pilot' else 'complete'
            result=dict(state=state,mode=mode,run_id=run_id,completed_folds=completed,full_fit_memory_measured_only_for=completed,automatic_next_fold=False if mode=='pilot' else None)
            save(run_dir/'status.json',result);save(OUT/'status.json',result)
        except BaseException as e:
            result=dict(state='stopped',run_id=run_id,mode=mode,completed_folds=completed,reason=str(e),automatic_retry=False)
            save(run_dir/'status.json',result);save(OUT/'status.json',result);raise

def main():
    import argparse,uuid
    parser=argparse.ArgumentParser();action=parser.add_mutually_exclusive_group()
    action.add_argument('--status',action='store_true');action.add_argument('--run',action='store_true');action.add_argument('--pilot',type=int,choices=range(1,6));action.add_argument('--worker',type=int,choices=range(1,6))
    parser.add_argument('--monitor-token');parser.add_argument('--attempt',type=Path);parser.add_argument('--parent',type=int);parser.add_argument('--parent-created',type=float);parser.add_argument('--run-id',default=None)
    args=parser.parse_args();require(__debug__,'Do not run Python with optimization: validation assertions must remain enabled')
    if args.status:
        print(json.dumps(inspect_status(OUT),indent=2));return
    if args.worker:
        require(args.attempt is not None and args.attempt.resolve().parent==(OUT/'attempts').resolve(),'Invalid attempt path')
        try:
            parent_gate(args.attempt,args.parent,args.parent_created,args.monitor_token);worker(args.worker,args.attempt)
        except BaseException as e:
            stage_event(args.attempt,'stopped',reason=str(e))
            save(args.attempt/'status.json',dict(stage='stopped',reason=str(e)));raise
    elif args.run or args.pilot:
        run_id=args.run_id or uuid.uuid4().hex
        require(run_id.isalnum(),'Invalid run ID')
        supervise('pilot' if args.pilot else 'run',args.pilot,run_id)
    else:
        cfg=verify_inputs(True);native_parameters(cfg);print('Preflight only; no training started.')

if __name__=='__main__':
    import uuid
    try:main()
    except BaseException:traceback.print_exc();sys.exit(1)

