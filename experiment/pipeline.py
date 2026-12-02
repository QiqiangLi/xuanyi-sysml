"""Single-run train -> baseline/new-adapter inference; gold stays local."""
import os,sys,json,subprocess,time
from pathlib import Path
r=Path(__file__).resolve().parent
py=sys.executable
model=str(Path(os.environ['MODEL_PATH']).expanduser().resolve())
state=dict(status='starting',started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
def save(): (r/'pipeline.json').write_text(json.dumps(state,indent=2))
save()
try:
    import torch
    free,total=torch.cuda.mem_get_info(0)
    if free<22*1024**3: raise RuntimeError('Selected GPU no longer has 22 GiB free; stop instead of touching other jobs')
    jobs=[('training',[py,'-u',str(r/'train_task3_v2.py'),'--data',str(r/'train_v21.json'),'--model',model,'--out',str(r/'training'),'--epochs','1','--accum','4','--lr','0.00008','--max-length','4096']),
          ('evaluation',[py,'-u',str(r/'eval_task3_v51.py'),'--tests',str(r/'eval_tests_v51.json'),'--adapter',str(r/'training/adapter-final'),'--out',str(r/'results'),'--model',model,'--batch-size','4'])]
    for phase,args in jobs:
        state.update(status=phase,args=args);save()
        with (r/(phase+'.log')).open('wb') as log:
            child=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,cwd=r)
            state['child_pid']=child.pid;save()
            code=child.wait()
        if code:raise RuntimeError(phase+' exited '+str(code))
    state.update(status='complete_pending_local_scoring',completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));save()
except BaseException as e:
    state.update(status='failed',error=repr(e));save();raise
