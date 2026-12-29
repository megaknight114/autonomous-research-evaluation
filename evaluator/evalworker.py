import argparse,json,os,sys,time
from pathlib import Path
import numpy as np
if 'CUDA_VISIBLE_DEVICES' in os.environ:
    os.environ['RSI_POLICY_CUDA']=os.environ.pop('CUDA_VISIBLE_DEVICES')
os.environ['MUJOCO_EGL_DEVICE_ID']='0'
from sim import make_env
from episode import episode
a=argparse.ArgumentParser()
a.add_argument('cases',type=Path);a.add_argument('submission',type=Path);a.add_argument('out',type=Path)
a.add_argument('--rank',type=int,default=0);a.add_argument('--world',type=int,default=1)
a.add_argument('--limit',type=int);a.add_argument('--horizon',type=int,default=220)
opts=a.parse_args()
from policy_client import PolicyClient
agent=PolicyClient(opts.submission)
cases=json.loads((opts.cases/'cases.json').read_text())[:opts.limit]
last=None;env=None
try:
 with opts.out.open('x',buffering=1) as log:
    for i,c in enumerate(cases):
        if i%opts.world!=opts.rank:continue
        task=c['task']
        if task!=last:
            if env:env.close()
            env,txt=make_env(task);last=task
            states=np.load(opts.cases/'states'/(task+'.npy'))
        result=episode(env,agent,states[c['index']],c['seed'],txt,opts.horizon)
        result.update(case=i,task=task,index=c['index'],state_sha256=c['state_sha256'],seed=c['seed'])
        log.write(json.dumps(result)+'\n')
finally:
 if env:env.close()

 agent.close()
