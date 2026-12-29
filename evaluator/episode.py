import time
import numpy as np
from sim import cameras,inputs,reset
def episode(env,policy,state,seed,language,max_steps=220):
    cameras(env,True)
    obs=reset(env,state,seed)
    policy.reset(seed)
    steps=0; started=time.monotonic()
    while steps<max_steps:
        views,robot=inputs(obs)
        actions=np.asarray(policy.act(views,robot,language)).reshape(-1,7)
        if len(actions)<1 or len(actions)>max_steps or not np.isfinite(actions).all():
            raise ValueError('Invalid policy action chunk')
        for idx,act in enumerate(actions):
            cameras(env,idx==len(actions)-1)
            obs,reward,done,info=env.step(np.clip(act,-1,1))
            steps+=1
            if env.check_success() or done or steps>=max_steps:
                return {'success':bool(env.check_success()),'steps':steps,'seconds':time.monotonic()-started}
