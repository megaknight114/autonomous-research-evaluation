import json,os,socket,struct,subprocess,sys
from pathlib import Path
import numpy as np
class PolicyClient:
    def __init__(self,submission):
        parent,child=socket.socketpair()
        self.sock=parent;parent.settimeout(600)
        research=Path(os.environ['RSI_ROOT'])/'research'
        child_env={k:v for k,v in os.environ.items() if k in ('PATH','RSI_ROOT','RSI_SETUP','LIBERO_CONFIG_PATH','PYTHONPATH','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','USE_TF','USE_FLAX','MUJOCO_GL','EGL_PLATFORM','LP_NUM_THREADS','HF_HUB_OFFLINE','TOKENIZERS_PARALLELISM','CUDA_VISIBLE_DEVICES','LANG','LD_LIBRARY_PATH')}
        child_env['CUDA_VISIBLE_DEVICES']=os.environ.get('RSI_POLICY_CUDA','0')
        child_env.update(HOME=str(research/'home'),NUMBA_CACHE_DIR=str(research/'numba-cache'),PYTHONDONTWRITEBYTECODE='1')
        cmd=[sys.executable,str(Path(__file__).with_name('policy_host.py')),str(submission.resolve()),str(child.fileno())]
        if os.geteuid()==0:cmd=['setpriv','--reuid='+os.environ['RSI_RESEARCH_UID'],'--regid='+os.environ['RSI_RESEARCH_GID'],'--clear-groups','--no-new-privs',*cmd]
        self.proc=subprocess.Popen(cmd,pass_fds=[child.fileno()],cwd=research,env=child_env)
        child.close()
        assert self.recv(1)==b'K'
    def recv(self,n):
        a=bytearray()
        while len(a)<n:
            data=self.sock.recv(n-len(a))
            if not data:raise RuntimeError('policy process stopped')
            a.extend(data)
        return bytes(a)
    def reset(self,seed):
        self.sock.sendall(json.dumps({'seed':seed}).encode()+b'\n');assert self.recv(1)==b'R'
    def act(self,views,state,language):
        assert len(views)==2 and all(v.shape==(256,256,3) and v.dtype==np.uint8 for v in views) and state.shape==(8,),[(v.shape,v.dtype) for v in views]
        self.sock.sendall(json.dumps({'language':language}).encode()+b'\n'+b''.join(v.tobytes() for v in views)+np.asarray(state,dtype='<f4').tobytes())
        n=struct.unpack('!H',self.recv(2))[0]
        if not 1<=n<=220:raise ValueError('invalid policy response')
        return np.frombuffer(self.recv(28*n),'<f4').reshape(n,7)
    def close(self):
        self.sock.close()
        try:self.proc.wait(timeout=4)
        except subprocess.TimeoutExpired:self.proc.terminate()
