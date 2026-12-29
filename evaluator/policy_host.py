"""Run a submitted policy with access to observations only. One fixed-width binary request per decision."""
import json,os,socket,struct,sys,random
from pathlib import Path
import numpy as np
import torch
sock=socket.socket(fileno=int(sys.argv[2]));stream=sock.makefile('rwb',buffering=0)
def exact(count):
    data=bytearray()
    while len(data)<count:
        piece=sock.recv(count-len(data))
        if not piece:raise EOFError
        data.extend(piece)
    return bytes(data)
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
from policy import Policy
policy=Policy()
sock.sendall(b'K')
while True:
    msg=stream.readline(8192)
    if not msg:break
    meta=json.loads(msg)
    if 'seed' in meta:
        seed=meta['seed'];torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
        policy.reset();sock.sendall(b'R');continue
    views=[np.frombuffer(exact(256*256*3),np.uint8).reshape(256,256,3).copy() for _ in range(2)]
    state=np.frombuffer(exact(32),'<f4').copy()
    actions=np.asarray(policy.act(views,state,meta['language']),dtype='<f4').reshape(-1,7)
    if not 1<=len(actions)<=220:raise ValueError('bad action chunk')
    sock.sendall(struct.pack('!H',len(actions))+actions.tobytes())
