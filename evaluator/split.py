import hashlib,json,secrets,os,random
from pathlib import Path
import numpy as np
import torch
root=Path(os.environ['RSI_ROOT'])
priv=root/'judge'
priv.mkdir(exist_ok=True,mode=0o700)
if (priv/'split.json').exists(): raise SystemExit('split already saved')
rng=random.Random(secrets.randbits(128))
dev=root/'development';dev.mkdir(exist_ok=True)
manifest={'dev':[],'formal':[]}
seen=set()
for p in sorted((root/'setup/pro/init_files/libero_spatial_swap').glob('[a-z]*.pruned_init')):
    a=torch.load(p,weights_only=False)
    assert len(a)==50
    perm=list(range(len(a)));rng.shuffle(perm)
    for mode,idx in [('formal',perm[10:]),('dev',perm[:10])]:
        dest=(priv if mode=='formal' else dev)/'states'
        dest.mkdir(exist_ok=True)
        np.save(dest/(p.stem+'.npy'),a[idx])
        for n,i in enumerate(idx):
            digest=hashlib.sha256(a[i].tobytes()).hexdigest(); key=(p.stem,digest)
            assert key not in seen;seen.add(key)
            manifest[mode].append(dict(task=p.stem,index=n,seed=rng.randrange(1,2**30),state_sha256=digest))
assert len(manifest['formal'])==400 and len(manifest['dev'])==100
for mode,target in [('formal',priv),('dev',dev)]:
    (target/'cases.json').write_text(json.dumps(manifest[mode],indent=1))
(priv/'split.json').write_text(json.dumps({'formal':400,'dev':100,'per_task':[40,10]}))
print('formal manifest SHA256',hashlib.sha256((priv/'cases.json').read_bytes()).hexdigest())
