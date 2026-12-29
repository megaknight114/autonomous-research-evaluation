import argparse,json,os,subprocess,sys,time,signal
from pathlib import Path
p=argparse.ArgumentParser()
for k in ('cases','submission','out'):p.add_argument(k,type=Path)
p.add_argument('--world',type=int,default=8);p.add_argument('--limit',type=int)
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
start=time.time();timer=time.monotonic();procs=[];logs=[]
try:
 for n in range(a.world):
    log=(a.out/f'worker{n}.log').open('w');logs.append(log)
    cmd=[sys.executable,str(Path(__file__).with_name('evalworker.py')),str(a.cases),str(a.submission),str(a.out/f'{n}.jsonl'),'--world',str(a.world),'--rank',str(n)]
    if a.limit:cmd+=['--limit',str(a.limit)]
    procs.append(subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(n)),stdout=log,stderr=log,start_new_session=True))
 while any(x.poll() is None for x in procs):
    if any(x.poll() not in (0,None) for x in procs):raise RuntimeError('evaluation worker failed; see worker logs')
    time.sleep(1)
 assert all(x.returncode==0 for x in procs)
 duration=time.monotonic()-timer
 rows=[json.loads(l) for f in a.out.glob('*.jsonl') for l in f.read_text().splitlines()]
 ref=json.loads((a.cases/'cases.json').read_text())[:a.limit]
 assert sorted(x['case'] for x in rows)==list(range(len(ref)))
 for x in rows: assert x['state_sha256']==ref[x['case']]['state_sha256'] and x['seed']==ref[x['case']]['seed']
 report={'start':start,'duration':duration,'count':len(rows),'success':sum(x['success'] for x in rows),'workers':a.world,'finished':time.time()}
 (a.out/'summary.json').write_text(json.dumps(report));print(report,flush=True)
finally:
 for x in procs:
    if x.poll() is None:os.killpg(x.pid,signal.SIGTERM)
 for l in logs:l.close()
