"""V0.2 full pretraining. Random initialization, 1 complete shuffled pass per tier."""
from pathlib import Path
import json,math,random,time,os,sys
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file,load_file
from train import MongolBabyLM,T,V,digest
from bench import dataset,evaluate
ROOT=Path(__file__).resolve().parent
BENCH_ID='65a09567bac20dea8704304b150f88a7684493dbf7e82eecfcc35ce48cdd88d5'
def write_json(p,obj):
 tmp=p.with_suffix('.tmp')
 tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
 tmp.replace(p)

def run(data,extra,destination,sizes=('1M','5M','10M'),batch=64,seed=176,device=None,quick=False):
 data,extra,destination=map(Path,(data,extra,destination))
 if not device:device='cuda' if torch.cuda.is_available() else 'cpu'
 if device=='cpu':torch.set_num_threads(3)
 mixed=device=='cuda'
 dtype=torch.bfloat16 if mixed and torch.cuda.is_bf16_supported() else torch.float16
 meta=json.loads((data/'summary.json').read_bytes())
 bench=dataset(data,extra)
 assert bench[2]==BENCH_ID
 reports=[]
 def fit(size):
  folder=destination/(('check-' if quick else '')+size)
  folder.mkdir(exist_ok=True,parents=True)
  last=folder/'resume.pt'
  result=folder/'result.json'
  path=data/(size+'.bin');info=meta['sizes'][size]
  assert digest(path)==info['sha256'] and digest(data/'tokenizer.json')==meta['tokenizer']
  random.seed(seed);torch.manual_seed(seed)
  a=np.memmap(path,mode='r',dtype='<u2')
  assert a.size==info['tokens'] and a.max()<V
  nb=math.ceil((len(a)-1)/T)
  order=np.random.default_rng(seed).permutation(nb)
  if quick:order=order[:batch*2]
  total=math.ceil(len(order)/batch)
  spec=dict(size=size,steps=total,params=15004416,batch=batch,seed=seed,run='check' if quick else 'full',source_sha256=info['sha256'],tokenizer=meta['tokenizer'],epochs=1,words=info['words'])
  if result.exists():
   old=json.loads(result.read_bytes())
   assert all(old.get(k)==v for k,v in spec.items()) and old['sha256']==digest(folder/'model.safetensors')
   return old
  model=MongolBabyLM().to(device)
  assert sum(p.numel() for p in model.parameters())==spec['params']
  opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.1,betas=(.9,.95))
  scaler=torch.amp.GradScaler('cuda',enabled=mixed and dtype==torch.float16,init_scale=2048)
  elapsed=0.;start=0;seen=0;logs=[]
  if last.exists():
   cp=torch.load(last,map_location='cpu',weights_only=True)
   assert cp['spec']==spec
   model.load_state_dict(cp['model']);opt.load_state_dict(cp['opt'])
   if scaler.is_enabled() and cp['scale']:scaler.load_state_dict(cp['scale'])
   start=cp['step'];seen=cp['seen'];elapsed=cp['elapsed'];logs=cp['log']
   torch.set_rng_state(cp['rng'])
   if mixed and cp['gpu'] is not None:torch.cuda.set_rng_state(cp['gpu'])
   del cp
  begin=time.monotonic()
  print('START',size,device,total,'updates, resume at',start,flush=True)
  def seconds():return elapsed+time.monotonic()-begin
  def save(step):
   tmp=last.with_suffix('.new')
   torch.save(dict(spec=spec,step=step,seen=seen,elapsed=seconds(),log=logs,model=model.state_dict(),opt=opt.state_dict(),scale=scaler.state_dict(),rng=torch.get_rng_state(),gpu=torch.cuda.get_rng_state() if mixed else None),tmp)
   tmp.replace(last)
  model.train()
  for i in range(start,total):
   ids=order[i*batch:(i+1)*batch]
   pos=ids[:,None]*T+np.arange(T+1)
   x=torch.as_tensor(np.where(pos<len(a),a[pos.clip(max=len(a)-1)],0).astype('int64'),device=device)
   warm=max(1,min(150,total//10))
   lr=.0003*min(1.,(i+1)/warm)*(.55+.45*math.cos(math.pi*max(0,i+1-warm)/max(1,total-warm)))
   for g in opt.param_groups:g['lr']=lr
   for attempt in range(8):
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device,enabled=mixed,dtype=dtype):
     loss=F.cross_entropy(model(x[:,:-1]).reshape(-1,V),x[:,1:].reshape(-1),ignore_index=0)
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=not scaler.is_enabled())
    scale=scaler.get_scale()
    scaler.step(opt);scaler.update()
    if scaler.get_scale()>=scale:break
   else:raise RuntimeError('Repeated overflow')
   seen+=int(np.sum(pos[:,1:]<len(a)))
   step=i+1
   if step in (1,total) or step%50==0:
    log=dict(step=step,seen=seen,seconds=round(seconds(),1),loss=round(float(loss.detach()),6))
    logs.append(log);write_json(folder/'progress.json',dict(**spec,progress=log))
    print(size,step,'/',total,log,flush=True)
   if step==total or step%(200 if mixed else 50)==0 or (folder/'pause').exists():
    save(step)
    if (folder/'pause').exists():raise SystemExit('Paused after checkpoint')
  if not quick:assert seen==len(a)-1
  weights=folder/'model.safetensors'
  save_file(model.state_dict(),str(weights))
  model.load_state_dict(load_file(str(weights)))
  model.eval()
  @torch.inference_mode()
  def score(rows):
   vals=[]
   for i in range(0,len(rows),batch):
    part=rows[i:i+batch]
    length=max(map(len,part))
    x=torch.tensor([d+[0]*(length-len(d)) for d in part],device=device)
    losses=F.cross_entropy(model(x[:,:-1]).transpose(1,2),x[:,1:],ignore_index=0,reduction='none')
    vals.extend(losses.double().sum(1).tolist())
   return vals
  if quick:
   testrows=[[1,4,5,2],[1,8,2]]
   assert np.isfinite(score(testrows)).all()
   return dict(smoke='pass',steps=total)
  metrics=evaluate(score,bench)
  report=dict(**spec,predictions=seen,kind='transformer',sha256=digest(weights),seconds=round(seconds(),2),**metrics)
  write_json(folder/'curve.json',logs)
  write_json(result,report)
  print('RESULT',json.dumps(report),flush=True)
  return report
 for size in sizes:
  reports.append(fit(size))
  if not quick:write_json(destination/'scores.json',reports)
  if device=='cuda':torch.cuda.empty_cache()
 return reports

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser()
 p.add_argument('--data',type=Path,default=ROOT.parent/'MongolBabyLM-v0.1')
 p.add_argument('--extra',type=Path,default=ROOT/'expanded')
 p.add_argument('--destination',type=Path,default=ROOT/'neural')
 p.add_argument('--sizes',nargs='+',default=['1M','5M','10M'])
 p.add_argument('--batch',type=int,default=64)
 p.add_argument('--quick',action='store_true')
 print(run(**vars(p.parse_args())))
