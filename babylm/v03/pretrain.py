"""MongolBabyLM V0.3. Three full independent shuffles, one model initialized from scratch."""
from pathlib import Path
import time,sys,math,json,random,hashlib
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from train import MongolBabyLM,T,V,digest
from bench import dataset,evaluate
from formal import BENCH_ID,write_json
root=Path(__file__).parent
D=root/'data'
out=root/'run03'
out.mkdir(exist_ok=True)
seed=176
batch=64
epochs=3
def run():
 assert torch.cuda.is_available()
 device='cuda'
 meta=json.loads((root/'corpus.json').read_bytes())
 assert digest(D/'expanded.bin')==meta['sha256'] and digest(D/'tokenizer.json')==meta['tokenizer']
 bench=dataset(D,root/'expanded')
 assert bench[2]==BENCH_ID
 a=np.memmap(D/'expanded.bin',mode='r',dtype='<u2')
 assert len(a)==meta['tokens'] and a.max()<V and a.min()>0
 nb=math.ceil((len(a)-1)/T);steps=math.ceil(nb/batch);total=steps*epochs
 amp=torch.bfloat16 if torch.cuda.get_device_capability()[0]>=8 else torch.float16
 torch.manual_seed(seed);random.seed(seed)
 model=MongolBabyLM().cuda()
 params=sum(p.numel() for p in model.parameters());assert params==15004416
 config=dict(version='0.3',kind='transformer',run='full',size='V0.3',words=meta['words'],epochs=epochs,params=params,steps=total,steps_per_epoch=steps,seed=seed,batch=batch,context=T,source_sha256=meta['sha256'],tokenizer=meta['tokenizer'],gpu=torch.cuda.get_device_name(0),precision=str(amp),initialization='random')
 opt=torch.optim.AdamW(model.parameters(),lr=.0003,betas=(.9,.95),weight_decay=.1,fused=True)
 scaler=torch.amp.GradScaler('cuda',enabled=amp==torch.float16,init_scale=2048)
 resume=out/'checkpoint.pt'
 start=0;seen=0;logs=[];elapsed=0.
 if resume.is_file():
  cp=torch.load(resume,map_location='cpu',weights_only=True)
  assert cp['config']==config
  model.load_state_dict(cp['model']);opt.load_state_dict(cp['optimizer'])
  scaler.load_state_dict(cp['scaler'])
  torch.set_rng_state(cp['rng']);torch.cuda.set_rng_state(cp['gpu'])
  start,seen,logs,elapsed=cp['start'],cp['seen'],cp['logs'],cp['seconds']
  del cp
 begin=time.monotonic()
 def seconds():return round(time.monotonic()-begin+elapsed,3)
 print('START',config,'resume',start,flush=True)
 model.train()
 for e in range(epochs):
  order=np.random.default_rng(seed+e).permutation(nb)
  for idx in range(steps):
   i=e*steps+idx
   if i<start:continue
   ids=order[idx*batch:(idx+1)*batch]
   pos=ids[:,None]*T+np.arange(T+1)
   x=torch.tensor(np.where(pos<len(a),a[pos.clip(max=len(a)-1)],0).astype(np.int64),device=device)
   lr=.0003*min(1.,(i+1)/150)*(.55+.45*math.cos(math.pi*max(0,i+1-150)/(total-150)))
   for g in opt.param_groups:g['lr']=lr
   for attempt in range(8):
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=amp):
     loss=F.cross_entropy(model(x[:,:-1]).reshape(-1,V),x[:,1:].reshape(-1),ignore_index=0)
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
    scaler.scale(loss).backward();scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=amp!=torch.float16)
    scale=scaler.get_scale()
    scaler.step(opt);scaler.update()
    if scaler.get_scale()>=scale:break
   else:raise RuntimeError('Repeated overflow')
   seen+=int(np.sum(pos[:,1:]<len(a)));step=i+1
   end_epoch=idx+1==steps
   if end_epoch:assert seen==(len(a)-1)*(e+1)
   if step in (1,25) or end_epoch or step%100==0:
    log=dict(epoch=e+1,step=step,seen=seen,seconds=seconds(),loss=round(loss.item(),7))
    logs.append(log);write_json(out/'curve.json',logs)
    print('PROGRESS',log,flush=True)
   if step%500==0 or end_epoch:
    tmp=resume.with_suffix('.tmp')
    torch.save(dict(config=config,start=step,seen=seen,logs=logs,seconds=seconds(),model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()),tmp)
    tmp.replace(resume)
 assert seen==epochs*(len(a)-1)
 raw=out/'model.safetensors'
 save_file(model.state_dict(),str(raw))
 model.load_state_dict(load_file(str(raw)))
 model.eval()
 @torch.inference_mode()
 def score(rows):
  values=[]
  for j in range(0,len(rows),batch):
   part=rows[j:j+batch]
   n=max(map(len,part))
   x=torch.tensor([a+[0]*(n-len(a)) for a in part],device=device)
   losses=F.cross_entropy(model(x[:,:-1]).transpose(1,2),x[:,1:],ignore_index=0,reduction='none')
   values.extend(losses.double().sum(1).tolist())
  return values
 metrics=evaluate(score,bench)
 report=dict(**config,predictions=seen,sha256=digest(raw),seconds=seconds(),**metrics)
 write_json(out/'result.json',report)
 print('FINISHED',json.dumps(report),flush=True)
if __name__=='__main__':run()

