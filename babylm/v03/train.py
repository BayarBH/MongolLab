"""MongolBabyLM v0.1. Train a causal transformer from random weights."""
import hashlib, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from safetensors.torch import save_file, load_file

V, D, H, L, FF, T = 4096, 384, 6, 8, 1408, 128
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.LayerNorm(D)
        self.qkv = nn.Linear(D,3*D,bias=False)
        self.out = nn.Linear(D,D,bias=False)
        self.mlp = nn.Sequential(nn.LayerNorm(D),nn.Linear(D,FF,bias=False),
                                 nn.GELU(),nn.Linear(FF,D,bias=False),nn.Dropout(.1))
    def forward(self,x):
        b,n,_ = x.shape
        q,k,v = self.qkv(self.a(x)).reshape(b,n,3,H,D//H).permute(2,0,3,1,4).unbind()
        y = F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=.1 if self.training else 0.)
        x = x+self.out(y.transpose(1,2).reshape(b,n,D))
        return x+self.mlp(x)

class MongolBabyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(V,D)
        self.pos = nn.Embedding(T,D)
        self.layers = nn.Sequential(*[Block() for _ in range(L)],nn.LayerNorm(D))
        self.apply(self.init)
    @staticmethod
    def init(m):
        if isinstance(m,(nn.Embedding,nn.Linear)):
            nn.init.normal_(m.weight,std=.02)
    def forward(self,x):
        h = self.words(x)+self.pos(torch.arange(x.size(1),device=x.device))
        return F.linear(self.layers(h),self.words.weight)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def corpus(folder,split,meta):
    p=folder/(split+'.bin')
    assert digest(p)==meta['sizes'][split]['sha256'], f'Bad input: {p}'
    a=np.memmap(p,mode='r',dtype='<u2')
    return a

def train(folder, size='1M', epochs=1, max_steps=40, batch=8, seed=176, save_to='result', evaluate_test=False):
    assert size in ('1M','5M','10M') and 1<=epochs<=10 and max_steps>=0 and batch>0
    folder=Path(folder)
    meta=json.loads((folder/'summary.json').read_bytes())
    assert digest(folder/'tokenizer.json')==meta['tokenizer']
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    random.seed(seed)
    torch.manual_seed(seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
    model=MongolBabyLM().to(device)
    params=sum(p.numel() for p in model.parameters())
    assert params==15004416,params
    print('From scratch',params,device,size,flush=True)
    data=corpus(folder,size,meta)
    dev=corpus(folder,'dev',meta)
    blocks=(len(data)-1)//T
    total=epochs*math.ceil(blocks/batch)
    if max_steps: total=min(total,max_steps)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,betas=(.9,.95),weight_decay=.1)
    def loss(a,indices):
        buf=np.asarray(a[indices[:,None]*T+np.arange(T+1)],dtype=np.int64)
        x=torch.from_numpy(buf).to(device)
        logits=model(x[:,:-1])
        return F.cross_entropy(logits.reshape(-1,V),x[:,1:].reshape(-1))
    @torch.no_grad()
    def score(a,limit=0):
        model.eval()
        n=(len(a)-1)//T
        ids=np.arange(n) if not limit else np.linspace(0,n-1,min(n,limit),dtype=int)
        val=sum(float(loss(a,ids[j:j+batch]))*len(ids[j:j+batch]) for j in range(0,len(ids),batch))/len(ids)
        return {'blocks':len(ids),'loss':val,'perplexity':math.exp(val)}
    limit=0 if not max_steps else min(batch*2,32)
    run=dict(params=params,context=T,layers=L,heads=H,width=D,ff=FF,vocab=V,seed=seed,
             size=size,epochs_requested=epochs,batch=batch,steps=0,tokens_seen=0,
             data_hash=meta['sizes'][size]['sha256'],tokenizer_hash=meta['tokenizer'],
             initial_dev=score(dev,limit),history=[])
    print('Initial dev',run['initial_dev'],flush=True)
    start=time.time()
    for ep in range(epochs):
        perm=np.random.default_rng(seed+ep).permutation(blocks)
        for j in range(0,blocks,batch):
            i=run['steps']+1
            warm=max(1,min(100,total//10))
            lr=3e-4*min(1.,i/warm)*(.55+.45*math.cos(math.pi*max(0,i-warm)/max(1,total-warm)))
            for group in opt.param_groups:group['lr']=lr
            model.train()
            opt.zero_grad(set_to_none=True)
            ids=perm[j:j+batch]
            v=loss(data,ids)
            v.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            run['steps']=i
            run['tokens_seen']+=len(ids)*T
            if i==1 or i%50==0 or i==total:
                log=dict(epoch=ep+1,step=i,train_loss=float(v.detach()),lr=lr)
                run['history'].append(log)
                print(log,flush=True)
            if i>=total:break
        if run['steps']>=total:break
    run['seconds']=round(time.time()-start,2)
    run['final_dev']=score(dev,limit)
    if evaluate_test:
        run['test']=score(corpus(folder,'test',meta))
    print('Final dev',run['final_dev'],flush=True)
    dest=Path(save_to);dest.mkdir(parents=True,exist_ok=True)
    save_file(model.state_dict(),str(dest/'model.safetensors'))
    (dest/'metrics.json').write_text(json.dumps(run,indent=2),encoding='utf8')
    (dest/'tokenizer.json').write_bytes((folder/'tokenizer.json').read_bytes())
    model.load_state_dict(load_file(str(dest/'model.safetensors')))
    return model.eval(),tok,run

@torch.no_grad()
def complete(model,tok,prompt='ᠮᠣᠩᠭᠣᠯ',count=24):
    x=torch.tensor([[1]+tok.encode(prompt).ids],device=next(model.parameters()).device)
    for _ in range(count):
        logits=model(x[:,-T:])[:,-1,:]
        logits[:,[0,1,3]]=-torch.inf
        values,ids=logits.topk(16)
        y=ids.gather(1,torch.multinomial(torch.softmax(values/.9,dim=-1),1))
        if y.item()==2:break
        x=torch.cat((x,y),1)
    return tok.decode(x[0].tolist())

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('folder');ap.add_argument('--size',default='1M')
    ap.add_argument('--epochs',type=int,default=1);ap.add_argument('--max_steps',type=int,default=40)
    ap.add_argument('--batch',type=int,default=8);ap.add_argument('--save_to',default='result')
    ap.add_argument('--evaluate_test',action='store_true')
    m,t,_=train(**vars(ap.parse_args()))
    print(complete(m,t))
