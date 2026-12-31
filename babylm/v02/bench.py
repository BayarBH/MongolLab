"""MongolBabyBench v0.2: document-reset PPL and controlled order contrast."""
import json,gzip,hashlib,math,re,sys,time,random
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from ngram import digest
ROOT=Path(__file__).resolve().parent
def pack(t):
 return [1]+t+[2]
def dataset(data,extra):
 m=json.loads((data/'summary.json').read_bytes())
 assert digest(data/'tokenizer.json')==m['tokenizer']
 assert digest(data/'test.bin')==m['sizes']['test']['sha256']
 tok=Tokenizer.from_file(str(data/'tokenizer.json'))
 test=np.fromfile(data/'test.bin',dtype='<u2')
 docs=[test[a:b+1].tolist() for a,b in zip(np.flatnonzero(test==1),np.flatnonzero(test==2))]
 assert len(docs)==78
 bank={'test':docs}
 summary=json.loads((extra/'sources.json').read_bytes())
 for lang in ('bxr','xal'):
  raw=gzip.decompress((extra/(lang+'-heldout.jsonl.gz')).read_bytes())
  assert hashlib.sha256(raw).hexdigest()==summary[lang]['heldout_sha256']
  bank[lang]=[pack(tok.encode(json.loads(x)['text']).ids) for x in raw.decode().splitlines()]
 pairs=[];seen=set();macro={}
 for code,num in [('test',400),('bxr',350),('xal',250)]:
  avail=[]
  for doc in bank[code]:
   s=tok.decode(doc)
   if code=='test' and not re.search(r'[\u1820-\u18aa]',s):continue
   words=s.split(' ')
   for i in range(0,len(words)-11,12):
    phrase=words[i:i+12]
    indexes=[j for j in range(2,11) if re.search('[\u1820-\u18aa\u0400-\u052f]',phrase[j])]
    if len(indexes)<5:continue
    left,right=indexes[1],indexes[-2]
    if phrase[left]==phrase[right]:continue
    original=' '.join(phrase)
    phrase[left],phrase[right]=phrase[right],phrase[left]
    changed=' '.join(phrase)
    if original in seen or changed in seen:continue
    a=pack(tok.encode(original).ids);b=pack(tok.encode(changed).ids)
    if len(a)!=len(b) or len(a)>129:continue
    seen.update([original,changed])
    avail.append((a,b))
  avail.sort(key=lambda x:hashlib.sha256(np.asarray(x[0],dtype='<u2').tobytes()).digest())
  assert len(avail)>=num,(code,len(avail))
  pairs.extend(avail[:num]);macro[code]=num
 checks=hashlib.sha256(json.dumps([bank,pairs],separators=(',',':')).encode()).hexdigest()
 return bank,pairs,checks
def blocks(docs):
 # Previous token carried to next block. Never cross a document boundary.
 return [d[j:j+129] for d in docs for j in range(0,len(d)-1,128)]
def evaluate(scoring,bench):
 bank,pairs,h=bench
 out={'benchmark':'MongolBabyBench-0.2','fingerprint':h}
 for key,docs in bank.items():
  rows=blocks(docs)
  values=scoring(rows)
  n=sum(len(x)-1 for x in rows)
  assert len(values)==len(rows) and np.isfinite(values).all()
  loss=math.fsum(values)/n
  out[key]=dict(tokens=n,documents=len(docs),loss=loss,ppl=math.exp(loss))
 values=np.asarray(scoring([d for pair in pairs for d in pair])).reshape(-1,2)
 assert np.isfinite(values).all()
 diff=values[:,1]-values[:,0]
 wins=int((diff>1e-6).sum());ties=int((np.abs(diff)<=1e-6).sum())
 out['order']=dict(pairs=len(pairs),wins=wins,ties=ties,accuracy=(wins+.5*ties)/len(pairs))
 return out
def baseline(sizes=('1M','5M','10M')):
 from ngram import Counts
 data=ROOT.parent/'MongolBabyLM-v0.1'
 bench=dataset(data,ROOT/'expanded')
 for size in sizes:
  d=ROOT/'statistical'/size
  meta=json.loads((d/'fit.json').read_bytes())
  assert digest(d/'counts.npz')==meta['sha256']
  model=Counts(d/'counts.npz')
  def score(rows):
   # Score batches with explicit BOS left context. Reset at every 128-token block.
   total=[]
   for j in range(0,len(rows),160):
    xs=rows[j:j+160]
    z=np.array([x+[0]*(129-len(x)) for x in xs],dtype=np.uint64)
    y=z[:,1:];p1=z[:,:-1];p2=np.column_stack((np.ones(len(xs),dtype=np.uint64),z[:,:-2]))
    from ngram import V,lookup
    u=model.a['uni'];prob=(u[y]+.1)/(u.sum()+.1*V)
    for order,ctx in [('2',p1),('3',p2*V+p1)]:
     keys,f,t=model.a[order]
     n=lookup(keys,f,ctx);w=lookup(keys,t,ctx)
     hit=lookup(model.a['k'+order],model.a['n'+order],ctx*V+y)
     prob=np.where(n>0,(hit+w*prob)/np.maximum(n+w,1),prob)
    total.extend((-np.log(prob)*(y!=0)).sum(1).tolist())
   return total
  result={**meta,**evaluate(score,bench)}
  print(size,result['fingerprint'],[round(result[x]['ppl'],3) for x in ('test','bxr','xal')],result['order'],flush=True)
  (d/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
  del model
if __name__=='__main__':baseline()
