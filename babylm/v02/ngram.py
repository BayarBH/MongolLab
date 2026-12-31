"""MongolBabyLM 0.2: independent count models. No cross-document predictions."""
import hashlib,json, numpy as np,time,sys
from pathlib import Path
root=Path(__file__).resolve().parent
data=root.parent/'MongolBabyLM-v0.1'
V=4096
def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
 return h.hexdigest()
def summarize(k):
 keys,count=np.unique(k,return_counts=True)
 return keys,count.astype(np.uint32)
def table(keys,c):
 start=np.flatnonzero(np.r_[True,(keys[1:]//V)!=(keys[:-1]//V)])
 return keys[start]//V,np.add.reduceat(c,start).astype(np.uint32),np.diff(np.r_[start,len(keys)]).astype(np.uint32)
def fit(size):
 p=data/(size+'.bin')
 info=json.loads((data/'summary.json').read_bytes())['sizes'][size]
 assert digest(p)==info['sha256']
 a=np.memmap(p,dtype='<u2',mode='r')
 assert a[0]==1 and a[-1]==2 and (a==1).sum()==info['documents'] and a.max()<V
 start=time.time()
 uni=np.bincount(a,minlength=V); uni[1]=0
 counts={}
 for n in (2,3):
  # Pack 12 bits per token. BOS,BOS is the left context of the first token.
  batches=[]
  for i in range(1,len(a),2000000):
   j=min(i+2000000,len(a))
   prev=a[i-1:j-1].astype(np.uint64)
   k=prev*V+a[i:j]
   if n==3:
    before=np.roll(prev,1);before[0]=a[i-2] if i>=2 else 1
    before[prev==1]=1
    k+=before*(V*V)
   batches.append(k[a[i:j]!=1])
  index,freq=summarize(np.concatenate(batches));del batches,k
  assert freq.sum()==uni.sum()
  counts['k'+str(n)],counts['n'+str(n)]=index,freq
  print(size,n,len(index),int(freq.sum()),flush=True)
 path=root/'statistical'/size;path.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(path/'counts.npz',uni=uni,**counts)
 record=dict(size=size,kind='trigram',source_sha256=info['sha256'],tokens=len(a),predictions=int(uni.sum()),words=info['words'],seconds=round(time.time()-start,1),epochs=1,sha256=digest(path/'counts.npz'))
 (path/'fit.json').write_text(json.dumps(record,indent=2),encoding='utf8')
 print('trained',size,record['seconds'],flush=True)
def lookup(k,v,x):
 i=np.minimum(np.searchsorted(k,x),len(k)-1)
 return np.where(k[i]==x,v[i],0).astype(float)
class Counts:
 def __init__(self,path):
  with np.load(path,allow_pickle=False) as f:self.a=dict(f)
  for n in ('2','3'):self.a[n]=table(self.a['k'+n],self.a['n'+n])
 def score(self,ids):
  t=np.asarray(ids,dtype=np.uint64)
  y=t[1:];context=t[:-1]
  u=self.a['uni'];p=(u[y]+.1)/(u.sum()+.1*V)
  for n in ('2','3'):
   if n=='3':
    before=np.roll(t[:-1],1);before[0]=1;before[t[:-1]==1]=1
    context=before*V+context
   k,f,types=self.a[n];cnt=lookup(k,f,context);w=lookup(k,types,context)
   hit=lookup(self.a['k'+n],self.a['n'+n],context*V+y)
   p=np.where(cnt>0,(hit+w*p)/np.maximum(1,cnt+w),p)
  return -np.log(p)
if __name__=='__main__':
 for size in sys.argv[1:] or ['1M','5M','10M']:fit(size)
