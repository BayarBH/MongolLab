"""Reconstruct the fixed expanded split without changing any holdouts."""
from pathlib import Path
from collections import Counter
import hashlib,gzip,json,shutil
import numpy as np
from tokenizers import Tokenizer
from rebuild import get,normalize
def sha(b):return hashlib.sha256(b).hexdigest()
def prepare(data,extra,cache,root):
 src=json.loads(gzip.decompress((data/'selection.json.gz').read_bytes()))
 meta=json.loads((root/'corpus.json').read_bytes())
 rows=json.loads(gzip.decompress((root/'additions.json.gz').read_bytes()))
 new={(s,k) for s,k,*_ in rows}
 assert len(new)==len(rows) and not new & {(s,k) for v in src['index'].values() for s,k,*_ in v}
 dst=data/'expanded.bin'
 if dst.exists() and sha(dst.read_bytes())==meta['sha256']:return
 assert sha((data/'10M.bin').read_bytes())==meta['base_sha256']
 assert sha((data/'tokenizer.json').read_bytes())==meta['tokenizer']
 tok=Tokenizer.from_file(str(data/'tokenizer.json'))
 texts={}
 for lang in ['bxr','xal']:
  with gzip.open(extra/(lang+'-train.jsonl.gz'),'rt',encoding='utf8') as f:
   for line in f:
    row=json.loads(line)
    if (lang,row['id']) in new:texts[lang,row['id']]=row['text']
 for i in sorted(set(int(k.partition(':')[0]) for s,k in new if s=='T001')):
  p=cache/f'part{i:02d}.txt'
  get(p,src['source'],src['chunks'][str(i)],i)
  for j,b in enumerate(p.read_bytes().split(b'\n')[1:-1],1):
   key=('T001',f'{i:02d}:{j}')
   if key in new:texts[key]=normalize(b.decode())
 assert len(texts)==len(rows)
 tmp=dst.with_suffix('.tmp');shutil.copyfile(data/'10M.bin',tmp)
 count=Counter()
 with tmp.open('ab') as f:
  for s,k,n,h in rows:
   t=texts[s,k];assert sha(t.encode())==h
   ids=tok.encode(t).ids
   assert min(ids)>=4
   f.write(np.asarray([1,*ids,2],dtype='<u2').tobytes())
   count[s]+=n
 assert count==meta['added'] and tmp.stat().st_size==2*meta['tokens']
 assert sha(tmp.read_bytes())==meta['sha256']
 tmp.replace(dst)
 print('Verified expanded training set',meta['words'],meta['sha256'],flush=True)
if __name__=='__main__':prepare(Path('data'),Path('expanded'),Path('sources'),Path('.'))

