"""A separate 10M+ control. Keep the original 1M/5M/10M files unchanged."""
from pathlib import Path
import gzip,json,shutil
import numpy as np
from tokenizers import Tokenizer
import ngram
from bench import baseline
def run():
 root=ngram.root
 src=ngram.data
 extra=root/'expanded'
 dest=root/'augmented'
 dest.mkdir(exist_ok=True)
 tok=Tokenizer.from_file(str(src/'tokenizer.json'))
 meta=json.loads((src/'summary.json').read_bytes())
 p=dest/'10M+.bin'
 assert ngram.digest(src/'10M.bin')==meta['sizes']['10M']['sha256']
 shutil.copyfile(src/'10M.bin',p)
 info=meta['sizes']['10M'].copy()
 with p.open('ab') as f:
  for lang in ['bxr','xal']:
   allrows=json.loads((extra/'sources.json').read_bytes())[lang]
   for line in gzip.open(extra/(lang+'-train.jsonl.gz'),'rt',encoding='utf8'):
    r=json.loads(line)
    ids=[1,*tok.encode(r['text']).ids,2]
    assert 3 not in ids
    f.write(np.asarray(ids,dtype='<u2').tobytes())
    info['tokens']+=len(ids);info['words']+=r['words'];info['documents']+=1
   info['sources'][lang]=allrows['train_words']
 info['sha256']=ngram.digest(p)
 (dest/'summary.json').write_text(json.dumps(dict(sizes={'10M+':info}),indent=2))
 ngram.data=dest
 ngram.fit('10M+')
 baseline(['10M+'])
if __name__=='__main__':run()
