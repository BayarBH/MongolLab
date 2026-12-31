"""Rebuild fixed MongolBabyLM splits from public upstream files. No credentials."""
from pathlib import Path
import json, gzip, hashlib, re, html, time, unicodedata, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from tokenizers import Tokenizer

WIKI='https://huggingface.co/datasets/wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.bxr/train-00000-of-00001.parquet'
DICT='https://raw.githubusercontent.com/ontaev/kalmyk-hunspell/92f10f374186899e658ef06fd823adae089efaee/xal.dict'
def sha(x):
    return hashlib.sha256(x).hexdigest()

def get(p,url,expected,chunk=None):
    if p.is_file() and sha(p.read_bytes())==expected:return
    headers={}
    if chunk is not None:
        start=chunk*400000000
        end=start+16777216-1
        headers['Range']=f'bytes={start}-{end}'
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=120) as h:
                if chunk is not None and h.headers.get('Content-Range')!=f'bytes {start}-{end}/12331588731':
                    raise IOError('Server did not return the requested range')
                data=h.read(16777217)
            if sha(data)!=expected: raise ValueError('Upstream hash mismatch: '+p.name)
            p.write_bytes(data)
            return
        except Exception:
            if attempt==2:raise
            time.sleep(2**attempt)

def normalize(t):
    return re.sub(r'[\t\r\n \u00a0]+',' ',unicodedata.normalize('NFC',t).strip()).strip()

def wiki(t):
    t=re.sub(r"</?(?:p|br|span|div|b|strong|i|em|a|ul|ol|li|h[1-6])\b[^<>]{0,500}>"," ",t,flags=re.I)
    t=re.sub(r"&#(?:x[0-9a-fA-F]{1,6}|[0-9]{1,7});|&(?:nbsp|amp|lt|gt|quot|apos|zwnj|zwj);",lambda m:html.unescape(m[0]),t)
    return normalize(re.sub(r'[ \t\r\n\u2028\u2029]+',' ',t.replace('\ufeff','')))

def readwiki(p):
    try:
        import pyarrow.parquet as pq
    except ImportError:
        import duckdb
        return duckdb.execute('select id,text from read_parquet(?)',[str(p)]).fetchall()
    return ((r['id'],r['text']) for r in pq.read_table(p,columns=['id','text']).to_pylist())

def rebuild(folder='data',size='1M',cache='sources'):
    folder=Path(folder);cache=Path(cache);cache.mkdir(exist_ok=True,parents=True)
    meta=json.loads((folder/'summary.json').read_bytes())
    assert sha((folder/'tokenizer.json').read_bytes())==meta['tokenizer']
    tokenizer=Tokenizer.from_file(str(folder/'tokenizer.json'))
    spec=json.loads(gzip.decompress((folder/'selection.json.gz').read_bytes()))
    sets=['1M','5M','10M']
    tiers=sets[:sets.index(size)+1]
    rows=spec['index']
    required={size:sum((rows[i] for i in tiers),[]),'dev':rows['dev'],'test':rows['test']}
    required={k:v for k,v in required.items() if not (folder/(k+'.bin')).is_file() or sha((folder/(k+'.bin')).read_bytes())!=meta['sizes'][k]['sha256']}
    if not required:return
    keys={int(k.split(':')[0]) for seq in required.values() for s,k,*_ in seq if s=='T001'}
    print('Fetching',len(keys),'× 16 MiB + wiki and lexicon. Cached files are reused.',flush=True)
    def download(i):
        get(cache/f'part{i:02d}.txt',spec['source'],spec['chunks'][str(i)],i)
    with ThreadPoolExecutor(4) as pool:list(pool.map(download,sorted(keys)))
    get(cache/'xal.dict',DICT,'6829d1a3faada32026b09c3a93c0c3b19d383e33d9cba99ae1f8aadbec8f5d1a')
    get(cache/'bxr.parquet',WIKI,'2777f528c0a59cfcbd9551dae673f7ef50cc5cb813391188cf6764e82a23bb7a')
    needed={(s,k) for seq in required.values() for s,k,*_ in seq}
    docs={}
    for j,line in enumerate((cache/'xal.dict').read_text(encoding='utf-8-sig').splitlines(),1):
        if ('KC006',str(j)) in needed:docs['KC006',str(j)]=normalize(line.strip().partition('/')[0])
    for j,t in readwiki(cache/'bxr.parquet'):
        if ('BH006',str(j)) in needed:docs['BH006',str(j)]=wiki(t)
    for i in sorted(keys):
        for j,raw in enumerate((cache/f'part{i:02d}.txt').read_bytes().split(b'\n')[1:-1],1):
            k=f'{i:02d}:{j}'
            if ('T001',k) in needed:docs['T001',k]=normalize(raw.decode('utf8'))
    for label,seq in required.items():
        tmp=folder/(label+'.tmp')
        with tmp.open('wb') as f:
            for j in range(0,len(seq),48):
                texts=[]
                for s,k,n,length,h in seq[j:j+48]:
                    text=docs[s,k][:length]
                    if sha(text.encode())!=h:raise ValueError(f'Input changed: {s}/{k}')
                    texts.append(text)
                for e in tokenizer.encode_batch(texts,add_special_tokens=False):
                    f.write(np.asarray([1,*e.ids,2],dtype='<u2').tobytes())
        if sha(tmp.read_bytes())!=meta['sizes'][label]['sha256']:raise ValueError('Token mismatch: '+label)
        tmp.replace(folder/(label+'.bin'))
        print('Verified',label,meta['sizes'][label]['words'],'words',flush=True)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--folder',default='data')
    ap.add_argument('--size',default='1M',choices=['1M','5M','10M'])
    ap.add_argument('--cache',default='sources')
    rebuild(**vars(ap.parse_args()))
