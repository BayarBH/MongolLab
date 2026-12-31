"""Independent Wikimedia extraction. Select new article IDs, keep article-level splits."""
from pathlib import Path
import gzip,hashlib,json,unicodedata as ud,re,sys,urllib.request as u
from collections import Counter
ROOT=Path(__file__).resolve().parent
SOURCES={
'bxr':('https://huggingface.co/datasets/omarkamali/wikipedia-monthly/resolve/155cc6a7906ee0cfa0e4f80ad5dd77630e29720c/20250801/bxr/full/full_part_000.parquet','79c201c4a649b151ff44553ea23d17d0ff8cb23b509e65090e27a669d2443a40','CC BY-SA 4.0'),
'xal':('https://huggingface.co/datasets/wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.xal/train-00000-of-00001.parquet','d96b6b8af5a16e328517e29ecabfa8b9ee2f398aef81825f74f6c05a5764bdd1','CC BY-SA 3.0')}
def sha(b):return hashlib.sha256(b).hexdigest()
def read_docs(path):
 try:
  import pyarrow.parquet as pq
  rows=[(x['id'],x['text']) for x in pq.read_table(path,columns=['id','text']).to_pylist()]
 except ImportError:
  import duckdb
  rows=duckdb.execute('select id,text from read_parquet(?)',[str(path)]).fetchall()
 return sorted([(str(k),t) for k,t in rows if t],key=lambda x:int(x[0]))
def normalize(text):
 return ' '.join(ud.normalize('NFC',text).lower().split())
def expand(data,cache,dest):
 cache.mkdir(parents=True,exist_ok=True);dest.mkdir(parents=True,exist_ok=True)
 spec=json.loads(gzip.decompress((data/'selection.json.gz').read_bytes()))
 existing={k for rows in spec['index'].values() for sid,k,*_ in rows if sid=='BH006'}
 report={};seen=set();seenlines=set();anchors=set()
 for lang,(url,h,license_id) in SOURCES.items():
  p=cache/(lang+'.parquet')
  if not p.exists():
   raw=u.urlopen(url,timeout=120).read(15000000)
   assert sha(raw)==h
   p.write_bytes(raw)
  assert sha(p.read_bytes())==h
  stats=Counter();rows=[]
  for key,t in read_docs(p):
   stats['original_docs']+=1
   if lang=='bxr' and key in existing:
    stats['old_id']+=1;continue
   lines=[];local=set()
   for line in t.splitlines():
    line=' '.join(ud.normalize('NFC',line).split())
    if len(line)<40 or len(line)>9000 or re.search(r'http|www\.|@|[<>{}|�\ue000-\uf8ff]|(?:\d[(). -]?){8}|(.)\1{6}',line,re.I):continue
    if len(re.findall('[А-Яа-яЁёӘәҺһҖҗҢңӨөҮү]',line))<.70*len(line):continue
    if not re.search('[ҮүӨөҺһ]' if lang=='bxr' else '[ӘәҺһҖҗҢңӨөҮү]',line):continue
    line_hash=sha(normalize(line).encode())
    if line_hash in seenlines or line_hash in local:continue
    local.add(line_hash);lines.append(line)
   doc=' '.join(lines)
   units=re.findall(r'[А-Яа-яЁёӘәҺһҖҗҢңӨөҮү]+',doc)
   if len(units)<16 or len(set(units))<10 or len(re.findall('[ҮүӨөҺһ]' if lang=='bxr' else '[ӘәҺһҖҗҢңӨөҮү]',doc))<3:
    stats['quality']+=1;continue
   tokens=normalize(doc).split()
   nine={' '.join(tokens[j:j+9]) for j in range(0,len(tokens)-8,3)}
   fp=sha(normalize(doc).encode())
   if fp in seen or len(anchors&nine)>.30*len(nine):stats['duplicate']+=1;continue
   anchors.update(nine);seen.add(fp);seenlines.update(local)
   count=sum(bool(re.search('[\u0400-\u052f]',s)) for s in doc.split(' '))
   rows.append(dict(language=lang,id=key,words=count,text=doc,url='https://'+lang+'.wikipedia.org/w/index.php?curid='+key,license=license_id))
  rows.sort(key=lambda a:sha((lang+'|'+a['id']).encode()))
  n=len(rows)
  for part,group in [('heldout',rows[:n//5]),('train',rows[n//5:])]:
   stats[part+'_words']=sum(x['words'] for x in group);stats[part+'_docs']=len(group)
   content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in group).encode()
   stats[part+'_sha256']=sha(content)
   (dest/(lang+'-'+part+'.jsonl.gz')).write_bytes(gzip.compress(content,mtime=0))
  report[lang]=dict(stats,url=url,sha256=h,license=license_id)
  print(lang,stats,flush=True)
 (dest/'sources.json').write_text(json.dumps(report,indent=2),encoding='utf8')
if __name__=='__main__':
 expand(ROOT.parent/'MongolBabyLM-v0.1',ROOT/'cache',ROOT/'expanded')
