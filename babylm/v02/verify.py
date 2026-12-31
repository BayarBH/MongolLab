"""Consistency check, not proof of provenance. Only publish metrics from known runs."""
import hashlib,json,math,re,sys
from pathlib import Path
def verified(path,R,A):
 source=json.loads((A/'summary.json').read_bytes())
 ref=json.loads((R/'statistical/1M/result.json').read_bytes()) if (R/'statistical/1M/result.json').is_file() else json.loads((R/'leaderboard.json').read_bytes())['statistical'][0]
 results=json.loads(Path(path).read_bytes()); by={}
 for row in results:
  name=row['size'];assert name in ('1M','5M','10M') and name not in by
  info=source['sizes'][name]
  assert row['source_sha256']==info['sha256'] and row['tokenizer']==source['tokenizer']
  assert row['seed']==176 and row['batch']==64 and row['predictions']==info['tokens']-1
  assert row['run']=='full' and row['kind']=='transformer' and row['epochs']==1
  assert row['params']==15004416 and row['words']==info['words']
  assert row['steps']==math.ceil(row['predictions']/8192)
  assert row['fingerprint']==ref['fingerprint'] and row['benchmark']==ref['benchmark']
  for k in ('bxr','xal','test'):
   assert row[k]['tokens']==ref[k]['tokens'] and row[k]['documents']==ref[k]['documents']
   assert 0<row[k]['loss']<100 and math.isclose(math.exp(row[k]['loss']),row[k]['ppl'],rel_tol=1e-7)
  r=row['order']
  assert r['pairs']==1000 and min(r['wins'],r['ties'])>=0 and r['wins']+r['ties']<=1000 and r['accuracy']==(r['wins']+.5*r['ties'])/1000
  assert re.fullmatch('[0-9a-f]{64}',row['sha256'])
  weights=Path(path).parent/name/'model.safetensors'
  if weights.is_file():assert hashlib.sha256(weights.read_bytes()).hexdigest()==row['sha256']
  by[name]=row
 return [by[k] for k in ('1M','5M','10M') if k in by]
if __name__=='__main__':
 R=Path(__file__).resolve().parent
 print([r['size'] for r in verified(Path(sys.argv[1]),R,Path(sys.argv[2]))])
