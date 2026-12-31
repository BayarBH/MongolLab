"""Aggregate exported MongolBabyLM blind review forms locally with a private panel key."""
import json,statistics,sys,collections,re
from pathlib import Path
def read(path):return json.loads(Path(path).read_bytes())
def tally(key,files):
 dims=['script','grammar','coherence','naturalness']
 by=collections.defaultdict(dict)
 for f in files:
  packet=read(f)
  if packet.get('version')!=key['version']:raise ValueError('Panel version mismatch')
  reviewer=packet['reviewer']
  if not re.fullmatch('[a-zA-Z0-9_-]{3,32}',reviewer):raise ValueError('Invalid reviewer code')
  for row in packet['reviews']:
   i=row['id']
   if i not in key['items'] or reviewer in by[i]:raise ValueError('Unknown or duplicate review '+i)
   if row['preferred'] not in ('A','B','tie','neither'):raise ValueError('Invalid vote')
   for c in ['A','B']:
    if len(row[c])!=4 or any(type(n)!=int or not 1<=n<=5 for n in row[c]):raise ValueError('Invalid scores')
   by[i][reviewer]=row
 report={}
 for lang in ['T001','bxr','xal']:
  items=[i for i in key['items'] if i.startswith(lang+'-')]
  complete=[i for i in items if len(by[i])>=2]
  scores={m:[] for m in key['models']}
  votes=collections.Counter();agree=0;comparisons=0;disagreement=[]
  for i in complete:
   pairs=list(by[i].values());mapping=key['items'][i]
   preferences=[]
   for c in ('A','B'):
    scores[mapping[c]].append([statistics.mean(r[c][j] for r in pairs) for j in range(4)])
   for r in pairs:
    pref=r['preferred'];preferences.append(mapping.get(pref,pref));votes[preferences[-1]]+=1
   for a,p in enumerate(preferences):
    for q in preferences[:a]:
     comparisons+=1;agree+=int(q==p)
   if len(set(preferences))>1:disagreement.append(i)
  ready=len(items)==len(complete)==12
  report[lang]=dict(items=len(items),double_scored=len(complete),status='ready' if ready else 'pending',
   means={m:{d:round(statistics.mean(row[j] for row in rows),3) for j,d in enumerate(dims)} for m,rows in scores.items()} if ready else None,
   votes=dict(votes) if ready else None,agreement=round(agree/comparisons,3) if ready else None,review_again=disagreement)
 return report
if __name__=='__main__':
 print(json.dumps(tally(read(sys.argv[1]),sys.argv[2:]),indent=2))

