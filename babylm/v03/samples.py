"""Generate fixed prompt completions with the exact native architecture."""
from pathlib import Path
import json,sys,hashlib
from tokenizers import Tokenizer
from safetensors.torch import load_file
from train import MongolBabyLM
import torch
@torch.inference_mode()
def generate(weight,dest):
 torch.set_num_threads(2)
 tok=Tokenizer.from_file(str(Path(__file__).parent/'data/tokenizer.json'))
 m=MongolBabyLM().eval()
 m.load_state_dict(load_file(str(weight)))
 samples=json.loads((Path(__file__).parent/'prompts.json').read_bytes())
 ids=[[1]+tok.encode(r['prompt']).ids for r in samples]
 initial=list(map(len,ids));ended=set()
 torch.manual_seed(176)
 for i in range(32):
  lens=list(map(len,ids));mx=max(lens)
  x=torch.tensor([t+[0]*(mx-len(t)) for t in ids])
  pred=m(x)[torch.arange(len(ids)),torch.tensor(lens)-1,:]
  pred[:,:4]=-torch.inf
  top,index=torch.topk(pred,32,dim=-1)
  pick=index.gather(1,torch.multinomial((top/.85).softmax(-1),1)).flatten().tolist()
  for j,v in enumerate(pick):ids[j].append(v)
  if i%8==7:print('Generated',i+1,flush=True)
 outputs={r['id']:tok.decode(t[n:]).rstrip('\ufffd') for t,n,r in zip(ids,initial,samples)}
 assert len(outputs)==36 and all(outputs.values())
 dest.write_text(json.dumps(dict(model=hashlib.sha256(weight.read_bytes()).hexdigest(),samples=outputs),ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':generate(Path(sys.argv[1]),Path(sys.argv[2]))
