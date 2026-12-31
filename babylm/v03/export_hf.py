"""Convert a native MongolBabyLM checkpoint to GPT2LMHeadModel. Test every mapping."""
from pathlib import Path
import sys,hashlib,os,json
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import torch
from safetensors.torch import load_file
from transformers import GPT2Config,GPT2LMHeadModel,AutoModelForCausalLM,PreTrainedTokenizerFast,AutoTokenizer
from train import MongolBabyLM
def convert(weight,tokenizer,output):
 torch.set_num_threads(2)
 torch.manual_seed(176)
 state=load_file(str(weight))
 before=MongolBabyLM().eval()
 before.load_state_dict(state,strict=True)
 config=GPT2Config(vocab_size=4096,n_positions=128,n_ctx=128,n_embd=384,n_layer=8,n_head=6,n_inner=1408,activation_function='gelu',resid_pdrop=.1,embd_pdrop=0.,attn_pdrop=.1,layer_norm_epsilon=1e-5,bos_token_id=1,eos_token_id=2,pad_token_id=0,tie_word_embeddings=True,use_cache=True)
 model=GPT2LMHeadModel(config).eval()
 weights={'transformer.wte.weight':state['words.weight'],'transformer.wpe.weight':state['pos.weight'],'lm_head.weight':state['words.weight']}
 for suffix in ['weight','bias']:weights['transformer.ln_f.'+suffix]=state['layers.8.'+suffix]
 for i in range(8):
  source=f'layers.{i}.';dest=f'transformer.h.{i}.'
  for a,b in [('a','ln_1'),('mlp.0','ln_2')]:
   for suffix in ['weight','bias']:weights[dest+b+'.'+suffix]=state[source+a+'.'+suffix]
  for a,b in [('qkv','attn.c_attn'),('out','attn.c_proj'),('mlp.1','mlp.c_fc'),('mlp.3','mlp.c_proj')]:
   w=state[source+a+'.weight']
   weights[dest+b+'.weight']=w.t().contiguous()
   weights[dest+b+'.bias']=torch.zeros(w.shape[0])
 model.load_state_dict(weights,strict=True)
 model.tie_weights()
 tok=PreTrainedTokenizerFast(tokenizer_file=str(tokenizer),model_max_length=128,pad_token='<pad>',bos_token='<bos>',eos_token='<eos>',unk_token='<unk>',clean_up_tokenization_spaces=False)
 assert len(tok)==4096 and [tok.pad_token_id,tok.bos_token_id,tok.eos_token_id,tok.unk_token_id]==[0,1,2,3]
 model.save_pretrained(output,safe_serialization=True)
 tok.save_pretrained(output)
 loaded=AutoModelForCausalLM.from_pretrained(output,local_files_only=True,trust_remote_code=False).eval()
 ft=AutoTokenizer.from_pretrained(output,local_files_only=True,trust_remote_code=False)
 samples=['ᠮᠣᠩᠭᠣᠯ ᠬᠡᠯᠡ','Буряад хэлэн','Хальмг келн']
 err=[]
 with torch.inference_mode():
  for s in samples:
   ids=ft.encode(s,add_special_tokens=False)
   assert ids==tok.encode(s,add_special_tokens=False) and ft.decode(ids)==s
   x=torch.tensor([[1]+ids])
   err.append((loaded(x).logits-before(x)).abs().max().item())
  x=torch.randint(4,4096,(2,128))
  err.append((loaded(x).logits-before(x)).abs().max().item())
  assert max(err)<.0003,err
  print('Logits verified',err,flush=True)
  generation=loaded.generate(x[:1,:8],max_new_tokens=5,do_sample=False)
  assert generation.shape[1]>8
 counts=sum(p.numel() for p in loaded.parameters())
 loaded.train()
 for p in loaded.parameters():p.requires_grad_(False)
 for p in loaded.transformer.h[-1].parameters():p.requires_grad_(True)
 opt=torch.optim.AdamW(filter(lambda p:p.requires_grad,loaded.parameters()),lr=1e-5)
 old=loaded.transformer.h[-1].mlp.c_fc.weight.detach().clone()
 loss=loaded(x[:1,:15],labels=x[:1,:15],use_cache=False).loss
 assert torch.isfinite(loss)
 loss.backward();opt.step()
 assert not torch.equal(old,loaded.transformer.h[-1].mlp.c_fc.weight)
 return dict(original_parameters=sum(p.numel() for p in before.parameters()),hf_parameters=counts,max_logits_error=max(err),file_sha256=hashlib.sha256((output/'model.safetensors').read_bytes()).hexdigest(),test_step=float(loss.detach()))
if __name__=='__main__':
 print(json.dumps(convert(*map(Path,sys.argv[1:4])),indent=2))
