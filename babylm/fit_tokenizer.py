"""Fit an independent ByteLevel BPE on 1M only. Never overwrite release assets."""
import argparse
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers as pt, Regex, trainers, decoders
from rebuild import sha
import json

def fit(folder, dest):
    meta=json.loads((folder/'summary.json').read_bytes())
    data=folder/'1M.bin'
    if sha(data.read_bytes())!=meta['sizes']['1M']['sha256']:raise ValueError('Rebuild 1M first')
    if dest.exists():raise FileExistsError(dest)
    original=Tokenizer.from_file(str(folder/'tokenizer.json'))
    assert sha((folder/'tokenizer.json').read_bytes())==meta['tokenizer']
    ids=np.fromfile(data,dtype='<u2')
    rows=[original.decode(ids[a+1:b].tolist(),skip_special_tokens=False)
          for a,b in zip(np.flatnonzero(ids==1),np.flatnonzero(ids==2))]
    assert len(rows)==3008
    # Decoding recovers the selected Unicode documents. No vocabulary or merges are copied.
    new=Tokenizer(models.BPE(unk_token='<unk>'))
    new.pre_tokenizer=pt.Sequence([pt.Split(Regex(' ?[^ ]+| +'),'isolated'),pt.ByteLevel(add_prefix_space=False,use_regex=False)])
    new.decoder=decoders.ByteLevel()
    trainer=trainers.BpeTrainer(vocab_size=4096,min_frequency=3,initial_alphabet=pt.ByteLevel.alphabet(),special_tokens=['<pad>','<bos>','<eos>','<unk>'],show_progress=False)
    new.train_from_iterator(iter(rows),trainer=trainer,length=len(rows))
    assert new.get_vocab_size()==4096
    new.save(str(dest))
    print('Retrained vocabulary size',new.get_vocab_size(),'same hash',sha(dest.read_bytes())==meta['tokenizer'])
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,default=Path('data'))
    parser.add_argument('--dest',type=Path,default=Path('retrained.json'))
    fit(**vars(parser.parse_args()))
