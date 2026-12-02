"""Load the frozen v4 gate (3 seeds) and score prefixes. Gate classes are taken from e2e/run2.py so there is a single definition."""
import math, torch, torch.nn as nn, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
def _classes():
    src=open('e2e/run2.py').read(); ns={}
    exec(src[src.index('class Attn'):src.index('class Lin')],{'nn':nn,'math':math,'torch':torch},ns); return ns['Attn'],ns['TF']
class Gate:
    def __init__(self,gate_dir='results/gatefinal_v4',seeds=(0,1,2),device=None):
        Attn,TF=_classes(); self.dev=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        ck0=torch.load(f'{gate_dir}/gate_final_s{seeds[0]}.pt',map_location='cpu'); self.LAY=ck0['layers']; D3=ck0['D3']; self.ML=ck0['maxlen']
        self.tok=AutoTokenizer.from_pretrained(ck0['encoder']); self.tok.truncation_side='left'; self.tok.padding_side='left'
        if self.tok.pad_token is None: self.tok.pad_token=self.tok.eos_token
        self.enc=AutoModelForCausalLM.from_pretrained(ck0['encoder'],dtype=torch.bfloat16 if self.dev=='cuda' else torch.float32).to(self.dev).eval()
        self.heads=[]
        for s in seeds:
            ck=torch.load(f'{gate_dir}/gate_final_s{s}.pt',map_location='cpu'); net=(TF(D3,self.ML) if ck['head']=='tf' else Attn(D3)).to(self.dev); net.load_state_dict(ck['state_dict']); net.eval(); self.heads.append(net)
    @torch.no_grad()
    def probs(self,texts,bs=64):
        out=[]
        for k in range(0,len(texts),bs):
            e=self.tok(texts[k:k+bs],return_tensors='pt',padding=True,truncation=True,max_length=self.ML,add_special_tokens=False).to(self.dev)
            hs=self.enc(**e,output_hidden_states=True).hidden_states; X=torch.cat([hs[l] for l in self.LAY],-1).float(); M=e['attention_mask'].bool(); X=X*M.unsqueeze(-1)
            out.append(torch.stack([torch.sigmoid(h(X,M)) for h in self.heads],0).cpu().numpy())   # seeds x batch
        return np.concatenate(out,1)
