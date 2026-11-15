# Store unrefined compressor vectors in refine_dump's shard format, so qa_eval can read them with --mem_dir.
# usage: python scripts/dump_vectors.py <ckpt> <data.jsonl> <out_dir>
import os, sys, json, torch
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0]=[ROOT, ROOT+"/scripts"]
from train import load_rows
from src.compress.data import Collator
from src.compress.model import CompressRAG
ck, data, out = sys.argv[1:4]
rows=load_rows(data, None, 0); m=CompressRAG.load(ck).cuda().eval(); col=Collator(m,"recon"); mems=[]
with torch.no_grad():
    for i in range(0,len(rows),16):
        b={k:x.cuda() for k,x in col(rows[i:i+16]).items()}
        mems.append(m.compress(b["comp_ids"],b["comp_mask"]).to(torch.bfloat16).cpu())
os.makedirs(out, exist_ok=True)
torch.save({"ids":[r["id"] for r in rows],"mem":torch.cat(mems),"loss":[]}, os.path.join(out,"shard_00000.pt"))
json.dump({"ckpt":ck,"data":data,"steps":0,"n_rows":len(rows)}, open(os.path.join(out,"meta.json"),"w"))
print("stored", len(rows), "->", out)
