"""Geometry of the compressed vectors (E1-E3 of the anisotropy study, 2026-11-11).

Why are compressed vectors of different passages so similar (cos ~.85), is that inherited from the token embeddings
(anisotropy), and how do reconstruction-trained, QA-trained and refined vectors differ?

Vector sets per passage (all [n, 8, H]):
  pre      : compressor last-layer hidden states at the <MEM> positions, before the connector (recon step-1400)
  recon    : recon step-1400 compressor output (= the vectors of Recon-Comp, setup C)
  icae     : ICAE-like (setup B) compressor output
  pisco    : PISCO-like (setup D) compressor output
  recon_ref: recon vectors refined K=10 (stored dump)       pisco_ref: PISCO-like vectors refined K=10 (stored dump)
  cram     : vectors optimized from random until exact copy (qca_test200 only, stored dump)
References: input token embeddings (random vocab rows; tokens of the passages), last-layer hidden states of the
passage tokens (base model, adapters off), output embedding rows (if untied).

usage: CUDA_VISIBLE_DEVICES=1 python scripts/vec_geometry.py --out results/vec_geometry
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from refine_dump import load_mem
from train import load_rows
from src.compress.data import Collator
from src.compress.model import CompressRAG

M = "ckpt/Qwen3.5-4B_Qwen3.5-4B"
CK = {"recon": f"{M}/recon/step-1400", "icae": f"{M}/qa_B_distill_from1400/final",
      "pisco": f"{M}/qa_D_distill_from1400/final"}
SETS = {  # name -> (data, n, stored refined dir name)
    "wiki": ("data/processed/pisco_qca_val.jsonl", 500, "val"),
    "swap_sub": ("data/processed/qca_swap_v2_test1000.jsonl", 250, "swap2_sub"),
    "webqa": ("data/processed/webqa5v2_test1000.jsonl", 250, "webqa2n1000"),
    "test200": ("data/processed/pisco_qca_test200.jsonl", 200, None),
}
unit = lambda x: F.normalize(x.float(), dim=-1)


def dedup(rows):
    seen = set()
    return [r for r in rows if not (r["context"] in seen or seen.add(r["context"]))]


# ----------------------------------------------------------------------------------------------- metrics
def mean_offdiag_cos(X):
    """X [n, d] -> mean cosine over distinct pairs."""
    U = unit(X)
    G = U @ U.T
    n = len(X)
    return ((G.sum() - G.diagonal().sum()) / (n * (n - 1))).item()


def spectrum(X):
    """X [n, d], already centred -> (top1 share, top10 share, effective rank)."""
    s = torch.linalg.svdvals(X.float()) ** 2
    p = s / s.sum()
    erank = torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item()
    return p[0].item(), p[:10].sum().item(), erank


def rogue(X, k=(1, 10)):
    """Share of the mean pairwise cosine contributed by the top-k dimensions (Timkey & van Schijndel 2021)."""
    U = unit(X)
    m = U.mean(0)                                  # mean over pairs of u_i v_i  ~= (mean u_i)^2 for large n
    contrib = m ** 2
    tot = contrib.sum()
    top = contrib.sort(descending=True).values
    return {f"top{j}_dim_share": (top[:j].sum() / tot).item() for j in k} | {
        "top_dims": contrib.topk(5).indices.tolist()}


def geometry(V):
    """V [n, S, d]: the full E1 table for one vector set."""
    n, S, d = V.shape
    V = V.float()
    flat = V.reshape(n * S, d)
    g_mu, s_mu = flat.mean(0), V.mean(0)                                  # global mean, per-slot means [S, d]
    out = {"norm": V.norm(dim=-1).mean().item()}
    out["cos_same_slot"] = sum(mean_offdiag_cos(V[:, s]) for s in range(S)) / S
    out["cos_all"] = mean_offdiag_cos(flat[torch.randperm(n * S)[:4000]])
    out["cos_same_passage"] = (lambda U: ((U @ U.transpose(1, 2)).sum((1, 2)) - S).mean().item() / (S * (S - 1)))(unit(V))
    out["cos_same_slot_minus_global_mean"] = sum(mean_offdiag_cos(V[:, s] - g_mu) for s in range(S)) / S
    out["cos_same_slot_minus_slot_mean"] = sum(mean_offdiag_cos(V[:, s] - s_mu[s]) for s in range(S)) / S
    e2 = (flat ** 2).sum(-1).mean()
    out["energy_global_mean"] = (g_mu.pow(2).sum() / e2).item()                       # |mu|^2 / E|x|^2
    out["energy_slot_means"] = (s_mu.pow(2).sum(-1).mean() / e2).item()
    R = (V - s_mu).reshape(n * S, d)                                                 # passage-specific part
    out["energy_passage_specific"] = (R.pow(2).sum(-1).mean() / e2).item()
    out["pc1_share"], out["pc10_share"], out["erank"] = spectrum(R)
    out |= rogue(flat)
    # slot identity: nearest slot centroid (leave-one-out ignored; n >> 1)
    pred = torch.cdist(flat, s_mu).argmin(-1)
    out["slot_id_acc"] = (pred == torch.arange(S).repeat(n)).float().mean().item()
    return out


def ref_geometry(X):
    """X [n, d] reference cloud (embeddings, hidden states)."""
    X = X.float()
    mu = X.mean(0)
    out = {"norm": X.norm(dim=-1).mean().item(), "cos_all": mean_offdiag_cos(X[:4000]),
           "cos_minus_mean": mean_offdiag_cos((X - mu)[:4000]),
           "energy_global_mean": (mu.pow(2).sum() / X.pow(2).sum(-1).mean()).item()}
    out["pc1_share"], out["pc10_share"], out["erank"] = spectrum((X - mu)[:4000])
    return out | rogue(X[:4000])


def drift(A, B, train=0.7):
    """delta = B - A per passage and slot: how big, how shared, how predictable from A, Procrustes fit A -> B."""
    A, B = A.float(), B.float()
    n, S, d = A.shape
    D = B - A
    out = {"rel_norm": (D.norm(dim=-1) / A.norm(dim=-1)).mean().item(),
           "cos_A_B": F.cosine_similarity(A, B, dim=-1).mean().item(),
           "shared_offset_share": (D.mean(0).pow(2).sum(-1) / D.pow(2).sum(-1).mean(0)).mean().item(),
           "cos_between_passage_deltas": sum(mean_offdiag_cos(D[:, s]) for s in range(S)) / S,
           "cos_between_passage_deltas_centred": sum(mean_offdiag_cos(D[:, s] - D[:, s].mean(0)) for s in range(S)) / S}
    # passage spread after removing slot means: does B collapse passages together relative to A?
    sp = lambda V: (V - V.mean(0)).pow(2).sum(-1).mean().item()
    out["spread_ratio_B_over_A"] = sp(B) / sp(A)
    out["spread_ratio_rel_to_norm2"] = (sp(B) / B.pow(2).sum(-1).mean().item()) / (sp(A) / A.pow(2).sum(-1).mean().item())
    # linear CKA per slot (centred), and orthogonal Procrustes + translation fit on train, residual on held-out
    k = int(n * train)
    cka, proc = [], []
    for s in range(S):
        X, Y = A[:, s] - A[:, s].mean(0), B[:, s] - B[:, s].mean(0)
        hs = lambda P, Q: (P.T @ Q).pow(2).sum()
        cka.append((hs(X, Y) / (hs(X, X).sqrt() * hs(Y, Y).sqrt())).item())
        mx, my = A[:k, s].mean(0), B[:k, s].mean(0)
        Xt, Yt = A[:k, s] - mx, B[:k, s] - my
        sx = Xt.norm() / Yt.norm()
        U, _, Vh = torch.linalg.svd(Xt.T @ Yt, full_matrices=False)
        R = U @ Vh
        pred = ((A[k:, s] - mx) @ R) / sx + my
        proc.append(((B[k:, s] - pred).pow(2).sum() / (B[k:, s] - B[k:, s].mean(0)).pow(2).sum()).item())
    out["linear_cka"] = sum(cka) / S
    out["procrustes_heldout_resid"] = sum(proc) / S        # 0 = a rotation+scale+shift explains B from A; 1 = no better than B's mean
    return out


def shift_in_pcs(V, Vr, ks=(1, 10, 50, 200)):
    """Refinement shift Vr - V projected on the PCA basis of V's passage-specific part (per slot)."""
    V, Vr = V.float(), Vr.float()
    n, S, d = V.shape
    res = {k: [] for k in ks}
    var_share = {k: [] for k in ks}
    for s in range(S):
        C = V[:, s] - V[:, s].mean(0)
        _, sv, Vh = torch.linalg.svd(C, full_matrices=False)                 # rows of Vh: PCs
        D = Vr[:, s] - V[:, s]
        P = (D @ Vh.T).pow(2)                                                # energy per PC
        tot = D.pow(2).sum(-1, keepdim=True)
        ev = sv ** 2 / (sv ** 2).sum()
        for k in ks:
            res[k].append((P[:, :k].sum(-1, keepdim=True) / tot).mean().item())
            var_share[k].append(ev[:k].sum().item())
    out = {}
    for k in ks:
        out[f"shift_energy_top{k}pc"] = sum(res[k]) / S
        out[f"data_variance_top{k}pc"] = sum(var_share[k]) / S
    out["shift_energy_outside_span"] = 1 - sum(  # PCs of n points span at most n-1 dims
        [x for x in res[max(ks)]]) / S if max(ks) >= n - 1 else None
    return out


# ----------------------------------------------------------------------------------------------- vectors
@torch.no_grad()
def compress_all(model, rows, keep_pre=False, bs=8):
    col = Collator(model, "recon")
    pre, post = [], []
    hook = None
    if keep_pre:
        hook = model.connector.register_forward_hook(lambda m, i, o: pre.append(i[0].float().cpu()))
    for i in range(0, len(rows), bs):
        b = {k: x.cuda() for k, x in col(rows[i:i + bs]).items()}
        post.append(model.compress(b["comp_ids"], b["comp_mask"]).to(torch.bfloat16).float().cpu())
    if hook:
        hook.remove()
    return torch.cat(post), (torch.cat(pre) if keep_pre else None)


@torch.no_grad()
def references(model, rows, n_vocab=8000, bs=8):
    """Token embeddings and last-layer hidden states of the passage tokens (base model, adapters off)."""
    emb = model.model.get_input_embeddings()
    W = emb.weight if hasattr(emb, "weight") else emb.base_layer.weight
    W = W.detach().float().cpu()
    g = torch.Generator().manual_seed(0)
    ref = {"tok_emb_vocab": W[torch.randperm(W.shape[0] - 1, generator=g)[:n_vocab]]}
    out_emb = model.model.get_output_embeddings().weight.detach().float().cpu()
    ref["tied_embeddings"] = bool(torch.equal(out_emb[:1000], W[:1000]))
    if not ref["tied_embeddings"]:
        ref["tok_out_emb_vocab"] = out_emb[torch.randperm(out_emb.shape[0] - 1, generator=g)[:n_vocab]]
    ids_all, hid = [], []
    tok = model.tok
    with model.model.disable_adapter():
        for i in range(0, len(rows), bs):
            enc = tok([r["context"] for r in rows[i:i + bs]], return_tensors="pt", padding=True, truncation=True,
                      max_length=128).to("cuda")
            h = model.model(**enc, output_hidden_states=True).hidden_states[-1]
            m = enc["attention_mask"].bool()
            hid.append(h[m].float().cpu())
            ids_all.append(enc["input_ids"][m].cpu())
    ids = torch.cat(ids_all)
    ref["tok_emb_passage"] = W[ids]
    ref["hidden_last_passage"] = torch.cat(hid)
    return ref, W


def nearest_token(V, W, k=1):
    """cos of each vector to its nearest token embedding, and the norm ratio |v| / mean |w|."""
    Wn = unit(W.cuda())
    best = []
    for chunk in V.reshape(-1, V.shape[-1]).split(512):
        best.append((unit(chunk.cuda()) @ Wn.T).max(-1).values.cpu())
    b = torch.cat(best)
    return {"nearest_token_cos_mean": b.mean().item(), "nearest_token_cos_max": b.max().item(),
            "norm_ratio_to_tok_emb": (V.float().norm(dim=-1).mean() / W.norm(dim=-1).mean()).item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/vec_geometry")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = {k: dedup(load_rows(d, n, 0)) for k, (d, n, _) in SETS.items()}
    print({k: len(v) for k, v in rows.items()}, flush=True)
    vec, report = {}, {"sets": {k: len(v) for k, v in rows.items()}}

    for name, ck in CK.items():
        model = CompressRAG.load(ck).cuda().eval()
        for ds, rs in rows.items():
            if name != "recon" and ds == "test200":
                continue
            post, pre = compress_all(model, rs, keep_pre=(name == "recon"))
            vec[(name, ds)] = post
            if pre is not None:
                vec[("pre", ds)] = pre
        if name == "recon":
            ref, W = references(model, rows["wiki"])
        print("compressed with", name, flush=True)
        del model
        torch.cuda.empty_cache()

    for ds, (_, _, sub) in SETS.items():
        if sub is None:
            continue
        for name, key in (("recon", "recon_ref"), ("pisco", "pisco_ref")):
            store = load_mem(f"{CK[name]}/refined_k10/{sub}")
            missing = [r["id"] for r in rows[ds] if r["id"] not in store]
            if missing:
                print(f"{key}/{ds}: {len(missing)} ids missing in the dump, skipped", flush=True)
                continue
            vec[(key, ds)] = torch.stack([store[r["id"]] for r in rows[ds]]).float()
    cram = load_mem(f"{CK['recon']}/cramming/qca_test200_embed")
    vec[("cram", "test200")] = torch.stack([cram[r["id"]] for r in rows["test200"]]).float()

    # E1: geometry of every set, and the references
    report["E1"] = {f"{k[0]}/{k[1]}": geometry(v) | nearest_token(v, W) for k, v in vec.items()}
    report["E1_ref"] = {k: ref_geometry(v) for k, v in ref.items() if torch.is_tensor(v)}
    report["tied_embeddings"] = ref["tied_embeddings"]
    # E2: recon -> QA drifts; pre-connector -> connector
    report["E2"] = {}
    for ds in ("wiki", "swap_sub", "webqa"):
        for a, b in (("recon", "pisco"), ("recon", "icae"), ("pisco", "pisco_ref"), ("recon", "recon_ref")):
            if (a, ds) in vec and (b, ds) in vec:
                report["E2"][f"{a}->{b}/{ds}"] = drift(vec[(a, ds)], vec[(b, ds)])
    report["E2"]["recon->cram/test200"] = drift(vec[("recon", "test200")], vec[("cram", "test200")])
    # E3 (linear algebra part): where refinement moves the vectors, and the QA drift for comparison
    report["E3"] = {}
    for ds in ("wiki", "swap_sub", "webqa"):
        for a, b in (("pisco", "pisco_ref"), ("recon", "recon_ref"), ("recon", "pisco")):
            if (a, ds) in vec and (b, ds) in vec:
                report["E3"][f"{a}->{b}/{ds}"] = shift_in_pcs(vec[(a, ds)], vec[(b, ds)])
        if ("pisco_ref", ds) in vec:  # refinement shift vs QA drift direction
            dq = vec[("pisco", ds)] - vec[("recon", ds)]
            dr = vec[("pisco_ref", ds)] - vec[("pisco", ds)]
            report["E3"][f"cos(refine_shift, qa_drift)/{ds}"] = F.cosine_similarity(dq, dr, dim=-1).mean().item()
    json.dump(report, open(os.path.join(args.out, "report.json"), "w"), indent=1)
    torch.save({f"{a}/{b}": v.to(torch.bfloat16) for (a, b), v in vec.items()}, os.path.join(args.out, "vectors.pt"))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
