"""E2 of the anisotropy study (2026-11-11): is entity information still linearly present in the vectors?

Linear (kernel ridge) probes from the 8 flattened vectors of a passage to bag-of-entities and bag-of-other-words
labels. Trained on Wiki training passages, tested on held-out val passages. For each vector set:
  pre (recon, before the connector), recon, icae (setup B), pisco (setup D);
  recon_ref / pisco_ref: the same model's probe applied to its refined val vectors (stored refined_k10 dumps).
Labels: spaCy entities (lowercased strings) and non-entity content words, each kept if it occurs in >= --min_pos
training passages. Metric: mean ROC AUC over labels with >= 5 positives in the test set.
Saves the training-passage vectors (bf16) for the subspace experiment (scripts/refine_subspace.py).

usage: CUDA_VISIBLE_DEVICES=1 python scripts/vec_probe.py --n_train 4000 --out results/vec_probe
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

import spacy
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from refine_dump import load_mem
from train import load_rows
from vec_geometry import CK, compress_all, dedup
from src.compress.model import CompressRAG

STOP = set("""a an the of in on at to for from by with and or but is are was were be been being as that this these those it its
he she they his her their them we you i which who whom whose what when where why how not no than then also into over after before
during between about against under while has have had do does did can could will would may might shall should one two""".split())


def labels_for(nlp, texts):
    ents, words = [], []
    for doc in nlp.pipe(texts, batch_size=64):
        spans = {(e.start_char, e.end_char) for e in doc.ents}
        ents.append({e.text.lower().strip() for e in doc.ents if e.text.strip()})
        inside = lambda t: any(a <= t.idx < b for a, b in spans)
        words.append({t.text.lower() for t in doc if t.is_alpha and len(t) > 2 and t.text.lower() not in STOP
                      and not inside(t)})
    return ents, words


def label_matrix(sets, vocab):
    idx = {w: i for i, w in enumerate(vocab)}
    Y = torch.zeros(len(sets), len(vocab))
    for r, s in enumerate(sets):
        for w in s:
            if w in idx:
                Y[r, idx[w]] = 1
    return Y


def auc(scores, y):
    """ROC AUC per column; columns need both classes."""
    out = []
    for j in range(y.shape[1]):
        pos, neg = scores[y[:, j] == 1, j], scores[y[:, j] == 0, j]
        if len(pos) < 5 or len(neg) < 5:
            continue
        out.append((pos[:, None] > neg[None, :]).float().mean().item() + 0.5 * (pos[:, None] == neg[None, :]).float().mean().item())
    return sum(out) / len(out), len(out)


def kernel_ridge(Xtr, Ytr, Xte_list, lams=(1e-3, 1e-2, 1e-1, 1.0)):
    """Linear kernel ridge with a held-out split of the training rows to choose lambda; returns test scores."""
    mu = Xtr.mean(0)
    Xtr = Xtr - mu
    n = len(Xtr)
    k = int(n * 0.85)
    best, best_lam = -1, None
    for lam in lams:
        K = Xtr[:k] @ Xtr[:k].T
        a = torch.linalg.solve(K + lam * K.diagonal().mean() * torch.eye(k, device=K.device), Ytr[:k] - Ytr[:k].mean(0))
        s = (Xtr[k:] @ Xtr[:k].T @ a + Ytr[:k].mean(0)).cpu()
        v, _ = auc(s, Ytr[k:].cpu())
        if v > best:
            best, best_lam = v, lam
    K = Xtr @ Xtr.T
    a = torch.linalg.solve(K + best_lam * K.diagonal().mean() * torch.eye(n, device=K.device), Ytr - Ytr.mean(0))
    return [((X - mu) @ Xtr.T @ a + Ytr.mean(0)).cpu() for X in Xte_list], best_lam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=4000)
    ap.add_argument("--min_pos", type=int, default=15)
    ap.add_argument("--out", default="results/vec_probe")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tr = dedup(load_rows("data/processed/pisco_qca_train.jsonl", args.n_train, 0))
    te = dedup(load_rows("data/processed/pisco_qca_val.jsonl", 500, 0))
    print(f"train {len(tr)} test {len(te)}", flush=True)

    nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    e_tr, w_tr = labels_for(nlp, [r["context"] for r in tr])
    e_te, w_te = labels_for(nlp, [r["context"] for r in te])
    cnt_e, cnt_w = Counter(x for s in e_tr for x in s), Counter(x for s in w_tr for x in s)
    voc_e = [w for w, c in cnt_e.items() if c >= args.min_pos]
    voc_w = [w for w, c in cnt_w.items() if c >= args.min_pos]
    Y = {"entities": (label_matrix(e_tr, voc_e), label_matrix(e_te, voc_e)),
         "other_words": (label_matrix(w_tr, voc_w), label_matrix(w_te, voc_w))}
    print(f"labels: {len(voc_e)} entities, {len(voc_w)} other words", flush=True)

    vec_tr, vec_te = {}, {}
    for name, ck in CK.items():
        model = CompressRAG.load(ck).cuda().eval()
        a, pa = compress_all(model, tr, keep_pre=(name == "recon"))
        b, pb = compress_all(model, te, keep_pre=(name == "recon"))
        vec_tr[name], vec_te[name] = a, b
        if pa is not None:
            vec_tr["pre"], vec_te["pre"] = pa, pb
        del model
        torch.cuda.empty_cache()
        print("compressed with", name, flush=True)
    torch.save({k: v.to(torch.bfloat16) for k, v in vec_tr.items()} | {"ids": [r["id"] for r in tr]},
               os.path.join(args.out, "train_vectors.pt"))
    for name, key in (("recon", "recon_ref"), ("pisco", "pisco_ref")):
        store = load_mem(f"{CK[name]}/refined_k10/val")
        vec_te[key] = torch.stack([store[r["id"]] for r in te]).float()

    report = {"n_train": len(tr), "n_test": len(te), "n_entity_labels": len(voc_e), "n_word_labels": len(voc_w)}
    for name in ("pre", "recon", "icae", "pisco"):
        Xtr = vec_tr[name].reshape(len(tr), -1).float().cuda()
        tests = [vec_te[name]] + ([vec_te[name + "_ref"]] if name + "_ref" in vec_te else [])
        tests = [t.reshape(len(te), -1).float().cuda() for t in tests]
        for lab, (ytr, yte) in Y.items():
            scores, lam = kernel_ridge(Xtr, ytr.cuda(), tests)
            v, nl = auc(scores[0], yte)
            report[f"{name}/{lab}"] = {"auc": v, "n_labels": nl, "lambda": lam}
            if len(scores) > 1:
                report[f"{name}_ref/{lab}"] = {"auc": auc(scores[1], yte)[0], "n_labels": nl, "lambda": lam,
                                                "note": "probe trained on unrefined train vectors"}
            print(name, lab, report[f"{name}/{lab}"], flush=True)
        del Xtr
        torch.cuda.empty_cache()
    json.dump(report, open(os.path.join(args.out, "report.json"), "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
