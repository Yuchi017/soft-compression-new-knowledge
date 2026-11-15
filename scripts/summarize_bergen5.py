"""Our one-passage models in PISCO's top-5 setting on BERGEN NQ / HotpotQA (1,000 KILT dev questions each,
data from scripts/build_bergen5.py, run by scripts/pipeline_top5_ours.sh.bergen5).
Writes results/bergen5_ours.md and .json: acc. of raw / closed-book / compressed / refined, exact McNemar."""
import json
from math import comb

MODELS = [('Qwen3.5-4B', 'ckpt/Qwen3.5-4B_Qwen3.5-4B'),
          ('Llama-3.2-3B', 'ckpt/Llama-3.2-3B-Instruct_Llama-3.2-3B-Instruct')]
REG = [('ICAE-like', 'qa_B_distill_from1400/final'), ('PISCO-like', 'qa_D_distill_from1400/final')]


def load(p):
    return {(r := json.loads(l))['id']: float(r['match']) for l in open(p)}


def mcnemar(a, b):
    w = sum(a[k] > b[k] for k in a); l = sum(a[k] < b[k] for k in a); n = w + l
    return w, l, (min(1.0, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n) if n else 1.0)


out, lines = [], ['| reader | set | raw | closed | system | compressed | refined | McNemar |', '|---|---|---|---|---|---|---|---|']
for tag, m in MODELS:
    for ds in ['nq', 'hotpotqa']:
        raw = load(f'{m}/uncompressed/qa_eval/{ds}_top5.jsonl')
        cb = load(f'{m}/closed_book/qa_eval/{ds}_top5.jsonl')
        for nm, c in REG:
            b = load(f'{m}/{c}/qa_eval/{ds}_top5.jsonl'); a = load(f'{m}/{c}/qa_eval/{ds}_top5_refk10.jsonl')
            assert set(a) == set(b) == set(raw) == set(cb) and len(a) == 1000
            avg = lambda d: sum(d.values()) / len(d)
            w, l, p = mcnemar(a, b)
            out.append(dict(reader=tag, set=ds, system=nm, raw=avg(raw), closed=avg(cb), acc=avg(b), acc_ref=avg(a), wins=w, losses=l, p=p))
            lines.append(f'| {tag} | {ds} | {avg(raw):.3f} | {avg(cb):.3f} | {nm} | {avg(b):.3f} | {avg(a):.3f} | +{w}/-{l}, p={p:.2g} |')
json.dump(out, open('results/bergen5_ours.json', 'w'), indent=1)
open('results/bergen5_ours.md', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
