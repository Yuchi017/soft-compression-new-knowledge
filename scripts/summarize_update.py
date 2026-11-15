"""Collect all results on the real 2026 knowledge-update set (data/processed/update_test.jsonl).

Writes
  results/update/summary.md        one table: acc. before/after refinement, old-answer rate, paired p
  results/update/summary.json      same numbers
  results/update/per_question.csv  every question with every system's prediction and correctness

Usage: python scripts/summarize_update.py
"""
import csv, json, os

D = 'data/processed/update_test.jsonl'
Q, L = 'ckpt/Qwen3.5-4B_Qwen3.5-4B', 'ckpt/Llama-3.2-3B-Instruct_Llama-3.2-3B-Instruct'
OUT = 'results/update'


def jl(p):
    return [json.loads(l) for l in open(p)]


def ours(path):  # qa_eval output -> {id: (pred, ok, leak)}
    return {r['id']: (r['pred'], float(r['match']), float(r['org_leak'])) for r in jl(path)}


def ext(path, key):  # pisco_webqa5 / xrag_eval output -> {id: (pred, ok, leak)}
    # BERGEN metric (as in every other PISCO / xRAG number of the paper)
    return {r['id']: (r[key], float(r[key + '_bergen_ok']), float(r[key + '_leak'])) for r in jl(path)}


def mcnemar(a, b):  # exact two-sided McNemar on paired 0/1 outcomes; returns (wins, losses, p)
    from math import comb
    w = sum(x > y for x, y in zip(a, b)); l = sum(x < y for x, y in zip(a, b)); n = w + l
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n) if n else 1.0
    return w, l, p


data = jl(D)
ids = [r['id'] for r in data]
systems = []  # (group, name, before{id:..}, after{id:..} or None)

for m, tag in [(Q, 'Qwen3.5-4B'), (L, 'Llama-3.2-3B')]:
    e = f'{m}/%s/qa_eval/%s.jsonl'
    systems.append((tag, 'raw passage', ours(e % ('uncompressed', 'update')), None))
    systems.append((tag, 'closed book', ours(e % ('closed_book', 'update')), None))
    for c, nm in [('qa_B_distill_from1400/final', 'ICAE-like'),
                  ('qa_D_distill_from1400/final', 'PISCO-like')]:
        systems.append((tag, nm, ours(e % (c, 'update')), ours(e % (c, 'update_refk10'))))
for c, nm in [('branch700_swap_D/final', 'PISCO-like, +Swap branch'),
              ('qa_D_wikimore/final', 'PISCO-like, +Wiki-only (same steps)')]:
    e = f'{Q}/{c}/qa_eval/%s.jsonl'
    systems.append(('Qwen3.5-4B', nm, ours(e % 'update'), ours(e % 'update_refk10')))

pg = 'results/pisco_gold/update_%s.jsonl'
base = pg % 'lr3e-2_k10'
for key, nm in [('upper', 'raw passage'), ('closed', 'closed book')]:
    systems.append(('PISCO (Mistral-7B)', nm, ext(base, key), None))
for f, nm in [('lr3e-2_k10', 'PISCO'), ('piscoonly_final_lr3e-2_k10', 'PISCO, continued (PISCO data)'),
              ('swapmix_final_lr3e-2_k10', 'PISCO, continued (Swap mix)')]:
    p = pg % f
    systems.append(('PISCO (Mistral-7B)', nm, ext(p, 'pisco'), ext(p, 'pisco_ref')))
xp = 'results/xrag_gold/update_lr3_k20.jsonl'
for key, nm in [('upper', 'raw passage'), ('closed', 'closed book')]:
    systems.append(('xRAG (Mistral-7B)', nm, ext(xp, key), None))
systems.append(('xRAG (Mistral-7B)', 'xRAG', ext(xp, 'xrag'), ext(xp, 'xrag_ref')))

for _, _, b, a in systems:  # outputs were produced on v1 (285 items, a superset of the current test set)
    assert set(b) >= set(ids) and (a is None or set(a) >= set(ids))

os.makedirs(OUT, exist_ok=True)
N = len(ids)
avg = lambda d, i: sum(d[k][i] for k in ids) / N
summ, lines = [], [f'# Real knowledge updates (2026), n = {N}\n',
                   'acc. = gold new answer appears in output; old = old (pre-update) answer appears; '
                   'p = exact McNemar, refined vs compressed (+wins/-losses). Metric: match for ours, BERGEN for PISCO / xRAG.\n',
                   '| reader | system | acc. | acc. refined | gain | p | old | old refined |',
                   '|---|---|---|---|---|---|---|---|']
for g, nm, b, a in systems:
    row = dict(reader=g, system=nm, acc=avg(b, 1), old=avg(b, 2))
    if a:
        row.update(acc_ref=avg(a, 1), old_ref=avg(a, 2),
                   wins_losses_p=mcnemar([a[k][1] for k in ids], [b[k][1] for k in ids]))
        row['p'] = row['wins_losses_p'][2]
    summ.append(row)
    f = lambda k: f'{row[k]:.3f}' if k in row else ''
    gain = f"{100 * (row['acc_ref'] - row['acc']):+.1f}" if a else ''
    pv = (f"{row['p']:.2g} (+{row['wins_losses_p'][0]}/-{row['wins_losses_p'][1]})") if a else ''
    lines.append(f"| {g} | {nm} | {f('acc')} | {f('acc_ref')} | {gain} | {pv} | {f('old')} | {f('old_ref')} |")

# conflict subset: questions where the same reader, closed-book, names the old answer
closed = {g: b for g, nm, b, a in systems if nm == 'closed book'}
lines += ['', '## Conflict subset (closed-book output names the old answer)', '',
          '| reader | system | n | acc. | acc. refined | old | old refined |', '|---|---|---|---|---|---|---|']
for g, nm, b, a in systems:
    if a is None:
        continue
    K = [k for k in ids if closed[g][k][2] > 0]
    m = lambda d, i: sum(d[k][i] for k in K) / len(K)
    row = next(r for r in summ if r['reader'] == g and r['system'] == nm)
    row['conflict'] = dict(n=len(K), acc=m(b, 1), acc_ref=m(a, 1), old=m(b, 2), old_ref=m(a, 2))
    lines.append(f"| {g} | {nm} | {len(K)} | {m(b,1):.3f} | {m(a,1):.3f} | {m(b,2):.3f} | {m(a,2):.3f} |")
# Swap branch vs Wiki-only at the same step
S = next(b for g, nm, b, a in systems if nm.startswith('PISCO-like, +Swap'))
W = next(b for g, nm, b, a in systems if nm.startswith('PISCO-like, +Wiki'))
sw = mcnemar([S[k][1] for k in ids], [W[k][1] for k in ids])
lines += ['', f'Swap branch vs Wiki-only, compressed: +{sw[0]}/-{sw[1]}, p={sw[2]:.3f}']
json.dump(summ, open(f'{OUT}/summary.json', 'w'), indent=1)
open(f'{OUT}/summary.md', 'w').write('\n'.join(lines) + '\n')

with open(f'{OUT}/per_question.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    cols = [f'{g} | {nm}' for g, nm, _, _ in systems]
    hdr = ['id', 'prop', 'subject', 'start', 'question', 'new_answer', 'old_answer']
    for (g, nm, b, a), c in zip(systems, cols):
        hdr += [c + ' | pred', c + ' | ok'] + ([c + ' | refined pred', c + ' | refined ok'] if a else [])
    w.writerow(hdr)
    for r in data:
        k = r['id']
        row = [k, r['prop'], r['subject'], r['start'], r['question'],
               ' / '.join(r['sub_answers']), ' / '.join(r['org_answers'])]
        for g, nm, b, a in systems:
            row += [b[k][0], int(b[k][1])] + ([a[k][0], int(a[k][1])] if a else [])
        w.writerow(row)
print(open(f'{OUT}/summary.md').read())
