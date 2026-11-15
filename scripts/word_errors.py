"""Word-level reconstruction errors: every word of the original is kept or lost, by category.

Words: digit strings as one word ("162/2", "33.449324", "S-2" -> "S", "2"), else \\w+ runs. Categories:
  code     : contains a digit (numbers, dates, IDs, model numbers, coordinates)
  name     : inside a spaCy named entity (non-numeric)
  content  : other words
  function : stopwords (the, of, ...)
Original and rewrite are aligned with difflib on lowercased words; a word is kept if it falls in an "equal" block,
otherwise lost, and the rewrite words aligned to it are recorded as its replacement ("" = dropped).

usage: python scripts/word_errors.py --test qca_test --label "step-1400" <ckpt> --label "entity x3" <ckpt2> ...
out  : results/word_errors_<test>.tsv (summary) and results/word_errors_<test>.html (browse the errors)
"""
import argparse
import difflib
import html
import json
import os
import re
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.compress.recon_metrics import CODE, _nlp

WORD = re.compile(CODE.pattern + r"|\w+")
STOP = set("""a an the of and or but in on at to for by with from as is was were be been being are am that this these
those it its his her their them they he she we you i which who whom whose what when where how than then there here
not no so if into onto over under about after before also has have had do does did can could would should will may
might must s""".split())
CATS = ["code", "name", "content", "function"]


def words(text):
    return [(m.group(0), m.start(), m.end()) for m in WORD.finditer(text)]


def categorize(text, doc):
    ents = [(e.start_char, e.end_char) for e in doc.ents]
    out = []
    for w, s, e in words(text):
        if any(c.isdigit() for c in w):
            c = "code"
        elif any(a <= s < b for a, b in ents):
            c = "name"
        elif w.lower() in STOP:
            c = "function"
        else:
            c = "content"
        out.append((w, c))
    return out


def align(orig_words, rewrite):
    """Per original word: (kept, replacement text)."""
    a = [w.lower() for w, _ in orig_words]
    b_full = [w for w, _, _ in words(rewrite)]
    b = [w.lower() for w in b_full]
    res = [(False, "")] * len(a)
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        for i in range(i1, i2):
            res[i] = (True, "") if tag == "equal" else (False, " ".join(b_full[j1:j2]))
    return res


PAGE = """<title>Word Errors __TEST__</title>
<meta name="claude:viewport-fit-sides" content="cover">
<style>
:root { --bg:#fafaf8; --paper:#ffffff; --ink:#1c1b18; --ink2:#5b5952; --rule:#e5e3dc;
  --code:#d9480f; --code-bg:#fde3d6; --name:#1c62b9; --name-bg:#dbe8fb; --content:#7a5a00; --content-bg:#f6ebc7;
  --function:#6b6a64; --function-bg:#ecebe6; --on:#1c1b18; --on-ink:#ffffff; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#161614; --paper:#1e1e1c; --ink:#ecebe6;
  --ink2:#b5b3aa; --rule:#36352f; --code:#ff8a5c; --code-bg:#4a2416; --name:#7fb0f0; --name-bg:#1c3354;
  --content:#e0c36a; --content-bg:#3f3517; --function:#b5b3aa; --function-bg:#33322d; --on:#ecebe6; --on-ink:#161614; color-scheme:dark; } }
:root[data-theme="dark"] { --bg:#161614; --paper:#1e1e1c; --ink:#ecebe6; --ink2:#b5b3aa; --rule:#36352f;
  --code:#ff8a5c; --code-bg:#4a2416; --name:#7fb0f0; --name-bg:#1c3354; --content:#e0c36a; --content-bg:#3f3517;
  --function:#b5b3aa; --function-bg:#33322d; --on:#ecebe6; --on-ink:#161614; color-scheme:dark; }
* { box-sizing:border-box; }
body { background:var(--bg); color:var(--ink); font:15px/1.7 system-ui,-apple-system,"Noto Sans TC",sans-serif; }
.wrap { max-width:960px; margin:0 auto; padding-block:24px 60px; padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); }
h1 { font-size:22px; margin:0 0 4px; }
.sub { color:var(--ink2); font-size:13px; margin:0 0 16px; }
.tbl { overflow-x:auto; }
table { border-collapse:collapse; font-variant-numeric:tabular-nums; font-size:13.5px; margin-bottom:16px; }
th, td { padding:5px 12px; border-bottom:1px solid var(--rule); text-align:right; white-space:nowrap; }
th:first-child, td:first-child { text-align:left; }
.bar { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin:10px 0; font-size:13px; }
.bar label { color:var(--ink2); }
button { font:inherit; font-size:13px; border:1px solid var(--rule); background:var(--paper); color:var(--ink); border-radius:999px; padding:3px 12px; cursor:pointer; }
button[aria-pressed="true"] { background:var(--on); color:var(--on-ink); border-color:var(--on); }
button:focus-visible { outline:2px solid var(--name); outline-offset:2px; }
.card { background:var(--paper); border:1px solid var(--rule); border-radius:6px; padding:12px 14px; margin:10px 0; }
.card .hd { font-size:12px; color:var(--ink2); margin-bottom:4px; display:flex; flex-wrap:wrap; gap:4px 12px; }
.orig { margin:0; }
.rew { margin:6px 0 0; color:var(--ink2); font-size:14px; border-top:1px dashed var(--rule); padding-top:6px; }
.lost { border-radius:3px; padding:0 2px; text-decoration:line-through; text-decoration-thickness:1px; cursor:help; }
.lost.code { background:var(--code-bg); color:var(--code); }
.lost.name { background:var(--name-bg); color:var(--name); }
.lost.content { background:var(--content-bg); color:var(--content); }
.lost.function { background:var(--function-bg); color:var(--function); }
.rep { font-size:12px; color:var(--ink2); }
.key span { display:inline-block; padding:0 6px; border-radius:3px; margin-right:4px; }
</style>
<div class="wrap">
<h1>逐詞重建錯誤 · __TEST__</h1>
<p class="sub">原文中被丟失的詞依類別上色並劃線，滑鼠停留可看到重寫裡對應的內容（空白 = 被省略）。代碼 = 含數字的詞；名稱 = spaCy 實體；功能詞 = the、of 等。</p>
<div class="tbl"><table id="summary"></table></div>
<div class="bar"><label>模型</label><span id="models"></span></div>
<div class="bar"><label>只看含有此類錯誤的段落</label><span id="cats"></span></div>
<div class="bar"><label>排序</label><span id="sorts"></span><span class="key"><span class="lost code">代碼</span><span class="lost name">名稱</span><span class="lost content">其他實詞</span><span class="lost function">功能詞</span></span></div>
<p class="sub" id="count"></p>
<div id="list"></div>
</div>
<script>
const D = __DATA__;
const CATS = ["code","name","content","function"], CN = {code:"代碼",name:"名稱",content:"其他實詞",function:"功能詞"};
let m = 0, cat = "code", sort = "count";
function esc(s){return s.replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));}
function btns(id, items, get, set){ const el=document.getElementById(id); el.innerHTML="";
  items.forEach(([v,label])=>{ const b=document.createElement("button"); b.textContent=label; b.setAttribute("aria-pressed", get()===v);
    b.onclick=()=>{set(v); render();}; el.appendChild(b); el.append(" "); }); }
function summary(){ const t=document.getElementById("summary");
  let h="<tr><th>模型</th>"+CATS.map(c=>`<th>${CN[c]} 丟失率</th>`).join("")+"<th>全部</th></tr>";
  D.models.forEach((name,i)=>{ const s=D.summary[i];
    h+=`<tr><td>${esc(name)}</td>`+CATS.map(c=>`<td>${(100*s[c][1]/Math.max(1,s[c][0])).toFixed(1)}% <span class="rep">(${s[c][1]}/${s[c][0]})</span></td>`).join("")+
       `<td>${(100*s.all[1]/s.all[0]).toFixed(1)}%</td></tr>`; });
  t.innerHTML=h; }
function render(){
  btns("models", D.models.map((n,i)=>[i,n]), ()=>m, v=>m=v);
  btns("cats", [["all","全部"]].concat(CATS.map(c=>[c,CN[c]])), ()=>cat, v=>cat=v);
  btns("sorts", [["count","該類錯誤多的在前"],["order","原始順序"]], ()=>sort, v=>sort=v);
  let rows = D.passages.map((p,i)=>({p,i,n:p.words.filter(w=>!w.k[m] && (cat==="all"||w.c===cat)).length}));
  if (cat!=="all") rows = rows.filter(r=>r.n>0);
  if (sort==="count") rows.sort((a,b)=>b.n-a.n);
  document.getElementById("count").textContent = `${rows.length} 段（顯示前 150 段）`;
  document.getElementById("list").innerHTML = rows.slice(0,150).map(({p,i,n})=>{
    let pos=0, out="";
    p.words.forEach(w=>{ out+=esc(p.ctx.slice(pos,w.s)); const t=esc(p.ctx.slice(w.s,w.e));
      out+= w.k[m] ? t : `<span class="lost ${w.c}" title="${CN[w.c]}：→ ${esc(w.r[m]||"（省略）")}">${t}</span>`; pos=w.e; });
    out+=esc(p.ctx.slice(pos));
    return `<div class="card"><div class="hd"><span>#${i}</span><span>${n} 個${cat==="all"?"":CN[cat]}錯誤</span></div><p class="orig">${out}</p><p class="rew">重寫：${esc(p.rew[m])}</p></div>`; }).join("");
}
summary(); render();
</script>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="qca_test")
    ap.add_argument("--label", action="append", required=True)
    ap.add_argument("ckpts", nargs="+")
    args = ap.parse_intermixed_args()
    assert len(args.label) == len(args.ckpts)

    runs = [[json.loads(l) for l in open(os.path.join(ck, "recon_eval", f"{args.test}.jsonl"))] for ck in args.ckpts]
    ctx = [r["context"] for r in runs[0]]
    assert all([r["context"] for r in run] == ctx for run in runs)
    passages, summ = [], [{c: [0, 0] for c in CATS + ["all"]} for _ in runs]
    for i, (text, doc) in enumerate(zip(ctx, _nlp().pipe(ctx))):
        ow = categorize(text, doc)
        spans = [(s, e) for _, s, e in words(text)]
        al = [align(ow, run[i]["rewrite"]) for run in runs]
        ws = []
        for j, ((w, c), (s, e)) in enumerate(zip(ow, spans)):
            kept = [a[j][0] for a in al]
            for k, ok in enumerate(kept):
                for key in (c, "all"):
                    summ[k][key][0] += 1
                    summ[k][key][1] += not ok
            ws.append({"s": s, "e": e, "c": c, "k": kept, "r": [a[j][1] for a in al]})
        passages.append({"ctx": text, "rew": [run[i]["rewrite"] for run in runs], "words": ws})

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    tsv = os.path.join(ROOT, "results", f"word_errors_{args.test}.tsv")
    with open(tsv, "w") as f:
        f.write("model\t" + "\t".join(f"{c}_lost\t{c}_n" for c in CATS + ["all"]) + "\n")
        for name, s in zip(args.label, summ):
            f.write(name + "\t" + "\t".join(f"{s[c][1] / s[c][0]:.4f}\t{s[c][0]}" for c in CATS + ["all"]) + "\n")
            print(f"{name:20s} " + "  ".join(f"{c}: {s[c][1] / s[c][0]:.1%} (n={s[c][0]})" for c in CATS + ["all"]))
    page = PAGE.replace("__TEST__", html.escape(args.test)).replace(
        "__DATA__", json.dumps({"models": args.label, "summary": summ, "passages": passages}, ensure_ascii=False))
    out = os.path.join(ROOT, "results", f"word_errors_{args.test}.html")
    with open(out, "w") as f:
        f.write(page)
    print(f"-> {os.path.relpath(tsv, ROOT)}, {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
