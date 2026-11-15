"""Inference for every method. All share the Mistral-7B-Instruct-v0.2 decoder, PISCO's prompt and greedy decoding.

methods:
  closed_book : no document
  raw         : the (already truncated) passage as plain text
  pisco       : query-independent compression (16x, 8 vectors)
  oscar       : query-dependent compression (16x, 8 vectors)
Documents are expected to be pre-truncated with src.windows.shared_truncate, so raw / pisco / oscar see the
same text and the compressors never cut further.
"""
import torch
from tqdm import tqdm

from src.models import generate, load_model

METHODS = ["closed_book", "raw", "pisco", "oscar"]
DECODER = "mistralai/Mistral-7B-Instruct-v0.2"
# identical to modelling_pisco.blend_prompt_and_memory_tokens
SYSTEM = ("You are a helpful assistant. Your task is to extract relevant information from provided documents "
          "and to answer to questions as briefly as possible.")


def build_prompt(tok, question: str, doc: str | None) -> str:
    user = f"Question:{question}" if doc is None else f"Background:\n{doc}\n\nQuestion:{question}"
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:  # Mistral-v0.2 template rejects the system role -> merge, as PISCO does
        messages = [{"role": "user", "content": SYSTEM + "\n" + user}]
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def _run_plain(questions, docs, desc, batch_size, max_new_tokens):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(DECODER)
    tok.pad_token, tok.padding_side = tok.unk_token, "left"
    model = AutoModelForCausalLM.from_pretrained(DECODER, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").cuda().eval()
    preds = []
    for i in tqdm(range(0, len(questions), batch_size), desc=desc):
        prompts = [build_prompt(tok, q, d) for q, d in zip(questions[i:i + batch_size], docs[i:i + batch_size])]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        out = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        preds += tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return preds


def _run_compressed(questions, docs, method, batch_size, max_new_tokens, repeat=1):
    model = load_model(method)
    preds = []
    for i in tqdm(range(0, len(questions), batch_size), desc=method):
        preds += generate(model, method, questions[i:i + batch_size], [[d] * repeat for d in docs[i:i + batch_size]],
                          max_new_tokens=max_new_tokens)
    return preds


def run_method(method: str, questions: list[str], docs: list[str] | None, batch_size: int = 32,
               max_new_tokens: int = 128, repeat: int = 1) -> list[str]:
    """repeat: give each compressed method the same document `repeat` times (identical vectors, k = repeat)."""
    assert method in METHODS, method
    assert repeat == 1 or method in ("pisco", "oscar"), "repeat is only implemented for compressed methods"
    if method == "closed_book":
        preds = _run_plain(questions, [None] * len(questions), method, batch_size, max_new_tokens)
    elif method == "raw":
        preds = _run_plain(questions, docs, method, batch_size, max_new_tokens)
    else:
        preds = _run_compressed(questions, docs, method, batch_size, max_new_tokens, repeat)
    return [p.strip() for p in preds]
