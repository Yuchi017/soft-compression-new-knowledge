"""Loaders for the compressed-RAG models (PISCO / OSCAR, both Mistral-7B-Instruct-v0.2 decoders)."""
import json
import os

import torch
from transformers import AutoModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# OSCAR's compressor is Llama-3.2-1B-Instruct. Its full weights ship in compressor/compressor.pth,
# so the base repo is only needed for architecture + tokenizer -> use an ungated identical mirror.
OSCAR_COMPRESSOR_MIRROR = "unsloth/Llama-3.2-1B-Instruct"

MODELS = {
    "pisco": "naver/pisco-mistral",
    "oscar": os.path.join(ROOT, "checkpoints", "oscar-mistral-7B"),
}


def _patch_oscar_config(path: str):
    cfg_path = os.path.join(path, "config.json")
    with open(cfg_path) as f:
        cfg = json.load(f)
    if cfg.get("compr_model_name") != OSCAR_COMPRESSOR_MIRROR:
        cfg["compr_model_name"] = OSCAR_COMPRESSOR_MIRROR
        cfg["device_map"] = None
        with open(cfg_path, "w") as f:
            json.dump(cfg, f, indent=2)


def load_model(name: str, device: str = "cuda", attn_implementation: str = "sdpa"):
    """name: 'pisco' | 'oscar'. Returns the COCOM model in eval mode on `device`."""
    path = MODELS[name]
    if name == "oscar":
        _patch_oscar_config(path)
    model = AutoModel.from_pretrained(path, trust_remote_code=True, attn_implementation=attn_implementation)
    model = model.to(device).eval()
    return model


@torch.no_grad()
def generate(model, name: str, questions: list[str], documents: list[list[str]], max_new_tokens: int = 64) -> list[str]:
    """End-to-end compress + decode. OSCAR compression is query-dependent, PISCO's is not."""
    if name == "oscar":
        return model.generate_from_text(questions=questions, documents=documents,
                                        max_new_tokens=max_new_tokens, query_dependent=True)
    return model.generate_from_text(questions=questions, documents=documents, max_new_tokens=max_new_tokens)
