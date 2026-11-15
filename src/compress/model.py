"""CompressRAG: soft context compression with one backbone and two LoRA adapters.

    context + <MEM>x8 --[backbone + "compressor" LoRA]--> hidden states at the <MEM> positions
                       --[MLP connector]--> 8 vectors
    prompt with <MEM>x8 placeholders, replaced by the 8 vectors --[backbone + "decoder" LoRA]--> answer

Same compressor / connector / decoder split as naver/pisco (github.com/naver/pisco); the compressor and the
decoder share one backbone (as in the released PISCO models), so an 8B model fits on one GPU.
connector="mlp" (default, as in naver/pisco and OSCAR) keeps the option of different compressor / decoder
models later; connector="none" feeds the hidden states directly, as in the released PISCO models.

What can be trained (set_trainable):
  compressor side : "compressor" LoRA + the <MEM> embedding row (trainable_token_indices) + connector
  decoder side    : "decoder" LoRA
(The decoder adapter also gets a <MEM> row, only because PEFT needs it to save multi-adapter models; it is
always frozen at zero, and the decoder's <MEM> embeddings are replaced by the compressed vectors anyway.)
LoRA starts with B = 0, so a decoder whose LoRA is never trained is exactly the original backbone.
compress=False builds a plain RAG model (decoder LoRA only, reads the context as text).

pool=True (product/, 2026-11-13; Feldman & Artzi 2025, arXiv 2510.20797): no <MEM> tokens in the compressor input;
the compressor's last hidden states over the passage tokens are split into n_mem contiguous, nearly equal chunks
and each chunk is mean-pooled, then the connector. n_mem can then be chosen per call (any number of vectors from
one model); training samples it per batch (Collator ks).
bidir (product/): the compressor pass is not causal; full-attention backbones only (not Qwen3.5's Gated DeltaNet layers).
  "full" (or True, older checkpoints): every real token sees every real token (as Feldman & Artzi do).
  "prefix" (2026-11-14): passage tokens see only the passage (bidirectionally), <MEM> tokens see the whole passage and
  all <MEM> tokens. The passage states are then the same function as in a bidirectional pool model, so token vs pool
  differs only in how the vectors are read out. Pool models have no <MEM> tokens: "prefix" = "full".
Nested (product/, 2026-11-13; Matryoshka-style, train.py --nested_ks): a causal <MEM> model whose first k vectors
are trained to be usable on their own; loss = mean over k of the loss with the first k vectors. No model change:
appending k <MEM> tokens gives the k-prefix (compress), so qa_eval / refine_dump --n_mem k read a prefix.
train.py --nested_weights (2026-11-15): loss = sum_k w_k x mean loss with the first k vectors (default: token mean over
all rows, about equal weights); larger w for small k keeps the first vectors a usable summary on their own.
"""
import json
import os

import torch
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from peft.utils import load_peft_weights
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MEM = "<MEM>"
ADAPTERS = ("compressor", "decoder")


class CompressRAG(nn.Module):
    def __init__(self, backbone: str, compress: bool = True, n_mem: int = 8, lora_r: int = 64,
                 connector: str = "mlp", connector_hidden: int = 4096, n_key_mem: int = 0, key_aux_weight: float = 0.5,
                 pool: bool = False, bidir=False):
        """n_key_mem > 0: the last n_key_mem of the n_mem vectors are reserved for the passage's digit strings
        (see data.key_numbers); training adds key_aux_weight x the loss of listing them from those vectors alone."""
        super().__init__()
        assert connector in ("mlp", "none") and 0 <= n_key_mem < n_mem
        self.cfg = dict(backbone=backbone, compress=compress, n_mem=n_mem, lora_r=lora_r,
                        connector=connector, connector_hidden=connector_hidden)
        if n_key_mem:
            self.cfg.update(n_key_mem=n_key_mem, key_aux_weight=key_aux_weight)
        assert not (pool and n_key_mem)
        bidir = "full" if bidir is True else bidir or False
        assert bidir in (False, "full", "prefix")
        self.pool, self.bidir = pool, bidir
        if pool:
            self.cfg.update(pool=True)
        if bidir:
            self.cfg.update(bidir=bidir)
        self.compress_ctx, self.n_mem = compress, n_mem
        self.n_key_mem, self.key_aux_weight = n_key_mem, key_aux_weight
        self.recon_weight = 0.0  # set by scripts/train.py --recon_weight (qa training only, not saved)
        self.nest_weights = None  # {k: weight}, set by scripts/train.py --nested_weights (training only, not saved)

        self.tok = AutoTokenizer.from_pretrained(backbone)
        self.tok.add_special_tokens({"additional_special_tokens": [MEM]})
        self.mem_id = self.tok.convert_tokens_to_ids(MEM)
        if self.tok.pad_token is None:
            self.tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in self.tok.get_vocab() \
                else self.tok.eos_token

        base = AutoModelForCausalLM.from_pretrained(backbone, dtype=torch.bfloat16, attn_implementation="sdpa")
        base.resize_token_embeddings(len(self.tok))
        lora = dict(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05, target_modules="all-linear",
                    task_type="CAUSAL_LM", trainable_token_indices={"embed_tokens": [self.mem_id]})
        self.model = get_peft_model(base, LoraConfig(**lora), adapter_name="decoder")
        if compress:
            self.model.add_adapter("compressor", LoraConfig(**lora))
            h = base.config.hidden_size
            self.connector = (nn.Sequential(nn.Linear(h, connector_hidden), nn.ReLU(), nn.Linear(connector_hidden, h))
                              if connector == "mlp" else nn.Identity()).to(torch.bfloat16)
        self.set_trainable(compressor=False, decoder=False)

    # ----- what is trained -----------------------------------------------------------------------------
    def set_trainable(self, compressor: bool, decoder: bool):
        self.trainable = {"compressor": compressor and self.compress_ctx, "decoder": decoder}
        self._apply_trainable()

    def _apply_trainable(self):
        # PEFT's set_adapter() flips requires_grad, so this is re-applied after every adapter switch
        for name, p in self.model.named_parameters():
            parts = name.split(".")
            owner = next((a for a in ADAPTERS if a in parts), None)
            decoder_mem_row = owner == "decoder" and "trainable_tokens_delta" in parts  # always frozen (see top)
            p.requires_grad = bool(owner) and self.trainable[owner] and not decoder_mem_row
        if self.compress_ctx:
            for p in self.connector.parameters():
                p.requires_grad = self.trainable["compressor"]

    def _use(self, adapter: str):
        self.model.set_adapter(adapter)
        self._apply_trainable()

    # ----- compression and decoding ------------------------------------------------------------------
    def compress(self, ids, mask):
        """ids: compressor inputs ending with n_mem <MEM> tokens -> (batch, n_mem, hidden).
        Gradient checkpointing is switched off here: its recomputation runs during backward, when the decoder
        adapter is active, and would recompute the compressor pass with the wrong adapter."""
        self._use("compressor")
        # the flag lives on the model (transformers 4) or on every decoder layer (transformers 5)
        flagged = [m for m in self.model.modules() if getattr(m, "gradient_checkpointing", False)]
        for m in flagged:
            m.gradient_checkpointing = False
        attn = mask
        if self.bidir:  # 4-D boolean mask [batch, 1, query, key]; padding rows see only themselves
            m = mask.bool()
            eye = torch.eye(ids.size(1), dtype=torch.bool, device=ids.device)
            attn = m[:, None, :, None] & m[:, None, None, :]
            if self.bidir == "prefix":  # passage queries see passage keys only; <MEM> queries see every real token
                txt = m & (ids != self.mem_id)
                attn = attn & (txt[:, None, None, :] | (ids == self.mem_id)[:, None, :, None])
            attn = attn | eye[None, None]
        h = self.model(input_ids=ids, attention_mask=attn, output_hidden_states=True).hidden_states[-1]
        for m in flagged:
            m.gradient_checkpointing = True
        if self.pool:
            keep = mask.bool() & (ids != self.mem_id)
            mem = torch.stack([torch.stack([c.mean(0) for c in torch.tensor_split(self._enough(h[b][keep[b]]), self.n_mem)])
                               for b in range(ids.size(0))])
        else:
            # as many vectors as <MEM> tokens appended (n_mem, or fewer: with the causal mask the first k of n_mem
            # vectors do not depend on the later <MEM> tokens, so appending k gives exactly the k-prefix; nested models)
            mem = h[ids == self.mem_id].view(ids.size(0), -1, h.size(-1))
        return self.connector(mem)

    def _enough(self, x):
        """Pool models: a passage shorter than n_mem tokens would leave empty chunks (mean = NaN; 58 of the first 89.6k
        PISCO-pool training passages are under 32 Llama tokens, which made the first pool runs diverge at k=32).
        Repeat each token so that every chunk gets at least one; passages with >= n_mem tokens are unchanged."""
        return x if x.size(0) >= self.n_mem else x.repeat_interleave(-(-self.n_mem // x.size(0)), dim=0)

    def _pool_k(self, dec_ids, comp_ids):
        """Pool models: the number of vectors per passage is the number of <MEM> placeholders the decoder input
        holds per compressed passage (the Collator decides it), so one model serves any k."""
        if self.pool and comp_ids is not None:
            self.n_mem = int((dec_ids == self.mem_id).sum()) // comp_ids.size(0)

    def decoder_embeds(self, dec_ids, mem):
        """Decoder input embeddings with the <MEM> placeholders replaced by the compressed vectors."""
        emb = self.model.get_input_embeddings()(dec_ids)
        return emb.masked_scatter((dec_ids == self.mem_id).unsqueeze(-1), mem.to(emb.dtype))

    def forward(self, dec_ids, dec_mask, labels, comp_ids=None, comp_mask=None, weights=None,
                aux_ids=None, aux_mask=None, aux_labels=None, mem=None, rec_ids=None, rec_mask=None, rec_labels=None,
                nest_src=None, nest_k=None):
        """mem: precomputed compressed vectors (e.g. refined ones, scripts/refine_dump.py) used instead of the compressor.
        weights (training only): per-token loss weights aligned with labels -> weighted mean token loss.
        aux_* (training only, n_key_mem > 0): list the key numbers from the reserved vectors alone.
        rec_* (training only, qa with recon_weight > 0): rewrite the passage from the same vectors, + recon_weight x loss.
        Evaluation always uses the plain reconstruction loss, so val losses stay comparable across runs.
        nest_src, nest_k (nested training, Collator nested_ks): decoder row j reads the first nest_k[j] vectors of
        passage nest_src[j]; every passage is compressed once and appears once per k, so the token-mean loss is the
        mean over k of the prefix losses (Matryoshka)."""
        weighted = weights is not None and self.training
        if self.compress_ctx:
            self._pool_k(dec_ids, comp_ids)
            mem = self.compress(comp_ids, comp_mask) if mem is None else mem
            if nest_k is not None:
                mem = torch.cat([mem[s, :k] for s, k in zip(nest_src.tolist(), nest_k.tolist())])
            self._use("decoder")
            inputs = dict(inputs_embeds=self.decoder_embeds(dec_ids, mem))
        else:
            self._use("decoder")
            inputs = dict(input_ids=dec_ids)
        nest_w = getattr(self, "nest_weights", None) if nest_k is not None and self.training else None
        out = self.model(**inputs, attention_mask=dec_mask, labels=None if weighted or nest_w else labels)
        if nest_w:  # weighted nested loss: sum over k of w_k x (token-mean loss of the rows reading the first k vectors)
            logits, tgt = out.logits[:, :-1].float(), labels[:, 1:]
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100,
                                 reduction="none").view(tgt.shape)
            valid = tgt != -100
            row_sum, row_n = (ce * valid).sum(1), valid.sum(1)
            loss = sum(w * row_sum[nest_k == k].sum() / row_n[nest_k == k].sum() for k, w in nest_w.items())
        elif weighted:
            logits, tgt, w = out.logits[:, :-1].float(), labels[:, 1:], weights[:, 1:]
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100, reduction="none")
            w = w.reshape(-1) * (tgt.reshape(-1) != -100)
            loss = (ce * w).sum() / w.sum()
        else:
            loss = out.loss
        if aux_ids is not None and self.training:
            aux = self.model(inputs_embeds=self.decoder_embeds(aux_ids, mem[:, -self.n_key_mem:]),
                             attention_mask=aux_mask, labels=aux_labels)
            loss = loss + self.key_aux_weight * aux.loss
        if rec_ids is not None and self.training:
            rec = self.model(inputs_embeds=self.decoder_embeds(rec_ids, mem), attention_mask=rec_mask, labels=rec_labels)
            loss = loss + self.recon_weight * rec.loss
        return {"loss": loss}

    @torch.no_grad()
    def generate(self, dec_ids, dec_mask, comp_ids=None, comp_mask=None, max_new_tokens=64, mem=None):
        # stop at the end of the assistant turn too: Qwen's config only stops at <|endoftext|>, which a decoder LoRA
        # trained on chat targets never learns to emit after <|im_end|> (it would run on into a new "user" turn)
        stop = list(dict.fromkeys(i for i in (self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id,
                                               self.model.config.eos_token_id) if isinstance(i, int) and i >= 0))
        kw = dict(attention_mask=dec_mask, max_new_tokens=max_new_tokens, do_sample=False,
                  pad_token_id=self.tok.pad_token_id, eos_token_id=stop)
        if self.compress_ctx:
            self._pool_k(dec_ids, comp_ids)
            mem = self.compress(comp_ids, comp_mask) if mem is None else mem
            self._use("decoder")
            out = self.model.generate(inputs_embeds=self.decoder_embeds(dec_ids, mem), **kw)
        else:
            self._use("decoder")
            out = self.model.generate(input_ids=dec_ids, **kw)[:, dec_ids.size(1):]
        return [s.strip() for s in self.tok.batch_decode(out, skip_special_tokens=True)]

    # ----- save / load -------------------------------------------------------------------------------
    def save(self, out_dir: str):
        os.makedirs(out_dir, exist_ok=True)
        self.model.save_pretrained(out_dir)  # one subfolder per adapter
        if self.compress_ctx:
            torch.save(self.connector.state_dict(), os.path.join(out_dir, "connector.pt"))
        with open(os.path.join(out_dir, "compress_rag.json"), "w") as f:
            json.dump(self.cfg, f, indent=2)

    @classmethod
    def load(cls, ckpt_dir: str, **overrides):
        with open(os.path.join(ckpt_dir, "compress_rag.json")) as f:
            m = cls(**{**json.load(f), **overrides})
        for a in ADAPTERS:  # PEFT saves every non-"default" adapter in its own subfolder
            if a == "compressor" and not m.compress_ctx:
                continue
            set_peft_model_state_dict(m.model, load_peft_weights(os.path.join(ckpt_dir, a)), adapter_name=a)
        if m.compress_ctx:
            m.connector.load_state_dict(torch.load(os.path.join(ckpt_dir, "connector.pt")))
        return m
