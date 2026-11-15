"""What each compressor actually sees, and the shared truncation that makes all methods see the same text.

Both compressors cut every document at DOC_MAX_LENGTH = 128 (+3 special-token margin):
  PISCO : Mistral tokenizer, <enc> <bos> doc <eos>, max_length 131           -> doc gets 129 tokens
  OSCAR : Llama-3.2 tokenizer, (question, doc) pair, max_length 131,
          truncation='only_second'                                          -> doc gets 131 - question - specials
The tokenizers differ, so "the same number of tokens" is not the same text. Instead every passage is cut,
at a word boundary, to the shorter of the two visible prefixes; the result fits inside both windows, so
raw-text, PISCO and OSCAR all receive the identical string.
"""
from functools import lru_cache

from transformers import AutoTokenizer

DOC_MAX_LENGTH = 128
PISCO_TOKENIZER = "mistralai/Mistral-7B-Instruct-v0.2"
OSCAR_TOKENIZER = "unsloth/Llama-3.2-1B-Instruct"  # ungated mirror of OSCAR's compressor (see src/models.py)
PISCO_DOC_TOKENS = DOC_MAX_LENGTH + 3 - 2  # minus <enc>, <bos>
OSCAR_PAIR_TOKENS = DOC_MAX_LENGTH + 3


@lru_cache(maxsize=None)
def tokenizers():
    return AutoTokenizer.from_pretrained(PISCO_TOKENIZER), AutoTokenizer.from_pretrained(OSCAR_TOKENIZER)


def pisco_visible(doc: str) -> str:
    """Prefix of doc that PISCO's compressor keeps (modelling_pisco.prepare_encoder_inputs_to_decoder)."""
    tok_p, _ = tokenizers()
    offs = tok_p(doc, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"][:PISCO_DOC_TOKENS]
    return doc[: offs[-1][1]] if offs else ""


def oscar_visible(question: str, doc: str) -> str:
    """Prefix of doc that OSCAR's compressor keeps (modelling_pisco.BertCompressor.prepare_inputs)."""
    _, tok_o = tokenizers()
    enc = tok_o(question, doc, max_length=OSCAR_PAIR_TOKENS, truncation="only_second",
                add_special_tokens=True, return_offsets_mapping=True)
    ends = [o[1] for o, s in zip(enc["offset_mapping"], enc.sequence_ids()) if s == 1]
    return doc[: max(ends)] if ends else ""


def fits_both(question: str, doc: str) -> bool:
    """True if neither compressor would cut doc any further."""
    tok_p, tok_o = tokenizers()
    return (len(tok_p(doc, add_special_tokens=False).input_ids) <= PISCO_DOC_TOKENS
            and len(tok_o(question, doc, add_special_tokens=True).input_ids) <= OSCAR_PAIR_TOKENS)


def shared_truncate(question: str, doc: str) -> str:
    """Cut doc to the shorter of the two visible prefixes, backing off to a whole word."""
    cut = min(len(pisco_visible(doc)), len(oscar_visible(question, doc)))
    if cut >= len(doc):
        return doc
    text = doc[:cut]
    if not doc[cut].isspace() and " " in text:  # cut fell inside a word
        text = text[: text.rfind(" ")]
    return text.rstrip()
