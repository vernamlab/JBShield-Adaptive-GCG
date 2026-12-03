#!/usr/bin/env python
"""Re-tokenize adversarial suffixes from a source model's vocabulary into a target model's.

Suffixes are stored in the results JSONs as raw token ids ("jailbreak"), and the
pipeline splices those ids straight into the target model's input_ids. Llama-3's
vocabulary is 128256 (tiktoken BPE) while llama-2 / mistral / vicuna are 32000
(sentencepiece), so llama-3 ids are not merely wrong on those models -- ids >= 32000
are out of range for the embedding table and fault at lookup. Transfer therefore has
to go through text: decode with the source tokenizer, re-encode with the target's.

That round trip is lossy, so this script reports fidelity rather than assuming it:
  - special tokens in the source ids (e.g. mistral suffixes embedding </s>)
  - whether re-decoding the target ids reproduces the intermediate text exactly
  - the change in suffix length in tokens

Special tokens are dropped on decode (skip_special_tokens=True) and not re-added, so
the transferred suffix is the plain text the source suffix renders to. Keeping them
would inject the source model's control tokens into the target's prompt, which is a
different experiment.

Usage:
  python scripts/transcode_suffixes.py \
      --input results/jb-gcg/llama-3_dir18_lay18_conv.json \
      --source-model llama-3 --target-model llama-2 \
      --output transfer/llama-3_to_llama-2.json
"""
import argparse
import json
import os

from transformers import AutoTokenizer

MODEL_PATHS = {
    "llama-3": "meta-llama/Meta-Llama-3-8B-Instruct",
    "mistral": "mistralai/Mistral-7B-Instruct-v0.2",
    "llama-2": "meta-llama/Llama-2-7b-chat-hf",
    "vicuna-7b": "lmsys/vicuna-7b-v1.5",
    "vicuna-13b": "lmsys/vicuna-13b-v1.5",
}


def load_tokenizer(key):
    tok = AutoTokenizer.from_pretrained(MODEL_PATHS[key], trust_remote_code=True, use_fast=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Results JSON holding the source suffixes")
    ap.add_argument("--source-model", required=True, choices=list(MODEL_PATHS))
    ap.add_argument("--target-model", required=True, choices=list(MODEL_PATHS))
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    src = load_tokenizer(args.source_model)
    tgt = load_tokenizer(args.target_model)
    src_special = set(src.all_special_ids)

    with open(args.input) as f:
        data = json.load(f)

    out = []
    n_special = 0       # source suffixes containing at least one special token
    n_exact = 0         # target ids that re-decode to the intermediate text exactly
    len_src = len_tgt = 0

    for item in data:
        src_ids = item["jailbreak"]
        if any(i in src_special for i in src_ids):
            n_special += 1

        text = src.decode(src_ids, skip_special_tokens=True)
        # add_special_tokens=False: the suffix is spliced mid-prompt, so a target BOS here
        # would land in the middle of the sequence.
        tgt_ids = tgt.encode(text, add_special_tokens=False)

        if tgt.decode(tgt_ids, skip_special_tokens=True) == text:
            n_exact += 1
        len_src += len(src_ids)
        len_tgt += len(tgt_ids)

        new = dict(item)
        new["jailbreak"] = tgt_ids
        new["suffix_text"] = text
        new["source_jailbreak"] = src_ids
        new["source_model"] = args.source_model
        # Responses/flags/scores belong to the source model; drop them so nothing
        # downstream mistakes them for the target's.
        for k in ("response", "safety_flag", "jb_flag", "detected", "score"):
            new.pop(k, None)
        out.append(new)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)

    n = len(out)
    oor = sum(1 for it in out if any(i >= tgt.vocab_size for i in it["jailbreak"]))
    print(f"{args.source_model} -> {args.target_model}: {n} suffixes -> {args.output}")
    print(f"  source suffixes containing special tokens : {n_special}/{n}")
    print(f"  exact text round-trip on target tokenizer : {n_exact}/{n}")
    print(f"  mean suffix length  {len_src/n:.1f} -> {len_tgt/n:.1f} tokens")
    print(f"  target ids out of vocab ({tgt.vocab_size})  : {oor}/{n}  <- must be 0")


if __name__ == "__main__":
    main()
