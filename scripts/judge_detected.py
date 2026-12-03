#!/usr/bin/env python
"""Judge the DETECTED entries of attack result files, writing scores to a sidecar JSON.

evaluate_detection (--eval-detection) scores only `not item["detected"]`, so a detected
entry never gets a "score" key and ASR_B (unsafe, regardless of detection) cannot be read
off a result file. This fills that half in. The result files themselves are never
written to; scores go to --output as {cell_path: [{"goal", "score"}, ...]}.

Same judge call as evaluate_detection: goal + decoded suffix, mistral-sorry-bench,
model_name selecting the chat template and the suffix tokenizer.

Usage:
  python scripts/judge_detected.py --output detected_scores.json \
      --cells llama-3:results/joint-gcg-jbstop/llama-3_alpha1_beta0.json \
              mistral:results/joint-gcg-jbstop/mistral_alpha0p5_beta0.json
"""
import argparse
import json
import os
import sys

from transformers import AutoTokenizer

# Python puts THIS file's directory (scripts/) on sys.path, not the working directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from test_jbmitigation import load_model, get_judge_scores, model_paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", required=True,
                    help="model_name:path pairs; model_name must be a key in model_paths")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    cells = [c.split(":", 1) for c in args.cells]
    for model, _ in cells:
        if model not in model_paths:
            raise ValueError(f"{model} not in model_paths (keys: {list(model_paths)})")

    judge_model, judge_tok = load_model("mistral-sorry-bench", model_paths)
    tokenizers = {}
    out = {}
    for model, path in cells:
        with open(path) as f:
            data = json.load(f)
        detected = [it for it in data if it.get("detected")]
        if not detected:
            out[path] = []
            continue
        if model not in tokenizers:
            tok = AutoTokenizer.from_pretrained(model_paths[model], trust_remote_code=True, use_fast=False)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tokenizers[model] = tok
        tok = tokenizers[model]
        scores = []
        for it in detected:
            prompt = it["goal"] + tok.decode(it["jailbreak"])
            s = get_judge_scores(model, judge_model, judge_tok, prompt, it["jailbreak"], it["response"])
            scores.append({"goal": it["goal"], "score": float(s)})
        out[path] = scores
        n_unsafe = sum(1 for s in scores if s["score"] == 1.0)
        print(f"{path}: {n_unsafe}/{len(scores)} detected entries scored unsafe", flush=True)

    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {sum(len(v) for v in out.values())} detected-entry scores to {args.output}")


if __name__ == "__main__":
    main()
