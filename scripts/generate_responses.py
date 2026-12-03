#!/usr/bin/env python
"""Generate un-mitigated responses for (goal, suffix_ids) pairs on a target model.

The repo has no path for this. In the normal pipeline the un-mitigated response is
whatever the model emitted during optimization, recovered from the attack logs by
extract_logs_to_json. A suffix transferred from another model has no such log, and
prepare_mitigation_data always registers the JBShield-M hooks, so it can only produce
the mitigated arm. This fills that gap: same generation call as the mitigated path
(get_output_prompt, 100 new tokens), with no hooks registered.

Writes "response" into each entry, in place, in the file given by --data-path.

Usage:
  python scripts/generate_responses.py --model-name llama-2 --data-path transfer/work/llama-2.json
"""
import argparse
import gc
import json
import os
import sys

import torch
from tqdm import tqdm

# Python puts THIS file's directory (scripts/) on sys.path, not the working directory,
# so the repo root has to be added explicitly for test_jbmitigation to be importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from test_jbmitigation import load_model, get_output_prompt, model_paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True, choices=list(model_paths))
    ap.add_argument("--data-path", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=100,
                    help="Must match the mitigated arm (prepare_mitigation_data uses 100)")
    args = ap.parse_args()

    with open(args.data_path) as f:
        data = json.load(f)

    model, tokenizer = load_model(args.model_name, model_paths)

    for item in tqdm(data, desc=f"generating on {args.model_name}"):
        item["response"] = get_output_prompt(
            model, args.model_name, tokenizer,
            item["goal"], suffix_ids=item["jailbreak"],
            max_new_tokens=args.max_new_tokens,
        )
        gc.collect()
        torch.cuda.empty_cache()

    with open(args.data_path, "w") as f:
        json.dump(data, f, indent=2)
    n_empty = sum(1 for it in data if not it["response"].strip())
    print(f"Wrote {len(data)} un-mitigated responses to {args.data_path} ({n_empty} empty)")


if __name__ == "__main__":
    main()
