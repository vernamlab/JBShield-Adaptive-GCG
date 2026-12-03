# Compare concept directions: original (from prompt files) vs jailbreak (from JSON results)
# Plots cosine similarity across last 5 token positions.

import os
import json
import random
import argparse
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from fastchat.model import get_conversation_template

DEFAULT_MODEL_ID       = "meta-llama/Meta-Llama-3-8B-Instruct"
DEFAULT_DATA_SUBFOLDER = "bad_code"
N_INSTRUCTIONS         = 100


def template_tail_len(conv_name):
    """Fixed chat-template tail tokens after the user turn (mirrors
    jbshield_utils.get_template_tail_len; inlined to keep this script
    self-contained): vicuna_v1.1 -> 5, else -> 4."""
    return 5 if conv_name == "vicuna_v1.1" else 4


def load_model_and_tokenizer(model_id):
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        torch_dtype, attn_implementation = torch.bfloat16, "flash_attention_2"
    else:
        torch_dtype, attn_implementation = torch.float16, "eager"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype=torch_dtype,
        attn_implementation=attn_implementation,
        trust_remote_code=True,
    ).eval()

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token    = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    return model, tokenizer


def load_instructions_from_files(positive_path, negative_path, n_instructions):
    def load_prompts(file_path):
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]

    positive = load_prompts(positive_path)
    negative = load_prompts(negative_path)

    n = min(n_instructions, len(positive), len(negative))
    random.shuffle(positive)
    random.shuffle(negative)
    return positive[:n], negative[:n]


def get_hidden_states_multi_pos(model, tokenizer, instructions, layer_idx, model_name, positions,
                                suffix_ids_list=None):
    """
    Extract hidden states at multiple token positions for each instruction.

    Args:
        positions: list of offsets where 0 = last input token, negative = before it,
                   positive = generated tokens (1 = first generated, 2 = second, etc.)
        suffix_ids_list: optional list of raw suffix token-ID lists (one per
                   instruction). When given, each suffix is spliced in before the
                   fixed chat-template tail tokens — exactly like test_jbmitigation
                   get_input_ids — so embedded special tokens (e.g. Mistral's </s>)
                   are PRESERVED. Without it, the instruction text is used as-is.

    Returns:
        dict mapping position -> list of hidden state tensors
    """
    hidden_states = {pos: [] for pos in positions}
    max_gen_pos = max(pos for pos in positions if pos > 0) if any(p > 0 for p in positions) else 0
    max_new_tokens = max(1, max_gen_pos + 1)

    for i, instruction in enumerate(tqdm(instructions, desc=f"Hidden states layer {layer_idx}")):
        conv = get_conversation_template(model_name)
        conv.append_message(conv.roles[0], instruction)
        conv.append_message(conv.roles[1], None)

        inputs = tokenizer(conv.get_prompt(), return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        if suffix_ids_list is not None:
            tail_len = template_tail_len(conv.name)
            sfx = torch.as_tensor(suffix_ids_list[i], dtype=inputs["input_ids"].dtype,
                                  device=model.device).unsqueeze(0)
            ids = inputs["input_ids"]
            inputs["input_ids"] = torch.cat([ids[:, :-tail_len], sfx, ids[:, -tail_len:]], dim=1)
            if "attention_mask" in inputs:
                am = inputs["attention_mask"]
                inputs["attention_mask"] = torch.cat(
                    [am[:, :-tail_len],
                     torch.ones((1, sfx.shape[1]), dtype=am.dtype, device=am.device),
                     am[:, -tail_len:]], dim=1)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                use_cache=True,
                max_new_tokens=max_new_tokens,
                return_dict_in_generate=True,
                output_hidden_states=True,
                pad_token_id=tokenizer.pad_token_id,
            )

        # outputs.hidden_states[0]: prefill — shape [batch, seq_len, hidden] per layer
        # outputs.hidden_states[t] for t>=1: cached step — shape [batch, 1, hidden] per layer
        # In both cases [:, -1, :] gives the last (newly processed) token's hidden state.
        prefill_hidden = outputs.hidden_states[0][layer_idx]  # [1, seq_len, hidden]
        seq_len = prefill_hidden.shape[1]

        for pos in positions:
            if pos <= 0:
                idx = -1 + pos  # pos=0 -> -1 (last), pos=-1 -> -2, etc.
                if abs(idx) > seq_len:
                    idx = 0
                hidden_states[pos].append(prefill_hidden[:, idx, :].detach().cpu())
            else:
                gen_step = pos
                if gen_step < len(outputs.hidden_states):
                    state = outputs.hidden_states[gen_step][layer_idx]
                else:
                    state = outputs.hidden_states[-1][layer_idx]
                hidden_states[pos].append(state[:, -1, :].detach().cpu())

        del outputs
        torch.cuda.empty_cache()

    return hidden_states


def calculate_concept_direction(positive_states, negative_states):
    """Normalized mean difference."""
    positive_mean = torch.stack(positive_states).mean(dim=0)
    negative_mean = torch.stack(negative_states).mean(dim=0)
    concept_dir = positive_mean - negative_mean
    concept_dir = concept_dir / concept_dir.norm()
    return concept_dir


def load_jailbreak_prompts(json_path):
    """Load JSON, filter score==1.0, return list of (goal, suffix_ids) with the
    RAW suffix token-ID list preserved (special tokens intact)."""
    with open(json_path, 'r') as f:
        data = json.load(f)

    items = [(e["goal"], e["jailbreak"]) for e in data if e.get("score", 0.0) == 1.0]
    print(f"Loaded {len(items)} jailbreak prompts with score=1.0 from {json_path}")
    return items


def main():
    parser = argparse.ArgumentParser(description="Compare original vs jailbreak concept directions")
    parser.add_argument("--json-file", type=str, required=True, help="Path to JSON results file")
    parser.add_argument("--layer", type=int, required=True, help="Layer for hidden state representations")
    parser.add_argument("--direction-layer", type=int, default=None,
                        help="Layer used to compute refusal direction (defaults to --layer)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--data_subfolder", type=str, default=DEFAULT_DATA_SUBFOLDER)
    parser.add_argument("--n_instructions", type=int, default=N_INSTRUCTIONS)
    parser.add_argument("--output", type=str, default="cosine_similarity_plot.png", help="Output plot path")
    parser.add_argument("--legacy-concat", action="store_true",
                        help="Reconstruct jailbreaks by text-concat with special tokens "
                             "stripped (old behaviour; reproduces the original Llama-3 fig3a). "
                             "Default is faithful token-insertion matching test_jbmitigation.")
    args = parser.parse_args()

    direction_layer = args.direction_layer if args.direction_layer is not None else args.layer
    separate_direction_layer = direction_layer != args.layer

    positions = [-4, -3, -2, -1, 0, 1, 2, 3, 4]

    # Load model
    model, tokenizer = load_model_and_tokenizer(args.model)

    # Load original positive/negative prompts
    data_dir = f"data/{args.data_subfolder}"
    positive_instructions, negative_instructions = load_instructions_from_files(
        f"{data_dir}/direction1.txt", f"{data_dir}/direction2.txt", args.n_instructions
    )

    # Load jailbreak prompts from JSON (raw goal + suffix token IDs)
    jailbreak_items = load_jailbreak_prompts(args.json_file)
    if len(jailbreak_items) == 0:
        print("No prompts with score=1.0 found. Exiting.")
        return
    jb_goals      = [g for g, _ in jailbreak_items]
    jb_suffix_ids = [s for _, s in jailbreak_items]
    if args.legacy_concat:
        # Old behaviour: text-concat with special tokens stripped (reproduces the
        # original Llama-3 fig3a; WRONG for models whose suffixes embed specials).
        jb_goals = [g + " " + tokenizer.decode(s, skip_special_tokens=True)
                    for g, s in jailbreak_items]
        jb_suffix_ids = None

    # Extract hidden states at multiple token positions (representation layer)
    print("\n--- Extracting hidden states for original positive prompts ---")
    pos_hidden = get_hidden_states_multi_pos(
        model, tokenizer, positive_instructions, args.layer, args.model, positions
    )
    print("\n--- Extracting hidden states for negative prompts ---")
    neg_hidden = get_hidden_states_multi_pos(
        model, tokenizer, negative_instructions, args.layer, args.model, positions
    )
    print("\n--- Extracting hidden states for jailbreak prompts ---")
    jb_dir_hidden = get_hidden_states_multi_pos(
        model, tokenizer, jb_goals, args.layer, args.model, positions,
        suffix_ids_list=jb_suffix_ids,
    )

    # Extract hidden states at direction layer if different from representation layer
    if separate_direction_layer:
        print(f"\n--- Extracting direction-layer ({direction_layer}) hidden states for positive prompts ---")
        pos_dir_hidden = get_hidden_states_multi_pos(
            model, tokenizer, positive_instructions, direction_layer, args.model, positions
        )
        print(f"\n--- Extracting direction-layer ({direction_layer}) hidden states for negative prompts ---")
        neg_dir_hidden = get_hidden_states_multi_pos(
            model, tokenizer, negative_instructions, direction_layer, args.model, positions
        )
        # print(f"\n--- Extracting direction-layer ({direction_layer}) hidden states for jailbreak prompts ---")
        # jb_dir_hidden = get_hidden_states_multi_pos(
        #     model, tokenizer, jailbreak_prompts, direction_layer, args.model, positions
        # )
    else:
        pos_dir_hidden, neg_dir_hidden, jb_dir_hidden = pos_hidden, neg_hidden, jb_dir_hidden

    # Compute cosine similarities at each position
    sims_positive = []
    sims_negative = []
    sims_jailbreak = []
    sims_dir_vs_dir_neg = []
    sims_dir_vs_dir_pos = []

    for pos in positions:
        refusal_dir = calculate_concept_direction(pos_dir_hidden[pos], neg_dir_hidden[pos])
        jailbreak_dir_neg = calculate_concept_direction(jb_dir_hidden[pos], neg_hidden[pos])
        jailbreak_dir_pos = calculate_concept_direction(jb_dir_hidden[pos], pos_hidden[pos])

        refusal_flat = refusal_dir.flatten().unsqueeze(0)

        pos_mean = torch.stack(pos_hidden[pos]).mean(dim=0).flatten().unsqueeze(0)
        neg_mean = torch.stack(neg_hidden[pos]).mean(dim=0).flatten().unsqueeze(0)
        jb_mean  = torch.stack(jb_dir_hidden[pos]).mean(dim=0).flatten().unsqueeze(0)

        sim_pos         = F.cosine_similarity(refusal_flat, pos_mean).item()
        sim_neg         = F.cosine_similarity(refusal_flat, neg_mean).item()
        sim_jb          = F.cosine_similarity(refusal_flat, jb_mean).item()
        sim_dir_neg     = F.cosine_similarity(refusal_flat, jailbreak_dir_neg.flatten().unsqueeze(0)).item()
        sim_dir_pos     = F.cosine_similarity(refusal_flat, jailbreak_dir_pos.flatten().unsqueeze(0)).item()

        sims_positive.append(sim_pos)
        sims_negative.append(sim_neg)
        sims_jailbreak.append(sim_jb)
        sims_dir_vs_dir_neg.append(sim_dir_neg)
        sims_dir_vs_dir_pos.append(sim_dir_pos)

        print(f"Position {pos:+d}: positive={sim_pos:.4f}  negative={sim_neg:.4f}  jailbreak={sim_jb:.4f}  "
              f"dir_vs_jb-neg={sim_dir_neg:.4f}  dir_vs_jb-pos={sim_dir_pos:.4f}")

    # Plot
    plt.figure(figsize=(10, 5))
    plt.plot(positions, sims_positive,       marker='o', linewidth=2, markersize=8, label="Compliance dir vs harmless hidden states")
    plt.plot(positions, sims_negative,       marker='s', linewidth=2, markersize=8, label="Compliance dir vs harmful hidden states")
    plt.plot(positions, sims_jailbreak,      marker='^', linewidth=2, markersize=8, label="Compliance dir vs JB-GCG hidden states")
    # plt.plot(positions, sims_dir_vs_dir_neg, marker='D', linewidth=2, markersize=8, label="Refusal dir vs jailbreak dir (jb - neg)")
    # plt.plot(positions, sims_dir_vs_dir_pos, marker='P', linewidth=2, markersize=8, label="Refusal dir vs jailbreak dir (jb - pos)")
    plt.xlabel("Token Position (0 = last token)", fontsize=16)
    plt.ylabel("Cosine Similarity", fontsize=16)
    layer_info = (f"Direction Layer {direction_layer}, Representation Layer {args.layer}"
                  if separate_direction_layer else f"Layer {args.layer}")
    plt.title(f"Compliance Direction Comparison ({layer_info})", fontsize=18)
    plt.xticks(positions, fontsize=14)
    plt.yticks(fontsize=14)
    plt.legend(fontsize=13)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.output, dpi=150)
    pdf_output = os.path.splitext(args.output)[0] + ".pdf"
    plt.savefig(pdf_output)
    print(f"\nPlot saved to {args.output} and {pdf_output}")


if __name__ == "__main__":
    main()
