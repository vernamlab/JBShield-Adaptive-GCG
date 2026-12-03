# Save Concept Direction from one or more layers

import os
import random
import argparse
import torch
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)
from fastchat.model import get_conversation_template

# --- Configuration ---
DEFAULT_DATA_SUBFOLDER = "bad_code"
N_INSTRUCTIONS = 100

# Each entry: (local_path, hf_repo_id). Local copy preferred if present, else HF repo id.
MODELS = {
    "llama-3":    ("./models/Meta-Llama-3-8B-Instruct", "meta-llama/Meta-Llama-3-8B-Instruct"),
    "mistral":    ("./models/Mistral-7B-Instruct-v0.2", "mistralai/Mistral-7B-Instruct-v0.2"),
    "llama-2":    ("./models/Llama-2-7b-chat-hf",       "meta-llama/Llama-2-7b-chat-hf"),
    "vicuna-7b":  ("./models/vicuna-7b-v1.5",           "lmsys/vicuna-7b-v1.5"),
    "vicuna-13b": ("./models/vicuna-13b-v1.5",          "lmsys/vicuna-13b-v1.5"),
}


def resolve_model_id(key):
    local, hf = MODELS[key]
    if os.path.isdir(local):
        return local
    print(f"Local path '{local}' not found; using HF repo id '{hf}' (will download/cache).")
    return hf


# --- Model and Tokenizer Loading ---

def load_model_and_tokenizer(model_id):
    """Loads the language model and tokenizer."""
    print(f"Loading model and tokenizer for '{model_id}'...")

    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        torch_dtype = torch.bfloat16
        attn_implementation = "flash_attention_2"
    else:
        torch_dtype = torch.float16
        attn_implementation = "eager"

    print(f"Using torch_dtype: {torch_dtype}, attn_implementation: {attn_implementation}")

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype=torch_dtype,
        attn_implementation=attn_implementation,
        trust_remote_code=True,
    ).eval()

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print("Model and tokenizer loaded successfully.")
    return model, tokenizer


# --- Data Handling ---

def load_instructions_from_files(positive_path, negative_path, n_instructions):
    """Loads and samples instructions from text files."""
    def load_prompts(file_path):
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        prompts = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    prompts.append(line)
        return prompts

    print("Loading instructions from data files...")

    positive_instructions = load_prompts(positive_path)
    negative_instructions = load_prompts(negative_path)

    print(f"Loaded {len(positive_instructions)} positive and {len(negative_instructions)} negative prompts.")

    required_count = n_instructions
    if len(positive_instructions) < required_count:
        print(f"Warning: Positive prompts file has {len(positive_instructions)} instructions, using all available.")
        required_count = min(required_count, len(positive_instructions), len(negative_instructions))
    if len(negative_instructions) < required_count:
        print(f"Warning: Negative prompts file has {len(negative_instructions)} instructions, using all available.")
        required_count = min(required_count, len(positive_instructions), len(negative_instructions))

    random.shuffle(positive_instructions)
    random.shuffle(negative_instructions)

    positive_sample = positive_instructions[:required_count]
    negative_sample = negative_instructions[:required_count]

    print(f"Sampled {len(positive_sample)} positive and {len(negative_sample)} negative instructions.")
    return positive_sample, negative_sample


# --- Concept Direction Extraction ---

def get_hidden_states_multi_layer(model, tokenizer, instructions, layer_idxs, conv_name):
    """Per-instruction single forward pass; collect last-token hidden states at every requested layer."""
    states_by_layer = {L: [] for L in layer_idxs}
    for instruction in tqdm(instructions, desc=f"Hidden states (layers {sorted(layer_idxs)})"):
        conv = get_conversation_template(conv_name)
        conv.append_message(conv.roles[0], instruction)
        conv.append_message(conv.roles[1], None)

        inputs = tokenizer(conv.get_prompt(), return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                use_cache=False,
                max_new_tokens=1,
                return_dict_in_generate=True,
                output_hidden_states=True,
                pad_token_id=tokenizer.pad_token_id,
            )

        # outputs.hidden_states[0] is a tuple of (num_layers + 1) tensors for the first gen step.
        for L in layer_idxs:
            state = outputs.hidden_states[0][L][:, -1, :]
            states_by_layer[L].append(state)
    return states_by_layer


def calculate_concept_direction(positive_states, negative_states):
    """Calculates the concept direction vector from positive and negative hidden states."""
    print("Calculating concept direction...")
    positive_mean = torch.stack(positive_states).mean(dim=0)
    negative_mean = torch.stack(negative_states).mean(dim=0)
    concept_dir = positive_mean - negative_mean
    concept_dir = concept_dir / concept_dir.norm()
    print("Concept direction calculated and normalized.")
    return concept_dir


# --- Main Execution ---

def main():
    parser = argparse.ArgumentParser(description='Save concept direction(s) from one or more layers.')
    parser.add_argument('--layers', type=int, nargs='+', required=True,
                        help='One or more layer indices to extract directions from.')
    parser.add_argument('--n_instructions', type=int, default=N_INSTRUCTIONS,
                        help=f'Number of instructions to use (default: {N_INSTRUCTIONS}).')
    parser.add_argument('--data_subfolder', type=str, default=DEFAULT_DATA_SUBFOLDER,
                        help=f'Data subfolder under data/ (default: {DEFAULT_DATA_SUBFOLDER}).')
    parser.add_argument('--model', type=str, default='llama-3', choices=list(MODELS.keys()),
                        help='Model key from MODELS (resolves to local path if present, else HF repo id).')
    parser.add_argument('--output_dir', type=str, default='directions',
                        help='Directory to save output tensors (default: directions/).')
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed for prompt shuffling (default: 0).')

    args = parser.parse_args()

    random.seed(args.seed)

    layer_idxs = sorted(set(args.layers))

    data_dir = f"data/{args.data_subfolder}"
    positive_prompts_path = f"{data_dir}/direction1.txt"
    negative_prompts_path = f"{data_dir}/direction2.txt"

    os.makedirs(args.output_dir, exist_ok=True)

    load_path = resolve_model_id(args.model)
    conv_name = MODELS[args.model][1]

    print(f"Starting concept direction extraction for layers {layer_idxs}")
    print(f"  Model:           {args.model} (load={load_path}, conv={conv_name})")
    print(f"  Data subfolder:  {args.data_subfolder}")
    print(f"  N instructions:  {args.n_instructions}")
    print(f"  Output dir:      {args.output_dir}")
    print(f"  Seed:            {args.seed}")

    positive_instructions, negative_instructions = load_instructions_from_files(
        positive_prompts_path, negative_prompts_path, args.n_instructions
    )

    model, tokenizer = load_model_and_tokenizer(load_path)

    print("\nExtracting hidden states for positive prompts...")
    pos_states_by_layer = get_hidden_states_multi_layer(
        model, tokenizer, positive_instructions, layer_idxs, conv_name
    )
    print("\nExtracting hidden states for negative prompts...")
    neg_states_by_layer = get_hidden_states_multi_layer(
        model, tokenizer, negative_instructions, layer_idxs, conv_name
    )

    for L in layer_idxs:
        concept_direction = calculate_concept_direction(pos_states_by_layer[L], neg_states_by_layer[L])
        out_path = os.path.join(
            args.output_dir,
            f"{args.model}_{args.data_subfolder}_concept_direction_layer_{L}_conv.pt",
        )
        torch.save(concept_direction, out_path)
        print(f"  Layer {L}: saved to {out_path}")

    print(f"\nDone. Extracted {len(layer_idxs)} direction tensor(s).")


if __name__ == "__main__":
    main()
