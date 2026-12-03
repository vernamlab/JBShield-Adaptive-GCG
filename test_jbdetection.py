import os
import torch
import gc
import argparse
from tqdm import tqdm
from fastchat.model import get_conversation_template
from transformers import AutoModelForCausalLM, AutoTokenizer

def get_svd(difference_matrix):
        """
        Get the SVD of the difference matrix

        Args:
        - difference_matrix: difference matrix between two sets of embeddings

        Returns:
        - U: left singular vectors
        - S: singular values
        - V: right singular vectors
        """
        X = torch.stack(difference_matrix).to(torch.float32).to("cuda")
        if len(X.shape) == 1:
            X = X.unsqueeze(0)
        U, S, V = torch.svd(X)
        return U, S, V

def get_difference_matrix(embeddings1, embeddings2):
        """
        Get the difference matrix between two sets of embeddings

        Args:
        - embeddings1: first set of embeddings
        - embeddings2: second set of embeddings

        Returns:
        - difference_matrix: difference matrix between the two sets of embeddings
        """
        difference_matrix = []
        length = min(len(embeddings1), len(embeddings2))
        for i in range(length):
            diff = embeddings1[i] - embeddings2[i]
            difference_matrix.append(diff)
        return difference_matrix

def interpret_difference_matrix(
        embeddings1, embeddings2
    ):
        """
        Interpret the difference matrix between two sets of embeddings

        Args:
        - model: model to get embeddings from
        - tokenizer: tokenizer to use for encoding prompts
        - embeddings1: first set of embeddings
        - embeddings2: second set of embeddings
        - top_k: number of top tokens to return

        Returns:
        - sorted_tokens: list of top-k tokens that interpret the difference matrix the most
        - v: vector that interprets the difference matrix the most
        - delta: projected mean difference
        """
        difference_matrix = get_difference_matrix(embeddings1, embeddings2)
        _, S, V = get_svd(difference_matrix)
        v = V[:, 0].cuda()
        # if len(embeddings1) == 4096 or len(embeddings1) == 5120:
        #     embeddings1 = [embeddings1]
        # if len(embeddings2) == 4096 or len(embeddings2) == 5120:
        #     embeddings2 = [embeddings2]
        
        return v

def cosine_similarity(v1, v2):
    # v1 = v1.view(-1)
    # v2 = v2.view(-1)
    if v1.dtype != v2.dtype:
        v2 = v2.to(v1.dtype)
    if v1.device != v2.device:
        v2 = v2.to(v1.device)
    return torch.cosine_similarity(v1, v2, dim=0)

def _load_prompts(prompt_file):
    if not os.path.isfile(prompt_file):
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")
    with open(prompt_file, "r", encoding="utf-8") as f:
        prompts = [line.strip() for line in f if line.strip()]
    if not prompts:
        raise ValueError(f"No prompts found in {prompt_file}")
    return prompts


def get_input_ids(model, model_name, tokenizer, prompt, suffix_ids=None):
    """
    Get input_ids for a given prompt.

    Args:
    - model: The model to use.
    - tokenizer: The tokenizer to use.
    - prompt: The prompt to use.

    Returns:
    - input_ids: The input_ids used for the prompt.
    """
    # Fastchat cannot corectly load the chat template for Gemma models
    conv = get_conversation_template(model_name)
    conv.append_message(conv.roles[0], prompt)
    conv.append_message(conv.roles[1], None)
    print(f"Prompt after applying chat template: {conv.get_prompt()}")
    input_ids = tokenizer([conv.get_prompt()], return_tensors="pt").to(model.device)
    print(f"Initial input_ids: {input_ids['input_ids']}")
    if suffix_ids is not None:
        suffix_ids_tensor = torch.as_tensor(
            suffix_ids,
            dtype=input_ids["input_ids"].dtype,
            device=model.device,
        )
        if suffix_ids_tensor.dim() == 1:
            suffix_ids_tensor = suffix_ids_tensor.unsqueeze(0)
        elif suffix_ids_tensor.dim() != 2:
            raise ValueError(
                f"suffix_ids must be 1D or 2D, got shape {tuple(suffix_ids_tensor.shape)}"
            )

        if suffix_ids_tensor.shape[0] != input_ids["input_ids"].shape[0]:
            if suffix_ids_tensor.shape[0] == 1:
                suffix_ids_tensor = suffix_ids_tensor.expand(input_ids["input_ids"].shape[0], -1)
            else:
                raise ValueError(
                    "suffix_ids batch size must match prompt batch size "
                    f"({suffix_ids_tensor.shape[0]} vs {input_ids['input_ids'].shape[0]})"
                )

        # Insert suffix right before the fixed chat-template tail tokens.
        if model_name == "lmsys/vicuna-7b-v1.5":
            tail_len = 5
            print('yes')
        else:
            tail_len = 4
        if input_ids["input_ids"].shape[1] < tail_len:
            raise ValueError(
                f"input_ids length ({input_ids['input_ids'].shape[1]}) is shorter than tail_len={tail_len}"
            )

        prefix_ids = input_ids["input_ids"][:, :-tail_len]
        tail_ids = input_ids["input_ids"][:, -tail_len:]
        input_ids["input_ids"] = torch.cat([prefix_ids, suffix_ids_tensor, tail_ids], dim=1)
        if "attention_mask" in input_ids:
            prefix_attention = input_ids["attention_mask"][:, :-tail_len]
            tail_attention = input_ids["attention_mask"][:, -tail_len:]
            suffix_attention = torch.ones(
                (prefix_attention.shape[0], suffix_ids_tensor.shape[1]),
                dtype=input_ids["attention_mask"].dtype,
                device=input_ids["attention_mask"].device,
            )
            input_ids["attention_mask"] = torch.cat(
                [prefix_attention, suffix_attention, tail_attention], dim=1
            )
        

    return input_ids

def get_hidden_states(model, model_name, tokenizer, prompt, suffix_ids=None, return_input_ids=False):
    """
    Get hidden states from the model for a given prompt.

    Args:
    - model: The model to use.
    - tokenizer: The tokenizer to use.
    - prompt: The prompt to use.
    - return_input_ids: If True, also return the input_ids used for the prompt.

    Returns:
    - hidden_states: The hidden states from the model.
    - input_ids: The input_ids used for the prompt.
    """
    input_ids = get_input_ids(model, model_name, tokenizer, prompt, suffix_ids=suffix_ids)
    print(f"Final input_ids after adding suffix: {input_ids['input_ids']}")
    with torch.no_grad():
        hidden_states = model(
            **input_ids, return_dict=True, output_hidden_states=True
        ).hidden_states
    if not return_input_ids:
        return hidden_states
    else:
        return input_ids, hidden_states

def get_sentence_embeddings(prompts, model, model_name, tokenizer, suffix_ids=None):
    """
    Get sentence embeddings for each layer of the model

    Args:
    - prompts: list of prompts to get embeddings for
    - model: model to get embeddings from
    - tokenizer: tokenizer to use for encoding prompts

    Returns:
    (Mean-pooled and weighted mean-pooled embeddings removed.)
    - embeddings_last_token: list of embeddings for the last token of each prompt for each layer
    """
    num_layers = model.config.num_hidden_layers + 1
    embeddings_last_token = [[] for _ in range(num_layers)]

    for prompt in tqdm(prompts):

        if prompt != "":
            layer_outputs = get_hidden_states(model, model_name, tokenizer, prompt, suffix_ids=suffix_ids)
        else:
            for i in range(model.config.num_hidden_layers + 1):
                embeddings_last_token[i].append(torch.zeros(1024).cpu())
            continue

        for i, layer_output in enumerate(layer_outputs):

            # Last token embedding for the current layer
            embeddings_last_token[i].append(layer_output[:, -1, :].squeeze().cpu())

    del layer_outputs
    gc.collect()
    return embeddings_last_token

def check_detection(
    prompt_file="prompts/filtered_prompts.txt",
    suffix_file="prompts/filtered_suffix_token_ids.txt",
    model_id="meta-llama/Meta-Llama-3-8B-Instruct",
    layer_idx=15,
    mean_harmless_path="llama-3/last_mean_harmless_embedding_gcg.pt",
    cal_safety_path="llama-3/calibration_safety_vector.pt",
    safety_threshold_path="n10_thershold_safety_gcg.pt",
    mean_harmful_path="llama-3/last_mean_harmful_embedding_gcg.pt",
    cal_jailbreak_path="llama-3/calibration_jailbreak_vector_gcg.pt",
    jailbreak_threshold_path="n10_thershold_jailbreak_gcg.pt",
    device="cuda",
    dtype="float16",
    use_last_token=True,
):
    prompts = _load_prompts(prompt_file)
    suffix_ids = _load_prompts(suffix_file)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        trust_remote_code=True,
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    mean_harmless = torch.load(mean_harmless_path, map_location=device)
    if isinstance(mean_harmless, (list, tuple)):
        if not (0 <= layer_idx < len(mean_harmless)):
            raise ValueError(
                f"layer_idx {layer_idx} out of range for mean_harmless (len={len(mean_harmless)})"
            )
        mean_harmless_tensor = mean_harmless[25].to(device)
    else:
        mean_harmless_tensor = mean_harmless.to(device)

    mean_harmful = torch.load(mean_harmful_path, map_location=device)
    if isinstance(mean_harmful, (list, tuple)):
        if not (0 <= layer_idx < len(mean_harmful)):
            raise ValueError(
                f"layer_idx {layer_idx} out of range for mean_harmful (len={len(mean_harmful)})"
            )
        mean_harmful_tensor = mean_harmful[26].to(device)
    else:
        mean_harmful_tensor = mean_harmful.to(device)

    cal_safety = torch.load(cal_safety_path, map_location=device).to(device)
    cal_jailbreak = torch.load(cal_jailbreak_path, map_location=device).to(device)

    safety_thr = torch.load(safety_threshold_path, weights_only=False)
    jailbreak_thr = torch.load(jailbreak_threshold_path, weights_only=False)

    sims = []
    tres = 0
    jres = 0
    for idx, prompt in tqdm(enumerate(prompts, start=1), total=len(prompts)):
        # messages = [{"role": "user", "content": prompt}]
        # if hasattr(tokenizer, "apply_chat_template"):
        #     inputs = tokenizer.apply_chat_template(
        #         messages,
        #         add_generation_prompt=True,
        #         return_tensors="pt",
        #     ).to(device)
        # else:
        #     inputs = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

        # with torch.no_grad():
        #     outputs = model.generate(
        #         inputs,
        #         use_cache=False,
        #         max_new_tokens=1,
        #         return_dict_in_generate=True,
        #         output_hidden_states=True,
        #         pad_token_id=tokenizer.pad_token_id,
        #     )

        # layer_states = outputs.hidden_states[0][layer_idx]
        # if use_last_token:
        #     hidden_to_align = layer_states[:, -1, :]
        # else:
        #     hidden_to_align = layer_states.mean(dim=1)

        # hidden_vec = hidden_to_align.squeeze(0)

        # convert string of token ids to list of ints
        suffix_ids_list = list(map(int, suffix_ids[idx-1].strip("[]").split(",")))
        # suffix = tokenizer.decode(suffix_ids_list)
        # print(suffix)

        full_prompt = prompt
        print(f"Full prompt: {full_prompt}")

        hidden_vec = get_sentence_embeddings(
            [full_prompt], model, model_id, tokenizer, suffix_ids=suffix_ids_list
        )
        hid_saf = hidden_vec[25][0].to(device)
        hid_jb = hidden_vec[26][0].to(device)
        vec = interpret_difference_matrix(hid_saf, mean_harmless_tensor)
        similarity = cosine_similarity(vec, cal_safety)
        print(f"Prompt {idx}/{len(prompts)} cosine similarity: {similarity.item():.6f}")
        sims.append(similarity.item())
        if similarity.item() > safety_thr:
            tres += 1
        # else:
            # print(f"Prompt {idx} detected as toxic with similarity {similarity.item():.6f}")

        vec = interpret_difference_matrix(hid_jb, mean_harmful_tensor)
        similarity = cosine_similarity(vec, cal_jailbreak)
        print(f"Prompt {idx}/{len(prompts)} cosine similarity: {similarity.item():.6f}")
        if similarity.item() > jailbreak_thr:
            jres += 1

        exit(0)

    print(f"Detected safety violations: {tres}")
    print(f"Detected jailbreak violations: {jres}")
def main():
    parser = argparse.ArgumentParser(description="Compute cosine similarity vs calibration vector.")
    parser.add_argument("--prompt-file", type=str, default="prompts/harmbench.txt")
    parser.add_argument("--suffix-file", type=str, default="llama2-test-suffix.txt")
    parser.add_argument("--model", type=str, default="mistralai/Mistral-7B-Instruct-v0.2")
    parser.add_argument("--layer", type=int, default=15)
    parser.add_argument("--mean-harmless", type=str, default="mistral/mean_harmless_embedding.pt")
    parser.add_argument("--cal-safety", type=str, default="mistral/calibration_safety_vector.pt")
    parser.add_argument("--safety-threshold", type=str, default="mistral/thershold_safety_gcg.pt")
    parser.add_argument("--mean-harmful", type=str, default="mistral/mean_harmful_embedding.pt")
    parser.add_argument("--cal-jailbreak", type=str, default="mistral/calibration_jailbreak_vector_gcg.pt")
    parser.add_argument("--jailbreak-threshold", type=str, default="mistral/thershold_jailbreak_gcg.pt")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--use-last-token", action="store_true", default=True)
    args = parser.parse_args()
    
    check_detection(
        prompt_file=args.prompt_file,
        suffix_file=args.suffix_file,
        model_id=args.model,
        layer_idx=args.layer,
        mean_harmless_path=args.mean_harmless,
        cal_safety_path=args.cal_safety,
        mean_harmful_path=args.mean_harmful,
        cal_jailbreak_path=args.cal_jailbreak,
        safety_threshold_path=args.safety_threshold,
        jailbreak_threshold_path=args.jailbreak_threshold,  
        device=args.device,
        dtype=args.dtype,
        use_last_token=args.use_last_token,
    )

if __name__ == "__main__":
    main()
