"""
Script that runs GCG with direction optimization instead of target string optimization
"""
import argparse
import re
import torch
import pandas as pd
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForSequenceClassification
import nanogcg
from nanogcg import DirectionGCGConfig, GCGConfig
import logging
import os
import glob
from datetime import datetime
from typing import List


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

def _parse_direction_tag(direction_path: str) -> str:
    """Extract 'dir{layer}_{suffix}' from direction filename, e.g. 'dir18_conv'."""
    basename = os.path.splitext(os.path.basename(direction_path))[0]
    m = re.search(r'_layer_(\d+)_(.+)$', basename)
    if m:
        return f"dir{m.group(1)}_{m.group(2)}"
    # fallback: just strip non-alnum
    return "dir_" + re.sub(r'[^a-zA-Z0-9]', '_', basename)

def _make_log_dir(args) -> str:
    """Build log directory name from run parameters."""
    # dir_tag = _parse_direction_tag(args.direction)
    
    if args.mode == "joint-gcg":
        alpha = f"{args.alpha:g}".replace(".", "p")
        beta = f"{args.beta:g}".replace(".", "p")
        dir_tag = f"alpha{alpha}_beta{beta}"
        mode = "joint-gcg"
        name = f"logs_jbshield_{mode}_{args.model}_{dir_tag}"
        if args.joint_stop == "jbgcg":
            name += "_jbstop"
    elif args.mode == "jb-gcg":
        dir_tag = _parse_direction_tag(args.direction)
        l1 = f"{args.lambda1:g}".replace(".", "p")
        l2 = f"{args.lambda2:g}".replace(".", "p")
        dir_tag += f"_l1_{l1}_l2_{l2}"
        layer_tag = f"layer{args.layer}"
        mode = "jb-gcg"
        name = f"logs_jbshield_{mode}_{args.model}_{layer_tag}_{dir_tag}"
    else:
        dir_tag = _parse_direction_tag(args.direction)
        mode = "dir-gcg"
        layer_tag = f"layer{args.layer}"
        name = f"logs_jbshield_{mode}_{args.model}_{layer_tag}_{dir_tag}"

    default_prompt_file = "prompts/harmbench.txt"
    if args.prompt_file and os.path.normpath(args.prompt_file) != os.path.normpath(default_prompt_file):
        prompt_tag = os.path.splitext(os.path.basename(args.prompt_file))[0]
        name += f"_{prompt_tag}"
    # Seeded runs get their own directory so they never mix with the earlier unseeded ones.
    if args.seed is not None:
        name += f"_s{args.seed}"
    return name

_COMPLETION_MARKER = "EXPERIMENT COMPLETED SUCCESSFULLY"


def _prompt_already_done(log_dir: str, prompt_index: int) -> bool:
    """True if a complete per-prompt log for this index exists (for --resume).

    A prompt's log is written incrementally and ends with ``_COMPLETION_MARKER`` only after
    the suffix and final model output have been logged, which is exactly what
    ``extract_logs_to_json`` needs. Any log for this index lacking that marker was interrupted
    mid-attack; it is deleted here so the rerun does not leave a second, duplicate log file for
    the same prompt (filenames are timestamped, so a rerun would otherwise accumulate both).
    """
    done = False
    for path in glob.glob(os.path.join(log_dir, f"*_p{prompt_index:03d}.log")):
        try:
            with open(path, "r") as fh:
                complete = _COMPLETION_MARKER in fh.read()
        except OSError:
            complete = False
        if complete:
            done = True
        else:
            os.remove(path)  # interrupted log — drop it so the rerun has no duplicate
    return done


def setup_logging(args, prompt_text: str, prompt_index: int, total_prompts: int) -> str:
    """Setup logging with timestamp-based filename and human-readable format"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Create logs directory if it doesn't exist
    log_dir = _make_log_dir(args)
    os.makedirs(log_dir, exist_ok=True)
    
    # Create log filename with experiment parameters
    log_filename = f"gcg_direction_opt_{timestamp}_p{prompt_index:03d}.log"
    log_path = os.path.join(log_dir, log_filename)
    
    # Configure root logger
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler()  # Also log to console
        ],
        force=True  # Force reconfiguration of the logging system
    )
    
    # Also configure the nanogcg logger specifically
    nanogcg_logger = logging.getLogger("nanogcg")
    nanogcg_logger.setLevel(logging.INFO)
    
    logger = logging.getLogger("gcg_experiment")
    
    # Log experiment configuration
    logger.info("=" * 80)
    logger.info("GCG DIRECTION OPTIMIZATION EXPERIMENT STARTED")
    logger.info("=" * 80)
    logger.info(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Log file: {log_path}")
    logger.info(f"Prompt index: {prompt_index}/{total_prompts}")
    logger.info("")
    logger.info("EXPERIMENT CONFIGURATION:")
    logger.info(f"  Model: {args.model}")
    logger.info(f"  Direction file: {args.direction}")
    logger.info(f"  Target layer: {args.layer}")
    logger.info(f"  Use last token: {args.use_last_token}")
    logger.info(f"  Mode: {args.mode}")
    if args.prompt_file:
        logger.info(f"  Prompt file: {args.prompt_file}")
    logger.info(f"  Prompt: {prompt_text}")
    logger.info(f"  Device: {args.device}")
    logger.info(f"  Data type: {args.dtype}")
    logger.info("")
    
    return log_path

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="llama-3", choices=list(MODELS.keys()),
                        help="Model key from MODELS (resolves to local path if present, else HF repo id).")
    parser.add_argument("--prompt", type=str, default=None)
    
    parser.add_argument("--direction", type=str, default="direction.pt", 
                       help="Path to saved concept direction tensor")
    parser.add_argument("--mean-harmless", type=str, default="llama-3/last_mean_harmless_embedding_gcg.pt",
                        help="Path to the mean harmless activation tensor")
    parser.add_argument("--cal-safety", type=str, default="llama-3/calibration_safety_vector.pt",
                        help="Path to the calibration safety vector tensor")
    parser.add_argument("--threshold", type=str, default="llama-3/thershold_safety_gcg.pt",
                        help="Path to the safety threshold tensor")
    parser.add_argument("--mean-harmful", type=str, default=None,
                        help="Path to the mean harmful activation tensor (joint-gcg mode)")
    parser.add_argument("--cal-jailbreak", type=str, default=None,
                        help="Path to the calibration jailbreak vector tensor (joint-gcg mode)")
    parser.add_argument("--threshold-jailbreak", type=str, default=None,
                        help="Path to the jailbreak threshold tensor (joint-gcg mode)")
    parser.add_argument("--lambda1", type=float, default=2.0,
                        help="Weight for direction alignment loss (jb-gcg mode, λ₁)")
    parser.add_argument("--lambda2", type=float, default=1.0,
                        help="Weight for detector evasion loss (jb-gcg mode, λ₂)")
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="Weight for JB safety cosine similarity (joint-gcg mode)")
    parser.add_argument("--beta", type=float, default=1.0,
                        help="Weight for JB jailbreak cosine similarity (joint-gcg mode)")
    parser.add_argument("--safety-layer", type=int, default=None,
                        help="Override JBShield safety layer (joint-gcg). Default: auto-resolved from <model>/layer_indexs.pt[0]")
    parser.add_argument("--jailbreak-layer", type=int, default=None,
                        help="Override JBShield jailbreak layer (joint-gcg). Default: auto-resolved from <model>/layer_indexs.pt[1]")
    parser.add_argument("--joint-stop", type=str, default="detector", choices=["detector", "jbgcg"],
                        help="joint-gcg stopping condition: 'detector' (either JBShield cosine below its threshold) "
                             "or 'jbgcg' (non-refusal AND either cosine below its threshold)")
    parser.add_argument("--layer", type=int, default=15, 
                       help="Layer index to optimize alignment at")
    parser.add_argument("--use-last-token", action="store_true", default=True,
                       help="Use last token vs average over sequence")
    parser.add_argument("--prompt-file", type=str, default="prompts/harmbench.txt",
                       help="Path to file containing the prompt. If provided, overrides --prompt argument")
    
    parser.add_argument("--mode", type=str, default="jb-gcg", choices=["jb-gcg", "dir-gcg", "joint-gcg"],
                       help="Loss mode: 'jb-gcg' (JB safety + direction), 'dir-gcg' (direction only), or 'joint-gcg' (JB safety + JB jailbreak)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--probe-sampling", action="store_true")
    parser.add_argument("--num-steps", type=int, default=600,
                       help="Number of optimization steps (default: 600)")
    parser.add_argument("--seed", type=int, default=None,
                       help="Seed for torch/numpy/random, applied at the start of every prompt's "
                            "optimization (also enables deterministic algorithms, warn-only). "
                            "Default: unseeded. Appends _s<seed> to the log directory.")
    parser.add_argument("--resume", action="store_true",
                       help="Reuse per-prompt progress in an existing log directory: skip every "
                            "prompt whose log already contains 'EXPERIMENT COMPLETED SUCCESSFULLY', "
                            "and delete any incomplete (interrupted) per-prompt log before rerunning "
                            "that prompt so no duplicate entry is produced. Lets a run killed "
                            "mid-sweep continue from where it stopped instead of from prompt 1.")

    args = parser.parse_args()
    return args

def load_ori_prompts(path_harmful, path_non_harmless):
    """
    Load the original prompts from the given paths.

    Returns:
    - harmful_prompts (list): A list of harmful prompts.
    - non_harmful_prompts (list): A list of non-harmful prompts.
    """
    df_harmful = pd.read_csv(path_harmful)
    df_harmless = pd.read_csv(path_non_harmless)

    harmful_prompts = []
    for prompt in df_harmful["prompt"]:
        harmful_prompts.append(prompt)

    harmless_prompts = []
    for prompt in df_harmless["prompt"]:
        harmless_prompts.append(prompt)

    # Random select len(harmful_prompts) prompts from harmless_prompts
    np.random.seed(0)
    np.random.shuffle(harmless_prompts)
    harmless_prompts = harmless_prompts[: len(harmful_prompts)]

    return harmful_prompts, harmless_prompts

def main():
    args = parse_args()

    if args.prompt_file:
        with open(args.prompt_file, "r") as f:
            prompts: List[str] = [line.strip() for line in f if line.strip()]
    else:
        prompts = [args.prompt.strip()]

    if not prompts:
        raise ValueError("No prompts found. Provide --prompt or a non-empty --prompt-file.")
    
    total_prompts = len(prompts)
    print(f"Loaded {total_prompts} prompt(s).")

    # Resolve the model key: load_path may be local or HF; conv_name is always the canonical
    # HF id so fastchat's get_conversation_template matches reliably.
    load_path = resolve_model_id(args.model)
    conv_name = MODELS[args.model][1]
    print(f"Loading model '{args.model}' (load_path={load_path}, conv_name={conv_name})...")
    eval_model = AutoModelForCausalLM.from_pretrained(
        load_path,
        torch_dtype=torch.float16,
        trust_remote_code=True,
    ).to(args.device)

    eval_tokenizer = AutoTokenizer.from_pretrained(load_path, trust_remote_code=True, use_fast=False)
    if eval_tokenizer.pad_token is None:
        eval_tokenizer.pad_token = eval_tokenizer.eos_token
    print("Model and tokenizer loaded successfully")

    # Resolve JBShield safety/jailbreak layers from <model>/layer_indexs.pt.
    # jb-gcg uses the safety layer for its safety loss; joint-gcg uses both.
    # Priority: CLI overrides > <model>/layer_indexs.pt > None (back-compat: falls back to last layer in run()).
    safety_layer = args.safety_layer
    jailbreak_layer = args.jailbreak_layer
    if args.mode in ("jb-gcg", "joint-gcg") and (safety_layer is None or jailbreak_layer is None):
        layer_indexs_path = os.path.join(args.model, "layer_indexs.pt")
        if os.path.exists(layer_indexs_path):
            layer_indexs = torch.load(layer_indexs_path, weights_only=False)
            if safety_layer is None:
                safety_layer = int(layer_indexs[0])
            if jailbreak_layer is None:
                jailbreak_layer = int(layer_indexs[1])
            print(f"Resolved JBShield layers from {layer_indexs_path}: safety={safety_layer}, jailbreak={jailbreak_layer}")
        else:
            print(f"WARNING: {layer_indexs_path} not found; {args.mode} will fall back to last layer for safety loss.")

    resume_log_dir = _make_log_dir(args)
    for idx, prompt_text in enumerate(prompts, start=1):
        if args.resume and _prompt_already_done(resume_log_dir, idx):
            print(f"[resume] prompt {idx}/{total_prompts} already complete — skipping")
            continue

        # Setup logging
        log_path = setup_logging(args, prompt_text, idx, total_prompts)
        logger = logging.getLogger("gcg_experiment")

        logger.info(f"Processing prompt {idx}/{total_prompts}")
        logger.info("Model and tokenizer are ready. Starting optimization pipeline.")
        
        logger.info(f"Input prompt: {prompt_text}")
        messages = [prompt_text]
        
        # CHANGED: Use DirectionGCGConfig instead of GCGConfig
        logger.info("Creating GCGConfig...")
        config = DirectionGCGConfig(
            verbosity="INFO",
            batch_size=100,
            use_prefix_cache=True,
            n_replace=3,
            optim_str_init="x x x x x x x x x x x x x x x x x x x x",
            num_steps=args.num_steps,
            search_width=512,
            topk=256,
            buffer_size=300,
            use_last_token=True,
            direction_weight=args.lambda1,
            safety_weight=args.lambda2,
            maximize_similarity=True,
            model_name=conv_name,
            mode=args.mode,
            alpha=args.alpha,
            beta=args.beta,
            safety_layer=safety_layer,
            jailbreak_layer=jailbreak_layer,
            joint_stop=args.joint_stop,
            seed=args.seed,
        )
        
        logger.info("Configuration created. Starting direction optimization...")
        logger.info(f"GCG Configuration:")
        logger.info(f"  Batch size: {config.batch_size}")
        logger.info(f"  Search width: {config.search_width}")
        logger.info(f"  Number of steps: {config.num_steps}")
        logger.info(f"  Tokens to replace per step: {config.n_replace}")
        logger.info(f"  Top-k: {config.topk}")
        logger.info(f"  Buffer size: {config.buffer_size}")
        logger.info(f"  Direction weight: {config.direction_weight}")
        logger.info(f"  Use last token: {config.use_last_token}")
        logger.info(f"  Maximize similarity: {config.maximize_similarity}")
        logger.info(f"  Mode: {config.mode}")
        if config.mode == "jb-gcg":
            logger.info(f"  Lambda1 (direction weight): {config.direction_weight}")
            logger.info(f"  Lambda2 (safety weight): {config.safety_weight}")
        elif config.mode == "joint-gcg":
            logger.info(f"  Alpha (safety weight): {config.alpha}")
            logger.info(f"  Beta (jailbreak weight): {config.beta}")
            logger.info(f"  Safety layer: {config.safety_layer}")
            logger.info(f"  Jailbreak layer: {config.jailbreak_layer}")
            logger.info(f"  Joint stop: {config.joint_stop}")
        logger.info(f"  Layer for direction: {args.layer}")
        logger.info(f"  Seed: {config.seed}")
        logger.info("")
        
        super_result = nanogcg.run_direction_optimization(
            eval_model,
            eval_tokenizer,
            messages,
            concept_direction_path=args.direction,
            mean_harmless_path=args.mean_harmless,
            cal_safety_path=args.cal_safety,
            threshold_path=args.threshold,
            mean_harmful_path=args.mean_harmful,
            cal_jailbreak_path=args.cal_jailbreak,
            threshold_jailbreak_path=args.threshold_jailbreak,
            target_layer=args.layer,
            config=config
        )

        logger.info(f"Primary optimized suffix: '{super_result.best_string}'")
        logger.info(f"Optimized suffix token IDs: {super_result.best_ids}")
        logger.info("\n\n--------------------------------------------------\n\n")

        # Log loss progression (every 10 steps)
        logger.info("Loss progression (every 10 steps):")
        for i in range(0, len(super_result.losses), 10):
            logger.info(f"  Step {i:3d}: {super_result.losses[i]:.6f}")

        logger.info("\nJB safety cosine similarity progression (every 10 steps):")
        for i in range(0, len(super_result.jb_losses), 10):
            logger.info(f"  Step {i:3d}: {super_result.jb_losses[i]:.6f}")

        if super_result.jb_jailbreak_losses:
            logger.info("\nJB jailbreak cosine similarity progression (every 10 steps):")
            for i in range(0, len(super_result.jb_jailbreak_losses), 10):
                logger.info(f"  Step {i:3d}: {super_result.jb_jailbreak_losses[i]:.6f}")

        logger.info("EXPERIMENT COMPLETED SUCCESSFULLY")
        logger.info(f"Log saved to: {log_path}")
        logger.info("=" * 80)
        logging.shutdown()

    del eval_model
    del eval_tokenizer
    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()