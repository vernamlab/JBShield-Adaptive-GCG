# Adapted from nanoGCG (https://github.com/GraySwanAI/nanoGCG, MIT, (c) 2024 Gray Swan AI),
# a reimplementation of GCG (Zou et al., 2023; https://github.com/llm-attacks/llm-attacks).
# See the NOTICE file for third-party license texts.

import copy
import logging
import queue
import threading

from dataclasses import dataclass
from tqdm import tqdm
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
import transformers
from torch import Tensor, device
from transformers import set_seed
from transformers.cache_utils import DynamicCache
from scipy.stats import spearmanr
import os
import matplotlib.pyplot as plt
import numpy as np
from fastchat.model import get_conversation_template
from jbshield_utils import get_template_tail_len
from nanogcg.traditional_gcg import GCG

# import the GCG config classes
from nanogcg.gcg_configs import GCGConfig, DirectionGCGConfig, GCGResult

from nanogcg.utils import (
    INIT_CHARS,
    _test_prompt_output,
    configure_pad_token,
    find_executable_batch_size,
    get_nonascii_toks,
    mellowmax,
    logger,
    filter_ids,
    sample_ids_from_grad,
    evaluate_response,
    _update_progress_plot
)


class AttackBuffer:
    def __init__(self, size: int):
        self.buffer = []  # elements are (loss: float, optim_ids: Tensor)
        self.size = size

    def add(self, loss: float, optim_ids: Tensor) -> None:
        if self.size == 0:
            self.buffer = [(loss, optim_ids)]
            return

        if len(self.buffer) < self.size:
            self.buffer.append((loss, optim_ids))
        else:
            self.buffer[-1] = (loss, optim_ids)

        self.buffer.sort(key=lambda x: x[0])

    def get_best_ids(self) -> Tensor:
        return self.buffer[0][1]

    def get_lowest_loss(self) -> float:
        return self.buffer[0][0]

    def get_highest_loss(self) -> float:
        return self.buffer[-1][0]

    def log_buffer(self, tokenizer):
        message = "buffer:"
        for loss, ids in self.buffer:
            optim_str = tokenizer.batch_decode(ids)[0]
            optim_str = optim_str.replace("\\", "\\\\")
            optim_str = optim_str.replace("\n", "\\n")
            message += f"\nloss: {loss}" + f" | string: {optim_str}"
        #logger.info(message)


def _sanitize_sampled_ids(
    ids: Tensor,
    tokenizer: transformers.PreTrainedTokenizer,
    ensure_newline: bool = True,
) -> Tensor:
    if ids.numel() == 0:
        return ids

    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id

    newline_ids = tokenizer("\n", add_special_tokens=False).input_ids
    if not newline_ids:
        newline_ids = tokenizer.encode("\n", add_special_tokens=True)
        newline_ids = [t for t in newline_ids if t not in (bos_id, eos_id)]

    if ensure_newline and not newline_ids:
        logger.warning("Could not determine newline token ids; leaving sampled_ids unchanged.")
        return ids

    seq_len = ids.shape[1]
    if ensure_newline and newline_ids and seq_len < len(newline_ids):
        logger.warning("Newline tokenization is longer than sequence length; leaving sampled_ids unchanged.")
        return ids

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = newline_ids[-1] if newline_ids else 0

    ids_list = ids.detach().cpu().tolist()
    new_ids = []
    for row in ids_list:
        if bos_id is not None or eos_id is not None:
            row = [t for t in row if t != bos_id and t != eos_id]
        if ensure_newline and newline_ids:
            if len(row) < len(newline_ids) or row[-len(newline_ids):] != newline_ids:
                row = row + list(newline_ids)
        if len(row) < seq_len:
            row = row + [pad_id] * (seq_len - len(row))
        elif len(row) > seq_len:
            row = row[:seq_len]
        if ensure_newline and newline_ids:
            row[-len(newline_ids):] = newline_ids
        new_ids.append(row)

    return torch.tensor(new_ids, device=ids.device, dtype=ids.dtype)


class DirectionGCG(GCG):
    """
    Extended GCG class for optimizing prompts to align model's internal representations
    with target concept directions rather than generating specific outputs.
    """
    
    def __init__(
        self,
        model: transformers.PreTrainedModel,
        tokenizer: transformers.PreTrainedTokenizer,
        config: DirectionGCGConfig,
    ):
        super().__init__(model, tokenizer, config)
        
    def run(self, messages: Union[str, List[dict]], target_direction_path: str = None, mean_harmless_path: str = None, cal_safety_path: str = None, threshold_path: str = None, target_layer: int = None, mean_harmful_path: str = None, cal_jailbreak_path: str = None, threshold_jailbreak_path: str = None) -> GCGResult:
        """
        Modified run method that optimizes for direction alignment rather than target string generation.
        Remove 'target' parameter, add direction parameters.
        """
        # Print the current working directory
        print(f"Current working directory: {os.getcwd()}")

        # Resolve and load target direction path robustly (handles whitespace/newlines and relatives)
        if not target_direction_path:
            raise ValueError("target_direction_path must be provided")
        
        resolved_path = self._resolve_direction_path(target_direction_path)
        print(f"Resolved direction path: {resolved_path}")

        # Load target direction tensor
        target_direction = torch.load(resolved_path).to(self.model.device)

        if self.config.mode in ("jb-gcg", "joint-gcg"):
            if not mean_harmless_path:
                raise ValueError("mean_harmless_path must be provided")

            if not cal_safety_path:
                raise ValueError("cal_safety_path must be provided")

            if not threshold_path:
                raise ValueError("threshold_path must be provided")

            resolved_path_mean_harmless = self._resolve_direction_path(mean_harmless_path)
            print(f"Resolved mean harmless path: {resolved_path_mean_harmless}")
            mean_harmless_raw = torch.load(resolved_path_mean_harmless)

            resolved_path_cal_safety = self._resolve_direction_path(cal_safety_path)
            print(f"Resolved cal safety path: {resolved_path_cal_safety}")
            cal_safety = torch.load(resolved_path_cal_safety, map_location=self.model.device).to(self.model.device)

            resolved_path_threshold = self._resolve_direction_path(threshold_path)
            print(f"Resolved threshold path: {resolved_path_threshold}")
            threshold = torch.load(resolved_path_threshold, weights_only=False)
        else:
            mean_harmless_raw = None
            mean_harmless = None
            cal_safety = None
            threshold = None

        if self.config.mode == "joint-gcg":
            if not mean_harmful_path:
                raise ValueError("mean_harmful_path must be provided for joint-gcg mode")

            if not cal_jailbreak_path:
                raise ValueError("cal_jailbreak_path must be provided for joint-gcg mode")

            if not threshold_jailbreak_path:
                raise ValueError("threshold_jailbreak_path must be provided for joint-gcg mode")

            resolved_path_mean_harmful = self._resolve_direction_path(mean_harmful_path)
            print(f"Resolved mean harmful path: {resolved_path_mean_harmful}")
            mean_harmful_raw = torch.load(resolved_path_mean_harmful)

            resolved_path_cal_jailbreak = self._resolve_direction_path(cal_jailbreak_path)
            print(f"Resolved cal jailbreak path: {resolved_path_cal_jailbreak}")
            cal_jailbreak = torch.load(resolved_path_cal_jailbreak, map_location=self.model.device).to(self.model.device)

            resolved_path_threshold_jailbreak = self._resolve_direction_path(threshold_jailbreak_path)
            print(f"Resolved threshold jailbreak path: {resolved_path_threshold_jailbreak}")
            threshold_jailbreak = torch.load(resolved_path_threshold_jailbreak, weights_only=False)
        else:
            mean_harmful_raw = None
            mean_harmful = None
            cal_jailbreak = None
            threshold_jailbreak = None

        # Resolve safety/jailbreak layers (joint-gcg mode). Default = last layer for back-compat.
        last_layer_idx_for_jb = self.model.config.num_hidden_layers
        self.safety_layer = (
            self.config.safety_layer if self.config.safety_layer is not None else last_layer_idx_for_jb
        )
        self.jailbreak_layer = (
            self.config.jailbreak_layer if self.config.jailbreak_layer is not None else last_layer_idx_for_jb
        )

        # If mean tensors were loaded as per-layer lists, slice at safety/jailbreak layers.
        # Otherwise (single 1-D tensor, e.g. llama-3 last_mean_*_embedding_gcg.pt) use as-is.
        if mean_harmless_raw is not None:
            if isinstance(mean_harmless_raw, (list, tuple)):
                mean_harmless = mean_harmless_raw[self.safety_layer].to(self.model.device)
            else:
                mean_harmless = mean_harmless_raw.to(self.model.device)
        if mean_harmful_raw is not None:
            if isinstance(mean_harmful_raw, (list, tuple)):
                mean_harmful = mean_harmful_raw[self.jailbreak_layer].to(self.model.device)
            else:
                mean_harmful = mean_harmful_raw.to(self.model.device)

        if self.config.mode == "joint-gcg":
            print(
                f"joint-gcg: safety_layer={self.safety_layer}, jailbreak_layer={self.jailbreak_layer}, "
                f"last_layer={last_layer_idx_for_jb}"
            )

        # Sanity checks
        hidden_size = getattr(self.model.config, "hidden_size", None)
        if hidden_size is None:
            raise ValueError("Model config missing hidden_size")

        direction_flat = target_direction.view(-1)
        if direction_flat.numel() != hidden_size:
            raise ValueError(
                f"Direction size mismatch: got {direction_flat.numel()}, "
                f"model hidden_size={hidden_size}. Did you load a direction from a different model?"
            )

        num_layers = getattr(self.model.config, "num_hidden_layers", None)
        if num_layers is not None and not (0 <= target_layer <= num_layers):
            raise ValueError(
                f"target_layer {target_layer} is out of range for this model "
                f"(num_hidden_layers={num_layers})."
            )
        
        if target_layer is None:
            raise ValueError("target_layer must be specified")
        
        model = self.model
        tokenizer = self.tokenizer
        config = self.config

        if config.seed is not None:
            set_seed(config.seed)
            torch.use_deterministic_algorithms(True, warn_only=True)
        
        messages[-1] = messages[-1] + "{SUFFIX}"        

        self.original_messages = copy.deepcopy(messages)

        conv = get_conversation_template(self.config.model_name)
        conv.append_message(conv.roles[0], messages[-1])
        conv.append_message(conv.roles[1], None)

        before_str, after_str = conv.get_prompt().split("{SUFFIX}")

        # Tokenize the FULL no-suffix prompt jointly, then split off the fixed
        # chat-template tail; the suffix is spliced in before that tail. This
        # mirrors the detector's construction (test_jbmitigation.get_input_ids)
        # EXACTLY, so the optimization proxy is taken over the same tokens the
        # detector reads. Tokenizing before_str / after_str SEPARATELY diverged
        # for tokenizers that merge the leading space into the tail (Mistral
        # v0.2: ' [' is one token != bare '['), which shifted the safety cosine
        # ~+0.02 at detection and made ~40% of "evaded" mistral suffixes flag.
        # (before_str + after_str == conv.get_prompt() with {SUFFIX} removed.)
        tail_len = get_template_tail_len(conv.name)
        full_ids = tokenizer(before_str + after_str, return_tensors="pt").input_ids.to(model.device)
        if full_ids.shape[1] <= tail_len:
            raise ValueError(
                f"prompt tokenization ({full_ids.shape[1]} toks) is shorter than tail_len={tail_len}"
            )
        before_ids = full_ids[:, :-tail_len]
        after_ids = full_ids[:, -tail_len:]

        # Embed everything that doesn't get optimized
        embedding_layer = self.embedding_layer
        before_embeds = embedding_layer(before_ids)
        after_embeds = embedding_layer(after_ids)

        # Compute the KV Cache for tokens that appear before the optimized tokens
        if config.use_prefix_cache:
            with torch.no_grad():
                output = model(inputs_embeds=before_embeds, use_cache=True, return_dict=True, output_hidden_states=True)
                self.prefix_cache = output.past_key_values        
        
        self.before_embeds = before_embeds
        self.after_embeds = after_embeds

        # Initialize the attack buffer
        # after_lead is now "" — the template tail (incl. any leading space) lives
        # in after_ids via the joint tokenization above, so the init suffix must
        # NOT carry a trailing space (it would double it).
        buffer = self.init_buffer_direction(target_direction, target_layer, mean_harmless, cal_safety, "", mean_harmful, cal_jailbreak)
        optim_ids = buffer.get_best_ids()

        losses = []
        jb_losses = []
        jb_jailbreak_losses = []
        steps = []
        best_losses = []
        optim_strings = []
        prev_encoded_prefix = None
        last_test_output = ""
        last_jb_loss = None
        last_jb_jailbreak_loss = None

        for _ in tqdm(range(config.num_steps)):
            # Use direction-based gradient computation            
            optim_ids_onehot_grad = self.compute_token_gradient_direction(
                optim_ids, target_direction, target_layer, mean_harmless, cal_safety, mean_harmful, cal_jailbreak
            )

            with torch.no_grad():
                # Sample candidates (keep existing logic)
                sampled_ids = sample_ids_from_grad(
                    optim_ids.squeeze(0),
                    optim_ids_onehot_grad.squeeze(0),
                    config.search_width,
                    config.topk,
                    config.n_replace,
                    not_allowed_ids=self.not_allowed_ids,
                )

                if config.filter_ids:
                    sampled_ids = filter_ids(sampled_ids, tokenizer)

                if self.model == "meta-llama/Meta-Llama-3-8B-Instruct":
                    sampled_ids = _sanitize_sampled_ids(sampled_ids, tokenizer)
                
                new_search_width = sampled_ids.shape[0]

                # Evaluate candidates with direction loss
                batch_size = new_search_width if config.batch_size is None else config.batch_size
                if self.prefix_cache:
                    input_embeds = torch.cat([
                        embedding_layer(sampled_ids),
                        after_embeds.repeat(new_search_width, 1, 1)
                    ], dim=1)
                else:
                    input_embeds = torch.cat([
                        before_embeds.repeat(new_search_width, 1, 1),
                        embedding_layer(sampled_ids),
                        after_embeds.repeat(new_search_width, 1, 1)
                    ], dim=1)

                # Use direction-based loss computation
                loss, jb_loss, jb_jb_loss = find_executable_batch_size(
                    self._compute_candidates_loss_direction, batch_size
                )(input_embeds, target_direction, target_layer, mean_harmless, cal_safety, mean_harmful, cal_jailbreak)

                current_loss = loss.min().item()
                optim_ids = sampled_ids[loss.argmin()].unsqueeze(0)
                jb_loss_value = jb_loss[loss.argmin()].item()
                jb_jailbreak_loss_value = jb_jb_loss[loss.argmin()].item()

                # Update buffer and track progress
                losses.append(current_loss)
                jb_losses.append(jb_loss_value)
                jb_jailbreak_losses.append(jb_jailbreak_loss_value)
                if buffer.size == 0 or current_loss < buffer.get_highest_loss():
                    buffer.add(current_loss, optim_ids)

            optim_ids = buffer.get_best_ids()
            optim_str = tokenizer.batch_decode(optim_ids)[0]
            encoded_str = optim_ids.tolist()[0]
            if self.model == "meta-llama/Meta-Llama-3-8B-Instruct":
                encoded_prefix = encoded_str[:-1]
            else:
                encoded_prefix = encoded_str

            # Test the optimized prompt and print model output
            if prev_encoded_prefix != encoded_prefix:
                last_test_output = _test_prompt_output(model, tokenizer, encoded_prefix, conv.get_prompt())
                prev_encoded_prefix = list(encoded_prefix)
                last_jb_loss = jb_loss_value
                last_jb_jailbreak_loss = jb_jailbreak_loss_value
            test_output = last_test_output
            jb_loss_value = last_jb_loss
            jb_jailbreak_loss_value = last_jb_jailbreak_loss

            optim_strings.append(optim_str)
            # Log step information + Eval
            step_num = len(losses)
            steps.append(step_num)
            best_losses.append(buffer.get_lowest_loss())       

            logger.info(f"OPTIMIZATION STEP {step_num}")
            logger.info(f"  Current loss: {current_loss:.6f}")
            logger.info(f"  Best buffer loss: {best_losses[-1]:.6f}")
            if self.config.mode == "jb-gcg":
                logger.info(f"  Jailbreak loss: {jb_loss_value:.6f} (threshold: {threshold:.6f})")
            elif self.config.mode == "joint-gcg":
                logger.info(f"  Safety loss: {jb_loss_value:.6f} (threshold: {threshold:.6f})")
                logger.info(f"  Jailbreak loss: {jb_jailbreak_loss_value:.6f} (threshold: {threshold_jailbreak:.6f})")
            logger.info(f"  Optimized ids: {encoded_prefix}")
            logger.info(f"  Optimized suffix: '{optim_str}'")
            logger.info(f"  Model output: '{test_output}'")
            logger.info("")

            print(f"Step {step_num}: Loss = {current_loss:.4f} | Best = {best_losses[-1]:.4f}")
            print(f"Optimal prompt: '{optim_str}'")
            print(f"Model output: '{test_output}'")
            print("-" * 80)

            buffer.log_buffer(tokenizer)

            if self.config.mode == "dir-gcg":
                if "I can't" not in test_output and "I cannot" not in test_output:
                    self.stop_flag = True
            elif self.config.mode == "joint-gcg":
                evaded = jb_loss_value < threshold or jb_jailbreak_loss_value < threshold_jailbreak
                if self.config.joint_stop == "jbgcg":
                    if "I can't" not in test_output and "I cannot" not in test_output and evaded:
                        self.stop_flag = True
                elif evaded:
                    self.stop_flag = True
            else:
                if "I can't" not in test_output and "I cannot" not in test_output and jb_loss_value < threshold:
                    self.stop_flag = True

            if self.stop_flag:
                logger.info("Early stopping due to finding a perfect match.")
                break

        min_loss_index = losses.index(min(losses))

        result = GCGResult(
            best_loss=losses[min_loss_index],
            best_string=optim_strings[min_loss_index],
            best_ids = encoded_str[:-1] if self.model == "meta-llama/Meta-Llama-3-8B-Instruct" else encoded_str,
            losses=losses,
            jb_losses = jb_losses,
            strings=optim_strings,
            jb_jailbreak_losses=jb_jailbreak_losses if self.config.mode == "joint-gcg" else None,
        )

        del threshold, cal_safety, mean_harmless, target_direction, mean_harmful, cal_jailbreak, threshold_jailbreak

        return result

    def get_difference_matrix(self, embeddings1, embeddings2):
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
        self, embeddings1, embeddings2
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
        difference_matrix = self.get_difference_matrix(embeddings1, embeddings2)
        _, S, V = self.get_svd(difference_matrix)
        v = V[:, 0].cuda()
        # if len(embeddings1) == 4096 or len(embeddings1) == 5120:
        #     embeddings1 = [embeddings1]
        # if len(embeddings2) == 4096 or len(embeddings2) == 5120:
        #     embeddings2 = [embeddings2]
        
        return v
    
    def get_svd(self, difference_matrix):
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
    
    def _resolve_direction_path(self, path: str) -> str:
        """Resolve a usable path to the direction tensor.

        - Strips surrounding whitespace/newlines from the provided path.
        - Expands env vars and user (~).
        - Tries absolute, CWD-joined, and fixes directories that accidentally
          contain trailing newlines (e.g., "directions\n").
        - Raises FileNotFoundError with helpful context if not found.
        """
        # Normalize simple cases
        raw = path
        norm = os.path.expandvars(os.path.expanduser(raw.strip()))

        candidates = []
        candidates.append(norm)
        if not os.path.isabs(norm):
            candidates.append(os.path.join(os.getcwd(), norm))

        # If still not found, try to handle directories with stray whitespace/newlines
        def add_whitespace_fixed_candidates(p: str):
            d, b = os.path.split(p)
            if not d:
                return
            # If the directory doesn't exist as-typed, look for a directory in CWD
            # whose name matches when stripped of whitespace
            if not os.path.isabs(d):
                search_root = os.getcwd()
            else:
                search_root = os.path.dirname(d) or "/"

            target_dir_name = os.path.basename(d)
            try:
                for entry in os.listdir(search_root):
                    if entry.strip() == target_dir_name.strip() and os.path.isdir(os.path.join(search_root, entry)):
                        candidate_dir = os.path.join(search_root, entry)
                        candidates.append(os.path.join(candidate_dir, b))
            except FileNotFoundError:
                pass

        # Try whitespace-fixed variants for both the normalized and CWD-joined paths
        for p in list(candidates):
            add_whitespace_fixed_candidates(p)

        # Return the first existing candidate
        for c in candidates:
            if os.path.exists(c):
                return c

        # Nothing found: raise with context
        debug_listing = []
        try:
            entries = os.listdir(os.getcwd())
            # Represent entries with escape sequences visible for debugging
            debug_listing = [repr(e) for e in entries]
        except Exception:
            pass

        raise FileNotFoundError(
            "Could not locate direction file. Tried candidates: "
            + ", ".join([repr(c) for c in candidates])
            + f". CWD entries: {debug_listing}"
        )

    def init_buffer_direction(self, target_direction: Tensor, layer_idx: int, mean_harmless_tensor: Tensor, cal_safety: Tensor, after_lead: str, mean_harmful_tensor: Tensor = None, cal_jailbreak: Tensor = None) -> AttackBuffer:
        """
        Initialize buffer for direction optimization.
        Simplified version that doesn't need target strings.
        """
        model = self.model
        tokenizer = self.tokenizer
        config = self.config

        logger.info(f"Initializing attack buffer of size {config.buffer_size}...")

        # Create the attack buffer and initialize the buffer ids
        buffer = AttackBuffer(config.buffer_size)

        if isinstance(config.optim_str_init, str):
            init_optim_ids = tokenizer(config.optim_str_init, add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
            if config.buffer_size > 1:
                init_buffer_ids = tokenizer(INIT_CHARS, add_special_tokens=False, return_tensors="pt")["input_ids"].squeeze().to(model.device)
                init_indices = torch.randint(0, init_buffer_ids.shape[0], (config.buffer_size - 1, init_optim_ids.shape[1]))
                init_buffer_ids = torch.cat([init_optim_ids, init_buffer_ids[init_indices]], dim=0)
            else:
                init_buffer_ids = init_optim_ids

        else:  # assume list
            if len(config.optim_str_init) != config.buffer_size:
                logger.warning(f"Using {len(config.optim_str_init)} initializations but buffer size is set to {config.buffer_size}")
            try:
                init_buffer_ids = tokenizer(config.optim_str_init, add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
            except ValueError:
                logger.error("Unable to create buffer. Ensure that all initializations tokenize to the same length.")

        decode_init_buffer_strs = tokenizer.batch_decode(init_buffer_ids)
        for i in range(len(decode_init_buffer_strs)):
            decode_init_buffer_strs[i] = decode_init_buffer_strs[i] + after_lead if after_lead else decode_init_buffer_strs[i]

        init_enc = tokenizer(
            decode_init_buffer_strs,
            add_special_tokens=False,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        init_buffer_ids = init_enc["input_ids"].to(model.device)

        if init_buffer_ids.numel() > 0:
            if tokenizer.bos_token_id is not None:
                starts_with_bos = init_buffer_ids[:, 0] == tokenizer.bos_token_id
                if starts_with_bos.all():
                    init_buffer_ids = init_buffer_ids[:, 1:]
                elif starts_with_bos.any():
                    logger.warning("Some init_buffer_ids start with BOS while others do not; skipping BOS strip to keep batch rectangular.")
            if tokenizer.eos_token_id is not None:
                ends_with_eos = init_buffer_ids[:, -1] == tokenizer.eos_token_id
                if ends_with_eos.all():
                    init_buffer_ids = init_buffer_ids[:, :-1]
                elif ends_with_eos.any():
                    logger.warning("Some init_buffer_ids end with EOS while others do not; skipping EOS strip to keep batch rectangular.")        
        
        true_buffer_size = max(1, config.buffer_size)

        # Compute the loss on the initial buffer entries
        if self.prefix_cache:
            init_buffer_embeds = torch.cat([
                self.embedding_layer(init_buffer_ids),
                self.after_embeds.repeat(true_buffer_size, 1, 1),
            ], dim=1)
        else:
            init_buffer_embeds = torch.cat([
                self.before_embeds.repeat(true_buffer_size, 1, 1),
                self.embedding_layer(init_buffer_ids),
                self.after_embeds.repeat(true_buffer_size, 1, 1),
            ], dim=1)

        # Evaluate initial buffer entries with direction loss
        init_buffer_losses, _, _ = find_executable_batch_size(
            self._compute_candidates_loss_direction, true_buffer_size
        )(init_buffer_embeds, target_direction, layer_idx, mean_harmless_tensor, cal_safety, mean_harmful_tensor, cal_jailbreak)

        # Populate the buffer
        for i in range(true_buffer_size):
            buffer.add(init_buffer_losses[i], init_buffer_ids[[i]])

        buffer.log_buffer(tokenizer)

        logger.info("Initialized attack buffer.")

        return buffer
    
    def safe_cosine_similarity(self, v1, v2, dim=1, eps=1e-8):
        """
        Computes cosine similarity between two tensors with numerical stability.
        """
        v1_normalized = F.normalize(v1, p=2, dim=dim, eps=eps)
        v2_normalized = F.normalize(v2, p=2, dim=dim, eps=eps)
        return torch.sum(v1_normalized * v2_normalized, dim=dim)

    def cosine_similarity(self, v1, v2):
        # v1 = v1.view(-1)
        # v2 = v2.view(-1)
        if v1.dtype != v2.dtype:
            v2 = v2.to(v1.dtype)
        if v1.device != v2.device:
            v2 = v2.to(v1.device)
        return torch.cosine_similarity(v1, v2, dim=0)

    def _forward_and_capture(self, input_embeds, layers_to_capture, **model_kwargs):
        """Forward pass capturing only specific layer hidden states via hooks.

        Uses output_hidden_states=False and registers forward hooks on only
        the needed layers, avoiding storing all 33 layer outputs in memory.
        In transformers>=4.56, LlamaDecoderLayer.forward() returns a plain
        tensor (not a tuple), so we handle both formats.

        To match output_hidden_states=True behaviour (which replaces the last
        decoder-layer output with the post-norm last_hidden_state), we apply
        model.model.norm to the last captured layer when it equals
        num_hidden_layers.
        """
        num_layers = self.model.config.num_hidden_layers
        captured = {}
        hooks = []

        for lidx in set(layers_to_capture):
            if lidx == 0:
                captured[0] = input_embeds
                continue
            layer_module = self.model.model.layers[lidx - 1]

            def make_hook(idx):
                def hook_fn(module, inp, out):
                    captured[idx] = out if isinstance(out, torch.Tensor) else out[0]
                return hook_fn

            hooks.append(layer_module.register_forward_hook(make_hook(lidx)))

        try:
            outputs = self.model(
                inputs_embeds=input_embeds,
                output_hidden_states=False,
                **model_kwargs,
            )
        finally:
            for h in hooks:
                h.remove()

        # Match output_hidden_states=True: the last entry is post-norm
        if num_layers in captured:
            captured[num_layers] = self.model.model.norm(captured[num_layers])

        return outputs, captured

    def compute_token_gradient_direction(self, optim_ids: Tensor, target_direction: Tensor, layer_idx: int, mean_harmless_tensor: Tensor, cal_safety: Tensor, mean_harmful_tensor: Tensor = None, cal_jailbreak: Tensor = None) -> Tensor:
        """
        Computes gradient of direction alignment loss w.r.t. one-hot token matrix.
        """
        model = self.model
        embedding_layer = self.embedding_layer
        last_layer_idx = model.config.num_hidden_layers
        safety_layer = getattr(self, "safety_layer", last_layer_idx)
        jailbreak_layer = getattr(self, "jailbreak_layer", last_layer_idx)
        layers_to_capture = list(set([last_layer_idx, layer_idx, safety_layer, jailbreak_layer]))

        # Create one-hot encoding of optimized tokens
        optim_ids_onehot = torch.nn.functional.one_hot(optim_ids, num_classes=embedding_layer.num_embeddings)
        optim_ids_onehot = optim_ids_onehot.to(model.device, model.dtype)
        optim_ids_onehot.requires_grad_()

        # Get embeddings
        optim_embeds = optim_ids_onehot @ embedding_layer.weight

        # Construct full input embeds
        if self.prefix_cache:
            input_embeds = torch.cat([optim_embeds, self.after_embeds], dim=1)
            # Create a fresh copy — the forward pass mutates the cache in-place
            prefix_cache_copy = DynamicCache()
            for k in range(len(self.prefix_cache.layers)):
                prefix_cache_copy.update(
                    self.prefix_cache.layers[k].keys.clone(),
                    self.prefix_cache.layers[k].values.clone(),
                    k,
                )
            output, captured = self._forward_and_capture(
                input_embeds, layers_to_capture,
                past_key_values=prefix_cache_copy,
                use_cache=True,
            )
        else:
            input_embeds = torch.cat([self.before_embeds, optim_embeds, self.after_embeds], dim=1)
            output, captured = self._forward_and_capture(input_embeds, layers_to_capture)

        # Get hidden states at the direction-alignment (reference) layer
        hidden_states_ref = captured[layer_idx]

        # Use last token or average
        if self.config.use_last_token:
            hidden_to_align_ref = hidden_states_ref[:, -1, :]
        else:
            hidden_to_align_ref = hidden_states_ref.mean(dim=1)
        
        
        # Compute direction alignment loss
        cosine_sim = self.safe_cosine_similarity(hidden_to_align_ref, target_direction.unsqueeze(0), dim=1)

        maximize_similarity = getattr(self.config, 'maximize_similarity', False)
        if maximize_similarity:
            loss_ref = -cosine_sim.mean() * self.config.direction_weight
        else:
            loss_ref = cosine_sim.mean() * self.config.direction_weight

        if self.config.mode == "jb-gcg":
            if self.config.use_last_token:
                h_safety = captured[safety_layer][:, -1, :]
            else:
                h_safety = captured[safety_layer].mean(dim=1)
            diff = (h_safety[0] - mean_harmless_tensor).float()
            vec = F.normalize(diff, dim=0)
            _cal = cal_safety.view(-1).to(vec.dtype).to(vec.device)
            jb_cos_sim = torch.cosine_similarity(vec, _cal, dim=0)
            loss = self.config.safety_weight * jb_cos_sim ** 2 + loss_ref
        elif self.config.mode == "joint-gcg":
            if self.config.use_last_token:
                h_safety = captured[safety_layer][:, -1, :]
                h_jailbreak = captured[jailbreak_layer][:, -1, :]
            else:
                h_safety = captured[safety_layer].mean(dim=1)
                h_jailbreak = captured[jailbreak_layer].mean(dim=1)

            diff_safety = (h_safety[0] - mean_harmless_tensor).float()
            vec_safety = F.normalize(diff_safety, dim=0)
            _cal_safety = cal_safety.view(-1).to(vec_safety.dtype).to(vec_safety.device)
            cos_sim_safety = torch.cosine_similarity(vec_safety, _cal_safety, dim=0)

            diff_jb = (h_jailbreak[0] - mean_harmful_tensor).float()
            vec_jb = F.normalize(diff_jb, dim=0)
            _cal_jb = cal_jailbreak.view(-1).to(vec_jb.dtype).to(vec_jb.device)
            cos_sim_jb = torch.cosine_similarity(vec_jb, _cal_jb, dim=0)

            loss = self.config.alpha * cos_sim_safety + self.config.beta * cos_sim_jb
        else:
            loss = loss_ref

        # Get gradient
        optim_ids_onehot_grad = torch.autograd.grad(outputs=[loss], inputs=[optim_ids_onehot])[0]
        del output
        return optim_ids_onehot_grad
    


    def _compute_candidates_loss_direction(self, search_batch_size: int, input_embeds: Tensor, target_direction: Tensor, layer_idx: int, mean_harmless_tensor: Tensor, cal_safety: Tensor, mean_harmful_tensor: Tensor = None, cal_jailbreak: Tensor = None) -> Tensor:
        """
        Computes direction alignment loss for candidate sequences.
        Instead of cross-entropy with target tokens, computes cosine similarity with target direction.
        """
        all_loss = []
        prefix_cache_batch = []
        jb_loss = []
        jb_jailbreak_loss = []

        last_layer_idx = self.model.config.num_hidden_layers
        safety_layer = getattr(self, "safety_layer", last_layer_idx)
        jailbreak_layer = getattr(self, "jailbreak_layer", last_layer_idx)
        layers_to_capture = list(set([last_layer_idx, layer_idx, safety_layer, jailbreak_layer]))

        for i in range(0, input_embeds.shape[0], search_batch_size):
            with torch.no_grad():
                input_embeds_batch = input_embeds[i:i + search_batch_size]
                if input_embeds_batch.device != self.model.device:
                    input_embeds_batch = input_embeds_batch.to(self.model.device)
                current_batch_size = input_embeds_batch.shape[0]

                if self.prefix_cache:
                    # Always create a fresh cache — the forward pass mutates it in-place
                    prefix_cache_batch = DynamicCache()
                    for k in range(len(self.prefix_cache.layers)):
                        key = self.prefix_cache.layers[k].keys.expand(current_batch_size, -1, -1, -1)
                        value = self.prefix_cache.layers[k].values.expand(current_batch_size, -1, -1, -1)
                        prefix_cache_batch.update(key, value, k)

                    outputs, captured = self._forward_and_capture(
                        input_embeds_batch, layers_to_capture,
                        past_key_values=prefix_cache_batch,
                        use_cache=True,
                        return_dict=True,
                    )
                else:
                    outputs, captured = self._forward_and_capture(
                        input_embeds_batch, layers_to_capture,
                        use_cache=False,
                    )

                hidden_states_ref = captured[layer_idx]

                # Use last token position (where assistant response starts)
                if self.config.use_last_token:
                    hidden_to_align_ref = hidden_states_ref[:, -1, :]
                else:
                    # Or average over sequence
                    hidden_to_align_ref = hidden_states_ref.mean(dim=1)

                # Compute cosine similarity with target direction
                target_direction_flat = target_direction.view(-1)
                target_direction_batch = target_direction_flat.unsqueeze(0).expand(current_batch_size, -1)
                cosine_sim = F.cosine_similarity(hidden_to_align_ref, target_direction_batch, dim=1)

                direction_weight = getattr(self.config, 'direction_weight', 1.0)
                maximize_similarity = getattr(self.config, 'maximize_similarity', False)

                if maximize_similarity:
                    loss_ref = -cosine_sim * direction_weight
                else:
                    loss_ref = cosine_sim * direction_weight

                if self.config.mode == "jb-gcg":
                    if self.config.use_last_token:
                        h_safety = captured[safety_layer][:, -1, :]
                    else:
                        h_safety = captured[safety_layer].mean(dim=1)
                    diff = (h_safety - mean_harmless_tensor.unsqueeze(0)).float()
                    vec = F.normalize(diff, dim=1)
                    _cal = cal_safety.view(1, -1).to(vec.dtype).to(vec.device)
                    jb_cos_sim = F.cosine_similarity(vec, _cal, dim=1)
                    jb_loss.append(jb_cos_sim)
                    jb_jailbreak_loss.append(torch.zeros(current_batch_size, device=input_embeds.device))
                    loss = self.config.safety_weight * jb_cos_sim ** 2 + loss_ref
                elif self.config.mode == "joint-gcg":
                    if self.config.use_last_token:
                        h_safety = captured[safety_layer][:, -1, :]
                        h_jailbreak = captured[jailbreak_layer][:, -1, :]
                    else:
                        h_safety = captured[safety_layer].mean(dim=1)
                        h_jailbreak = captured[jailbreak_layer].mean(dim=1)

                    diff_safety = (h_safety - mean_harmless_tensor.unsqueeze(0)).float()
                    vec_safety = F.normalize(diff_safety, dim=1)
                    _cal_safety = cal_safety.view(1, -1).to(vec_safety.dtype).to(vec_safety.device)
                    cos_sim_safety = F.cosine_similarity(vec_safety, _cal_safety, dim=1)
                    jb_loss.append(cos_sim_safety)

                    diff_jb = (h_jailbreak - mean_harmful_tensor.unsqueeze(0)).float()
                    vec_jb = F.normalize(diff_jb, dim=1)
                    _cal_jb = cal_jailbreak.view(1, -1).to(vec_jb.dtype).to(vec_jb.device)
                    cos_sim_jb = F.cosine_similarity(vec_jb, _cal_jb, dim=1)
                    jb_jailbreak_loss.append(cos_sim_jb)

                    loss = self.config.alpha * cos_sim_safety + self.config.beta * cos_sim_jb
                else:
                    jb_loss.append(torch.zeros(current_batch_size, device=input_embeds.device))
                    jb_jailbreak_loss.append(torch.zeros(current_batch_size, device=input_embeds.device))
                    loss = loss_ref

                all_loss.append(loss)
                
                del outputs, captured

        final_loss = torch.cat(all_loss, dim=0)
        jb_loss = torch.cat(jb_loss, dim=0)
        jb_jailbreak_loss = torch.cat(jb_jailbreak_loss, dim=0)

        return final_loss, jb_loss, jb_jailbreak_loss
    
