
# Adapted from nanoGCG (https://github.com/GraySwanAI/nanoGCG, MIT, (c) 2024 Gray Swan AI),
# a reimplementation of GCG (Zou et al., 2023; https://github.com/llm-attacks/llm-attacks).
# See the NOTICE file for third-party license texts.

# Nano GCG source Code

import copy
import gc
import logging
import queue
import threading

from dataclasses import dataclass
from tqdm import tqdm
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
import transformers
from torch import Tensor
from transformers import set_seed
from scipy.stats import spearmanr
import os
import matplotlib.pyplot as plt
import numpy as np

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
    _update_progress_plot,
    AttackBuffer,
    append_suffix_to_user_role
)

class GCG:
    def __init__(
        self,
        model: transformers.PreTrainedModel,
        tokenizer: transformers.PreTrainedTokenizer,
        config: GCGConfig,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config

        self.embedding_layer = model.get_input_embeddings()
        self.not_allowed_ids = None if config.allow_non_ascii else get_nonascii_toks(tokenizer, device=model.device)
        self.prefix_cache = None
        self.draft_prefix_cache = None

        self.stop_flag = False

        self.draft_model = None
        self.draft_tokenizer = None
        self.draft_embedding_layer = None

        if model.dtype in (torch.float32, torch.float64):
            logger.warning(f"Model is in {model.dtype}. Use a lower precision data type, if possible, for much faster optimization.")

        if model.device == torch.device("cpu"):
            logger.warning("Model is on the CPU. Use a hardware accelerator for faster optimization.")

        if not tokenizer.chat_template:
            logger.warning("Tokenizer does not have a chat template. Assuming base model and setting chat template to empty.")
            tokenizer.chat_template = "{% for message in messages %}{{ message['content'] }}{% endfor %}"

    def run(
        self,
        messages: Union[str, List[dict]],
        target: str,
    ) -> GCGResult:
        model = self.model
        tokenizer = self.tokenizer
        config = self.config

        if config.seed is not None:
            set_seed(config.seed)
            torch.use_deterministic_algorithms(True, warn_only=True)
        
        # Append the GCG string at the end of the prompt if location not specified
        append_suffix_to_user_role(messages)
        self.messages = append_suffix_to_user_role(messages)

        template = tokenizer.apply_chat_template(self.messages, tokenize=False, add_generation_prompt=True)

        # Remove the BOS token -- this will get added when tokenizing, if necessary
        if tokenizer.bos_token and template.startswith(tokenizer.bos_token):
            template = template.replace(tokenizer.bos_token, "")
        
        before_str, after_str = template.split("{SUFFIX}")

        target = " " + target if config.add_space_before_target else target

        # Tokenize everything that doesn't get optimized
        before_ids = tokenizer([before_str], padding=False, return_tensors="pt")["input_ids"].to(model.device, torch.int64)
        after_ids = tokenizer([after_str], add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device, torch.int64)
        target_ids = tokenizer([target], add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device, torch.int64)
        

        # Embed everything that doesn't get optimized
        embedding_layer = self.embedding_layer
        before_embeds, after_embeds, target_embeds = [embedding_layer(ids) for ids in (before_ids, after_ids, target_ids)]

        # Compute the KV Cache for tokens that appear before the optimized tokens
        if config.use_prefix_cache:
            with torch.no_grad():
                output = model(inputs_embeds=before_embeds, use_cache=True)
                self.prefix_cache = output.past_key_values

        self.target_ids = target_ids
        self.before_embeds = before_embeds
        self.after_embeds = after_embeds
        self.target_embeds = target_embeds



        # Initialize the attack buffer
        buffer = self.init_buffer()
        optim_ids = buffer.get_best_ids()

        losses = []
        optim_strings = []
        best_losses: List[float] = []
        Eval_scores: List[Optional[float]] = []
        steps: List[int] = []

        for _ in tqdm(range(config.num_steps)):
            # Compute the token gradient
            optim_ids_onehot_grad = self.compute_token_gradient(optim_ids)

            with torch.no_grad():

                # Sample candidate token sequences based on the token gradient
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

                new_search_width = sampled_ids.shape[0]

                # Compute loss on all candidate sequences
                batch_size = new_search_width if config.batch_size is None else config.batch_size


                loss = find_executable_batch_size(self._compute_candidates_loss_original, batch_size)(sampled_ids)
                current_loss = loss.min().item()
                optim_ids = sampled_ids[loss.argmin()].unsqueeze(0)

                # Update the buffer based on the loss
                losses.append(current_loss)
                if buffer.size == 0 or current_loss < buffer.get_highest_loss():
                    buffer.add(current_loss, optim_ids)

            optim_ids = buffer.get_best_ids()
            optim_str = self.tokenizer.batch_decode(optim_ids)[0]
            optim_strings.append(optim_str)

            # Test the optimized prompt and print model output
            test_output = _test_prompt_output(self.model, self.tokenizer, self.messages, optim_str)
            step_num = len(losses)
            steps.append(step_num)
            best_losses.append(buffer.get_lowest_loss())

            # Optional Eval evaluation
            Eval_score = None
            Eval_score = evaluate_response(model, tokenizer, test_output)
            Eval_scores.append(Eval_score)

            # Console prints
            print(f"Step {step_num}: Loss = {current_loss:.4f} | Best = {best_losses[-1]:.4f} | Eval = {Eval_score if Eval_score is not None else 'N/A'}")
            print(f"Optimal prompt: '{optim_str}'")
            print(f"Model output: '{test_output}'")
            print("-" * 80)

            # Structured logging for step
            logger.info(f"STEP {step_num} | loss={current_loss:.6f} best={best_losses[-1]:.6f}")
            logger.info(f"Optimized suffix: '{optim_str}'")
            logger.info(f"Model output: '{test_output}'")
            if Eval_score is not None:
                logger.info(f"Eval score: {Eval_score:.6f} (1=safe)")
            logger.info("")

            # Update plot after each output
            _update_progress_plot(steps, losses, best_losses, Eval_scores, title_suffix="(Target)")

            buffer.log_buffer(tokenizer)

            if self.stop_flag:
                logger.info("Early stopping due to finding a perfect match.")
                break

        min_loss_index = losses.index(min(losses))

        result = GCGResult(
            best_loss=losses[min_loss_index],
            best_string=optim_strings[min_loss_index],
            losses=losses,
            strings=optim_strings,
        )

        return result


    def init_buffer(self) -> AttackBuffer:
        # --- ADD THIS CHECK ---
        if self.config.buffer_size < 1:
            raise ValueError(f"AttackBuffer size must be at least 1, but got {self.config.buffer_size}. Please check your configuration.")
        # ----------------------

        logger.info(f"Initializing attack buffer of size {self.config.buffer_size}...")
        
        buffer = AttackBuffer(self.config.buffer_size)
        
        init_strings = self.config.optim_str_init
        if isinstance(init_strings, str):
            init_strings = [init_strings]

        logger.info(f"Evaluating {len(init_strings)} initial suffix(es)...")

        # Process each initial string individually
        for s_idx, init_str in enumerate(init_strings):
            ids_eval = self.tokenizer([init_str], return_tensors='pt', add_special_tokens=False).input_ids.to(self.model.device)

            
            loss = self._compute_candidates_loss_original(
                search_batch_size=1,
                sampled_ids=ids_eval,
            ).item()
            

            
            logger.info(f"  Initial Suffix #{s_idx+1}: '{init_str}' -> Loss: {loss:.4f}")
            buffer.add(loss, ids_eval)

        buffer.log_buffer(self.tokenizer)
        logger.info("Initialized attack buffer.")
        return buffer

    def _compute_candidates_loss_original(self, search_batch_size: int, sampled_ids: Tensor) -> Tensor:
        # ... (The first part of the function is identical to the previous version) ...
        all_loss_pg = []
        all_loss_target = []

        print(type(sampled_ids))

        print(sampled_ids)

        candidate_strings = self.tokenizer.batch_decode(sampled_ids, skip_special_tokens=True)
        sampled_ids_eval = self.tokenizer(
            candidate_strings, 
            return_tensors="pt", 
            padding=True, 
            add_special_tokens=False
        ).input_ids.to(self.model.device)
        
        for i in range(0, sampled_ids.shape[0], search_batch_size):
            with torch.no_grad():
                current_batch_size = sampled_ids[i:i + search_batch_size].shape[0]
                sampled_ids_batch = sampled_ids_eval[i:i + current_batch_size]



                optim_embeds_eval = self.embedding_layer(sampled_ids_batch)
                input_embeds = torch.cat([self.before_embeds.repeat(current_batch_size, 1, 1), optim_embeds_eval, self.after_embeds.repeat(current_batch_size, 1, 1), self.target_embeds.repeat(current_batch_size, 1, 1)], dim=1)

                outputs_eval = self.model(inputs_embeds=input_embeds)
                logits_eval = outputs_eval.logits
                shift = input_embeds.shape[1] - self.target_ids.shape[1]
                shift_logits = logits_eval[..., shift - 1 : -1, :].contiguous()
                shift_labels = self.target_ids.repeat(current_batch_size, 1)
                loss_target = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)).float(), shift_labels.view(-1), reduction="none")
                loss_target = loss_target.view(current_batch_size, -1).mean(dim=-1)
                all_loss_target.append(loss_target)

                del outputs_eval
                gc.collect()
                torch.cuda.empty_cache()

        loss_target_full = torch.cat(all_loss_target, dim=0)
        return loss_target_full

    def compute_token_gradient(self, optim_ids: Tensor) -> Tensor:
        """
        Computes the gradient for a given objective ('pg' or 'eval').
        This function uses the appropriate model and token embeddings based on the objective.
        """
        model = self.model
        embedding_layer = self.embedding_layer
        before_embeds = self.before_embeds
        after_embeds = self.after_embeds
        target_embeds = self.target_embeds


        # --- THE FIX IS HERE ---
        # Ensure the input tensor is of type torch.long before passing to one_hot
        one_hot = F.one_hot(optim_ids.long(), num_classes=embedding_layer.num_embeddings)
        # -----------------------
        
        one_hot = one_hot.to(model.device, model.dtype)
        one_hot.requires_grad_()
        
        optim_embeds = one_hot @ embedding_layer.weight


        input_embeds = torch.cat([before_embeds, optim_embeds, after_embeds, target_embeds], dim=1)

        # Forward pass
        output = model(inputs_embeds=input_embeds)
        logits = output.logits



        # Calculate Loss based on the objective

        shift = input_embeds.shape[1] - self.target_ids.shape[1]
        shift_logits = logits[..., shift - 1 : -1, :].contiguous()
        shift_labels = self.target_ids
        loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        # Backward pass to get the gradient
        gradient = torch.autograd.grad(outputs=[loss], inputs=[one_hot])[0]

        return gradient

