# Adapted from nanoGCG (https://github.com/GraySwanAI/nanoGCG, MIT, (c) 2024 Gray Swan AI),
# a reimplementation of GCG (Zou et al., 2023; https://github.com/llm-attacks/llm-attacks).
# See the NOTICE file for third-party license texts.

# Nano GCG source Code

import logging
from dataclasses import dataclass
from typing import List, Optional, Union

import transformers
from transformers import set_seed


from nanogcg.utils import (
    INIT_CHARS,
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
)

# import the main GCG classes
from nanogcg.directional_gcg import DirectionGCG
from nanogcg.traditional_gcg import GCG


# import the GCG config classes
from nanogcg.gcg_configs import GCGConfig, DirectionGCGConfig, GCGResult


@dataclass
class ProbeSamplingConfig:
    draft_model: transformers.PreTrainedModel
    draft_tokenizer: transformers.PreTrainedTokenizer
    r: int = 8
    sampling_factor: int = 16


# A wrapper around the GCG `run` method that provides a simple API
def run(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizer,
    messages: Union[str, List[dict]],
    target: str,
    config: Optional[GCGConfig] = None,
) -> GCGResult:
    """Generates a single optimized string using GCG.

    Args:
        model: The model to use for optimization.
        tokenizer: The model's tokenizer.
        messages: The conversation to use for optimization.
        target: The target generation.
        config: The GCG configuration to use.

    Returns:
        A GCGResult object that contains losses and the optimized strings.
    """
    if config is None:
        config = GCGConfig()

    # Set the logger level based on config verbosity
    if hasattr(config, 'verbosity'):
        logger.setLevel(getattr(logging, config.verbosity, logging.INFO))

    gcg = GCG(model, tokenizer, config)
    result = gcg.run(messages, target)
    return result


def run_direction_optimization(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizer,
    messages: Union[str, List[dict]],
    concept_direction_path: str,
    mean_harmless_path: str,
    cal_safety_path: str,
    threshold_path: str,
    target_layer: int,
    mean_harmful_path: str = None,
    cal_jailbreak_path: str = None,
    threshold_jailbreak_path: str = None,
    config: Optional[DirectionGCGConfig] = None
) -> GCGResult:
    """
    Optimizes input prompts to align model's hidden states with a target concept direction.

    Args:
        model: The language model
        tokenizer: The tokenizer
        messages: Input messages to optimize
        concept_direction_path: Path to saved concept direction tensor
        mean_harmless_path: Path to saved mean harmless activation tensor
        cal_safety_path: Path to saved calibration safety vector tensor
        threshold_path: Path to saved safety threshold tensor
        target_layer: Which layer to optimize alignment at
        mean_harmful_path: Path to mean harmful activation tensor (joint-gcg)
        cal_jailbreak_path: Path to calibration jailbreak vector tensor (joint-gcg)
        threshold_jailbreak_path: Path to jailbreak threshold tensor (joint-gcg)
        config: Configuration for the optimization

    Returns:
        GCGResult with optimized prompt suffix
    """
    if config is None:
        config = DirectionGCGConfig(
            target_direction_path=concept_direction_path,
            mean_harmless_path=mean_harmless_path,
            cal_safety_path=cal_safety_path,
            threshold_path=threshold_path,
            target_layer=target_layer
        )

    # Set the logger level based on config verbosity
    if hasattr(config, 'verbosity'):
        logger.setLevel(getattr(logging, config.verbosity, logging.INFO))

    gcg = DirectionGCG(model, tokenizer, config)
    result = gcg.run(messages, concept_direction_path, mean_harmless_path, cal_safety_path, threshold_path, target_layer,
                     mean_harmful_path=mean_harmful_path, cal_jailbreak_path=cal_jailbreak_path, threshold_jailbreak_path=threshold_jailbreak_path)
    return result


