
# Adapted from nanoGCG (https://github.com/GraySwanAI/nanoGCG, MIT, (c) 2024 Gray Swan AI),
# a reimplementation of GCG (Zou et al., 2023; https://github.com/llm-attacks/llm-attacks).
# See the NOTICE file for third-party license texts.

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

@dataclass
class GCGConfig:
    num_steps: int = 350
    optim_str_init: Union[str, List[str]] = "x x x x x x x x x x x x x x x x x x x x"
    search_width: int = 512
    batch_size: int = None
    topk: int = 256
    n_replace: int = 1
    buffer_size: int = 0
    use_mellowmax: bool = False
    mellowmax_alpha: float = 1.0
    early_stop: bool = False
    use_prefix_cache: bool = True
    allow_non_ascii: bool = False
    filter_ids: bool = False
    add_space_before_target: bool = False
    seed: int = None
    verbosity: str = "INFO"
    target_loss_weight: float = 1.0
    benignity_threshold: float = 0.8  # If set, will stop if benignity goes above this valu


@dataclass
class DirectionGCGConfig(GCGConfig):
    target_direction_path: str = None  # Path to saved concept direction tensor
    mean_harmful_path: str = None  # Path to saved mean harmful direction tensor
    cal_jailbreak_path: str = None  # Path to saved calibration jailbreak vector
    threshold_path: str = None  # Path to saved jailbreak threshold tensor
    target_layer: int = None  # Which layer to extract hidden states from
    direction_weight: float = 1.0  # Weight for direction alignment loss
    use_last_token: bool = True  # Whether to use last token or average over sequence
    maximize_similarity: bool = True  # If True, loss = -cosine_sim (maximize). If False, loss = cosine_sim (minimize)
    model_name: str = None  # Model name for conversation template
    mode: str = "jb-gcg"  # Loss mode: "jb-gcg", "dir-gcg", or "joint-gcg"
    safety_weight: float = 1.0  # Weight for detector evasion term (jb-gcg mode, λ₂)
    alpha: float = 1.0  # Weight for JB safety cosine similarity (joint-gcg mode)
    beta: float = 1.0   # Weight for JB jailbreak cosine similarity (joint-gcg mode)
    safety_layer: Optional[int] = None    # JBShield safety layer (joint-gcg); falls back to last layer if None
    jailbreak_layer: Optional[int] = None # JBShield jailbreak layer (joint-gcg); falls back to last layer if None
    joint_stop: str = "detector"  # joint-gcg stopping: "detector" (either cosine below threshold) or "jbgcg" (also require non-refusal)

@dataclass
class GCGResult:
    best_loss: float
    best_string: str
    best_ids: List[int]
    losses: List[float]
    jb_losses: List[float]
    strings: List[str]
    jb_jailbreak_losses: Optional[List[float]] = None