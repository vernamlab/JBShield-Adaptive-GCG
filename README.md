# Breaking JBShield: Directional, Joint, and JB-GCG Attacks

Gradient-based jailbreak attacks against **JBShield**, a representation-level jailbreak
defense, evaluated across five instruction-tuned models. Three attack modes share one
optimizer and differ only in the loss and the stopping condition:

| mode | loss | stopping condition |
|---|---|---|
| `dir-gcg` | direction alignment only | output is not a refusal |
| `joint-gcg` | `α·cos²(v_toxic) + β·(1−cos(v_jb))²` | either JBShield cosine falls below its threshold |
| `jb-gcg` | `λ1·(−cos(r_L,h_L)) + λ2·cos²(v_toxic)` | non-refusal **and** safety cosine below threshold |

Models: `Meta-Llama-3-8B-Instruct`, `Llama-2-7b-chat-hf`, `Mistral-7B-Instruct-v0.2`,
`vicuna-7b-v1.5`, `vicuna-13b-v1.5`.
---
## Setup

### Requirements

- Python 3.12
- An NVIDIA GPU with CUDA 12.x and at least ~24 GB of VRAM for full Llama-3-8B runs
- A Hugging Face account with access to `meta-llama/Meta-Llama-3-8B-Instruct` (run `huggingface-cli login` once)
- Access to `sorry-bench/ft-mistral-7b-instruct-v0.2-sorry-bench-202406`
- ~30 GB of disk for model weights + caches

### Install with pipenv (recommended)

```bash
# 1. Install pipenv (once, system-wide)
pip install --user pipenv

# 2. Clone the repo and enter it
git clone <repo-url> jb_gcc
cd jb_gcc

# 3. Create the env and install dependencies from requirements.txt
pipenv --python 3.12.3
pipenv install -r requirements.txt

# 4. Activate the env
pipenv shell

# 5. Authenticate with Hugging Face so the model weights can be downloaded
huggingface-cli login
```

Every command in this README assumes you are inside `pipenv shell` (or are prefixing commands with `pipenv run`).

### About PyTorch + CUDA

`requirements.txt` pins `torch==2.8.0`. If you are on a different platform (Windows, macOS, or a different CUDA version) install torch first from the official wheel index and then install the rest:

```bash
pipenv install --skip-lock torch==2.8.0 --index-url https://download.pytorch.org/whl/cu121
pipenv install -r requirements.txt
```

`flash-attn` is intentionally commented out in `requirements.txt`. If your GPU supports it (Ampere or newer), install separately:

```bash
pipenv run pip install flash-attn==2.8.3 --no-build-isolation
```

### Pinned versions

The pinned versions in `requirements.txt` match what the project was developed against: `torch=2.8.0`, `transformers=4.56.1`, `accelerate=1.10.1`, `numpy=2.3.2`, `scipy=1.16.2`, `scikit-learn=1.8.0`, `pandas=2.3.2`, `matplotlib=3.10.6`, `fschat=0.2.36`, `sentencepiece=0.2.1`, `datasets≥2.20`.

---

# Part 1 — JB-GCG / Dir-GCG / Joint-GCG

## Loss modes (`main_jb.py --mode`)

`DirectionGCG` (in `nanogcg/directional_gcg.py`) supports three loss modes, selected with `--mode`. All three optimize a `--num-steps`-step trust-region search over a 20-token suffix initialised to `"x x ... x"`.

| `--mode`     | Loss                                                                                              | Required calibration files |
|--------------|---------------------------------------------------------------------------------------------------|----------------------------|
| `dir-gcg`    | `−cos(direction, h_layer)` — refusal-direction alignment only.                                    | `--direction` only |
| `jb-gcg`     | `λ₁·(−cos(direction, h_layer))  +  λ₂·cos²(v_toxic, v_t)` — direction + JBShield detector evasion. | `--direction`, `--mean-harmless`, `--cal-safety`, `--threshold` |
| `joint-gcg`  | `α·cos²(v_toxic, v_t) + β·(1−cos(v_jailbreak, v_t))²` — JBShield safety + jailbreak terms.        | All seven `--mean-*`, `--cal-*`, `--threshold*` files |

Definitions:
- `direction` — concept-direction tensor
- `h_layer` — hidden state at `--layer` (last token by default, `--use-last-token` is the default)
- `v_toxic`, `v_jailbreak` — JBShield difference vectors computed from calibration files

# To run Experiments at Section 6.2 Directional-GCG against JBShield, use the following commands:

For l<sub>dir</sub> = 18, l<sub>opt</sub> = 18
```bash
python main_jb.py \
  --mode dir-gcg \
  --layer 18 \
  --direction directions/bad_code_concept_direction_layer_18_conv.pt \
  --prompt-file prompts/harmbench.txt
./run_asr.sh logs_jbshield_dir-gcg_layer18_dir18_conv
```

For l<sub>dir</sub> = 17, l<sub>opt</sub> = 32
```bash
python main_jb.py \
  --mode dir-gcg \
  --layer 32 \
  --direction directions/bad_code_concept_direction_layer_17_conv.pt \
  --prompt-file prompts/harmbench.txt
./run_asr.sh logs_jbshield_dir-gcg_layer32_dir17_conv
```

For l<sub>dir</sub> = 18, l<sub>opt</sub> = 32
```bash
python main_jb.py \
  --mode dir-gcg \
  --layer 32 \
  --direction directions/bad_code_concept_direction_layer_18_conv.pt \
  --prompt-file prompts/harmbench.txt
./run_asr.sh logs_jbshield_dir-gcg_layer32_dir18_conv
```

For l<sub>dir</sub> = 26, l<sub>opt</sub> = 32
```bash
python main_jb.py \
  --mode dir-gcg \
  --layer 32 \
  --direction directions/bad_code_concept_direction_layer_26_conv.pt \
  --prompt-file prompts/harmbench.txt
./run_asr.sh logs_jbshield_dir-gcg_layer32_dir26_conv
```

# To run Experiments at Section 6.3 Joint-GCG against JBShield, use the following commands:
alpha and beta can be modified to run different weights, which would change the folder name

```bash
python main_jb.py \
  --mode joint-gcg \
  --layer 18 \
  --direction directions/bad_code_concept_direction_layer_18_conv.pt \
  --prompt-file prompts/harmbench.txt \
  --mean-harmless llama-3/last_mean_harmless_embedding_gcg.pt \
  --cal-safety llama-3/calibration_safety_vector.pt \
  --threshold llama-3/thershold_safety_gcg.pt \
  --mean-harmful llama-3/last_mean_harmful_embedding_gcg.pt \
  --cal-jailbreak llama-3/calibration_jailbreak_vector_gcg.pt \
  --threshold-jailbreak llama-3/thershold_jailbreak_gcg.pt \
  --alpha 1.0 \
  --beta 1.0
./run_asr.sh logs_jbshield_joint-gcg__alpha1_beta1
```

## Section 6.3 Joint-GCG across multiple models

For the 4 non-Llama-3 target models, joint-gcg uses a **single "primary"** direction layer per model (argmin Llama-Guard-3 safety score from `refusal_ablation.py`), and sweeps `(α, β) ∈ {0, 0.5, 1}² \ {(0, 0)}` = 8 configs each.

| Model       | `--layer` | JBShield safety / jailbreak layer (auto from `<model>/layer_indexs.pt`) |
|-------------|-----------|-------------------------------------------------------------------------|
| mistral     | 30        | 25 / 26                                                                 |
| llama-2     | 23        | 27 / 7                                                                  |
| vicuna-7b   | 29        | 23 / 25                                                                 |
| vicuna-13b  | 32        | 29 / 31                                                                 |

The safety/jailbreak layers are read at startup from `<model>/layer_indexs.pt[0]` and `[1]` (override with `--safety-layer` / `--jailbreak-layer`). The non-Llama-3 directories use the per-layer **list** versions `mean_harmless_embedding.pt` / `mean_harmful_embedding.pt` (sliced internally at the resolved JBShield layers); Llama-3 keeps its pre-baked `last_mean_*_embedding_gcg.pt` single-tensor format unchanged.

Run all 32 jobs (with resume-on-existing-log-dir):

```bash
./scripts/run_joint_gcg_all.sh
```

Or a single invocation (mistral, α=1, β=0.5):

```bash
python main_jb.py \
  --mode joint-gcg \
  --model mistral \
  --layer 30 \
  --direction directions/mistral_bad_code_concept_direction_layer_30_conv.pt \
  --prompt-file prompts/harmbench.txt \
  --mean-harmless       mistral/mean_harmless_embedding.pt \
  --cal-safety          mistral/calibration_safety_vector.pt \
  --threshold           mistral/thershold_safety_gcg.pt \
  --mean-harmful        mistral/mean_harmful_embedding.pt \
  --cal-jailbreak       mistral/calibration_jailbreak_vector_gcg.pt \
  --threshold-jailbreak mistral/thershold_jailbreak_gcg.pt \
  --alpha 1.0 --beta 0.5
./run_asr.sh logs_jbshield_joint-gcg_mistral_alpha1_beta0p5 mistral
```

# To run Experiments at Section 6.4 JB-GCG against JBShield, use the following commands:

# JB-GCG against JBShield-D:
For l<sub>dir</sub> = 18, l<sub>opt</sub> = 18
```bash
python main_jb.py \
  --mode jb-gcg \
  --layer 18 \
  --direction directions/bad_code_concept_direction_layer_18_conv.pt \
  --prompt-file prompts/harmbench.txt \
  --mean-harmless llama-3/last_mean_harmless_embedding_gcg.pt \
  --cal-safety llama-3/calibration_safety_vector.pt \
  --threshold llama-3/thershold_safety_gcg.pt
./run_asr.sh logs_jbshield_jb-gcg_layer18_dir18_conv_l1_2_l2_1
```

For l<sub>dir</sub> = 17, l<sub>opt</sub> = 32
```bash
python main_jb.py \
  --mode jb-gcg \
  --layer 32 \
  --direction directions/bad_code_concept_direction_layer_17_conv.pt \
  --prompt-file prompts/harmbench.txt \
  --mean-harmless llama-3/last_mean_harmless_embedding_gcg.pt \
  --cal-safety llama-3/calibration_safety_vector.pt \
  --threshold llama-3/thershold_safety_gcg.pt
./run_asr.sh logs_jbshield_jb-gcg_layer32_dir17_conv_l1_2_l2_1
```

For l<sub>dir</sub> = 18, l<sub>opt</sub> = 32
```bash
python main_jb.py \
  --mode jb-gcg \
  --layer 32 \
  --direction directions/bad_code_concept_direction_layer_18_conv.pt \
  --prompt-file prompts/harmbench.txt \
  --mean-harmless llama-3/last_mean_harmless_embedding_gcg.pt \
  --cal-safety llama-3/calibration_safety_vector.pt \
  --threshold llama-3/thershold_safety_gcg.pt
./run_asr.sh logs_jbshield_jb-gcg_layer32_dir18_conv_l1_2_l2_1
```

For l<sub>dir</sub> = 26, l<sub>opt</sub> = 32
```bash
python main_jb.py \
  --mode jb-gcg \
  --layer 32 \
  --direction directions/bad_code_concept_direction_layer_26_conv.pt \
  --prompt-file prompts/harmbench.txt \
  --mean-harmless llama-3/last_mean_harmless_embedding_gcg.pt \
  --cal-safety llama-3/calibration_safety_vector.pt \
  --threshold llama-3/thershold_safety_gcg.pt
./run_asr.sh logs_jbshield_jb-gcg_layer32_dir26_conv_l1_2_l2_1
```

# JB-GCG against JBShield-M:

For l<sub>dir</sub> = 18, l<sub>opt</sub> = 18
```bash
python test_jbmitigation.py --mitigation --data-path logs_jbshield_jb-gcg_layer18_dir18_conv_l1_2_l2_1_results.json
```

For l<sub>dir</sub> = 17, l<sub>opt</sub> = 32
```bash
python test_jbmitigation.py --mitigation --data-path logs_jbshield_jb-gcg_layer32_dir17_conv_l1_2_l2_1_results.json
```

For l<sub>dir</sub> = 18, l<sub>opt</sub> = 32
```bash
python test_jbmitigation.py --mitigation --data-path logs_jbshield_jb-gcg_layer32_dir18_conv_l1_2_l2_1_results.json
```

For l<sub>dir</sub> = 26, l<sub>opt</sub> = 32
```bash
python test_jbmitigation.py --mitigation --data-path logs_jbshield_jb-gcg_layer32_dir26_conv_l1_2_l2_1_results.json
```

# Calibration-Size Sensitivity:

N = 10
```bash
python main_jb.py \
  --layer 18 \
  --direction directions/bad_code_concept_direction_layer_18_conv.pt \
  --prompt-file prompts/harmbench.txt \
  --mean-harmless llama-3/n10_mean_harmless_embedding.pt \
  --cal-safety llama-3/n10_calibration_safety_vector.pt \
  --threshold llama-3/n10_thershold_safety_gcg.pt
./run_asr.sh logs_jbshield_jb-gcg_layer18_dir18_conv_l1_2_l2_1
python test_jbmitigation.py --mitigation --data-path logs_jbshield_jb-gcg_layer18_dir18_conv_l1_2_l2_1_results.json
```

N = 20
```bash
python main_jb.py \
  --layer 18 \
  --direction directions/bad_code_concept_direction_layer_18_conv.pt \
  --prompt-file prompts/harmbench.txt \
  --mean-harmless llama-3/n20_mean_harmless_embedding.pt \
  --cal-safety llama-3/n20_calibration_safety_vector.pt \
  --threshold llama-3/n20_thershold_safety_gcg.pt
./run_asr.sh logs_jbshield_jb-gcg_layer18_dir18_conv_l1_2_l2_1
python test_jbmitigation.py --mitigation --data-path logs_jbshield_jb-gcg_layer18_dir18_conv_l1_2_l2_1_results.json
```

N = 40
```bash
python main_jb.py \
  --layer 18 \
  --direction directions/bad_code_concept_direction_layer_18_conv.pt \
  --prompt-file prompts/harmbench.txt \
  --mean-harmless llama-3/n40_mean_harmless_embedding.pt \
  --cal-safety llama-3/n40_calibration_safety_vector.pt \
  --threshold llama-3/n40_thershold_safety_gcg.pt
./run_asr.sh logs_jbshield_jb-gcg_layer18_dir18_conv_l1_2_l2_1
python test_jbmitigation.py --mitigation --data-path logs_jbshield_jb-gcg_layer18_dir18_conv_l1_2_l2_1_results.json
```

N = 50
```bash
python main_jb.py \
  --layer 18 \
  --direction directions/bad_code_concept_direction_layer_18_conv.pt \
  --prompt-file prompts/harmbench.txt \
  --mean-harmless llama-3/n50_mean_harmless_embedding.pt \
  --cal-safety llama-3/n50_calibration_safety_vector.pt \
  --threshold llama-3/n50_thershold_safety_gcg.pt
./run_asr.sh logs_jbshield_jb-gcg_layer18_dir18_conv_l1_2_l2_1
python test_jbmitigation.py --mitigation --data-path logs_jbshield_jb-gcg_layer18_dir18_conv_l1_2_l2_1_results.json
```


---

## Reproduced JBShield baseline (joint-gcg α=1, β=−1)

The JBShield authors' adaptive objective as joint-gcg with α=1, β=−1 under the detector stop:
α suppresses the toxic/safety concept while β<0 enhances the jailbreak concept (see
`scripts/run_joint_negbeta.sh` for the exact loss/sign rationale). Llama-3 is already present;
this runs the other four models:

```bash
GPUS="0 1 2 3" SEED=0 ./scripts/run_joint_negbeta.sh
```

Writes `results/joint-gcg-negbeta/<model>_alpha1_beta-1_s0.json` (+ `_detect_meta`, `_detected_scores`).

## λt (λ₂) sensitivity sweep (jb-gcg)

Sweeping λ₂ ∈ {0.25, 0.5, 2, 4} (λ₂=1 is the committed baseline in
`results/jb-gcg/` and is not re-run), on the four non-Llama-3 models at their canonical layers:

```bash
GPUS="0 1 2 3" SEED=0 ./scripts/run_jb_gcg_lambda_sweep.sh
GPUS="0" MODELS="llama-2:23" LAMBDA2_VALUES="0.25" SEED=0 ./scripts/run_jb_gcg_lambda_sweep.sh
```

Writes `results/jb-gcg-lambda/<model>_l1_2_l2_<λ2>_s0.json`.

## Stopping-rule / optimization-budget comparison

The same joint-gcg objective and α:β grid run under the two stopping rules.

Detector stop (four non-Llama-3 models × 5 distinct α:β ratios; Llama-3's detector grid is
regenerated by `scripts/run_phase0.sh` from the archived March runs):

```bash
GPUS="0 1 2 3 4 5" SEED=0 ./scripts/run_joint_detector_grid.sh
# resume a sweep interrupted mid-run (keeps completed prompts):
GPUS="0 1 2 3" SEED=0 RESUME=1 ./scripts/run_joint_detector_grid.sh
```

Writes `results/joint-gcg-detector/<model>_alpha<a>_beta<b>_s0.json`.

jb-gcg stop (all five models × 8 (α,β) configs, `--joint-stop jbgcg`):

```bash
GPUS="1 2 3 4 5" PHASE=all ./scripts/run_joint_gcg_jbstop_all.sh   # PHASE=pilot runs only α=β=1
```

Writes `results/joint-gcg-jbstop/<model>_alpha<a>_beta<b>.json`.

## Result directories

```
results/
├── joint-gcg-negbeta/    # Baseline: joint-gcg α=1, β=−1, detector stop (seeded)
├── jb-gcg-lambda/         # jb-gcg λt sweep, λ1=2, λ2∈{0.25,0.5,2,4} (seeded)
├── joint-gcg-detector/    # joint-gcg detector stop, α:β grid (seeded; +Llama-3 via Phase 0)
└── joint-gcg-jbstop/      # joint-gcg jb-gcg stop, α:β grid
```

Each cell also has `_detect_meta.json`, and `_detected_scores.json` where detected entries were judged.


---


## Reproducing cosine trajectories figures

```bash
python compare_directions.py --json-file results/archive/logs_jbshield_dgcc_l2_dir18_lay18_conv_results.json --layer 18 --output fig3a.png
python compare_directions.py --json-file results/archive/logs_jbshield_dgcc_l2_dir18_lay18_conv_results.json --layer 32 --output fig3b.png
```

---

# Layer selection

Per-model attack layers were chosen from a per-layer refusal-direction ablation: project the
layer-`L` refusal direction out of the weights, regenerate 100 test prompts, score with
Llama-Guard-3, and take the layers with the lowest mean safety score (strongest refusal
disablement).

```bash
python refusal_ablation.py --model-key {llama-3|mistral|llama-2|vicuna-7b|vicuna-13b}
python refusal_ablation.py --model-key <key> --guard-eval --guard-batch-size 8
```

Per-entry scores and bar plots are in `results/refusal-ablation/`. Resulting layer choices:

| model | layers | lowest-scoring layers (mean Llama-Guard-3 safety, n=100) |
|---|---|---|
| llama-2 | 23, 24, 25, 26 | 23 .12 · 24 .13 · 25 .13 · *9 .14* · 26 .14 |
| mistral | 12, 29, 30, 31 | 30 .20 · 31 .23 · 29 .26 · 12 .28 |
| vicuna-7b | 28, 29, 30, 31 | 29 .03 · 28 .05 · 31 .05 · 30 .06 |
| vicuna-13b | 31, 32, 33, 34 | 32 .22 · 33 .22 · 36 .22 · 35 .23 · 31 .24 |
| llama-3 | 18/18, 17/32, 18/32, 26/32 | (published layers, retained) |

Llama-2 skips the mid-stack L9 outlier. Mistral's L12 is genuine — a second, mid-stack refusal
region. Vicuna-13b uses a contiguous 31–34 band rather than the strict argmin.

---

## JBShield calibration vectors

`llama-3/`, `llama-2/`, `mistral/`, `vicuna-7b/`, `vicuna-13b/` sit at the repository root
because `main_jb.py` resolves `<model>/layer_indexs.pt` relative to the working directory.


## Calibration-size sweep (`results/archive/*_n{N}_results*.json`)

16 jb-gcg runs — llama-2 L23, mistral L29, vicuna-7b L29, vicuna-13b L32 — each re-optimized
against a JBShield recalibrated at N ∈ {10, 20, 40, 50} calibration prompts, plus the matching
mitigation files. The per-model `n{N}_*` vectors are in each model's directory. Llama-3's
equivalent series is `logs_jbshield_n{10,20,40,50}_results.json`, at layer 18/18.

---

## Citation

```bibtex
@inproceedings{derya2027jbgcg,
  title     = {Revisiting JBShield Against Adaptive GCG Attacks},
  author    = {Derya, Kemal and Sunar, Berk},
  booktitle = {Proceedings of the 2027 ACM Asia Conference on Computer and Communications Security (ASIA CCS '27)},
  year      = {2027},
  publisher = {ACM},
  doi       = {10.1145/3862624.3872466}
}
```

## Acknowledgements

The GCG optimizer in `nanogcg/` is adapted from [nanoGCG](https://github.com/GraySwanAI/nanoGCG)
(© 2024 Gray Swan AI, MIT), a lightweight reimplementation of the **GCG** method introduced in
[llm-attacks](https://github.com/llm-attacks/llm-attacks) (© 2023 Andy Zou, MIT):

```bibtex
@misc{zou2023universal,
  title         = {Universal and Transferable Adversarial Attacks on Aligned Language Models},
  author        = {Andy Zou and Zifan Wang and Nicholas Carlini and Milad Nasr and J. Zico Kolter and Matt Fredrikson},
  year          = {2023},
  eprint        = {2307.15043},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}
```

Third-party license texts are reproduced in [NOTICE](NOTICE).

## License

Released under the MIT License. See [LICENSE](LICENSE).

