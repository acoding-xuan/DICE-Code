# DICE: Direct Item Choice Estimation

Code for **[Decision-Native Recommendation with Large Language Models](https://arxiv.org/abs/2610.34124)** (Liu et al., 2026).

DICE replaces answer-token generation with a probability distribution over a supplied candidate set. Each candidate gets an isolated path through a shared LLM backbone: `history + question + one candidate`. The final non-padding hidden state feeds a LayerNorm and a shared scalar head, and softmax is computed only over the real candidates in that request. No answer tokens are decoded and no candidate position encoding is used.

`--set-head none` gives **DICE-I**: candidates are scored independently. `--set-head attention` gives **DICE-S**: a masked, position-free set-attention head adds a set-aware residual to the DICE-I logits. Both are permutation equivariant; DICE-I additionally satisfies IIA over the original candidates.

This release contains the method implementation, its training/inference/evaluation entry points, the exact data and tokenization helpers they depend on, and one dataset (LastFM). It contains no trained weights, no predictions, no logs, no experiment reports, and no infrastructure configuration. Download `Qwen/Qwen3-0.6B` separately to use the defaults shown below.

## Layout

```text
src/dice_choice/    model, objectives, adapters, checkpoints, inference, calibration
legacy_pipeline/        strict JSONL schema, exact token construction, complete-question packing
scripts/                training, prediction, and evaluation entry points
data/lastfm/raw/        one dataset: full train.jsonl, dev.jsonl, test.jsonl
data/lastfm/protocol/   frozen dev IDs, SHA-256 values, and the dev_monitor data view
requirements.txt        Python dependencies
LICENSE                 MIT
```

A JSONL row has `id`, `state_id`, `family_id`, `split`, `state`, `questions`, `gold`, `gold_label_kind`, and `metadata`. For this dataset, `questions.next_item` is a `choice` question with 20 `item_*` criteria and `gold.next_item` names the observed next artist. `legacy_pipeline/train_pipeline_decisions.py` validates IDs, candidate sets, targets, duplicate keys, split grouping, and complete-question packing; `legacy_pipeline/predict_toy_decisions.py` constructs the exact `State / Question type / Question / Candidate / Decision` token paths without truncation.

`data/lastfm/raw/` holds the full source train/dev/test files. `data/lastfm/protocol/full_input/` holds the `dev_monitor` training view: its `train.jsonl` and `test.jsonl` contain the corresponding training and test examples, while its `dev.jsonl` contains the 1,398 `dev_monitor` records used for epoch selection. The frozen `cal_T` and `cal_tau` IDs in `data/lastfm/protocol/manifest.json` and the matching `*.txt` lists partition all 2,767 dev examples for temperature fitting and threshold selection. The lists use the prediction-file ID convention, with a `:next_item` suffix. `data/lastfm/protocol/manifest.json` records SHA-256 values for both views and the frozen dev partition.

| File | Rows | SHA-256 |
| --- | ---: | --- |
| `data/lastfm/raw/train.jsonl` | 47,872 | `66ff8b51920bafc8252266db40f17b0db9ca44462928a1b5735bc5449ba3c48e` |
| `data/lastfm/raw/dev.jsonl` | 2,767 | `f4f8bbcdda7b39b4e1c53543dc2792a5ba7ac14a1108ff017fffc55a04e28f3a` |
| `data/lastfm/raw/test.jsonl` | 2,495 | `de3c7ac85579c51de35604557f4954c4e96f50635b35acbec95b4fd97e1c4856` |
| `data/lastfm/protocol/full_input/dev.jsonl` | 1,398 | `af1dc941054193ed4552800daac37b7b3d75648e6cfd069eb4eabebbd6be60c3` |

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/src:$PWD/legacy_pipeline:$PWD/scripts"
```

The code uses Python 3.10 or newer. Training and numerical checks require the dependencies above; distributed training requires CUDA GPUs.

The trainer and checkpoint loader instantiate `transformers.AutoModel` and `AutoTokenizer`; give `--model` a local Qwen3-0.6B directory or a model identifier available to Transformers. Set `--base-model` when a checkpoint's `manifest.json` refers to a different model location. Checkpoint v2 stores the decision head, optional LoRA or full backbone weights, tokenizer, backbone config, and a manifest with the base model fingerprint.

## Quick start

Validate the included data and run the CPU-only schema/numerical checks:

```bash
python3 legacy_pipeline/train_pipeline_decisions.py \
  --input data/lastfm/protocol/full_input --validate-only

python3 scripts/train_dice_choice.py --self-check
```

Train DICE-I with LoRA and CE on one CUDA device:

```bash
python3 scripts/train_dice_choice.py \
  --input data/lastfm/protocol/full_input --output-dir outputs/dice_i \
  --model /path/to/Qwen3-0.6B \
  --objective observed_outcome --set-head none --adapter lora --loss ce
```

For DICE-S, use `--set-head attention`. For head-only or full fine-tuning, use `--adapter none` or `--adapter full`. `--loss` also accepts `brier`, `ce_brier`, and `choice_rlcd`; CE is the canonical objective. The trainer selects the best checkpoint by dev CE, writes `outputs/dice_i/best/`, and saves raw logits as `predictions_dev.jsonl`, `predictions_calibration.jsonl`, and `predictions_test.jsonl` when those splits contain rows. Use a fresh `--output-dir` for each run.

Multi-GPU training uses the same model, objective, and checkpoint protocol:

```bash
torchrun --standalone --nproc_per_node=2 scripts/train_dice_choice_distributed.py \
  --input data/lastfm/protocol/full_input --output-dir outputs/dice_i_ddp \
  --model /path/to/Qwen3-0.6B \
  --strategy ddp --set-head none --adapter lora \
  --objective observed_outcome --loss ce --epochs 3 \
  --global-batch-questions 128 --global-microbatch-questions 8 \
  --precision bf16 --gradient-checkpointing
```

`--strategy fsdp` requires `--adapter full`. Global batch and microbatch sizes must be divisible by the world size. Each epoch writes `epoch_NNN/`, including a compact v2 checkpoint, optimizer state, RNG state, and a CPU reload probe; `summary.json` records the best dev epoch.

## Predict and evaluate

Produce logits and probabilities for a trained checkpoint:

```bash
python3 scripts/predict_dice_choice.py \
  --checkpoint outputs/dice_i/best \
  --base-model /path/to/Qwen3-0.6B \
  --input data/lastfm/protocol/full_input --output outputs/dice_i/test_predictions.jsonl \
  --split test --chunk-questions 32
```

`--split` can be repeated; omit it to predict all splits. Each prediction row carries `example_id`, `candidate_ids`, `raw_logits`, `probabilities`, and `gold_index`. Score the predictions with `scripts/evaluate_choice_calibration.py`, which reports HR@1, HR@5, MRR, NLL, Brier, and ECE for raw and temperature-scaled logits:

```bash
python3 scripts/evaluate_choice_calibration.py \
  --predictions outputs/dice_i/test_predictions.jsonl \
  --temperature 1.0 --output outputs/dice_i/test_metrics.json
```

For independent temperature fitting, fit on a predictions file whose rows are explicitly marked `split: calibration`, then pass the fitted scalar to the evaluation command. `scripts/eval_system1_coverage.py` computes descriptive risk-coverage curves, or selects a threshold from `cal_tau` predictions and applies it unchanged to another split.

The prediction files used in the following commands come from a prediction run over `data/lastfm/raw/dev.jsonl` and its frozen dev ID lists; they are not included in this release:

```bash
python3 scripts/fit_temperature.py \
  --predictions outputs/dice_i/calibration_predictions.jsonl \
  --output outputs/dice_i/temperature.json

python3 scripts/eval_system1_coverage.py \
  --select-predictions outputs/dice_i/cal_tau_predictions.jsonl \
  --apply-predictions outputs/dice_i/test_predictions.jsonl \
  --temperature 1.0 --output outputs/dice_i/coverage.json
```

`protocol/full_input/dev.jsonl` is the `dev_monitor` view, so RQ3-style calibration runs predict on `raw/dev.jsonl` instead. To reproduce the three-way calibration partition, use `data/lastfm/protocol/cal_T.txt` and `data/lastfm/protocol/cal_tau.txt` to assign those dev predictions to their calibration sets by example ID. Set each row's `split` field to `calibration` before `scripts/fit_temperature.py`; use the selected `cal_tau` rows with `scripts/eval_system1_coverage.py`. A calibration target is a requirement used to choose a threshold, not a guarantee about test-set risk.

## Release scope

This archive provides flat candidate scoring and a cache-based shared-prefix helper. It does not include the tree-attention backend or all experiment scripts and datasets described in the paper, so it is not a complete reproduction package for every reported result. Renamed checkpoints written by this release use the `dice-choice-checkpoint-v2` schema. Older checkpoint schemas are not automatically migrated.

## Method files

| File | Purpose |
| --- | --- |
| `src/dice_choice/model.py` | `DecisionModel`, packed candidate paths, shared scalar head, optional set-attention residual |
| `src/dice_choice/objectives.py` | question-normalized CE/Brier/RLCD losses with padded-candidate masking |
| `src/dice_choice/adapters.py` | `none`/`lora`/`full` adapter modes and trainable-parameter audits |
| `src/dice_choice/checkpoint.py` | compact checkpoint v2 writer and strict loader |
| `src/dice_choice/inference.py` | flat logits and shared-prefix logits without vocabulary decoding |
| `src/dice_choice/calibration.py` | temperature fitting, ECE, and risk-coverage |
| `src/dice_choice/data.py` | prefix/suffix path construction for shared-prefix inference |
| `legacy_pipeline/train_pipeline_decisions.py` | input validation, tokenization, targets, complete-question packing |
| `legacy_pipeline/predict_toy_decisions.py` | exact request contract and candidate token paths |

## License

The source code is released under the MIT license; see [LICENSE](LICENSE). The MIT code license does **not** apply to the LastFM-derived data. That data is provided for **non-commercial use** under its source terms; see [data/lastfm/README.md](data/lastfm/README.md) and [data/lastfm/LICENSE.txt](data/lastfm/LICENSE.txt). Externally obtained model weights retain their own licenses.

## Acknowledgements and upstream code

This implementation builds on and adapts the training-data schema, validation, and token-construction helpers from **[NanoJev](https://github.com/TianyuCodings/NanoJev)**. We thank its contributors and retain the upstream `Copyright (c) 2026 OpenJev contributors` notice and MIT permission text in [LICENSE](LICENSE). The local package is named `dice_choice`; this rename does not remove or replace upstream attribution. Helper modules under `legacy_pipeline/` are used by the DICE entry points; their older standalone training/inference modes depend on upstream files that are outside this release.

The decision-native motivation is inspired by [Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev), as discussed in the paper. The default backbone is [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), obtained separately. These references describe public research and dependencies.

## Citation

If you use DICE, please cite the paper:

```bibtex
@misc{liu2026decisionnative,
  title = {Decision-Native Recommendation with Large Language Models},
  author = {Daoxuan Liu and Jiayi Liao and Jiancan Wu and An Zhang and Xiang Wang and Xiangnan He},
  year = {2026},
  eprint = {2610.34124},
  archivePrefix = {arXiv},
  primaryClass = {cs.IR},
  url = {https://arxiv.org/abs/2610.34124}
}
```

For LastFM data, also acknowledge [Last.fm](https://www.last.fm/) and the [HetRec 2011 dataset release](https://grouplens.org/datasets/hetrec-2011/).
