# Training: LangBridge AI Igbo 1.0

- **Script:** [`src/langbridge/train.py`](../src/langbridge/train.py)
- **Kaggle launcher:** [`notebooks/02_training_runner_kaggle.ipynb`](../notebooks/02_training_runner_kaggle.ipynb)
- **Learning-rate range test:** [`notebooks/01_lr_range_test_cyclic_lr.ipynb`](../notebooks/01_lr_range_test_cyclic_lr.ipynb), output in [`results/lr_range_test/`](../results/lr_range_test)
- **All settings in one file:** [`configs/igbo_1.0_qlora.yaml`](../configs/igbo_1.0_qlora.yaml) (a reference copy; the script doesn't read it)

## Hardware

- 2 × NVIDIA T4 (15 GB each) on Kaggle.
- Launched with `accelerate launch --num_processes 2` (one model copy per GPU).
- The runner starts training as a background process and writes logs to `/kaggle/working/ddp_debug.log`. Metrics go to `training_metrics.jsonl` and `evaluation_metrics.jsonl`.

## Model

| Setting | Value |
|---|---|
| Base model | `facebook/nllb-200-distilled-1.3B` |
| 4-bit loading | NF4, double quantization, float32 compute |
| `tie_word_embeddings` | `False` (keeps the separate embedding and output weights in the checkpoint; see [LB-006](engineering_log.md#lb-006-tied-weight-conflict-between-transformers-versions-and-a-cublas-error)) |
| Preparation | `prepare_model_for_kbit_training` |

## Adapter (LoRA)

| Setting | Value |
|---|---|
| Target modules | `all-linear` → `q_proj, k_proj, v_proj, out_proj, fc1, fc2` |
| Rank `r` | 32 |
| `lora_alpha` | 32 |
| `use_rslora` | `True` (scale = 32/√32 ≈ 5.66) |
| Dropout | 0.05 |
| Bias | `lora_only` |
| Adapter file size | 188.9 MB |

## Data

| Setting | Value |
|---|---|
| Train | `train` split of `coded-by-49/langbridge_ai_v3_igbo_datasets` (12,009 pairs) |
| Validation | `igbo_eng_lv1_validation_256_filtered.jsonl` (589 pairs) |
| Direction | English (`eng_Latn`) → Igbo (`ibo_Latn`) |
| Max length | 256 tokens, source and target |
| Padding | Added per batch by `DataCollatorForSeq2Seq`. Label padding is set to −100 so the loss ignores it ([LB-015](engineering_log.md#lb-015-target-padding-tokens-were-counted-in-the-training-loss)) |

Before training starts, the script prints a check that confirms the labels contain no padding token IDs.

## Optimisation

| Setting | Value |
|---|---|
| Batch per GPU | 3 |
| Gradient accumulation | 4 |
| Effective batch | 3 × 4 × 2 GPUs = 24 |
| Optimizer | AdamW, weight decay 0.01 |
| Schedule | `CyclicLR`, triangular, 2e-5 → 3.3e-4, `step_size_up=1002`, `cycle_momentum=False` |
| Epochs | up to 9.4 (4,710 steps) |
| Precision | fp16 |
| Gradient checkpointing | on, `use_reentrant=False` |
| Gradient clipping | 1.0 |
| Label smoothing | 0.1 |
| `ddp_find_unused_parameters` | `False` |
| Logging | every 3 steps |

One epoch is about 501 update steps. Each GPU gets 6,005 examples, which makes 2,002 batches of 3, or 501 updates of 4 batches each.

## How the learning rate was chosen

The LR range test used the same model and an effective batch of 24 (6 per step × 4 accumulation). It ran 501 steps, with the learning rate rising from 1e-7 to 5, and took 9 h 45 min on one T4.

| Point | Learning rate | Loss |
|---|---|---|
| Start | 1e-7 | 2.2292 |
| Loss starts to fall | ≈1e-5 | 2.1975 |
| Chosen maximum | 3.3e-4 | ≈1.9937 |
| Lowest loss | 5.14e-4 | 1.9904 |
| Loss becomes NaN | ≈0.24 | NaN |

![LR range test](../results/lr_range_test/lr_zoom_1e-7_to_3e-3.png)

- The minimum learning rate (2e-5) sits just after the loss starts to fall.
- The maximum (3.3e-4) sits just before the lowest point.
- The tool's automatic suggestion (0.2287) was in the NaN range and was not used ([LB-014](engineering_log.md#lb-014-the-lr-finders-suggested-learning-rate-was-unusable)).

`step_size_up=1002` is two epochs, so the learning rate rises for 2 epochs and falls for 2.

## Checkpoints

- Evaluated and saved every 167 steps (about 3 times per epoch). All checkpoints are kept.
- The trainer keeps the checkpoint with the lowest validation loss (`load_best_model_at_end=True`, `metric_for_best_model="eval_loss"`).
- Early stopping patience: 12 evaluations.
- **Released checkpoint:** epoch 1.333666, which is step 668, the fourth evaluation point. That's 501 steps in epoch 1 plus 167 in epoch 2. The epoch value is 1 + 668 / 2,002.

## Run it on Kaggle

1. Create a Kaggle notebook with "GPU T4 × 2" and internet on.
2. Add a secret named `HF_TOKEN` with a Hugging Face token.
3. Make the script available. The runner expects it at `/kaggle/usr/lib/notebooks/bernardchiagoziem/lb_train_script_main/notebooks/bernardchiagoziem/lb_train_script_main.py`, which is the Kaggle script notebook attached as a utility script. To use the repo copy instead, upload `src/langbridge/train.py` and change that path in cell 3 of notebook 02.
4. Run notebook 02. It installs `bitsandbytes` and `accelerate`, then starts training.
5. Watch progress with cells 4–7 (process status, debug log, metric files).
6. Checkpoints are written to `/kaggle/working/langbridge_ai_checkpoints/`.

Memory notes from getting this to run on 2 × T4: [LB-008](engineering_log.md#lb-008-expected-float-got-half-with-an-fp16-model-and-fp16-compute) and [LB-009](engineering_log.md#lb-009-out-of-memory-on-2-t4-at-512-tokens-with-fp32-activations).
