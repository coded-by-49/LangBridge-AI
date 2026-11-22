# Testing

How LangBridge models are tested, and the results.

## Metric: AfriCOMET

AfriCOMET is a neural network that scores a translation by reading the source sentence, the model's translation and a human reference translation. It is a version of COMET adapted to African languages (Wang et al., 2024). Higher is better. The score is not a percentage. Use it to compare models on the same sentences.

| Setting | Value |
|---|---|
| Checkpoint | `masakhane/africomet-mtl` |
| Library | `unbabel-comet` 2.2.7 |
| Batch size | 8, one GPU |
| Reported score | `system_score` (average over all sentences) |

## How a test runs

1. **Translate:** [`notebooks/03_evaluation.ipynb`](../notebooks/03_evaluation.ipynb) loads a model, translates the test sentences, and saves a JSON file of `{src, mt, ref}` records (source, machine translation, reference).
2. **Score:** [`notebooks/04_evaluation_africomet.ipynb`](../notebooks/04_evaluation_africomet.ipynb) loads that file and scores it with AfriCOMET.
3. Repeat for each model and each direction.

Both notebooks run on a Kaggle T4 GPU.

## Translation settings

The same settings are used for every model:

| Setting | Value |
|---|---|
| Beam size | 4 |
| Max new tokens | 256 |
| `no_repeat_ngram_size` | 3 (stops repeated phrases) |
| Target language | forced as the first token: `tokenizer.convert_tokens_to_ids("ibo_Latn")` for Igbo, `"eng_Latn"` for English |
| Source length | cut to 256 tokens |
| Batching | 8 sentences per batch, 100 sentences per chunk |

## LangBridge AI Igbo 1.0

- **Test data:** the `test` split of [`coded-by-49/langbridge_ai_v3_igbo_datasets`](https://huggingface.co/datasets/coded-by-49/langbridge_ai_v3_igbo_datasets): 1,693 sentence pairs.
- **Models:** NLLB-200-distilled-1.3B (base) and the base with the Igbo 1.0 adapter (epoch 1.333666). Base model loaded in 4-bit.

| Direction | NLLB-1.3B (base) | LangBridge AI Igbo 1.0 | Change |
|---|---|---|---|
| English → Igbo | 0.6459 | 0.6580 | +0.0122 (+1.88%) |
| Igbo → English | 0.6440 | 0.5741 | −0.0699 (−10.86%) |

A data issue was found in the test split after this evaluation. These scores will be re-measured and updated.

Data: [`results/igbo1_vs_nllb1.3b.csv`](../results/igbo1_vs_nllb1.3b.csv)

![Igbo 1.0 vs base model](../results/igbo1_vs_nllb1.3b.png)

## LangBridge v1 (archived)

- **Test data:** for each direction, 2,000 sentence pairs sampled at random (seed 42) from the v1 test files. That dataset has since been deleted.
- **Slices:** scored in three separate slices of that sample: sentences 0–100, 100–600 and 600–1600. The 600–1600 slice (1,000 sentences) is the main number.
- **Models:** NLLB-200-distilled-600M (base) and LangBridge v1.

**LangBridge v1**

| Direction | 0–100 | 100–600 | 600–1600 |
|---|---|---|---|
| Igbo → English | 0.3091 | 0.3685 | 0.3764 |
| Hausa → English | 0.2772 | 0.2794 | 0.2804 |
| English → Igbo | 0.5325 | 0.5678 | 0.5637 |
| English → Hausa | 0.6592 | 0.6600 | 0.6538 |
| English → Yoruba | 0.4223 | 0.4578 | 0.4509 |

**NLLB-200-distilled-600M (base)**

| Direction | 0–100 | 100–600 | 600–1600 |
|---|---|---|---|
| Igbo → English | 0.4021 | 0.4159 | 0.4029 |
| Hausa → English | 0.5210 | 0.5187 | 0.5205 |
| English → Igbo | 0.5616 | 0.5992 | 0.5985 |
| English → Hausa | 0.6778 | 0.6777 | 0.6697 |
| English → Yoruba | 0.4842 | 0.4991 | 0.4940 |

v1 scored below its base model in every direction and every slice.

Data: [`results/v1_vs_nllb600m.csv`](../results/v1_vs_nllb600m.csv). Code: [`archive/v1/evaluation/`](../archive/v1/evaluation).

## Comparing results

Compare each model only with its own base model. v1 and Igbo 1.0 use different base models (600M vs 1.3B) and different test sets.
