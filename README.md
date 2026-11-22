# LangBridge AI

English → Igbo translation. A QLoRA adapter for Meta's NLLB-200, trained on free Kaggle GPUs.

[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-LANGBRIDGE__AI__IGBO__1.0-ffcc4d)](https://huggingface.co/coded-by-49/LANGBRIDGE_AI_IGBO_1.0)
[![Dataset on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-langbridge__ai__v3__igbo-ffcc4d)](https://huggingface.co/datasets/coded-by-49/langbridge_ai_v3_igbo_datasets)
[![Code license: Apache 2.0](https://img.shields.io/badge/code-Apache%202.0-blue)](LICENSE)
[![Weights: CC-BY-NC 4.0](https://img.shields.io/badge/weights-CC--BY--NC%204.0-lightgrey)](https://huggingface.co/facebook/nllb-200-distilled-1.3B)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue)](pyproject.toml)
[![Status: deployment in progress](https://img.shields.io/badge/status-deployment%20in%20progress-orange)](#deployment)

## What it is

**LangBridge AI Igbo 1.0** is a LoRA adapter (a small set of extra weights) for `facebook/nllb-200-distilled-1.3B`. It was trained to translate English into Igbo.

## Results

AfriCOMET scores on the project's test split (1,693 sentences). AfriCOMET is a learned translation-quality metric for African languages. Higher is better.

| Direction | NLLB-1.3B (base) | LangBridge AI Igbo 1.0 | Change |
|---|---|---|---|
| English → Igbo | 0.6459 | 0.6580 | +0.0122 (+1.88%) |
| Igbo → English | 0.6440 | 0.5741 | −0.0699 (−10.86%) |

A data issue was found in the test split after this evaluation. These scores will be re-measured and updated.

The adapter was trained on English → Igbo only. Use it for that direction only. Igbo → English and all other directions should use the base model.

![Igbo 1.0 vs base model](results/igbo1_vs_nllb1.3b.png)

## How we got here

The first version, **LangBridge v1**, was a LoRA adapter on NLLB-200-distilled-600M. It covered six Hausa, Igbo and Yoruba ↔ English directions and was trained on 3,000,000 mixed-quality sentence pairs. It scored below its base model in every direction we could compare:

| Direction | NLLB-600M (base) | LangBridge v1 | Change |
|---|---|---|---|
| Igbo → English | 0.4029 | 0.3764 | −6.57% |
| Hausa → English | 0.5205 | 0.2804 | −46.13% |
| English → Igbo | 0.5985 | 0.5637 | −5.80% |
| English → Hausa | 0.6697 | 0.6538 | −2.38% |
| English → Yoruba | 0.4940 | 0.4509 | −8.73% |

AfriCOMET on 1,000 sentences per direction. Data: [`results/v1_vs_nllb600m.csv`](results/v1_vs_nllb600m.csv).

What changed for Igbo 1.0:

- **Data:** 12,009 human-translated pairs from FLORES, MAFAND-MT and Ezeani et al., instead of millions of noisy pairs.
- **Scope:** one language and one direction.
- **Model:** a bigger base model (1.3B), with the adapter on all linear layers.
- **Training:** a learning-rate range test chose the range for a cyclical learning rate.
- **Language tags:** source and target language codes are set explicitly in training and evaluation.

The two versions use different base models and test sets. Compare each one only with its own base model.

## How it was built

- **Base model:** `facebook/nllb-200-distilled-1.3B`, loaded in 4-bit (QLoRA).
- **Adapter:** rsLoRA, r=32, alpha=32, dropout 0.05, on `q/k/v/out_proj`, `fc1` and `fc2`.
- **Data:** [`coded-by-49/langbridge_ai_v3_igbo_datasets`](https://huggingface.co/datasets/coded-by-49/langbridge_ai_v3_igbo_datasets). English → Igbo.
- **Hardware:** 2 × T4 GPUs on Kaggle, run with `accelerate`. Effective batch size 24.
- **Optimizer:** AdamW with a cyclical learning rate (2e-5 to 3.3e-4).
- **Checkpoint:** saved every 167 steps. The released one is from epoch 1.333666 (step 668).

More: [technical report](docs/technical_report.md) · [training](docs/training.md) · [testing](docs/testing.md) · [data](docs/data.md) · [engineering log](docs/engineering_log.md)

## Install

```bash
git clone https://github.com/coded-by-49/LangBridge-AI.git
cd LangBridge-AI
uv sync          # or: pip install -r requirements.txt
```

To use the model, load the base model and attach the adapter with PEFT. See the [model card](MODEL_CARD.md#usage).

## Deployment

No public demo yet. The target is free CPU hosting, with each direction sent to the model that serves it best:

| Direction | Model |
|---|---|
| English → Igbo | LangBridge AI Igbo 1.0 |
| Every other direction | Base NLLB-1.3B |

Next: a CPU inference script, an int8 model bundle, an API, then Igbo → English, Hausa and Yoruba.

## Limitations

- It only improves English → Igbo.
- Igbo → English is worse than the base model.
- The training data is news and encyclopedia text. Casual and dialect Igbo is barely covered.

## Repository

```
src/langbridge/train.py   training script (Kaggle, 2 × T4)
notebooks/                01 LR range test · 02 training runner · 03 evaluation
                          04 AfriCOMET scoring · 05 production bundling
configs/                  training settings (reference copy)
scripts/                  chart script, data preparation scripts
results/                  score CSVs, charts, LR range test output
docs/                     technical report, training, testing, data, engineering log
archive/                  LangBridge v1 code and notes
```

## License

- **Code:** Apache 2.0 ([LICENSE](LICENSE)).
- **Model weights:** CC-BY-NC 4.0, the same license as NLLB-200. No commercial use.
- **Data sources:** FLORES is CC-BY-SA 4.0, MAFAND-MT is CC-BY-NC 4.0.

## Citation

```bibtex
@misc{bernard2026langbridge,
  author       = {Bernard, Fabian},
  title        = {LangBridge AI Igbo 1.0: an English-Igbo QLoRA adapter for NLLB-200},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/coded-by-49/LANGBRIDGE_AI_IGBO_1.0}}
}
```

Built on NLLB-200 (Meta AI), AfriCOMET (Masakhane), FLORES, MAFAND-MT and the Ezeani et al. Igbo–English benchmark.

## Author

**Fabian Bernard**: [GitHub](https://github.com/coded-by-49) · [Hugging Face](https://huggingface.co/coded-by-49)
