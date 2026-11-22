---
language:
  - en
  - ig
license: cc-by-nc-4.0
library_name: peft
pipeline_tag: translation
base_model: facebook/nllb-200-distilled-1.3B
base_model_relation: adapter
datasets:
  - coded-by-49/langbridge_ai_v3_igbo_datasets
tags:
  - english-igbo
  - igbo
  - nllb
  - low-resource
  - african-languages
  - machine-translation
  - peft
  - lora
  - qlora
---

# LangBridge AI Igbo 1.0

A LoRA adapter for [NLLB-200-distilled-1.3B](https://huggingface.co/facebook/nllb-200-distilled-1.3B), trained for **English → Igbo** translation. This repository holds the adapter and tokenizer only. Load the base model and attach the adapter to use it.

## Model details

| Field | Value |
|---|---|
| Developer | Fabian Bernard ([coded-by-49](https://huggingface.co/coded-by-49)) |
| Direction | English (`eng_Latn`) → Igbo (`ibo_Latn`) |
| Base model | `facebook/nllb-200-distilled-1.3B` |
| Method | 4-bit QLoRA with rsLoRA |
| Adapter | r=32, alpha=32, dropout 0.05, bias `lora_only`, on `q_proj, k_proj, v_proj, out_proj, fc1, fc2` |
| Released checkpoint | Epoch 1.333666 (step 668) |
| Max length | 256 tokens |
| Released | 2026-11-03 |

## Intended use

English → Igbo translation for research, drafts and further fine-tuning. Have a fluent Igbo speaker check anything important.

## Out-of-scope use

- Igbo → English. The adapter scores lower than the base model here; use the base model.
- Any other language pair.
- Commercial use (the license is non-commercial).
- Medical, legal or official translation without human review.

## Training data

[`coded-by-49/langbridge_ai_v3_igbo_datasets`](https://huggingface.co/datasets/coded-by-49/langbridge_ai_v3_igbo_datasets), English → Igbo pairs from:

- FLORES-101/200 (CC-BY-SA 4.0)
- MAFAND-MT (CC-BY-NC 4.0)
- Ezeani et al. (2020)

| Split | Pairs |
|---|---|
| Train | 12,009 |
| Validation (used in training, pairs over 256 tokens removed) | 589 |
| Test | 1,693 |

## Training procedure

- **Base model:** loaded in 4-bit NF4 with double quantization and float32 compute. `tie_word_embeddings=False`.
- **Hardware:** 2 × T4 GPUs (Kaggle) with `accelerate`.
- **Batch:** 3 per GPU × 4 accumulation steps × 2 GPUs = 24.
- **Optimizer:** AdamW, weight decay 0.01.
- **Learning rate:** cyclical (triangular), 2e-5 to 3.3e-4, `step_size_up=1002`.
- **Other settings:** label smoothing 0.1, gradient clipping 1.0, fp16, gradient checkpointing.
- **Checkpoints:** evaluated and saved every 167 steps. The trainer keeps the checkpoint with the lowest validation loss. Early stopping patience is 12 evaluations, with up to 9.4 epochs.

## Evaluation

- **Metric:** AfriCOMET (`masakhane/africomet-mtl`, unbabel-comet 2.2.7). Higher is better. The score is not a percentage.
- **Data:** the test split (1,693 sentences). Both models were run on the same sentences.
- **Decoding:** beam size 4, `max_new_tokens=256`, `no_repeat_ngram_size=3`, with the target language forced as the first token.

| Direction | NLLB-1.3B (base) | LangBridge AI Igbo 1.0 | Change |
|---|---|---|---|
| English → Igbo | 0.645850 | 0.658012 | +0.012162 (+1.88%) |
| Igbo → English | 0.643982 | 0.574051 | −0.069931 (−10.86%) |

A data issue was found in the test split after this evaluation. These scores will be re-measured and updated.

## Usage

```python
import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

BASE = "facebook/nllb-200-distilled-1.3B"
ADAPTER = "coded-by-49/LANGBRIDGE_AI_IGBO_1.0"

tokenizer = AutoTokenizer.from_pretrained(ADAPTER, src_lang="eng_Latn")
model = AutoModelForSeq2SeqLM.from_pretrained(BASE)
model = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload().eval()

inputs = tokenizer(["Good morning."], return_tensors="pt", truncation=True, max_length=256)
with torch.inference_mode():
    out = model.generate(
        **inputs,
        forced_bos_token_id=tokenizer.convert_tokens_to_ids("ibo_Latn"),
        num_beams=4,
        max_new_tokens=256,
        no_repeat_ngram_size=3,
    )
print(tokenizer.batch_decode(out, skip_special_tokens=True)[0])
```

## Limitations

- Trained on English → Igbo only. Igbo → English is worse than the base model.
- Training data is news and encyclopedia text. Casual speech, slang and dialects are barely covered.
- Igbo spelling and tone marks vary between sources, and the model can repeat that inconsistency.
- Inputs longer than 256 tokens were cut in training. Split long text into sentences.

## License

CC-BY-NC 4.0, the same license as NLLB-200. No commercial use.

## Citation

```bibtex
@misc{bernard2026langbridge,
  author       = {Bernard, Fabian},
  title        = {LangBridge AI Igbo 1.0: an English-Igbo QLoRA adapter for NLLB-200},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/coded-by-49/LANGBRIDGE_AI_IGBO_1.0}}
}
```

Please also cite NLLB ([arXiv:2207.04672](https://arxiv.org/abs/2207.04672)), AfriCOMET ([Wang et al., 2024](https://aclanthology.org/2024.naacl-long.334/)), FLORES-101 ([Goyal et al., 2022](https://aclanthology.org/2022.tacl-1.30/)), Ezeani et al. ([2020](https://arxiv.org/abs/2004.00648)) and MAFAND-MT ([Adelani et al., 2022](https://aclanthology.org/2022.naacl-main.223/)).
