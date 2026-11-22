# LangBridge AI: Technical Report

Fabian Bernard, November 2026

Model: [coded-by-49/LANGBRIDGE_AI_IGBO_1.0](https://huggingface.co/coded-by-49/LANGBRIDGE_AI_IGBO_1.0) · Data: [coded-by-49/langbridge_ai_v3_igbo_datasets](https://huggingface.co/datasets/coded-by-49/langbridge_ai_v3_igbo_datasets)

## Abstract

LangBridge AI fine-tunes Meta's NLLB-200 for Nigerian languages. The first version, LangBridge v1, trained one LoRA adapter on NLLB-200-distilled-600M for six Hausa, Igbo and Yoruba ↔ English directions, using 3,000,000 mixed-quality pairs. It scored below its base model in every direction we could compare. We then cut the scope to one direction and a small, human-translated dataset. LangBridge AI Igbo 1.0 is a 4-bit QLoRA adapter (rsLoRA, r=32) on NLLB-200-distilled-1.3B, trained on 12,009 English → Igbo pairs. On the project's test split it scores 0.6580 AfriCOMET against the base model's 0.6459 (+1.88%). On Igbo → English, a direction it was not trained on, it scores 10.86% lower.

## 1. Problem

Hausa, Igbo and Yoruba have many speakers but little translated text online. General translation models are weaker for them. The question here: can a small fine-tune on free GPUs make a large multilingual model measurably better for one Nigerian language?

## 2. Background

- **NLLB-200:** Meta's translation model for 200 languages (NLLB Team, 2022). Each language has a code, such as `eng_Latn` or `ibo_Latn`. The source code is added to the input. The target code is forced as the first output token (`forced_bos_token_id`). We use the distilled 600M and 1.3B versions. Their license is CC-BY-NC 4.0.
- **LoRA:** freezes the model and trains two small matrices added to chosen layers (Hu et al., 2021).
- **QLoRA:** LoRA on a model stored in 4-bit (NF4) to save memory (Dettmers et al., 2023).
- **rsLoRA:** scales the LoRA update by alpha/√r instead of alpha/r, which keeps training stable at higher ranks (Kalajdzievski, 2023).
- **AfriCOMET:** a neural metric that predicts translation quality from the source, the output and a reference, adapted to African languages (Wang et al., 2024). Higher is better. It is useful for comparing systems on the same sentences.

## 3. LangBridge v1

### Setup

- **Base model:** NLLB-200-distilled-600M, in 4-bit NF4.
- **Adapter:** LoRA r=32, alpha=64, dropout 0.05, on `q/k/v/out_proj`.
- **Training:** batch 16 × 2 accumulation, learning rate 2e-4, 1 epoch, one T4 GPU.
- **Data:** 3,000,000 examples from JW300, OPUS (CCMatrix, WikiTitles, XLEnt), FLORES-200, Tatoeba, Hypa_Fleurs, MAFAND-MT and web scraping. Cleaning used character filters and exact de-duplication. This dataset has since been deleted.

### Results

AfriCOMET on 1,000 sentences per direction (sentences 600–1600 of a fixed 2,000-sentence sample). Data: [`results/v1_vs_nllb600m.csv`](../results/v1_vs_nllb600m.csv).

| Direction | NLLB-600M | LangBridge v1 | Change |
|---|---|---|---|
| Igbo → English | 0.4029 | 0.3764 | −0.0264 (−6.57%) |
| Hausa → English | 0.5205 | 0.2804 | −0.2401 (−46.13%) |
| English → Igbo | 0.5985 | 0.5637 | −0.0347 (−5.80%) |
| English → Hausa | 0.6697 | 0.6538 | −0.0159 (−2.38%) |
| English → Yoruba | 0.4940 | 0.4509 | −0.0431 (−8.73%) |

![v1 vs base model](../results/v1_vs_nllb600m.png)

v1 was worse than its base model in all five directions. The into-English directions dropped the most.

### What we changed because of v1

- **Noisy, mixed data:** much of the v1 data was religious text and web-mined text. Igbo 1.0 uses only human-translated benchmark data.
- **Six directions in one small adapter:** Igbo 1.0 trains one direction.
- **Language tags:** parts of the v1 code did not set the source and target language codes. Igbo 1.0 sets them in training and evaluation.

## 4. Data for Igbo 1.0

Three human-translated sources: FLORES-101/200 (Goyal et al., 2022), MAFAND-MT (Adelani et al., 2022) and the Igbo–English benchmark of Ezeani et al. (2020). All are news or encyclopedia text.

Steps (`scripts/data_v3/`):

1. Pair English and Igbo text files line by line into JSONL.
2. Remove rows whose English sentence already appears in another source file.
3. Join files and renumber the ids.
4. Drop validation pairs longer than 256 NLLB tokens (597 → 589).

Result: 12,009 train, 589 validation (used in training) and 1,693 test pairs.

## 5. Method

### Model and adapter

- NLLB-200-distilled-1.3B in 4-bit NF4 (double quantization, float32 compute).
- rsLoRA r=32, alpha=32, dropout 0.05, bias `lora_only`, on all linear layers (`q/k/v/out_proj`, `fc1`, `fc2`).
- English inputs and Igbo targets, cut to 256 tokens.
- Two T4 GPUs with `accelerate`. Batch 3 per GPU × 4 accumulation steps = 24 per update.
- fp16, gradient checkpointing, label smoothing 0.1, gradient clipping 1.0.

### Choosing the learning rate

An LR range test trains for a short time while the learning rate grows, and records the loss at each step (Smith, 2017). We ran it with the same model and an effective batch of 24: 501 steps, learning rate from 1e-7 to 5. It took 9 h 45 min on one T4.

- The loss started to fall near 1e-5.
- It was lowest (1.9904) at 5.14e-4.
- It became NaN from about 0.24.

We set the cyclical learning rate between **2e-5** and **3.3e-4**, inside the range where the loss falls and below the lowest point. The tool's automatic suggestion (0.2287) was in the NaN range, so it was not used. Output: [`results/lr_range_test/`](../results/lr_range_test).

### Learning-rate schedule

PyTorch `CyclicLR`, triangular: the learning rate rises linearly from 2e-5 to 3.3e-4 over 1,002 steps, then falls back the same way, and repeats. One epoch is about 501 steps, so one rise takes about 2 epochs.

### Checkpoints

The model is evaluated and saved every 167 steps (about three times per epoch). The trainer keeps the checkpoint with the lowest validation loss. Early stopping patience is 12 evaluations, with up to 9.4 epochs (4,710 steps). The released adapter is from epoch 1.333666, which is step 668, the fourth evaluation point.

## 6. Evaluation

- **Metric:** AfriCOMET, checkpoint `masakhane/africomet-mtl` (unbabel-comet 2.2.7), batch 8. We report the system score.
- **Data:** the test split, 1,693 sentences. Both models were run on the same sentences.
- **Decoding:** beam size 4, up to 256 new tokens, `no_repeat_ngram_size=3`, target language forced as the first token. Base model loaded in 4-bit on a T4.
- **Notebooks:** `notebooks/03_evaluation.ipynb` generates the translations. `notebooks/04_evaluation_africomet.ipynb` scores them.
- **Full details:** [testing.md](testing.md).

## 7. Results

Data: [`results/igbo1_vs_nllb1.3b.csv`](../results/igbo1_vs_nllb1.3b.csv).

| Direction | NLLB-1.3B (base) | LangBridge AI Igbo 1.0 | Change |
|---|---|---|---|
| English → Igbo | 0.6459 | 0.6580 | +0.0122 (+1.88%) |
| Igbo → English | 0.6440 | 0.5741 | −0.0699 (−10.86%) |

![Igbo 1.0 vs base model](../results/igbo1_vs_nllb1.3b.png)

A data issue was found in the test split after this evaluation. These scores will be re-measured and updated.

## 8. Discussion

- The adapter improved the direction it was trained on (English → Igbo) by 0.0122 AfriCOMET.
- It was trained only on English → Igbo, and it scored lower on Igbo → English. So in deployment, only English → Igbo goes to the adapter. Every other direction goes to the base model.
- v1 and Igbo 1.0 numbers can't be compared directly: they use different base models (600M vs 1.3B) and different test sets. For example, the base model alone scores 0.5985 on English → Igbo in the v1 test and 0.6459 in the Igbo 1.0 test.

## 9. Limitations

- Only English → Igbo improves. Igbo → English is worse than the base model.
- One automatic metric. No human evaluation yet.
- News and encyclopedia text only.
- Licensed for non-commercial use only (NLLB-200 and MAFAND-MT are CC-BY-NC 4.0).

## 10. Next steps

1. Re-measure the Igbo 1.0 scores, and add a significance test (paired bootstrap, Koehn 2004) and chrF++.
2. Train Igbo → English, then Hausa and Yoruba, one direction at a time.
3. Deploy on CPU, with each direction sent to its best model.

## References

- Adelani, D. et al. (2022). A Few Thousand Translations Go a Long Way! Leveraging Pre-trained Models for African News Translation. NAACL. https://aclanthology.org/2022.naacl-main.223
- Dettmers, T. et al. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. https://arxiv.org/abs/2305.14314
- Ezeani, I. et al. (2020). Igbo-English Machine Translation: An Evaluation Benchmark. https://arxiv.org/abs/2004.00648
- Goyal, N. et al. (2022). The Flores-101 Evaluation Benchmark for Low-Resource and Multilingual Machine Translation. TACL. https://aclanthology.org/2022.tacl-1.30/
- Hu, E. et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. https://arxiv.org/abs/2106.09685
- Kalajdzievski, D. (2023). A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA. https://arxiv.org/abs/2312.03732
- Koehn, P. (2004). Statistical Significance Tests for Machine Translation Evaluation. EMNLP. https://aclanthology.org/W04-3250/
- NLLB Team et al. (2022). No Language Left Behind: Scaling Human-Centered Machine Translation. https://arxiv.org/abs/2207.04672
- Smith, L. N. (2017). Cyclical Learning Rates for Training Neural Networks. https://arxiv.org/abs/1506.01186
- Vaswani, A. et al. (2017). Attention Is All You Need. https://arxiv.org/abs/1706.03762
- Wang, J. et al. (2024). AfriMTE and AfriCOMET: Enhancing COMET to Embrace Under-resourced African Languages. NAACL. https://aclanthology.org/2024.naacl-long.334/
