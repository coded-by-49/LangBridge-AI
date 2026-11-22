# Engineering Log

Bugs hit while building LangBridge AI, and how each was fixed. One entry per bug, all in the same format.

- **Type:** Bug (something broke) or Finding (something learned from results).
- **Severity:** High = blocked training or gave misleading numbers. Medium = slowed work, a workaround existed. Low = quick fix.
- **Status:** Resolved = fixed and checked.

IDs never change and are never reused. New entries take the next number.

## Index

<!-- INDEX:START -->
| ID | Title | Type | Category | Severity | Status | Version |
|---|---|---|---|---|---|---|
| [LB-001](#lb-001-out-of-memory-error-when-loading-nllb-600m-on-one-gpu) | Out-of-memory error when loading NLLB-600M on one GPU | Bug | Environment | Medium | Resolved | v1 |
| [LB-002](#lb-002-v1-code-did-not-set-the-language-tags) | v1 code did not set the language tags | Bug | Training | High | Resolved | v1 |
| [LB-003](#lb-003-repetition-loops-in-generated-translations) | Repetition loops in generated translations | Bug | Inference | Medium | Resolved | v1 |
| [LB-004](#lb-004-evaluation-dataset-class-broke-on-list-type-encodings) | Evaluation dataset class broke on list-type encodings | Bug | Evaluation | Medium | Resolved | v1 |
| [LB-005](#lb-005-tokenizerlang_code_to_id-removed-in-newer-transformers) | tokenizer.lang_code_to_id removed in newer transformers | Bug | Inference | Low | Resolved | v1 |
| [LB-006](#lb-006-tied-weight-conflict-between-transformers-versions-and-a-cublas-error) | Tied-weight conflict between transformers versions and a CUBLAS error | Bug | Training | High | Resolved | Igbo 1.0 |
| [LB-007](#lb-007-gradient-checkpointing-warning-about-use_reentrant) | Gradient checkpointing warning about use_reentrant | Bug | Training | Low | Resolved | Igbo 1.0 |
| [LB-008](#lb-008-expected-float-got-half-with-an-fp16-model-and-fp16-compute) | Expected Float, got Half with an fp16 model and fp16 compute | Bug | Training | High | Resolved | Igbo 1.0 |
| [LB-009](#lb-009-out-of-memory-on-2-t4-at-512-tokens-with-fp32-activations) | Out-of-memory on 2× T4 at 512 tokens with fp32 activations | Bug | Training | High | Resolved | Igbo 1.0 |
| [LB-010](#lb-010-fp16-gradient-scaling-failed-on-bf16-gradients) | FP16 gradient scaling failed on BF16 gradients | Bug | Training | High | Resolved | Igbo 1.0 |
| [LB-011](#lb-011-ddp-find_unused_parameters-warning-on-every-training-step) | DDP find_unused_parameters warning on every training step | Bug | Training | Low | Resolved | Igbo 1.0 |
| [LB-012](#lb-012-data-collator-failed-on-leftover-text-columns) | Data collator failed on leftover text columns | Bug | Data | Medium | Resolved | Igbo 1.0 |
| [LB-013](#lb-013-lr-finder-passed-the-input-dictionary-to-nllb-as-one-argument) | LR finder passed the input dictionary to NLLB as one argument | Bug | Training | Medium | Resolved | Igbo 1.0 |
| [LB-014](#lb-014-the-lr-finders-suggested-learning-rate-was-unusable) | The LR finder's suggested learning rate was unusable | Finding | Training | Low | Resolved | Igbo 1.0 |
| [LB-015](#lb-015-target-padding-tokens-were-counted-in-the-training-loss) | Target padding tokens were counted in the training loss | Bug | Data | High | Resolved | Igbo 1.0 |
<!-- INDEX:END -->

## Entries

---

### LB-001: Out-of-memory error when loading NLLB-600M on one GPU

| Field | Value |
|---|---|
| Type | Bug |
| Category | Environment |
| Severity | Medium |
| Status | Resolved |
| Version | v1 |
| Environment | Tesla T4 (16 GB), 4-bit quantization |

**Summary.** Loading `facebook/nllb-200-distilled-600M` with `.to("cuda")` filled one GPU and crashed.

**Symptoms.** CUDA out-of-memory during loading or the first forward pass, before any data was processed.

**Root cause.** `.to("cuda")` puts every layer on one GPU. The model plus activations did not fit in 16 GB.

**Fix.** Let Accelerate spread the layers across the GPUs:

```python
model = AutoModelForSeq2SeqLM.from_pretrained(model_checkpoint, device_map="balanced")
```

**Lesson.** Load large models with `device_map` and check free memory with `nvidia-smi` first.

---

### LB-002: v1 code did not set the language tags

| Field | Value |
|---|---|
| Type | Bug |
| Category | Training |
| Severity | High |
| Status | Resolved |
| Version | v1 |

**Summary.** NLLB needs the source language set on the tokenizer and the target language forced as the first output token. Parts of the v1 code set neither.

**Symptoms.** The v1 training notebook loads the tokenizer with no languages. Its sample-translation step calls `generate()` without `forced_bos_token_id`.

**Root cause.** Tokenizer and generation settings were left at their defaults.

**Fix.** Igbo 1.0 sets both:

```python
tokenizer = NllbTokenizer.from_pretrained(model_id, src_lang="eng_Latn", tgt_lang="ibo_Latn")
forced_bos_token_id = tokenizer.convert_tokens_to_ids("ibo_Latn")
```

**Lesson.** In a multilingual model, check the first token of `input_ids` and `labels` in a real batch before training or evaluating.

---

### LB-003: Repetition loops in generated translations

| Field | Value |
|---|---|
| Type | Bug |
| Category | Inference |
| Severity | Medium |
| Status | Resolved |
| Version | v1 |

**Summary.** Some outputs repeated the same phrase until the token limit, which pulled average scores down.

**Symptoms.** A short fragment repeated many times before the end token. BLEU on those sentences fell to near zero.

**Root cause.** Beam or greedy search got stuck in a high-probability loop. Nothing stopped it from repeating a phrase.

**Fix.** Ban repeated 3-token sequences:

```python
model.generate(**inputs, forced_bos_token_id=forced_bos_token_id, max_new_tokens=100, no_repeat_ngram_size=3)
```

Every evaluation notebook now uses `no_repeat_ngram_size=3`.

**Lesson.** Read a sample of raw outputs before you trust an average score.

---

### LB-004: Evaluation dataset class broke on list-type encodings

| Field | Value |
|---|---|
| Type | Bug |
| Category | Evaluation |
| Severity | Medium |
| Status | Resolved |
| Version | v1 |

**Summary.** A custom PyTorch `Dataset` failed in `__len__` because the tokenizer returned Python lists, not tensors.

**Symptoms.** `__len__` used `.shape`, which lists don't have.

**Root cause.** The tokenizer was called without `return_tensors="pt"`.

**Fix.** v1 tokenized with `padding=True, return_tensors="pt"`. The Igbo 1.0 notebook uses `len(encodings["input_ids"])` and pads each batch with `DataCollatorForSeq2Seq`.

**Verification.** The Igbo 1.0 evaluation notebook processed all 1,693 test sentences in 17 chunks.

**Lesson.** Know whether your data is lists or tensors at each step.

---

### LB-005: tokenizer.lang_code_to_id removed in newer transformers

| Field | Value |
|---|---|
| Type | Bug |
| Category | Inference |
| Severity | Low |
| Status | Resolved |
| Version | v1 |

**Summary.** The old v1 README got the target language ID with `tokenizer.lang_code_to_id[...]`. Newer transformers versions removed that attribute.

**Symptoms.** The README example fails at:

```python
forced_bos_token_id = tokenizer.lang_code_to_id[tgt_lang]
```

**Root cause.** An API change in transformers.

**Fix.**

```python
forced_bos_token_id = tokenizer.convert_tokens_to_ids(tgt_lang)
```

**Lesson.** README code breaks when libraries change. Use stable APIs and run docs examples after upgrades.

---

### LB-006: Tied-weight conflict between transformers versions and a CUBLAS error

| Field | Value |
|---|---|
| Type | Bug |
| Category | Training |
| Severity | High |
| Status | Resolved |
| Version | Igbo 1.0 |
| Environment | NLLB-1.3B in 4-bit; transformers 5.0.0 and 4.57.6 |

**Summary.** The model config says to share (tie) the embedding and output weights, but the checkpoint stores them separately. The two transformers versions handled this differently, and 4.57.6 then hit a CUBLAS error. CUBLAS is NVIDIA's GPU math library.

**Symptoms.** Transformers 5.0.0 printed this, and the same line for the encoder and decoder embeddings:

```
The tied weights mapping and config for this model specifies to tie model.shared.weight to lm_head.weight, but both are present in the checkpoints, so we will NOT tie them.
```

Transformers 4.57.6 tied the weights anyway (`tie_word_embeddings=True`), and training then failed with a CUBLAS error.

**Root cause.** The config and the checkpoint disagree about weight tying, and each version picks a different default.

**Fix.**

```python
model_config = AutoConfig.from_pretrained(model_id)
model_config.tie_word_embeddings = False
```

**Verification.** The separate weights were kept and the CUBLAS error stopped.

**Lesson.** When a loader warns about tied weights, set the behaviour yourself. Don't rely on the library default.

---

### LB-007: Gradient checkpointing warning about use_reentrant

| Field | Value |
|---|---|
| Type | Bug |
| Category | Training |
| Severity | Low |
| Status | Resolved |
| Version | Igbo 1.0 |

**Summary.** PyTorch warned that gradient checkpointing needs `use_reentrant` set explicitly, and that leaving it out will become an error. Gradient checkpointing saves memory by recomputing activations during the backward pass.

**Symptoms.**

```
UserWarning: torch.utils.checkpoint: the use_reentrant parameter should be passed explicitly. Starting in PyTorch 2.9, calling checkpoint without use_reentrant will raise an exception.
```

**Root cause.** Gradient checkpointing was not configured in the training arguments.

**Fix.**

```python
gradient_checkpointing=True,
gradient_checkpointing_kwargs={"use_reentrant": False},
```

**Verification.** The warning stopped.

**Lesson.** Fix deprecation warnings while they are still warnings.

---

### LB-008: Expected Float, got Half with an fp16 model and fp16 compute

| Field | Value |
|---|---|
| Type | Bug |
| Category | Training |
| Severity | High |
| Status | Resolved |
| Version | Igbo 1.0 |
| Environment | NLLB-1.3B QLoRA, 2 × T4 |

**Summary.** Loading the model in fp16 with an fp16 4-bit compute type caused a type error.

**Symptoms.**

```
Expected Float, got Half
```

**Root cause.** A layer inside NLLB requires fp32 inputs and rejects fp16.

**Fix.** Load in fp32 with fp32 compute:

```python
bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                bnb_4bit_compute_dtype=torch.float32, bnb_4bit_use_double_quant=True)
model = AutoModelForSeq2SeqLM.from_pretrained(model_id, quantization_config=bnb_config, torch_dtype=torch.float32)
```

**Verification.** Training ran with this setup. It then ran out of memory, which is the next entry.

**Lesson.** `bnb_4bit_compute_dtype` must match the dtype the model is loaded in.

---

### LB-009: Out-of-memory on 2× T4 at 512 tokens with fp32 activations

| Field | Value |
|---|---|
| Type | Bug |
| Category | Training |
| Severity | High |
| Status | Resolved |
| Version | Igbo 1.0 |
| Environment | 2 × T4 (16 GB each), NLLB-1.3B 4-bit QLoRA |

**Summary.** Training ran out of GPU memory several times before a working setup was found.

**Symptoms.**

| Step | Change | Result |
|---|---|---|
| 1 | fp32 model + fp32 compute, 512 tokens | Out of memory |
| 2 | `expandable_segments:True`, 256 tokens | Out of memory |
| 3 | fp16 model + fp16 compute | `Expected Float, got Half` (LB-008) |
| 4 | fp32 model + fp32 compute | Ran, then out of memory |
| 5 | Batch 4 → 3, accumulation 2 → 4 | Training runs |

**Root cause.** fp32 activations (4 bytes each), long sequences and a batch size too large for 16 GB.

**Fix.**

```python
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
per_device_train_batch_size=3, gradient_accumulation_steps=4   # 256-token max length
```

The effective batch became 3 × 4 × 2 GPUs = 24 (it was 16).

**Verification.** Training ran end to end.

**Lesson.** Lower the per-step batch and raise gradient accumulation to cut memory while keeping the effective batch size.

---

### LB-010: FP16 gradient scaling failed on BF16 gradients

| Field | Value |
|---|---|
| Type | Bug |
| Category | Training |
| Severity | High |
| Status | Resolved |
| Version | Igbo 1.0 |

**Summary.** With `fp16=True`, the trainer scales gradients to avoid underflow. Gradients from the quantized model arrived in BF16, which that scaling step doesn't support, so training crashed.

**Symptoms.** A `NotImplementedError` from PyTorch's `_amp_foreach_non_finite_check_and_unscale_cuda` operation.

**Root cause.** The fp16 gradient scaler received BF16 gradients.

**Fix.** At the time, the scaler was turned off:

```python
fp16=False,
bf16=True,
```

The final script uses `fp16=True` with float32 compute, so the gradients are no longer BF16.

**Verification.** Training started and ran:

```
[54/4506 02:06 < 3:00:34, 0.41 it/s, Epoch 0.04/3]
```

**Lesson.** The mixed-precision flag and the model's compute dtype must agree.

---

### LB-011: DDP find_unused_parameters warning on every training step

| Field | Value |
|---|---|
| Type | Bug |
| Category | Training |
| Severity | Low |
| Status | Resolved |
| Version | Igbo 1.0 |
| Date | 2026-10-08 |
| Environment | 2 × T4, PyTorch DDP via `accelerate` |

**Summary.** DDP (one model copy per GPU) was set to look for unused parameters, but none existed. PyTorch warned that this adds extra work on every step.

**Symptoms.**

```
[rank1]:[W1008 13:10:13.455936698 reducer.cpp:1502] Warning: find_unused_parameters=True was specified in DDP constructor, but did not find any unused parameters in the forward pass. This flag results in an extra traversal of the autograd graph every iteration,  which can adversely affect performance.
```

**Root cause.** `find_unused_parameters=True` on a model that uses all its parameters.

**Fix.**

```python
ddp_find_unused_parameters=False,
```

**Lesson.** Read the warnings at the start of a multi-GPU run. Some only cost speed, but they cost it on every step.

---

### LB-012: Data collator failed on leftover text columns

| Field | Value |
|---|---|
| Type | Bug |
| Category | Data |
| Severity | Medium |
| Status | Resolved |
| Version | Igbo 1.0 |

**Summary.** `DataCollatorForSeq2Seq` raised a `ValueError` while building tensors, because the tokenized dataset still held the raw text columns.

**Symptoms.** `ValueError` when creating tensors from a batch.

**Root cause.** `dataset.map(tokenize_function)` adds `input_ids`, `attention_mask` and `labels`, but keeps the original `id` and `translation` columns. `translation` holds raw text, which can't become a tensor.

**Fix.**

```python
igbo_dataset_train = igbo_dataset_train.map(
    tokenize_function, batched=True, remove_columns=igbo_dataset_train.column_names,
)
```

The validation set got the same change.

**Verification.** The LR range test ran all 501 steps.

**Lesson.** `map()` adds columns but doesn't remove the old ones. Keep only `input_ids`, `attention_mask` and `labels`.

---

### LB-013: LR finder passed the input dictionary to NLLB as one argument

| Field | Value |
|---|---|
| Type | Bug |
| Category | Training |
| Severity | Medium |
| Status | Resolved |
| Version | Igbo 1.0 |
| Environment | `torch-lr-finder`, NLLB-1.3B |

**Summary.** `torch-lr-finder` called the model with the whole batch dictionary as one argument. NLLB treated it as `input_ids` and failed.

**Symptoms.**

```
TypeError: embedding(): argument 'indices' must be Tensor, not dict
```

**Root cause.** `LRFinder` calls `model(inputs)`, which passes the dictionary as one positional argument. `model(**inputs)` would unpack it into named arguments.

**Fix.** A small wrapper unpacks the dictionary. A criterion returns the loss NLLB already computes:

```python
class NLLBModelWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    def forward(self, inputs):
        return self.model(**inputs)

def nllb_criterion(outputs, labels):
    return outputs.loss
```

**Verification.** The LR range test ran all 501 steps.

**Lesson.** `model(inputs)` and `model(**inputs)` are different calls. A thin wrapper can fix an interface mismatch without changing either side.

---

### LB-014: The LR finder's suggested learning rate was unusable

| Field | Value |
|---|---|
| Type | Finding |
| Category | Training |
| Severity | Low |
| Status | Resolved |
| Version | Igbo 1.0 |
| Date | 2026-10-14 |

**Summary.** `torch-lr-finder` suggested a learning rate of 0.2287. At that value the loss was already NaN.

**Observation.** In 501 steps from 1e-7 to 5, the loss started to fall near 1e-5, was lowest (1.9904) at 5.14e-4, and became NaN from about 0.24 ([`results/lr_range_test/result.json`](../results/lr_range_test/result.json)).

**Root cause.** The tool picks the steepest point of the curve, without checking whether the loss there is still valid.

**Decision.** The curve was read by hand. The cyclical learning rate uses 2e-5 to 3.3e-4.

**Lesson.** Always look at the LR range curve yourself.

---

### LB-015: Target padding tokens were counted in the training loss

| Field | Value |
|---|---|
| Type | Bug |
| Category | Data |
| Severity | High |
| Status | Resolved |
| Version | Igbo 1.0 |
| Environment | NLLB-1.3B, PEFT/QLoRA, 2 × T4 |

**Summary.** The target labels were padded during tokenization with the padding token (ID 1). The loss only ignores −100, so the model was trained to predict padding after each sentence ended.

**Symptoms.**

- Training loss was about 57 while evaluation loss was about 13.25.
- Training loss dropped about 9–10 points at every epoch boundary (57.57 → 48.27 → 56.82 around epoch 1).
- The stored training labels held 1,042,087 padding IDs out of 1,442,513 positions, and none were −100.

**Root cause.** Tokenizing with `padding=True` stored padding ID 1 in the labels. `DataCollatorForSeq2Seq(label_pad_token_id=-100)` only marks padding it adds itself.

**Fix.**

- Tokenize with `padding=False` and rebuild the dataset.
- Let the collator pad each batch, with −100 for labels.
- Set `trainer.model_accepts_loss_kwargs = False`, because the model's `forward()` doesn't use `num_items_in_batch`.

**Verification.** Training loss fell to 1.825 and 1.791, with evaluation loss 1.981 at epoch 0.3337. The epoch-boundary jump shrank to 0.092. The script now checks the labels for padding IDs before training.

**Lesson.** A large, steady gap between training and evaluation loss usually means the data is wrong. Check what the loss is actually computed on.

## Adding a new entry

Copy this below the last entry, use the next free ID, and re-run the index script. Leave out any field or section you can't fill with a confirmed fact.

```markdown
---

### LB-0XX: Short, specific title

| Field | Value |
|---|---|
| Type | Bug / Finding |
| Category | Data / Training / Evaluation / Inference / Environment / Deployment |
| Severity | High / Medium / Low |
| Status | Resolved / Open |
| Version | v1 / Igbo 1.0 |
| Environment | hardware and library versions |
| Date | YYYY-MM-DD |

**Summary.** One or two sentences.

**Symptoms.** What you saw. Error messages in a code block, cut to the key lines.

**Root cause.** Why it happened.

**Fix.** What changed.

**Verification.** How you know it worked.

**Lesson.** One sentence another engineer can use.
```
