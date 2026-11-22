# Data

## LangBridge AI Igbo 1.0

The data is on Hugging Face: **[coded-by-49/langbridge_ai_v3_igbo_datasets](https://huggingface.co/datasets/coded-by-49/langbridge_ai_v3_igbo_datasets)**. It isn't stored in this repo.

Each row is one English sentence and its Igbo translation:

```json
{"id": 1, "translation": {"eng_Latn": "We are confusing regulation with policy.", "ibo_Latn": "Anyị na-ewehie ndozi dịka iwu"}}
```

### Sources

| Source | What it is |
|---|---|
| FLORES-101/200 (Goyal et al., 2022) | Professional translations of English Wikipedia sentences |
| MAFAND-MT (Adelani et al., 2022) | African news translations, including English–Igbo |
| Ezeani et al. (2020) | Human-translated Igbo–English news sentences |

All three are human-translated, and all are news or encyclopedia text. Licenses: FLORES is CC-BY-SA 4.0, MAFAND-MT is CC-BY-NC 4.0. The MAFAND-MT loader used is in [`scripts/data_v3/mafand.py`](../scripts/data_v3/mafand.py).

### How it was built

Scripts: [`scripts/data_v3/`](../scripts/data_v3)

1. **Pair files:** read an English file and an Igbo file line by line, and write `{"id", "translation": {...}}` rows.
2. **Remove duplicates across sources:** drop rows whose English sentence already appears in another source file.
3. **Join files:** append one file to another and renumber the ids.
4. **Length filter:** drop validation pairs where either side is longer than 256 NLLB tokens (597 → 589).

### Splits

| Split | File | Pairs | Built from |
|---|---|---|---|
| Train | `igbo_eng_lv1_train.jsonl` | 12,009 | FLORES, MAFAND-MT, Ezeani et al. |
| Validation | `igbo_eng_lv1_validation.jsonl` | 597 | Ezeani et al. test set |
| Validation (used in training) | `igbo_eng_lv1_validation_256_filtered.jsonl` | 589 | Validation with pairs over 256 tokens removed |
| Test | `igbo_eng_lv1_test_.jsonl` | 1,693 | MAFAND-MT dev (1,500) + Ezeani et al. validation (193) |

Loading tip: `split="validation"` matches both validation files. Load the filtered one by file name, as [`src/langbridge/train.py`](../src/langbridge/train.py) does.

## LangBridge v1 (archived)

The v1 dataset, "LangBridge Wazobia", covered Hausa, Igbo and Yoruba paired with English. It has been deleted.

- **Sources:** JW300, OPUS (CCMatrix, WikiTitles, XLEnt), FLORES-200, Tatoeba, Hypa_Fleurs, MAFAND-MT, web scraping.
- **Size:** 3,000,000 tokenized training examples.
- **Cleaning** ([`archive/v1/data_pipeline/Data_cleaning.py`](../archive/v1/data_pipeline/Data_cleaning.py)):
  - drop empty lines
  - drop lines with 10% or more non-Latin characters
  - drop lines with 5% or more control or broken characters
  - drop lines where one character makes up 20% or more of the line
  - remove exact duplicate lines

## Citations

```bibtex
@article{nllb2022,
  author = {NLLB Team and Costa-jussà, Marta R. and Cross, James and others},
  title  = {No Language Left Behind: Scaling Human-Centered Machine Translation},
  year   = {2022},
  eprint = {2207.04672},
  archivePrefix = {arXiv}
}
@article{goyal2022flores,
  title   = {The Flores-101 Evaluation Benchmark for Low-Resource and Multilingual Machine Translation},
  author  = {Goyal, Naman and Gao, Cynthia and Chaudhary, Vishrav and Chen, Peng-Jen and Wenzek, Guillaume and Ju, Da and Krishnan, Sanjana and Ranzato, Marc'Aurelio and Guzm{\'a}n, Francisco and Fan, Angela},
  journal = {Transactions of the Association for Computational Linguistics},
  volume  = {10},
  pages   = {522--538},
  year    = {2022}
}
@misc{ezeani2020igboenglish,
  title  = {Igbo-English Machine Translation: An Evaluation Benchmark},
  author = {Ezeani, Ignatius and Rayson, Paul and Onyenwe, Ikechukwu and Uchechukwu, Chinedu and Hepple, Mark},
  year   = {2020},
  eprint = {2004.00648},
  archivePrefix = {arXiv}
}
@inproceedings{adelani-etal-2022-thousand,
  title     = {A Few Thousand Translations Go a Long Way! Leveraging Pre-trained Models for {A}frican News Translation},
  author    = {Adelani, David and Alabi, Jesujoba and Fan, Angela and Kreutzer, Julia and others},
  booktitle = {Proceedings of NAACL-HLT 2022},
  pages     = {3053--3070},
  year      = {2022},
  url       = {https://aclanthology.org/2022.naacl-main.223}
}
```

Full author lists: [`archive/notes/v3_data/citations_for_langbridge_ai_v3.txt`](../archive/notes/v3_data/citations_for_langbridge_ai_v3.txt).
