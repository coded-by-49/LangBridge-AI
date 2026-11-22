# Data

The data isn't stored in this repo.

- **LangBridge AI Igbo 1.0:** [coded-by-49/langbridge_ai_v3_igbo_datasets](https://huggingface.co/datasets/coded-by-49/langbridge_ai_v3_igbo_datasets) on Hugging Face.

  ```python
  from datasets import load_dataset
  train = load_dataset("coded-by-49/langbridge_ai_v3_igbo_datasets", split="train")
  ```

- **LangBridge v1:** the "LangBridge Wazobia" dataset has been deleted.

`samples/` holds two small JSONL files (14 rows) used to test the data scripts.

Details: [docs/data.md](../docs/data.md).
