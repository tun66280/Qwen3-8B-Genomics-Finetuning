# Qwen3-8B-Genomics-Finetuning

This project fine-tunes Qwen3-8B on genomics-focused data using parameter-efficient fine-tuning (PEFT). The objective of this work was to create a specialized model that can perform excellent reasoning on computational genomic topics-- utilizing published papers in the field.   
The source code is hosted on GitHub, while the trained model adapter and datasets are hosted on Hugging Face.

| Resource | Link |
| --- | --- |
| Pretrained model | Qwen3-8B |
| Fine-tuned adapter | Qwen3-8B-Genomics |
| Dataset | Qwen3-8B-Genomics-Dataset |

Model weights(PEFT adapter) and dataset files can be found on the linked Hugging Face.

https://huggingface.co/AnimOhene/Qwen3-8B-Genomics/tree/main  
https://huggingface.co/datasets/AnimOhene/Qwen3-8B-Genomics-Dataset/tree/main

## Installation

Clone the directory:

```bash
git clone https://github.com/tun66280/Qwen3-8B-Genomics-Finetuning.git
```

After cloning this repository, navigate to its root directory and install the dependencies:

```bash
pip install -r requirements.txt
```

## Dataset

The source used to curate the  dataset is biorxiv, specifically published papers from 2021 - 2025. The resulting dataset is a domain-specific one intended for the  computational genomics fine-tuning task.

To download the dataset files locally:

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="AnimOhene/Qwen3-8B-Genomics-Dataset",
    repo_type="dataset",
    local_dir="data"
)
```

The dataset is versioned on Hugging Face, so a specific dataset commit can be selected using the `revision` argument for reproducible experiments.

## Inference

The published model consists of a PEFT adapter and tokenizer files. The following example loads the adapter and its associated base model directly from Hugging Face:

```python
import torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

model_id = "AnimOhene/Qwen3-8B-Genomics"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoPeftModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype="auto"
)
```

## Fine-Tuning

The fine-tuning implementation is located in `src/training.py`. QLORA was the PEFT strategy.

## Evaluation

The evaluation methodology includes a separate LLM as judge(claude-sonnet-4-6) and evaluating the perplexity of the fine-tined and base model on the test dataset. The relevant implementations are located in `src` folder. No statistical test were done at the moment between the fine-tuned and base model( will be performed later).

The objective is to compare the fine-tuned model against the original Qwen3-8B model on genomics-related tasks. Quantitative results and detailed evaluation settings will be documented here when available.

## Limitations

This fine-tuned model is intended for research and educational purposes, and may generate inaccurate or unsupported scientific claims. The model is not intended for clinical decision-making.

## Author

Anim Ohene
