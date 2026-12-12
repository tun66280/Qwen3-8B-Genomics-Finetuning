#!/usr/bin/env python3
"""Compare assistant-response perplexity of a Qwen3 PEFT adapter and its 4-bit base.

Usage: 
       python evaluate_perplexity.py --adapter-dir adapter/final_adapter --test-dataset sft_test_dataset.jsonl --output-dir evaluation_results
"""

import argparse
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter-dir", type=Path, required=True,
                        help="Existing directory containing adapter_config.json and adapter weights.")
    parser.add_argument("--test-dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--double-quant", action=argparse.BooleanOptionalAction, default=False,
                        help="Enable double quantization (disabled by default to match training).")
    parser.add_argument("--max-responses", type=int, default=None,
                        help="Optional smoke test on the first N assistant responses.")
    args = parser.parse_args()
    if args.max_responses is not None and args.max_responses <= 0:
        parser.error("--max-responses must be positive.")
    if not args.test_dataset.is_file():
        parser.error(f"Dataset not found: {args.test_dataset}")
    if not (args.adapter_dir / "adapter_config.json").is_file():
        parser.error(f"No adapter_config.json in {args.adapter_dir}")
    elif not any((args.adapter_dir / name).is_file() for name in
                 ("adapter_model.safetensors", "adapter_model.bin")):
        parser.error(f"No adapter weights in {args.adapter_dir}")
    return args


def prepare_examples(dataset, tokenizer):
    prepared = []
    split_tokenizations = 0
    for conversation_id, example in enumerate(dataset):
        messages = example["messages"]
        for turn_id, message in enumerate(messages):
            if message["role"] != "assistant":
                continue

            prompt = tokenizer.apply_chat_template(
                messages[:turn_id],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            full_text = tokenizer.apply_chat_template(
                messages[:turn_id + 1],
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            if not full_text.startswith(prompt):
                raise ValueError(f"Template prefix mismatch: {conversation_id}, {turn_id}")

            # Include the end-of-turn token, not the formatting newline.
            target_text = full_text[len(prompt):]
            if not target_text.endswith("<|im_end|>\n"):
                raise ValueError(f"Unexpected turn ending: {conversation_id}, {turn_id}")
            target_text = target_text[:-1]

            prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
            full_ids = tokenizer(prompt + target_text, add_special_tokens=False).input_ids

            # Ensure that the model sees exactly the inference prompt.
            # If tokenization merges across the boundary, encode the continuation
            # separately instead of accidentally masking an answer token.
            boundary_fallback = full_ids[:len(prompt_ids)] != prompt_ids
            if boundary_fallback:
                full_ids = prompt_ids + tokenizer(
                    target_text, add_special_tokens=False
                ).input_ids
                split_tokenizations += 1

            labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
            n_tokens = len(full_ids) - len(prompt_ids)
            if n_tokens <= 0 or not prompt_ids:
                raise ValueError(f"No valid target: {conversation_id}, {turn_id}")

            prepared.append({
                "conversation_id": conversation_id,
                "turn_id": turn_id,
                "input_ids": full_ids,
                "labels": labels,
                "n_tokens": n_tokens,
                "boundary_fallback": boundary_fallback,
            })
    if not prepared:
        raise ValueError("No assistant responses found.")
    print(f"Prepared {len(prepared)} responses")
    print(f"Scored tokens: {sum(e['n_tokens'] for e in prepared):,}")
    print(f"Longest sequence: {max(len(e['input_ids']) for e in prepared):,} tokens")
    print(f"Boundary tokenization fallbacks: {split_tokenizations}")
    return prepared


def evaluate_perplexity(model, examples, description):
    import torch
    from tqdm.auto import tqdm

    model.eval()
    total_nll = 0.0
    total_tokens = 0
    rows = []
    input_device = model.get_input_embeddings().weight.device

    for example in tqdm(examples, desc=description):
        input_ids = torch.tensor(
            [example["input_ids"]], dtype=torch.long, device=input_device
        )
        labels = torch.tensor(
            [example["labels"]], dtype=torch.long, device=input_device
        )
        n_tokens = (labels[:, 1:] != -100).sum().item()
        assert n_tokens == example["n_tokens"]

        outputs = model(
            input_ids=input_ids,
            labels=labels,
            use_cache=False,
        )
        mean_nll = outputs.loss.item()
        del outputs  # Release the logits before the next forward pass.
        if not math.isfinite(mean_nll):
            raise ValueError(f"Non-finite loss for {example['conversation_id']}, {example['turn_id']}")

        nll = mean_nll * n_tokens
        total_nll += nll
        total_tokens += n_tokens
        rows.append({
            "conversation_id": example["conversation_id"],
            "turn_id": example["turn_id"],
            "n_tokens": n_tokens,
            "nll": nll,
            "mean_nll": mean_nll,
        })

    avg_nll = total_nll / total_tokens
    return {
        "perplexity": math.exp(avg_nll),
        "mean_nll": avg_nll,
        "total_nll": total_nll,
        "total_tokens": total_tokens,
        "num_responses": len(rows),
        "rows": rows,
    }


def run_evaluation(args, adapter_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel, PeftConfig

    if not torch.cuda.is_available():
        raise RuntimeError("This 4-bit setup requires a CUDA GPU.")

    test_path = args.test_dataset
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    with test_path.open(encoding="utf-8") as f:
        test_dataset = [json.loads(line) for line in f if line.strip()]
    print(f"Conversations: {len(test_dataset)}")

    config = PeftConfig.from_pretrained(str(adapter_path))
    base_model_id = config.base_model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
    evaluation_examples = prepare_examples(test_dataset, tokenizer)

    if args.max_responses is not None:
        evaluation_examples = evaluation_examples[:args.max_responses]
        print(f"SMOKE TEST: scoring only {len(evaluation_examples)} responses")

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=args.double_quant,
    )
    load_kwargs = {}
    if getattr(config, "revision", None):
        load_kwargs["revision"] = config.revision
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id, quantization_config=bnb_config, device_map="auto", **load_kwargs
    )
    context_limit = getattr(base_model.config, "max_position_embeddings", None)
    longest = max(len(e["input_ids"]) for e in evaluation_examples)
    if context_limit is not None and longest > context_limit:
        raise ValueError(f"Sequence length {longest} exceeds model context {context_limit}.")
    model = PeftModel.from_pretrained(base_model, str(adapter_path), is_trainable=False)
    model.eval()

    with torch.inference_mode():
        finetuned_results = evaluate_perplexity(model, evaluation_examples, "Fine-tuned model")
        with model.disable_adapter():
            base_results = evaluate_perplexity(model, evaluation_examples, "Base model")

    base_ppl = base_results["perplexity"]
    finetuned_ppl = finetuned_results["perplexity"]

    assert base_results["total_tokens"] == finetuned_results["total_tokens"]
    reduction = 100 * (base_ppl - finetuned_ppl) / base_ppl

    print(f"{'Model':<24} {'Mean NLL':>12} {'Perplexity':>12}")
    print("-" * 50)
    print(f"{'Base model':<24} {base_results['mean_nll']:>12.4f} {base_ppl:>12.4f}")
    print(f"{'Fine-tuned model':<24} {finetuned_results['mean_nll']:>12.4f} {finetuned_ppl:>12.4f}")
    print(f"Perplexity reduction: {reduction:.2f}%")
    print(f"Scored tokens per model: {base_results['total_tokens']:,}")

    summary = {
        "base_model": base_model_id,
        "adapter_path": str(args.adapter_dir),
        "dataset": str(test_path),
        "num_conversations": len(test_dataset),
        "thinking_enabled": False,
        "quantization": "4-bit NF4",
        "double_quantization": args.double_quant,
        "smoke_test": args.max_responses is not None,
        "num_conversations_evaluated": len({e["conversation_id"] for e in evaluation_examples}),
        "boundary_tokenization_fallbacks": sum(e["boundary_fallback"] for e in evaluation_examples),
        "dataset_sha256": hashlib.sha256(test_path.read_bytes()).hexdigest(),
        "base_model_revision": getattr(base_model.config, "_commit_hash", None) or getattr(config, "revision", None),
        "package_versions": {name: version(name) for name in
                             ("torch", "transformers", "peft", "accelerate", "bitsandbytes")},
        "compute_dtype": str(compute_dtype),
        "includes_end_of_turn": True,
        "base": {k: v for k, v in base_results.items() if k != "rows"},
        "finetuned": {k: v for k, v in finetuned_results.items() if k != "rows"},
        "perplexity_reduction_percent": reduction,
    }
    (output_dir / "perplexity_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    keys = ["conversation_id", "turn_id", "n_tokens"]
    base_df = pd.DataFrame(base_results["rows"])[keys + ["mean_nll"]]
    finetuned_df = pd.DataFrame(finetuned_results["rows"])[keys + ["mean_nll"]]

    df = base_df.merge(
        finetuned_df,
        on=keys,
        suffixes=("_base", "_finetuned"),
        validate="one_to_one",
    ).rename(columns={
        "mean_nll_base": "base_mean_nll",
        "mean_nll_finetuned": "finetuned_mean_nll",
    })

    if len(df) != len(base_df) or len(df) != len(finetuned_df):
        raise ValueError("Base and fine-tuned response records do not match.")

    df["base_perplexity"] = np.exp(df["base_mean_nll"])
    df["finetuned_perplexity"] = np.exp(df["finetuned_mean_nll"])
    df.to_csv(output_dir / "per_response_perplexity.csv", index=False)
    print(f"Results saved to {output_dir.resolve()}")


def main():
    args = parse_args()
    run_evaluation(args, args.adapter_dir)


if __name__ == "__main__":
    main()
