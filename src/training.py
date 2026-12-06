#!/usr/bin/env python3
"""Single-GPU QLoRA supervised fine-tuning of Qwen3 on conversational JSONL."""

import argparse
import os
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dataset", type=Path, required=True,
                        help="Training JSONL file with a messages column.")
    parser.add_argument("--validation-dataset", type=Path, required=True,
                        help="Validation JSONL file with a messages column.")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Directory for checkpoints and final_adapter/.")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--precision", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--resume-from-checkpoint", type=Path, default=None,
                        help="Optional Trainer checkpoint directory (checkpoint-N).")
    args = parser.parse_args()

    for path in (args.train_dataset, args.validation_dataset):
        if not path.is_file():
            parser.error(f"Dataset file does not exist: {path}")
    if args.train_dataset.samefile(args.validation_dataset):
        parser.error("Training and validation must be different files.")
    if args.resume_from_checkpoint is not None and not args.resume_from_checkpoint.is_dir():
        parser.error(f"Checkpoint directory does not exist: {args.resume_from_checkpoint}")
    for name in ("epochs", "batch_size", "eval_batch_size", "gradient_accumulation_steps",
                 "learning_rate", "max_length"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive.")
    if (args.output_dir / "final_adapter").exists() and args.resume_from_checkpoint is None:
        parser.error("Final adapter already exists. Choose a new output directory or resume explicitly.")
    return args


def load_splits(train_path, validation_path):
    from datasets import load_dataset

    dataset = load_dataset(
        "json",
        data_files={"train": str(train_path), "validation": str(validation_path)},
    )

    for split in dataset:
        if not len(dataset[split]):
            raise ValueError(f"The {split} dataset is empty.")
        if "messages" not in dataset[split].column_names:
            raise ValueError(f"The {split} dataset must contain a messages column.")
        if "chat_template_kwargs" not in dataset[split].column_names:
            dataset[split] = dataset[split].add_column(
                "chat_template_kwargs",
                [{"enable_thinking": False} for _ in range(len(dataset[split]))],
            )

    return dataset["train"], dataset["validation"]


def main():
    args = parse_args()

    # Import after argument parsing so --help works without ML dependencies.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from trl import SFTConfig, SFTTrainer

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("This script is configured for a single GPU, not distributed training.")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this QLoRA training script.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one GPU with CUDA_VISIBLE_DEVICES before running this script.")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support BF16. Use --precision fp16 instead.")
    compute_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    print(f"GPU: {torch.cuda.get_device_name(torch.cuda.current_device())}", flush=True)

    train_dataset, valid_dataset = load_splits(args.train_dataset, args.validation_dataset)
    print(f"Training examples: {len(train_dataset)}", flush=True)
    print(f"Validation examples: {len(valid_dataset)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map={"": torch.cuda.current_device()},
        trust_remote_code=True,
    )
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = prepare_model_for_kbit_training(model)
    peft_model = get_peft_model(model, lora_config)
    peft_model.print_trainable_parameters()

    training_args = SFTConfig(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        max_length=args.max_length,
        assistant_only_loss=True,
        packing=False,
        bf16=args.precision == "bf16",
        fp16=args.precision == "fp16",
        gradient_checkpointing=True,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        eval_strategy="epoch",
        per_device_eval_batch_size=args.eval_batch_size,
        report_to="none",
    )
    trainer = SFTTrainer(
        model=peft_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        processing_class=tokenizer,
    )

    trainer.train(resume_from_checkpoint=(
        str(args.resume_from_checkpoint) if args.resume_from_checkpoint is not None else None
    ))

    # Save only the trained PEFT adapter and its configuration, not the base model.
    adapter_dir = args.output_dir / "final_adapter"
    trainer.model.save_pretrained(str(adapter_dir), safe_serialization=True)
    # The trainer may patch the Qwen chat template for assistant-only masking.
    trainer.processing_class.save_pretrained(str(adapter_dir))
    print(f"Final adapter saved to: {adapter_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
