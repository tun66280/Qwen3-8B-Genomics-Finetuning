#!/usr/bin/env python3
"""Generate a response with a Qwen3 PEFT adapter using 4-bit NF4 inference.

Usage:
    python inference.py --adapter-dir adapter/final_adapter --prompt "Explain epistasis."
"""

import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter-dir", type=Path, required=True,
                        help="Existing directory containing adapter_config.json and adapter weights.")
    parser.add_argument("--prompt", required=True, help="User prompt.")
    parser.add_argument("--system-prompt", help="Optional system message.")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--double-quant", action=argparse.BooleanOptionalAction, default=False,
                        help="Enable double quantization (disabled by default to match training).")
    parser.add_argument("--enable-thinking", action="store_true", help="Enable Qwen3 thinking mode.")
    parser.add_argument("--greedy", action="store_true", help="Use greedy decoding instead of sampling.")
    args = parser.parse_args()
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive.")
    if not args.prompt.strip():
        parser.error("--prompt must not be empty.")
    if not (args.adapter_dir / "adapter_config.json").is_file():
        parser.error(f"No adapter_config.json in {args.adapter_dir}")
    elif not any((args.adapter_dir / name).is_file() for name in
                 ("adapter_model.safetensors", "adapter_model.bin")):
        parser.error(f"No adapter weights in {args.adapter_dir}")
    return args


def load_model(adapter_path, double_quant=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftConfig, PeftModel

    if not torch.cuda.is_available():
        raise RuntimeError("This 4-bit inference setup requires a CUDA GPU.")

    config = PeftConfig.from_pretrained(str(adapter_path))
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=double_quant,
    )
    load_kwargs = {}
    if getattr(config, "revision", None):
        load_kwargs["revision"] = config.revision

    base_model = AutoModelForCausalLM.from_pretrained(
        config.base_model_name_or_path,
        quantization_config=bnb_config,
        device_map="auto",
        **load_kwargs,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
    model = PeftModel.from_pretrained(base_model, str(adapter_path), is_trainable=False)
    model.eval()
    return model, tokenizer


def inference(prompt, model, tokenizer, max_new_tokens=1024, system_prompt=None,
              enable_thinking=False, greedy=False):
    import torch

    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    input_device = model.get_input_embeddings().weight.device
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(input_device)

    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": not greedy,
        "use_cache": True,
    }
    if not greedy:
        generation_kwargs.update(temperature=0.6, top_p=0.95, top_k=20)
    # Leave EOS configuration intact: Qwen3 may have multiple stopping tokens.
    if tokenizer.pad_token_id is not None:
        generation_kwargs["pad_token_id"] = tokenizer.pad_token_id

    with torch.inference_mode():
        outputs = model.generate(**inputs, **generation_kwargs)

    generated_tokens = outputs[0, inputs.input_ids.shape[1]:]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True)


def main():
    args = parse_args()
    model, tokenizer = load_model(args.adapter_dir, args.double_quant)
    response = inference(
        args.prompt, model, tokenizer,
        max_new_tokens=args.max_new_tokens,
        system_prompt=args.system_prompt,
        enable_thinking=args.enable_thinking,
        greedy=args.greedy,
    )
    print(response)


if __name__ == "__main__":
    main()
