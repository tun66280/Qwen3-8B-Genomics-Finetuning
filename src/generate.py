import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

BASE_MODEL = 'Qwen/Qwen3-8B'

@torch.inference_mode()
def generate(model, tokenizer, history, seed, max_tokens, temperature, top_p, top_k):
    set_seed(seed)
    prompt = tokenizer.apply_chat_template(history, tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(prompt, return_tensors='pt', add_special_tokens=False).to(model.device)
    output = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=True,
        temperature=temperature, top_p=top_p, top_k=top_k, pad_token_id=tokenizer.pad_token_id)
    tokens = output[0, inputs['input_ids'].shape[1]:]
    return {'response': tokenizer.decode(tokens, skip_special_tokens=True).strip(),
            'num_generated_tokens': len(tokens), 'reached_token_limit': len(tokens) >= max_tokens}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, type=Path)
    p.add_argument('--adapter', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--limit', type=int)
    p.add_argument('--max-new-tokens', type=int, default=2048)
    p.add_argument('--revision', default=None)
    p.add_argument('--base-model', default=BASE_MODEL)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--temperature', type=float, default=0.7)
    p.add_argument('--top-p', type=float, default=0.8)
    p.add_argument('--top-k', type=int, default=20)
    args = p.parse_args()
    if args.limit is not None and args.limit <= 0:
        p.error("--limit must be positive.")
    if args.dataset.resolve() == args.output.resolve():
        p.error("Dataset and output must be different files.")
    if args.max_new_tokens <= 0:
        p.error("--max-new-tokens must be positive.")
    if not (args.temperature > 0 and 0 < args.top_p <= 1 and args.top_k >= 0):
        p.error("Require temperature > 0, 0 < top-p <= 1, and top-k >= 0.")
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)['id'] for l in path.read_text().splitlines() if l.strip()} if path.exists() else set()
    examples = []
    with open(args.dataset, encoding='utf-8') as f:
        for c, line in enumerate(l for l in f if l.strip()):
            messages = json.loads(line)['messages']
            for t, message in enumerate(messages):
                if message['role'] == 'assistant':
                    examples.append({'id': f'{c}_{t}', 'conversation_id': c, 'turn_id': t, 'history': messages[:t]})
    examples = [e for e in examples[:args.limit] if e['id'] not in done]
    if not examples:
        print('No pending examples.'); return
    tokenizer = AutoTokenizer.from_pretrained(str(args.adapter))
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=False)
    base = AutoModelForCausalLM.from_pretrained(args.base_model, revision=args.revision,
        quantization_config=quant, device_map='auto')
    model = PeftModel.from_pretrained(base, str(args.adapter))
    model.eval()
    with path.open('a', encoding='utf-8') as f:
        for i, e in enumerate(examples, 1):
            seed = args.seed + e['conversation_id'] * 10000 + e['turn_id']
            with model.disable_adapter():
                b = generate(model, tokenizer, e['history'], seed, args.max_new_tokens, args.temperature, args.top_p, args.top_k)
            s = generate(model, tokenizer, e['history'], seed, args.max_new_tokens, args.temperature, args.top_p, args.top_k)
            f.write(json.dumps({**e, 'seed': seed, 'base': b, 'sft': s}, ensure_ascii=False)+'\n')
            f.flush()
            print(f'{i}/{len(examples)}: {e["id"]}', flush=True)

if __name__ == '__main__':
    main()
