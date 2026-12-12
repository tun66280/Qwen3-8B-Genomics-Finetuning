import argparse
import json
from collections import Counter
from pathlib import Path

def pct(n,d):
    return round(100*n/d,4) if d else None

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    if args.input.resolve() == args.output.resolve():
        p.error("Input and output must be different files.")
    rows = [json.loads(l) for l in Path(args.input).read_text(encoding='utf-8').splitlines() if l.strip()]
    n = len(rows)
    if not n: raise ValueError('No judgments found')
    if len({r['id'] for r in rows}) != n: raise ValueError('Duplicate judgment IDs')
    counts = Counter(r['winner'] for r in rows)
    w,l,t,i = (counts[k] for k in ('sft','base','tie','inconsistent'))
    c = w+l+t
    if c+i != n: raise ValueError('Unknown winner label')
    calls = [r[k] for r in rows for k in ('judgment_1','judgment_2')]
    metrics = dict(num_conversations=len({r['conversation_id'] for r in rows}),
        total_comparisons=n,total_judge_calls=len(calls),judge_models=sorted({j['judge_model'] for j in calls}),
        reference_answer_provided=False,source_paper_provided=False,bidirectional_judging=True,
        sft_wins=w,base_wins=l,ties=t,inconsistent_judgments=i,
        sft_win_rate_percent=pct(w,n),base_win_rate_percent=pct(l,n),tie_rate_percent=pct(t,n),
        inconsistency_rate_percent=pct(i,n),judge_consistency_percent=pct(c,n),
        sft_tie_adjusted_win_rate_percent=pct(w+0.5*t,c),base_tie_adjusted_win_rate_percent=pct(l+0.5*t,c),
        base_token_limit_count=sum(r['base_reached_token_limit'] for r in rows),
        sft_token_limit_count=sum(r['sft_reached_token_limit'] for r in rows),
        judge_total_input_tokens=sum(j['input_tokens'] for j in calls),
        judge_total_output_tokens=sum(j['output_tokens'] for j in calls))
    path = Path(args.output); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(metrics,indent=4)+'\n',encoding='utf-8')
    print(json.dumps(metrics,indent=4))

if __name__ == '__main__':
    main()
