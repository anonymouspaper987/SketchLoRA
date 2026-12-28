"""Serve N exported SketchLoRA samples in an unmodified vLLM and predict with all of them.

    python serve_vllm.py --adapters adapters/qwen9b_seed1 --samples 16 --out runs/qwen9b_seed1/vllm

The adapters come from export_adapters.py. vLLM loads them through its own LoRA interface; nothing in vLLM is
changed. Every question is sent once per adapter (one generated token, with the log-probabilities of the ten answer
letters), and all requests of a test set go to vLLM in one call, which batches them itself.

Written to --out: predictions_<set>.npz with p (samples, rows, classes), p_mean (rows, classes), y and keep, in the
format of evaluation/evaluate.py, and vllm.json with the scores and the speed.

With --task math the adapters generate instead: every problem is solved once per adapter (greedy, up to
--max_new_tokens tokens), the majority answer is the final answer and the share of the adapters that agree with it is
the confidence, exactly as in generate.py --mode per_seq. Written to --out: vllm_generation.json.

    python serve_vllm.py --task math --adapters adapters/math_seed1 --samples 16 --out runs/math_seed1/vllm
"""
import argparse
import json
import os
import time

import numpy as np

from evaluation import metrics as M
from tasks import mmlu_pro as D

SETS = ("MMLU-Pro", "MMLU-Pro-heldout", "SuperGPQA")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapters", required=True, help="folder written by export_adapters.py")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--rows", type=int, default=0, help="use the first rows of every test set only; 0 = all")
    ap.add_argument("--task", default="mmlu_pro", choices=("mmlu_pro", "math"))
    ap.add_argument("--sets", nargs="+", default=["MATH-500", "GSM8K"], help="with --task math: the test sets")
    ap.add_argument("--max_new_tokens", type=int, default=768, help="with --task math")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    tok = AutoTokenizer.from_pretrained(args.model)
    labels = list(D.label_token_ids(tok))
    n, t0 = args.samples, time.time()
    rank = json.load(open(os.path.join(args.adapters, "sample_00", "adapter_config.json")))["r"]
    llm = LLM(model=args.model, dtype="bfloat16", enable_lora=True, max_loras=n + 1, max_cpu_loras=n + 1,
              max_lora_rank=max(64, rank), gpu_memory_utilization=0.85, seed=0)
    loras = [LoRARequest(f"sample_{i:02d}", i + 1, os.path.join(args.adapters, f"sample_{i:02d}")) for i in range(n)]
    mean = LoRARequest("mean", n + 1, os.path.join(args.adapters, "mean"))
    os.makedirs(args.out, exist_ok=True)
    if args.task == "math":
        return generation(args, llm, tok, loras, t0)
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprob_token_ids=labels, detokenize=False)

    def run(enc, reqs):
        """enc[j] is answered with the adapter reqs[j]. Returns probabilities (len(enc), classes) and seconds."""
        t = time.perf_counter()
        outs = llm.generate([{"prompt_token_ids": e} for e in enc], sp, lora_request=reqs, use_tqdm=False)
        t = time.perf_counter() - t
        lp = np.array([[o.outputs[0].logprobs[0][k].logprob for k in labels] for o in outs], dtype=np.float64)
        p = np.exp(lp - lp.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True), t

    info = {"adapters": args.adapters, "model": args.model, "samples": n, "load_seconds": round(time.time() - t0),
            "sets": {}}
    for name in SETS:
        rows = D.rows(name, "test")
        keep = ~D.overlap_mask(name)
        if args.rows:
            rows, keep = rows[:args.rows], keep[:args.rows]
        y = np.array([c for _, c in rows])
        enc = [D.encode(tok, p) for p, _ in rows]
        p_mean, t_mean = run(enc, [mean] * len(enc))
        p_mc, t_mc = run(enc * n, [lora for lora in loras for _ in enc])  # the requests of all adapters in one call
        p_mc = p_mc.reshape(n, len(enc), -1)
        np.savez_compressed(os.path.join(args.out, f"predictions_{name}.npz"), p=p_mc, p_mean=p_mean, y=y, keep=keep)
        line = {"rows": len(rows), "clean_rows": int(keep.sum()), "mean_seconds": round(t_mean, 1),
                "sample_seconds": round(t_mc, 1), "requests_per_s": round(len(rows) * n / t_mc, 1),
                "mean": {k: round(v, 4) for k, v in M.summary(p_mean[keep], y[keep]).items()},
                "samples": {k: round(v, 4) for k, v in M.summary(p_mc[:, keep].mean(0), y[keep]).items()}}
        info["sets"][name] = line
        print(f"    [vllm] {name}: {json.dumps(line)}", flush=True)
    info["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(info, open(os.path.join(args.out, "vllm.json"), "w"), indent=1)
    print(f"RESULT {json.dumps({'out': args.out, 'samples': n, 'minutes': info['minutes']})}", flush=True)


def generation(args, llm, tok, loras, t0):
    """Multi-step reasoning: all requests of a test set (problems x adapters) go to vLLM in one call."""
    from vllm import SamplingParams
    import generate as GEN
    from tasks import reasoning as G
    n = len(loras)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, repetition_penalty=1.0, skip_special_tokens=True)
    info = {"adapters": args.adapters, "model": args.model, "samples": n, "max_new_tokens": args.max_new_tokens,
            "load_seconds": round(time.time() - t0), "sets": {}}
    for name in args.sets:
        rows, kind = G.test_rows(name), G.kind_of(name)
        rows = rows[:args.rows] if args.rows else rows
        prompts = [{"prompt_token_ids": G.prompt_ids(tok, p)} for p, _ in rows]
        t = time.perf_counter()
        outs = llm.generate(prompts * n, sp, lora_request=[lora for lora in loras for _ in prompts], use_tqdm=False)
        t = time.perf_counter() - t
        texts = [[outs[i * len(rows) + q].outputs[0].text for q in range(len(rows))] for i in range(n)]
        tokens = sum(len(o.outputs[0].token_ids) for o in outs)
        answers, final, agree, correct = GEN.grade(rows, texts, kind)
        line, detail = GEN.summary(rows, answers, final, correct, agree, kind)
        line.update({"requests": len(outs), "new_tokens_per_s": round(tokens / t, 1), "minutes": round(t / 60, 1)})
        info["sets"][name] = {**line, "rows_detail": detail}
        print(f"    [vllm] {name}: {json.dumps(line)}", flush=True)
    info["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(info, open(os.path.join(args.out, "vllm_generation.json"), "w"), indent=1)
    print(f"RESULT {json.dumps({'out': args.out, 'samples': n, 'minutes': info['minutes']})}", flush=True)


if __name__ == "__main__":
    main()
