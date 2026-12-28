"""Multi-step reasoning: generate a solution for every test problem, grade the answer in \\boxed{}, and score how well
the confidence separates right from wrong answers.

    python generate.py --out runs/math_seed1 --mode per_seq --samples 8 --eval_bs 32

--mode (where the confidence comes from):
  greedy      no sampling (the posterior mean, or plain LoRA), one greedy pass. Confidence = the mean probability of
              the generated tokens (geometric mean). The LoRA row of the paper.
  per_seq     N weight samples, each used for a whole sequence, one greedy pass per sample. Confidence = the share of
              the passes that agree with the majority answer. SketchLoRA: the samples are held as LoRA factors, the
              same objects that export_adapters.py writes to disk. BLoB: the noise on A is drawn once per pass, which
              is the variant of BLoB with a fixed sample.
  per_token   N greedy passes, with a new weight sample at every decoding step, drawn the way the method draws them
              (BLoB and C-LoRA as published; plain LoRA with dropout on, which is MC Dropout; Bayesian-LoRA).
  ensemble    one greedy pass per checkpoint of the run, for the --members checkpoints with the lowest validation
              NLL. The LoRA ensemble row of the paper.
Final answer: the majority answer of the N passes (ties go to the earlier pass; a pass without \\boxed{} does not
vote but counts in the denominator). An answer without \\boxed{} is wrong and has confidence 0.

Written to --result (default: generation_<mode>.json in --out): accuracy, AUROC of error detection and ECE per test
set, and the answers, correctness and confidence of every problem.

The other arguments are those of train.py (--method, --model, --checkpoint, ...): pass the ones of the run. Without
--checkpoint the step with the lowest validation NLL is used.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import LogitsProcessor, LogitsProcessorList

import train as T
from evaluation import metrics as M
from sketchlora import posterior as P
from tasks import reasoning as G


class ChosenLogProb(LogitsProcessor):
    """Keeps the log-probability of the token chosen at every decoding step and returns the scores unchanged, so the
    generated text is the same. The scores of the whole vocabulary are never stored. The last column of the
    input_ids received at step t is the token chosen at step t - 1, so only the log-softmax of the previous step is
    kept."""

    def __init__(self):
        self.prev, self.lp = None, []

    def __call__(self, input_ids, scores):
        if self.prev is not None:
            self.lp.append(self.prev.gather(1, input_ids[:, -1:]).squeeze(1))
        self.prev = torch.log_softmax(scores.float(), -1)
        return scores

    def finish(self, new):
        """new: the generated tokens (rows x steps). Returns the log-probability of each of them, same shape."""
        self.lp.append(self.prev.gather(1, new[:, -1:]).squeeze(1))
        lp = torch.stack(self.lp, 1)
        assert lp.shape == new.shape, (lp.shape, new.shape)
        return lp


def batches(tok, enc, bs, device):
    """Batches of prompts sorted from long to short, left-padded. Returns [(row indices, input_ids, mask)]."""
    order = sorted(range(len(enc)), key=lambda i: -len(enc[i]))
    out = []
    for b in range(0, len(enc), bs):
        idx = order[b:b + bs]
        ml = max(len(enc[i]) for i in idx)
        ids = torch.full((len(idx), ml), tok.pad_token_id, dtype=torch.long, device=device)
        am = torch.zeros_like(ids)
        for j, i in enumerate(idx):
            ids[j, ml - len(enc[i]):] = torch.tensor(enc[i], device=device)
            am[j, ml - len(enc[i]):] = 1
        out.append((idx, ids, am))
    return out


@torch.no_grad()
def generate(model, tok, data, n_rows, max_new, want_prob=False):
    """One greedy pass over `data` (from batches()). Returns (texts, mean log-probability of the generated tokens of
    each row or None, number of new tokens)."""
    texts, logp, n_tok = [None] * n_rows, [None] * n_rows, 0
    for idx, ids, am in data:
        rec = ChosenLogProb() if want_prob else None
        out = model.generate(input_ids=ids, attention_mask=am, max_new_tokens=max_new, do_sample=False,
                             temperature=None, top_p=None, top_k=None, repetition_penalty=1.0, use_cache=True,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, return_dict_in_generate=True,
                             logits_processor=LogitsProcessorList([rec]) if want_prob else None)
        new = out.sequences[:, ids.shape[1]:]
        ended = (new == tok.eos_token_id).cumsum(1)
        keep = (ended == 0) | ((ended == 1) & (new == tok.eos_token_id))  # up to the first end token, included
        n_tok += int(keep.sum())
        if want_prob:
            lp = rec.finish(new)
            mean_lp = (lp * keep).sum(1) / keep.sum(1).clamp(min=1)
        for j, i in enumerate(idx):
            texts[i] = tok.decode(new[j][keep[j]], skip_special_tokens=True)
            if want_prob:
                logp[i] = float(mean_lp[j])
    return texts, (logp if want_prob else None), n_tok


def vote(answers, kind="math"):
    """answers: the answers of the N passes for one problem (None = no \\boxed{}). Returns (majority answer, share of
    the passes that agree with it). Answers that are the same after normalisation count as one. A pass without an
    answer does not vote but counts in the denominator; with no answer at all the result is (None, 0)."""
    live = [i for i, a in enumerate(answers) if a is not None]
    if not live:
        return None, 0.0
    count = lambda i: sum(G.same(answers[i], answers[j], kind) for j in live)
    best = max(live, key=lambda i: (count(i), -i))  # ties go to the earlier pass
    return answers[best], count(best) / len(answers)


def grade(rows, texts, kind):
    """rows: [(problem, gold answer)]; texts[i][q]: the text of pass i for problem q. Returns the answers of every
    pass, the final answers, their agreement and their correctness."""
    n = len(texts)
    answers = [[G.final_answer(texts[i][q], kind) for i in range(n)] for q in range(len(rows))]
    if kind == "bbh":  # the text of an option in the box, not its letter: read it as the letter
        answers = [[G.bbh_letter(a, rows[q][0]) for a in row] for q, row in enumerate(answers)]
    final, agree = zip(*[vote(a, kind) for a in answers])
    correct = np.array([G.same(f, gold, kind) for f, (_, gold) in zip(final, rows)], dtype=np.float64)
    return answers, final, np.array(agree), correct


def summary(rows, answers, final, correct, conf, kind):
    """The scores of one test set and the per-problem details."""
    conf = np.where([f is None for f in final], 0.0, conf)  # no answer: confidence 0, for every method
    first = np.array([G.same(a[0], gold, kind) for a, (_, gold) in zip(answers, rows)], dtype=np.float64)
    both = 0 < correct.sum() < len(correct)
    line = {"rows": len(rows), "acc": round(100 * float(correct.mean()), 2),
            "acc_first_sample": round(100 * float(first.mean()), 2),
            "auroc": round(float(M.auroc(conf, correct == 1)), 4) if both else None,
            "ece": round(float(M.ece(conf, correct, bins=10)), 2), "mean_confidence": round(float(conf.mean()), 4),
            "no_boxed_pct": round(100 * float(np.mean([a is None for row in answers for a in row])), 2)}
    detail = [{"gold": gold, "answers": a, "final": f, "correct": int(c), "confidence": float(v)}
              for (_, gold), a, f, c, v in zip(rows, answers, final, correct, conf)]
    return line, detail


def top_steps(curve_file, key, k):
    """The k checkpoints with the lowest validation NLL, best first."""
    rows = sorted((json.loads(line) for line in open(curve_file)), key=lambda r: (r[key]["nll"], r["step"]))
    assert len(rows) >= k, f"{len(rows)} checkpoints in {curve_file}: too few for an ensemble of {k}"
    return [r["step"] for r in rows[:k]]


def blob_layers(model):
    return [m for m in model.modules() if hasattr(m, "lora_A_rho")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, add_help=False)
    ap.add_argument("--mode", required=True, choices=("greedy", "per_seq", "per_token", "ensemble"))
    ap.add_argument("--samples", type=int, default=8, help="N of per_seq and per_token")
    ap.add_argument("--members", type=int, default=3, help="number of checkpoints of the ensemble")
    ap.add_argument("--sets", nargs="+", default=list(G.TESTS), choices=G.TESTS)
    ap.add_argument("--max_new_tokens", type=int, default=768)
    ap.add_argument("--sample_seed", type=int, default=0, help="random seed of the weight samples")
    ap.add_argument("--result", default="", help="output file (.json)")
    ge, rest = ap.parse_known_args()
    if "-h" in rest or "--help" in rest:
        ap.print_help()
        sys.exit(0)
    args = T.parse_args(rest)
    mode = ge.mode
    n = 1 if mode == "greedy" else ge.members if mode == "ensemble" else ge.samples
    assert mode != "per_seq" or args.method in ("sketchlora", "blob"), "one fixed weight sample per sequence exists for sketchlora and blob only"
    assert mode != "ensemble" or n >= 2, "an ensemble needs at least two checkpoints"
    curve_file = os.path.join(args.out, "validation.jsonl")
    key = T.selection_key(args)
    if mode == "ensemble":
        paths = [os.path.join(args.out, f"step{s}.pt") for s in top_steps(curve_file, key, n)]
    else:
        paths = [args.checkpoint or os.path.join(args.out, f"step{T.best_step(curve_file, key)}.pt")]
    result = ge.result or os.path.join(args.out, f"generation_{mode}.json")
    torch.manual_seed(ge.sample_seed); torch.cuda.manual_seed_all(ge.sample_seed); np.random.seed(ge.sample_seed)
    device, t0 = torch.device("cuda" if torch.cuda.is_available() else "cpu"), time.time()
    model, tok = T.build(args, device)
    T.load_trainable(model, paths[0])
    T.set_sampling(model, args, False)  # no sampling: the posterior mean; LoRA dropout off
    model.eval()

    # how the weight sample changes: the pass after use(i) runs with sample i
    if mode == "per_seq" and args.method == "sketchlora":
        P.bank_samples(model, n, generator=torch.Generator(device=device).manual_seed(ge.sample_seed))
        use = lambda i: P.pick_sample(model, i)
    elif mode == "per_seq":  # BLoB: noise on A once, kept for the whole pass
        layers = blob_layers(model)
        mean_a = [{k: m.lora_A[k].weight.detach().clone() for k in m.lora_A_rho} for m in layers]
        gen = torch.Generator(device=device).manual_seed(ge.sample_seed)

        def use(i):
            for m, keep in zip(layers, mean_a):
                for k, a in keep.items():
                    noise = torch.randn(a.shape, device=a.device, dtype=torch.float32, generator=gen)
                    m.lora_A[k].weight.data.copy_(a + (m.lora_A_rho[k].detach().float() ** 2 * noise).to(a.dtype))
    elif mode == "per_token":
        T.set_sampling(model, args, True)
        use = lambda i: None
    elif mode == "ensemble":
        use = lambda i: T.load_trainable(model, paths[i])
    else:
        use = lambda i: None

    info = {"mode": mode, "samples": n, "method": args.method, "checkpoints": paths,
            "max_new_tokens": ge.max_new_tokens, "seed": ge.sample_seed, "sets": {}}
    for name in ge.sets:
        rows, kind = G.test_rows(name), G.kind_of(name)
        rows = rows[:args.rows] if args.rows else rows
        data = batches(tok, [G.prompt_ids(tok, p) for p, _ in rows], args.eval_bs, device)
        t1, texts, tokens, logp = time.time(), [], 0, None
        for i in range(n):
            use(i)
            run, logp, k = generate(model, tok, data, len(rows), ge.max_new_tokens, want_prob=mode == "greedy")
            texts.append(run)
            tokens += k
        seconds = time.time() - t1
        answers, final, agree, correct = grade(rows, texts, kind)
        conf = np.exp(np.array(logp)) if mode == "greedy" else agree
        line, detail = summary(rows, answers, final, correct, conf, kind)
        line.update({"new_tokens_per_s": round(tokens / seconds, 1), "minutes": round(seconds / 60, 1)})
        info["sets"][name] = {**line, "rows_detail": detail}
        print(f"    [gen] {name}: {json.dumps(line)}", flush=True)
        print(f"    [gen] example: {texts[0][0][-200:]!r}", flush=True)
    info["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(info, open(result, "w"), indent=1)
    print(f"RESULT {json.dumps({'result': result, 'mode': mode, 'samples': n, 'minutes': info['minutes']})}", flush=True)


if __name__ == "__main__":
    main()
