"""Checks of the grading and of the generation helpers on CPU (no download).

    python tests/test_reasoning.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch

import generate as GEN
from tasks import reasoning as G


def test_math_grading():
    same = G.same
    for a, b in [("\\frac{1}{2}", "0.5"), ("\\dfrac{3}{4}", "3/4"), ("1,000", "1000"), ("10\\%", "10"), ("x=5", "5"),
                 ("\\text{east}", "east"), ("5\\text{ cm}", "5"), ("\\sqrt2", "\\sqrt{2}"), ("-\\frac{2}{4}", "-0.5"), (".5", "0.5")]:
        assert same(a, b) and same(b, a), (a, b, G.normalize(a), G.normalize(b))
    for a, b in [("1", "2"), (None, "1"), ("\\frac{1}{3}", "0.3"), ("A", "(A)"), ("x", "y")]:
        assert not same(a, b), (a, b)
    assert G.last_boxed("so \\boxed{\\frac{1}{2}} and then \\boxed{7}.") == "7"
    assert G.last_boxed("\\boxed{\\frac{a}{b}}") == "\\frac{a}{b}" and G.last_boxed("\\fbox{3}") == "3"
    assert G.last_boxed("no box here") is None and G.last_boxed("\\boxed{unclosed") is None
    assert G.final_answer("The answer is 4.") is None and G.final_answer("thus \\boxed{4}") == "4"
    print("OK math grading")


def test_bbh_grading():
    s = lambda a, b: G.same(a, b, "bbh")
    yes = [("A", "(A)"), ("(B)", "(B)"), ("\\text{(C)}", "(C)"), ("\\text{D}", "(D)"), ("(E) line", "(E)"), ("K. x", "(K)"),
           ("R", "(R)"), ("\\textbf{F}", "(F)"), ("yes", "Yes"), ("\\text{No}", "no"), ("No.", "No"), ("true", "True"),
           ("\\text{invalid}", "invalid"), ("\\text{valid }", "valid"), ("barn, damp, dot", "barn damp dot"),
           ("\\text{barn damp dot}", "barn damp dot"), ("\\text{barn}, \\text{damp}, \\text{dot}", "barn damp dot"),
           ("barn\\ damp\\ dot", "barn damp dot"), ("Barn damp\ndot", "barn damp dot")]
    no = [("A", "(B)"), (None, "(A)"), ("", "yes"), ("yes", "No"), ("valid", "invalid"), ("invalid", "valid"),
          ("True", "False"), ("barn dot damp", "barn damp dot"), ("barn damp", "barn damp dot"), ("Apple", "(A)"),
          ("line", "(E)"), ("a dog", "(A)"), ("none", "No")]
    for a, b in yes:
        assert s(a, b) and s(b, a), (a, b)
    for a, b in no:
        assert not s(a, b) and not s(b, a), (a, b)
    f = lambda t: G.final_answer(t, "bbh")
    for t, g in [("so \\boxed{(A)}", "(A)"), ("The answer is (K).", "(K)"), ("The correct option is B.", "(B)"),
                 ("the answer is **No**", "no"), ("the answer is $\\text{invalid}$", "invalid"),
                 ("So the answer is: Yes. But wait, the answer is no.", "No"),
                 ("I think the answer is \\boxed{yes}. The answer is no.", "yes"),
                 ("Therefore, the correct sentence is (B) little ancient Vietnamese cloth sweater.", "(B)"),
                 ("One is (A) x. So the edit is (D).", "(D)"), ("it is (A) but \\boxed{C}", "(C)")]:
        assert s(f(t), g), (t, f(t))
    for t in ["The answer is Because", "The answer is not clear", "nothing here", "the answer is 42", "it is (not) clear"]:
        assert f(t) is None, (t, f(t))
    prompt = "Q?\nOptions:\n(A) red ball\n(B) 02/18/2017\n(C) Catch-22\n(D) 11am to 1pm\n(E) same\n(F) same\n\nReason step by step"
    for a, g in [("red ball", "(A)"), ("\\text{Red ball}", "(A)"), ("02/18/2017", "(B)"), ("\\text{Catch-22}", "(C)"),
                 ("same", "same"), ("ball", "ball"), ("B", "B"), ("(D) x", "(D) x"), ("", ""), (None, None)]:
        assert G.bbh_letter(a, prompt) == g, (a, G.bbh_letter(a, prompt))
    assert G.kind_of("BBH") == "bbh" and G.kind_of("MATH-500") == G.kind_of("GSM8K") == "math"
    print("OK BBH grading")


def test_vote_and_summary():
    final, agree = GEN.vote(["A", "(A)", "B", None, "\\text{A}", "A.", "C", "(A) x"], "bbh")
    assert G._bbh(final) == "A" and agree == 5 / 8, (final, agree)
    assert GEN.vote(["No", "no", "\\text{No}", "yes"], "bbh") == ("No", 0.75)
    assert GEN.vote(["3", "4", "4", "3"]) == ("3", 0.5)  # a tie goes to the earlier pass
    assert GEN.vote([None, None]) == (None, 0.0)
    rows = [("p1", "4"), ("p2", "\\frac{1}{2}"), ("p3", "7")]
    texts = [["so \\boxed{4}", "\\boxed{0.5}", "no answer"], ["\\boxed{4}", "\\boxed{2}", "nothing"],
             ["\\boxed{5}", "\\boxed{\\frac{1}{2}}", "still nothing"]]
    answers, final, agree, correct = GEN.grade(rows, texts, "math")
    assert list(correct) == [1.0, 1.0, 0.0] and final[2] is None
    assert abs(agree[0] - 2 / 3) < 1e-12 and abs(agree[1] - 2 / 3) < 1e-12 and agree[2] == 0.0
    line, detail = GEN.summary(rows, answers, final, correct, agree, "math")
    assert line["acc"] == 66.67 and line["no_boxed_pct"] == 33.33 and detail[2]["confidence"] == 0.0
    assert line["auroc"] == 1.0
    print("OK vote, grade and summary")


class Tok:
    eos_token_id, pad_token_id = 1, 0

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(i)) for i in ids)


@torch.no_grad()
def reference_generate(model, tok, data, n_rows, max_new):
    """The plain way: keep the scores of the whole vocabulary of every step, read the chosen tokens at the end."""
    texts, logp = [None] * n_rows, [None] * n_rows
    for idx, ids, am in data:
        out = model.generate(input_ids=ids, attention_mask=am, max_new_tokens=max_new, do_sample=False, temperature=None,
                             top_p=None, top_k=None, repetition_penalty=1.0, use_cache=True, pad_token_id=tok.pad_token_id,
                             eos_token_id=tok.eos_token_id, output_scores=True, return_dict_in_generate=True)
        new = out.sequences[:, ids.shape[1]:]
        ended = (new == tok.eos_token_id).cumsum(1)
        keep = (ended == 0) | ((ended == 1) & (new == tok.eos_token_id))
        lp = torch.stack([torch.log_softmax(s.float(), -1).gather(1, new[:, t:t + 1]).squeeze(1)
                          for t, s in enumerate(out.scores)], 1)
        mean_lp = (lp * keep).sum(1) / keep.sum(1).clamp(min=1)
        for j, i in enumerate(idx):
            texts[i] = tok.decode(new[j][keep[j]], skip_special_tokens=True)
            logp[i] = float(mean_lp[j])
    return texts, logp


def test_generation_log_probability():
    from transformers import GPT2Config, GPT2LMHeadModel
    tok, vocab = Tok(), 50
    g = torch.Generator().manual_seed(1)
    enc = [torch.randint(2, vocab, (int(n),), generator=g).tolist() for n in torch.randint(3, 12, (20,), generator=g)]
    mixed = 0
    for bias in (0.0, 4.0, 8.0):  # the bias of the end token: rows of one batch end at different steps
        torch.manual_seed(0)
        model = GPT2LMHeadModel(GPT2Config(vocab_size=vocab, n_positions=128, n_embd=32, n_layer=2, n_head=2,
                                           bos_token_id=1, eos_token_id=1, initializer_range=0.3)).eval()
        model.lm_head.bias = torch.nn.Parameter(torch.zeros(vocab))
        model.lm_head.bias.data[1] = bias
        data = GEN.batches(tok, enc, 8, "cpu")
        for max_new in (1, 2, 24):
            t0, l0 = reference_generate(model, tok, data, len(enc), max_new)
            t1, l1, n1 = GEN.generate(model, tok, data, len(enc), max_new, want_prob=True)
            t2, l2, n2 = GEN.generate(model, tok, data, len(enc), max_new)
            lens = [len(t.split()) for t in t0]
            assert t0 == t1 == t2 and n1 == n2 == sum(lens) and l2 is None
            assert l0 == l1, max(abs(a - b) for a, b in zip(l0, l1))
            mixed += max_new == 24 and 0 < sum(n < max_new for n in lens) < len(enc) and max(lens) > 2
    assert mixed >= 1, "no batch with rows of different lengths was tested"
    print("OK generation: same text and the same log-probabilities as the plain way")


if __name__ == "__main__":
    test_math_grading()
    test_bbh_grading()
    test_vote_and_summary()
    test_generation_log_probability()
    print("RESULT all checks passed")
