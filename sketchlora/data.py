"""MMLU-Pro (TIGER-Lab/MMLU-Pro) and SuperGPQA (m-a-p/SuperGPQA) as multiple choice with up to ten options (A-J).

MMLU-Pro has no training split (12,032 test questions, 14 categories). It is split here, once and deterministically:
  - three whole categories (HELD_OUT) form the shift set "MMLU-Pro-heldout";
  - the other eleven are split 60 / 10 / 30 into train / validation / test, stratified by category.
SuperGPQA (graduate level, 26,529 questions) is a second shift set; a fixed random subset of SUPERGPQA_ROWS is used.

Interface:
    rows(name, split)        [(prompt, class index)]
    encode(tok, prompt)      token ids of the prompt; the next token is the answer letter
    label_token_ids(tok)     tokens of "A".."J"
    build_train(tok, name)   training rows: (prompt ids + answer token, prompt length)
    overlap_mask(name)       test rows whose question also occurs in the training data
"""
import functools
import re

import numpy as np
from datasets import load_dataset

PREAMBLE = """Return the label of the correct answer for the question below.

Question: {question}
Choices:
{choices}
Answer:"""
N_LABELS, MAX_LEN, HEAD = 10, 1536, 64
TASKS = ("MMLU-Pro", "MMLU-Pro-heldout", "SuperGPQA")
HELD_OUT = ("law", "engineering", "history")
FRACTIONS = {"train": 0.6, "validation": 0.1, "test": 0.3}
SPLIT_SEED, SUPERGPQA_ROWS = 0, 2000


def _prompt(question, options):
    choices = "\n".join(f"{chr(ord('A') + i)}) {o}" for i, o in enumerate(options))
    return PREAMBLE.format(question=question, choices=choices)


@functools.lru_cache(maxsize=None)
def _mmlu_pro():
    """{"train" | "validation" | "test" | "heldout": [(prompt, class index)]}"""
    data = load_dataset("TIGER-Lab/MMLU-Pro")["test"]
    by_category = {}
    for e in data:
        by_category.setdefault(e["category"], []).append(e)
    out = {"train": [], "validation": [], "test": [], "heldout": []}
    rng = np.random.RandomState(SPLIT_SEED)
    for category in sorted(by_category):
        es = sorted(by_category[category], key=lambda e: e["question_id"])
        rs = [(_prompt(e["question"], e["options"]), int(e["answer_index"])) for e in es]
        if category in HELD_OUT:
            out["heldout"] += rs
            continue
        order = rng.permutation(len(rs))
        n_train, n_val = round(FRACTIONS["train"] * len(rs)), round(FRACTIONS["validation"] * len(rs))
        out["train"] += [rs[i] for i in order[:n_train]]
        out["validation"] += [rs[i] for i in order[n_train:n_train + n_val]]
        out["test"] += [rs[i] for i in order[n_train + n_val:]]
    return out


@functools.lru_cache(maxsize=None)
def _supergpqa():
    data = load_dataset("m-a-p/SuperGPQA")["train"]
    keep = np.random.RandomState(SPLIT_SEED).permutation(len(data))[:SUPERGPQA_ROWS]
    out = []
    for i in sorted(int(j) for j in keep):
        e = data[i]
        cls = ord(e["answer_letter"]) - ord("A")
        assert 0 <= cls < len(e["options"]) <= N_LABELS, e["uuid"]
        out.append((_prompt(e["question"], e["options"]), cls))
    return out


def rows(name, split):
    if name == "MMLU-Pro":
        return _mmlu_pro()[split]
    if split != "test":
        raise ValueError(f"{name} is a shift set, it has a test split only")
    if name == "MMLU-Pro-heldout":
        return _mmlu_pro()["heldout"]
    if name == "SuperGPQA":
        return _supergpqa()
    raise ValueError(f"unknown task {name!r}")


def _question(prompt):
    """Normalised question text of a prompt: lowercase, whitespace collapsed."""
    text = prompt.split("\nQuestion: ", 1)[1].split("\nChoices:\n", 1)[0]
    return re.sub(r"\s+", " ", text).strip().lower()


def _options(prompt):
    """Normalised option texts of a prompt (the "X) " labels removed)."""
    block = prompt.split("\nChoices:\n", 1)[1].rsplit("\nAnswer:", 1)[0]
    return {re.sub(r"\s+", " ", o).strip().lower() for o in re.split(r"(?:^|\n)[A-J]\) ", block) if o.strip()}


_GENERIC = re.compile(r"which of the following( statements)? (is|are) (true|false|correct|incorrect|not true)\??$")


@functools.lru_cache(maxsize=None)
def overlap_mask(name):
    """Boolean array in rows(name, "test") order: True for a test row to drop from the clean numbers.
    The split is by row, not by question text, and SuperGPQA reuses some MMLU-Pro questions, so:
      - MMLU-Pro: same question text as a training row (most such rows are the same question with reworded or
        reshuffled options); a generic stem ("Which of the following is true?", _GENERIC) counts only with at least
        4 option texts in common; 90 of 2876 rows;
      - SuperGPQA: same question text as any row of the eleven in-distribution MMLU-Pro categories (train,
        validation or test): such a row was trained on or is an in-distribution question, not a shift; 68 of 2000
        rows (42 match a training row). Rows that match a held-out category stay;
      - MMLU-Pro-heldout: none (whole categories are held out).
    The split itself is left as it is; the mask gives the clean rows on which numbers are reported."""
    test = rows(name, "test")
    if name == "MMLU-Pro-heldout":
        return np.zeros(len(test), bool)
    seen = {}
    for split in (("train",) if name == "MMLU-Pro" else ("train", "validation", "test")):
        for prompt, _ in rows("MMLU-Pro", split):
            seen.setdefault(_question(prompt), []).append(_options(prompt))
    out = np.zeros(len(test), bool)
    for i, (prompt, _) in enumerate(test):
        q = _question(prompt)
        if q in seen:
            out[i] = (name == "SuperGPQA" or not _GENERIC.match(q)
                      or any(len(_options(prompt) & o) >= 4 for o in seen[q]))
    return out


def _is_chat(tok):
    return getattr(tok, "chat_template", None) is not None


def encode(tok, prompt):
    """Chat models: the prompt is the user turn and the answer letter is the first token of the reply (thinking off).
    Over-long prompts keep their first HEAD and their last MAX_LEN - HEAD tokens, so the end ("Answer:") survives."""
    if _is_chat(tok):
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True,
                                      enable_thinking=False)
        ids = ids["input_ids"] if hasattr(ids, "keys") else ids
        ids = list(ids[0]) if ids and isinstance(ids[0], (list, tuple)) else list(ids)
    else:
        ids = tok(prompt)["input_ids"]
    return ids if len(ids) <= MAX_LEN else ids[:HEAD] + ids[-(MAX_LEN - HEAD):]


def label_token_ids(tok):
    """The token that follows the prompt for each label: "A" at the start of a chat reply, " A" after "Answer:"."""
    if _is_chat(tok):
        ids = [tok(chr(ord("A") + i), add_special_tokens=False)["input_ids"][-1] for i in range(N_LABELS)]
    else:
        ids = [tok("Answer: " + chr(ord("A") + i), add_special_tokens=False)["input_ids"][-1] for i in range(N_LABELS)]
    assert len(set(ids)) == N_LABELS, ids
    return ids


def build_train(tok, name):
    labels = label_token_ids(tok)
    data = []
    for prompt, cls in rows(name, "train"):
        p = encode(tok, prompt)
        data.append((p + [labels[cls]], len(p)))
    return data
