"""Open-Jev, a decision task: a state, a question and a declared list of options go in, one probability per option
comes out. Same interface as tasks/mmlu_pro.py, so train.py trains and scores it like a multiple-choice task.

Tasks
  OpenJev      Open-Jev release-v2-redistributable (ZefanCai/Open-Jev, CC0): train / validation / test splits.
  OpenJev-ood  its "ood" split (test only).

Choices made here (not from the source):
  * the answer is one letter, the first token of the chat reply (thinking off); options are lettered A, B, ...;
    probabilities are the softmax over the letters of the declared options only (n_options, used by train.predict);
  * rows with a soft target (largest probability below 1; about 3.5% of Open-Jev) are left out of every split;
  * validation = a fixed random 1,000 of the hard validation rows (checkpoint selection only).
The dataset is downloaded data: it is only read here, never executed."""
import functools
import json

import numpy as np

REPO, CONFIG = "ZefanCai/Open-Jev", "release-v2-redistributable"
TASKS = ["OpenJev", "OpenJev-ood"]
N_LABELS = 16
MAX_LEN = 8192
HEAD = 64
N_VALIDATION = 1000


def _state_text(state):
    return state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)


def _prompt(state, question, options):
    assert 2 <= len(options) <= N_LABELS, len(options)
    lines = [f"{chr(ord('A') + i)}) {o}" for i, o in enumerate(options)]
    return (f"State:\n{_state_text(state)}\n\nQuestion: {question}\nOptions:\n" + "\n".join(lines)
            + "\nAnswer with the letter of the correct option.")


def _openjev(split):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(REPO, f"data/{CONFIG}/{split}-00000-of-00001.parquet", repo_type="dataset")
    table = pq.read_table(path, columns=["question", "options", "target", "state_json", "kind", "source"]).to_pylist()
    out = []
    for r in table:
        target = np.asarray(r["target"], dtype=np.float64)
        if target.max() < 1.0:  # soft target
            continue
        assert len(target) == len(r["options"])
        out.append((_prompt(json.loads(r["state_json"]), r["question"], r["options"]), int(target.argmax()),
                    len(r["options"]), f"{r['source']}|{r['kind']}"))
    return out


@functools.lru_cache(maxsize=None)
def _load(name, split):
    """[(prompt, class index, number of options, "source|kind")]"""
    if name == "OpenJev-ood":
        assert split == "test", "OpenJev-ood has a test split only"
        return _openjev("ood")
    assert name == "OpenJev" and split in ("train", "validation", "test"), (name, split)
    rs = _openjev(split)
    if split == "validation":
        keep = np.random.RandomState(0).permutation(len(rs))[:N_VALIDATION]
        rs = [rs[i] for i in sorted(keep)]
    return rs


def rows(name, split):
    return [(p, c) for p, c, _, _ in _load(name, split)]


def n_options(name, split):
    """Number of declared options of each row (same order as rows())."""
    return [n for _, _, n, _ in _load(name, split)]


def groups(name, split):
    """"source|kind" of each row (same order as rows()), for per-group tables."""
    return [g for _, _, _, g in _load(name, split)]


def encode(tok, prompt):
    """The prompt is the user turn and the answer letter is the first token of the reply (thinking off). Over-long
    prompts keep their first HEAD and their last MAX_LEN - HEAD tokens, so the question and the options survive."""
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True,
                                  enable_thinking=False)
    ids = ids["input_ids"] if hasattr(ids, "keys") else ids
    ids = list(ids[0]) if ids and isinstance(ids[0], (list, tuple)) else list(ids)
    return ids if len(ids) <= MAX_LEN else ids[:HEAD] + ids[-(MAX_LEN - HEAD):]


def label_token_ids(tok):
    ids = [tok(chr(ord("A") + i), add_special_tokens=False)["input_ids"][-1] for i in range(N_LABELS)]
    assert len(set(ids)) == N_LABELS, ids
    return ids


def build_train(tok, name):
    labels = label_token_ids(tok)
    data = []
    for prompt, cls in rows(name, "train"):
        p = encode(tok, prompt)
        data.append((p + [labels[cls]], len(p)))
    return data
