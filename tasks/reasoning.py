"""Multi-step reasoning: data and grading.

Training and validation: the train split of nlile/hendrycks-MATH-benchmark (12,000 problems with a worked solution that
ends in \\boxed{}). A fixed random VAL problems are the validation set; rows longer than MAX_LEN tokens are not used.

Test sets:
  MATH-500  the test split of the same dataset. In distribution.
  GSM8K     the first GSM8K_ROWS problems of the test split of openai/gsm8k: grade-school word problems. The gold
            answer is the number after "####". Graded like MATH.
  BBH       BIG-Bench Hard, read from the JSON files of its official repository (see BBH_DIR): reasoning tasks that
            are not mathematics. Of the 27 tasks, 3 are left out: multistep_arithmetic_two and object_counting are
            arithmetic, too close to the training data; the answers of dyck_languages are brackets, which clash with
            \\boxed{}. Each of the other 24 tasks gives a fixed random BBH_PER_TASK problems (seed 0), 504 in all;
            the 3 problems with options whose gold answer is not an option letter are never drawn. The order takes one
            problem of every task in turn.

Prompt: one user turn, INSTRUCTION + problem; the reply is the solution and the end-of-sequence token. Thinking is off.
Grading: the content of the last \\boxed{} of the reply, compared as a string after the usual normalisation of the
MATH dataset; two numbers are compared by value. BBH: option letters are compared as letters, everything else (yes/no,
True/False, valid/invalid, sorted words) as text, case-insensitive and with commas read as spaces.
"""
import glob
import json
import os
import random
import re

INSTRUCTION = "Solve the following math problem. Show your reasoning, then give the final answer in \\boxed{}.\n\n"
MAX_LEN, VAL = 1024, 500
TESTS = ("MATH-500", "GSM8K", "BBH")
GSM8K_ROWS = 500
# git clone https://github.com/suzgunmirac/BIG-Bench-Hard data/BIG-Bench-Hard   (or set BBH_DIR to its bbh/ folder)
BBH_DIR = os.environ.get("BBH_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                 "data", "BIG-Bench-Hard", "bbh"))
BBH_SKIP, BBH_PER_TASK = ("multistep_arithmetic_two", "object_counting", "dyck_languages"), 21
BBH = ("{question}\n\nReason step by step, then end your reply with the final answer in \\boxed{{}}: the letter of the correct "
       "option if the options have letters, otherwise only the answer itself (yes or no, True or False, valid or invalid, or the "
       "sorted words separated by spaces).")


def kind_of(name):
    """How the answers of this test set are compared: "bbh" or "math"."""
    return "bbh" if name == "BBH" else "math"


def _math(split):
    from datasets import load_dataset
    return load_dataset("nlile/hendrycks-MATH-benchmark")[split]


def _split():
    rows = [(r["problem"], r["solution"], r["answer"]) for r in _math("train")]
    order = list(range(len(rows)))
    random.Random(0).shuffle(order)  # a fixed split, whatever the training seed
    val = set(order[:VAL])
    return [r for i, r in enumerate(rows) if i not in val], [rows[i] for i in order[:VAL]]


def train_rows():
    return _split()[0]


def val_rows():
    return _split()[1]


def test_rows(name):
    """[(problem, gold answer)]"""
    from datasets import load_dataset
    if name == "MATH-500":
        return [(r["problem"], r["answer"]) for r in _math("test")]
    if name == "GSM8K":
        rows = list(load_dataset("openai/gsm8k", "main")["test"])[:GSM8K_ROWS]
        return [(r["question"], r["answer"].split("####")[-1].strip().replace(",", "")) for r in rows]
    if name == "BBH":
        return [(BBH.format(question=q), a) for _, q, a in bbh_rows()]
    raise ValueError(name)


def bbh_rows():
    """[(task, problem, gold answer)], one problem of every task in turn."""
    tasks = []
    for f in sorted(glob.glob(os.path.join(BBH_DIR, "*.json"))):
        task = os.path.basename(f)[:-5]
        if task in BBH_SKIP:
            continue
        rows = [(task, r["input"], r["target"]) for r in json.load(open(f))["examples"]
                if "\n(A) " not in r["input"] or re.fullmatch(r"\([A-Z]\)", r["target"])]
        tasks.append(random.Random(0).sample(rows, BBH_PER_TASK))
    return [t[i] for i in range(BBH_PER_TASK) for t in tasks]


def prompt_ids(tok, problem):
    ids = tok.apply_chat_template([{"role": "user", "content": INSTRUCTION + problem}], add_generation_prompt=True,
                                  tokenize=True, enable_thinking=False)
    ids = ids["input_ids"] if hasattr(ids, "keys") else ids
    return list(ids[0]) if ids and isinstance(ids[0], (list, tuple)) else list(ids)


def encode_pairs(tok, rows):
    """[(token ids, prompt length)], the format of train.collate; the reply is the solution and the
    end-of-sequence token. Returns (rows, number of rows dropped for their length)."""
    data, dropped = [], 0
    for problem, solution, _ in rows:
        p = prompt_ids(tok, problem)
        ids = p + tok(solution, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        if len(ids) > MAX_LEN:
            dropped += 1
            continue
        data.append((ids, len(p)))
    return data, dropped


# ---------------------------------------------------------------- grading

_SAID_BBH = re.compile(r"(?:answer|option|choice)\s+is\s*:?\s*\**\$?(?:\\text\{)?"
                       r"(\(?[A-R]\)?(?![A-Za-z])|(?:[Yy]es|[Nn]o|[Tt]rue|[Ff]alse|[Vv]alid|[Ii]nvalid)\b)"
                       r"|\bis\s*:?\s*\**(\([A-R]\))")  # second form: "the correct sentence is (B) ...", the letter in brackets


def final_answer(text, kind="math"):
    """The final answer in a generated text. MATH and GSM8K: the content of the last \\boxed{} only. BBH: without a
    \\boxed{}, "the answer is X" (last occurrence) is read as well. None when neither is there. The same for every
    method."""
    a = last_boxed(text)
    if a is None and kind == "bbh":
        m = _SAID_BBH.findall(text)
        a = m[-1] if m else None
        a = (a[0] or a[1]) if isinstance(a, tuple) else a
    return a


def last_boxed(text):
    """The content of the last \\boxed{...} or \\fbox{...} (matched braces), or None."""
    i = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        depth += text[k] == "{"
        depth -= text[k] == "}"
        if depth == 0:
            return text[j + 1:k]
    return None


def _fix_fracs(s):
    parts = s.split("\\frac")
    out = parts[0]
    for part in parts[1:]:
        out += "\\frac"
        if part and part[0] == "{":
            out += part
        elif len(part) >= 2:
            a, b, rest = part[0], part[1], part[2:]
            out += "{" + a + "}" + (b + rest if b == "{" else "{" + b + "}" + rest)
        else:
            out += part
    return out


def normalize(s):
    """The usual answer normalisation of the MATH dataset (after _strip_string of Hendrycks et al.)."""
    s = str(s).replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac").replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\$", "").replace("$", "")
    s = re.sub(r"\\text\{\s*([^}]*)\}", lambda m: m.group(1) if m.start() == 0 else "", s)
    s = re.sub(r"\\(mbox|textbf|mathrm|mathbf)\{([^}]*)\}", r"\2", s)
    s = s.replace("\\%", "").replace("%", "").replace(" .", " 0.").replace("{.", "{0.")
    s = s.strip().rstrip(".")
    if s.startswith("."):
        s = "0" + s
    if len(s.split("=")) == 2 and len(s.split("=")[0]) <= 2:
        s = s.split("=")[1]
    s = re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s).replace(" ", "")
    s = _fix_fracs(s)
    if s == "0.5":
        s = "\\frac{1}{2}"
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    if m:
        s = "\\frac{" + m.group(1) + "}{" + m.group(2) + "}"
    return re.sub(r"(\d),(\d{3})", r"\1\2", s)


def _number(s):
    try:
        return float(s)
    except ValueError:
        m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(\d+)\}", s)
        return (-1 if m.group(1) else 1) * int(m.group(2)) / int(m.group(3)) if m and int(m.group(3)) else None


def _bbh(s):
    """Normalised BBH answer: an option letter (A to R, written as A, (A), A. or (A) followed by the option text)
    gives the capital letter, anything else its lower-case text with commas read as spaces."""
    s = re.sub(r"\\(?:text|textbf|texttt|mathrm|mathbf)\s*\{([^{}]*)\}", r"\1", str(s))
    s = " ".join(re.sub(r"\\[ ,;]|\\quad|~|,|\n", " ", s).split()).strip("\"'`$* ")
    m = re.match(r"\(([A-Ra-r])\)|([A-Ra-r])(?:$|[.:)])", s)
    return (m.group(1) or m.group(2)).upper() if m else s.rstrip(".").lower()


def bbh_letter(a, prompt):
    """When the box holds the text of an option and not its letter, return the letter of that option. The text has
    to equal exactly one option (after normalisation); otherwise the answer is returned as it is."""
    if a is None or re.fullmatch("[A-R]", _bbh(a)):
        return a
    hit = [l for l, t in re.findall(r"\n(\([A-R]\)) ([^\n]*)", prompt) if _bbh(t) == _bbh(a) != ""]
    return hit[0] if len(hit) == 1 else a


def same_bbh(a, b):
    return a is not None and b is not None and _bbh(a) != "" and _bbh(a) == _bbh(b)


def same(a, b, kind="math"):
    """Are two answers (already taken out of \\boxed{}) the same? kind is "math" or "bbh"."""
    if kind == "bbh":
        return same_bbh(a, b)
    if a is None or b is None:
        return False
    a, b = normalize(a), normalize(b)
    if a == b:
        return True
    x, y = _number(a), _number(b)
    return x is not None and y is not None and abs(x - y) < 1e-9
