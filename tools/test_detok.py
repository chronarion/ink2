"""INK2_DETOK's test (CPU only, inside the image): the detokenizer primed with a clean suffix gives the text of the one
primed with the whole prompt.

  python3 tools/test_detok.py MODEL_DIR [CORPUS_JSON]

Prompts cut from real text (wiki, Chinese, code, emoji; when a corpus is given) and from random tokens at random
places, also inside multi-byte characters; continuations of the text's own next tokens, of random tokens (special and
byte-level ones included) and of the model's framing tokens. For each, vLLM's FastIncrementalDetokenizer as the image
builds it and as patched, with skip_special_tokens on and off: every step's text and the final output text equal."""
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from transformers import AutoTokenizer  # noqa: E402

from vllm import SamplingParams  # noqa: E402
from vllm.v1.engine import detokenizer as D  # noqa: E402

import ink2.detok as X  # noqa: E402

MODEL = sys.argv[1]
CORPUS = sys.argv[2] if len(sys.argv) > 2 else None
tok = AutoTokenizer.from_pretrained(MODEL)
rust = tok.backend_tokenizer
V = rust.get_vocab_size()
special = sorted(tok.all_special_ids) or [0]

orig_init = D.FastIncrementalDetokenizer.__init__
if getattr(D.FastIncrementalDetokenizer, "_ink2_detok", False):
    raise SystemExit("run without the sitecustomize hook (INK2_DETOK=0): the test installs the patch itself")


class Req:
    def __init__(self, ids, skip):
        self.request_id = "t"
        self.prompt_token_ids = ids
        self.sampling_params = SamplingParams(max_tokens=64, skip_special_tokens=skip)


def run(ids, cont, skip, patched):
    d = D.FastIncrementalDetokenizer.__new__(D.FastIncrementalDetokenizer)
    if patched:
        D.FastIncrementalDetokenizer.__init__(d, tok, Req(ids, skip))
    else:
        orig_init(d, tok, Req(ids, skip))
    steps = []
    for t in cont:
        steps.append(d.decode_next(t))
    return steps


texts = ["Hello world. " * 50, "中文文本测试，包含标点。" * 40, "emoji 😀👍🏽🇫🇷 mix " * 40, "def f(x):\n    return x * 2\n" * 30]
if CORPUS:
    raw = json.load(open(CORPUS))
    wiki = "".join(raw["wikitext_test"])
    texts += [wiki[i:i + 20000] for i in range(0, 400000, 20000)]
    texts += [d["text"][:20000] if isinstance(d, dict) else str(d)[:20000] for d in raw["zhwiki"][:20]]
rnd = random.Random(11)
X.install()                      # patched path below; the original kept in orig_init
cases = bad = fallback = 0
for t in texts:
    ids = rust.encode(t, add_special_tokens=False).ids
    for _ in range(25):
        cut = rnd.randint(1, max(1, len(ids) - 41))
        prompt = ids[:cut]
        kind = rnd.random()
        if kind < 0.5:
            cont = ids[cut:cut + 40]
        elif kind < 0.8:
            cont = [rnd.randrange(V) for _ in range(40)]
        else:
            cont = [rnd.choice(special) if rnd.random() < 0.5 else rnd.choice(ids) for _ in range(40)]
        if rnd.random() < 0.3:                       # a long prompt (past INK2_DETOK_MIN), its tail as above
            prompt = [rnd.randrange(V) for _ in range(rnd.randint(70, 400))] + prompt
        for skip in (True, False):
            cases += 1
            if len(prompt) > X.MIN_TOKENS and X.clean_suffix(rust, prompt[-23:]) is None:
                fallback += 1
            a = run(prompt, cont, skip, False)
            b = run(prompt, cont, skip, True)
            if a != b:
                bad += 1
                if bad <= 3:
                    print("MISMATCH", skip, prompt[-30:], cont[:10], a[:10], b[:10])
# prompts that end in raw bytes of the byte-level alphabet (pieces of multi-byte characters): no clean suffix for many
from tokenizers.pre_tokenizers import ByteLevel  # noqa: E402
vocab = rust.get_vocab()
alpha = ByteLevel.alphabet()
byte_ids = [vocab[c] for c in alpha if c in vocab]
high = [vocab[c] for c in alpha if c in vocab and ord(c) >= 0x100]   # (bytes >= 0x80 map above U+00FF... mostly)
pool = high or byte_ids
for k in range(600):
    base = rust.encode(texts[k % len(texts)][:3000], add_special_tokens=False).ids
    prompt = [rnd.randrange(V) for _ in range(80)] + base[: rnd.randint(1, len(base))] + \
        [rnd.choice(pool) for _ in range(rnd.randint(1, 30))]
    cont = [rnd.choice(pool) if rnd.random() < 0.6 else rnd.randrange(V) for _ in range(40)]
    for skip in (True, False):
        cases += 1
        if X.clean_suffix(rust, prompt[-23:]) is None:
            fallback += 1
        a1 = run(prompt, cont, skip, False)
        b1 = run(prompt, cont, skip, True)
        if a1 != b1:
            bad += 1
            if bad <= 3:
                print("MISMATCH bytes", skip, prompt[-10:], cont[:10], a1[:10], b1[:10])
print(f"detok: {cases} prompt / continuation pairs, {fallback} kept the whole-prompt stream: "
      f"{'PASS' if bad == 0 else f'FAIL ({bad})'}")
sys.exit(1 if bad else 0)
