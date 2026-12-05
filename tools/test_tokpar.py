"""INK2_TOKPAR's test (CPU only, inside the image): the same token ids as the image's renderer.

  python3 tools/test_tokpar.py MODEL_DIR [CORPUS_JSON] [SOURCE_DIR]

1. Long blocks cut at the safe points and tokenized in pieces against the image's call, for real text (the KL test's
   corpus and source files when given) and random strings heavy in the characters the cut rule depends on, at piece
   sizes from 24 characters up (most cuts) to the default.
2. The patched renderer against the image's on conversations (tools, tool results, reasoning, names, long blocks):
   the same ids, also from 8 threads at once.
4. Raw prompts (/v1/completions): the patched `_tokenize_prompt` against the image's on the same texts, with the
   added tokens' text read as special tokens, under the request options that reach the tokenizer (its truncation to
   the context length, truncate_prompt_tokens on either side, add_special_tokens off, offsets, the tokenizer's own
   truncation side), the fast path taken where it should be; also from 8 threads at once.
"""
import json
import os
import random
import sys
import threading

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from transformers import AutoTokenizer  # noqa: E402

import ink2.tokpar as T  # noqa: E402

MODEL = sys.argv[1]
CORPUS = sys.argv[2] if len(sys.argv) > 2 else None
SRCDIR = sys.argv[3] if len(sys.argv) > 3 else None

tok = AutoTokenizer.from_pretrained(MODEL)
from tokenizers import Tokenizer  # noqa: E402

fast = Tokenizer.from_str(tok.backend_tokenizer.to_str())
fast.encode_special_tokens = True


def ref(text):
    return tok.encode(text, add_special_tokens=False, split_special_tokens=True)


def joined(text, piece):
    ps = T.pieces(text, piece)
    assert "".join(ps) == text
    ids = []
    for e in fast.encode_batch_fast(ps, add_special_tokens=False):
        ids.extend(e.ids)
    return ids, len(ps)


texts = []
if CORPUS:
    raw = json.load(open(CORPUS))
    wiki = "".join(raw["wikitext_test"])
    texts += [wiki[i:i + 200000] for i in range(0, len(wiki), 200000)]
    texts += [d["text"] if isinstance(d, dict) else str(d) for d in raw["zhwiki"]]
    texts += [json.dumps(d, ensure_ascii=False) for d in raw["no_robots_test"]]
    texts += [json.dumps(d, ensure_ascii=False) for d in raw["gsm8k_test"]]
if SRCDIR:
    texts += [open(os.path.join(SRCDIR, f), errors="replace").read() for f in sorted(os.listdir(SRCDIR))
              if os.path.isfile(os.path.join(SRCDIR, f)) and not f.endswith(".json")]
texts += [t.replace("\n", "\r\n") for t in texts[:50]]
rnd = random.Random(7)
alpha = (list(" " * 12) + list("\n" * 6) + ["\r", "\r\n", "\t", " ", "　", " ", "\x1c", "\x85", "/", "//",
         "'", "'s", "'T", "'ll"] + list("abcxyzABCXYZ") + list("0123456789") + list(".,;:!?()[]{}<>-_=+*&^%$#@~`|\\\"")
         + ["é", "ß", "ǅ", "ʰ", "ー", "中", "文", "한", "ا", "́", "‍", "😀", "👍🏽", "∑", "€", "²", "½", "Ⅷ",
            "<|message_user|>", "<|endoftext|>", "<|content_text|>"])
for k in range(4000):
    n = rnd.choice([1, 2, 5, 40, 400, 4000])
    texts.append("".join(rnd.choice(alpha) for _ in range(n)))

bad = cuts = 0
for t in texts:
    r = ref(t)
    for piece in (24, 300, 4096, T.PIECE):
        c, k = joined(t, piece)
        cuts += k - 1
        if c != r:
            bad += 1
            print("MISMATCH piece", piece, repr(t[:120]))
            break
print(f"1. {len(texts)} texts, {cuts} cuts: {'PASS' if bad == 0 else f'FAIL ({bad})'}")
ok1 = bad == 0

# 2. the renderer, patched against the image's
from vllm.renderers import inkling as R  # noqa: E402
from vllm.renderers.inkling_encoding import render_inkling2_messages  # noqa: E402

T.MIN_SPLIT, T.PIECE = 2000, 700
T.install()                     # (already done if sitecustomize's hook ran at the import above)
image = R._HfBackedTmlTokenizer(tok, split_special_tokens=True)
image._ink2_fast = None         # the reference: every block through the image's own call
ours = R._HfBackedTmlTokenizer(tok, split_special_tokens=True)
assert ours._ink2_fast is not None and image.__class__ is ours.__class__
probe = texts[0] * (1 + 3000 // max(1, len(texts[0])))
assert image.encode_text(probe) == ref(probe) and T.pieces(probe, 700) != [probe]


def long_text(n):
    s = texts[rnd.randrange(len(texts))]
    while len(s) < n:
        s += "\n\n" + texts[rnd.randrange(len(texts))]
    return s[:n]


tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a file",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]


def conversation(seed):
    g = random.Random(seed)
    msgs = [{"role": "system", "content": "You are a coding agent. " + long_text(g.choice([100, 3000]))}]
    for turn in range(g.randint(1, 6)):
        msgs.append({"role": "user", "content": long_text(g.choice([20, 800, 5000, 30000]))})
        if g.random() < 0.5:
            msgs.append({"role": "assistant", "content": None, "reasoning": long_text(g.choice([50, 900])),
                         "tool_calls": [{"id": f"c{turn}", "type": "function",
                                         "function": {"name": "read_file", "arguments": json.dumps({"path": "a.py"})}}]})
            msgs.append({"role": "tool", "tool_call_id": f"c{turn}", "name": "read_file",
                         "content": long_text(g.choice([200, 9000, 40000]))})
        msgs.append({"role": "assistant", "content": long_text(g.choice([30, 600, 4000]))})
    msgs.append({"role": "user", "content": long_text(g.choice([10, 300]))})
    return msgs


def render(adapter, msgs, with_tools):
    return render_inkling2_messages(msgs, adapter, tools=tools if with_tools else None, reasoning_effort=0.7)


convs = [conversation(s) for s in range(40)]
want = [render(image, m, i % 2 == 0) for i, m in enumerate(convs)]
bad = sum(render(ours, m, i % 2 == 0) != want[i] for i, m in enumerate(convs))
print(f"2. 40 conversations: {'PASS' if bad == 0 else f'FAIL ({bad})'}")
ok2 = bad == 0

errs = []


def worker(k):
    for i in range(k, len(convs), 8):
        if render(ours, convs[i], i % 2 == 0) != want[i]:
            errs.append(i)


th = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
[t.start() for t in th]
[t.join() for t in th]
print(f"3. 8 threads at once: {'PASS' if not errs else f'FAIL {errs}'}")
ok3 = not errs

# 4. raw prompts: the renderer's _tokenize_prompt, patched against the image's
from vllm.renderers.base import BaseRenderer  # noqa: E402
from vllm.renderers.params import TokenizeParams  # noqa: E402
from vllm.tokenizers.hf import get_cached_tokenizer  # noqa: E402

ctok = get_cached_tokenizer(tok)
assert R.InklingRenderer._tokenize_prompt is not BaseRenderer._tokenize_prompt


class Counted(T.RawTokenizer):
    taken = 0

    def encode(self, tok, text, kwargs):
        ids = super().encode(tok, text, kwargs)
        Counted.taken += ids is not None
        return ids


class Stub:
    """the renderer's parts that _tokenize_prompt uses"""
    _wants_offsets = BaseRenderer._wants_offsets
    _build_tokens_prompt = staticmethod(BaseRenderer._build_tokens_prompt)

    def __init__(self, raw):
        self._ink2_raw = raw

    def get_tokenizer(self):
        return ctok

    def _can_produce_offsets(self):
        return True


raw = Counted(ctok)
assert raw.add_ok and not raw.split
ours4, image4 = Stub(raw), Stub(None)
ctx = 1048576
cases = [TokenizeParams(max_total_tokens=ctx, max_output_tokens=16),
         TokenizeParams(max_total_tokens=ctx, max_output_tokens=16, add_special_tokens=False),
         TokenizeParams(max_total_tokens=None),
         TokenizeParams(max_total_tokens=900, max_output_tokens=16),
         TokenizeParams(max_total_tokens=ctx, max_output_tokens=16, truncate_prompt_tokens=500),
         TokenizeParams(max_total_tokens=ctx, max_output_tokens=16, truncate_prompt_tokens=500, truncation_side="left"),
         TokenizeParams(max_total_tokens=ctx, max_output_tokens=16, truncate_prompt_tokens=-1),
         TokenizeParams(max_total_tokens=ctx, max_output_tokens=16, return_token_offsets=True)]
specials = ["<|message_user|>", "<|endoftext|>", "<|content_text|>", "<|end_message|>", "<|message_model|>",
            "<|content_thinking|>", "<|begin_of_text|>", "<|content_invoke_tool_json|>"]
g4 = random.Random(11)


def raw_text(n):
    parts = []
    while sum(map(len, parts)) < n:
        parts.append(texts[g4.randrange(len(texts))][:g4.choice([50, 900, 9000, 60000])])
        if g4.random() < 0.5:
            parts.append(g4.choice(specials) + g4.choice(["", " ", "\n", "\n\n", "  ", "/", "x"]))
    return "".join(parts)[:n]


prompts4 = [raw_text(g4.choice([1500, 2500, 9000, 40000, 200000])) for _ in range(120)]
prompts4 += [t for t in texts if len(t) >= 2000][:60]
T.MIN_SPLIT = 2000
bad = fast_expected = 0


def check4(text, ci, params, pieces_):
    global bad, fast_expected
    want = BaseRenderer._tokenize_prompt(image4, {"prompt": text}, params)
    for piece in pieces_:
        T.PIECE = piece
        got = R.InklingRenderer._tokenize_prompt(ours4, {"prompt": text}, params)
        fast_expected += len(text) >= T.MIN_SPLIT and not params.return_token_offsets
        if got != want:
            bad += 1
            print("MISMATCH piece", piece, "case", ci, ctok.truncation_side, repr(text[:100]))


for text in prompts4:
    for ci, params in enumerate(cases):
        check4(text, ci, params, (24, 300, 700, 8192))
ctok.truncation_side = "left"
for text in prompts4[:40]:
    for ci in (3, 4):
        check4(text, ci, cases[ci], (300, 8192))
ctok.truncation_side = "right"
ok4 = bad == 0 and Counted.taken == fast_expected
print(f"4. raw prompts: {len(prompts4)} texts x {len(cases)} options x 4 piece sizes (+ left side), fast path "
      f"{Counted.taken} of {fast_expected}: {'PASS' if ok4 else f'FAIL ({bad})'}")

T.PIECE = 700
want4 = [BaseRenderer._tokenize_prompt(image4, {"prompt": t}, cases[0]) for t in prompts4]
errs4 = []


def worker4(k):
    for i in range(k, len(prompts4), 8):
        if R.InklingRenderer._tokenize_prompt(ours4, {"prompt": prompts4[i]}, cases[0]) != want4[i]:
            errs4.append(i)


th = [threading.Thread(target=worker4, args=(k,)) for k in range(8)]
[t.start() for t in th]
[t.join() for t in th]
print(f"5. raw prompts from 8 threads at once: {'PASS' if not errs4 else f'FAIL {errs4}'}")

sys.exit(0 if ok1 and ok2 and ok3 and ok4 and not errs4 else 1)
