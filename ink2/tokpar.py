"""Long chat messages turned into tokens on several cores, with the same token ids (INK2_TOKPAR=1).

The image's Inkling renderer tokenizes every text block of every message on each request, one block after another on
one core, at about 1.6 us per token: 0.5 s for a conversation of 300K tokens before the engine sees it, which is most
of the first token when a long conversation resumes from its cached KV, and part of every long prompt's.

Here a block of INK2_TOKPAR_MIN characters or more is cut into pieces of about INK2_TOKPAR_PIECE characters, and the
pieces are tokenized at once (the tokenizer library's own thread pool, INK2_TOKPAR_THREADS threads). A cut goes only
where the tokenizer's pre-tokenizer always ends one piece of text and starts the next one the same way, so the joined
ids are exactly the ids of the image's call (`encode(text, add_special_tokens=False, split_special_tokens=True)`):
  * after a CR or LF that is followed by neither whitespace nor '/' (a run of punctuation keeps trailing CR, LF and '/'),
  * before a space that follows a character other than whitespace (nothing keeps a space after a letter, digit or
    punctuation; the next piece starts with the space as it would in the whole text).
The pattern has no look-behind and its only look-ahead belongs to whitespace runs, which never end at a cut. Python's
whitespace class contains every character the tokenizer's regex treats as whitespace, so a cut found with it is one of
these points. The model's added tokens are all special and, with split_special_tokens, read as plain text.

Only the inkling2 renderer's adapter (split_special_tokens) takes this path; shorter blocks and other adapters keep the
image's call.
"""
import os
import re

_CUT = re.compile(r"(?<=\S)(?= )|(?<=[\r\n])(?=[^\s/])")


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


PIECE = _env_int("INK2_TOKPAR_PIECE", 8192)       # characters per piece of a long block
MIN_SPLIT = _env_int("INK2_TOKPAR_MIN", 16384)    # blocks of at least this many characters are cut
THREADS = _env_int("INK2_TOKPAR_THREADS", 16)     # the tokenizer library's thread pool (RAYON_NUM_THREADS)


def pieces(text, piece=None):
    """text cut at safe points about `piece` characters apart (one piece if none is found)"""
    piece = piece or PIECE
    out, start, n = [], 0, len(text)
    while n - start > piece + piece // 2:
        m = _CUT.search(text, start + piece)
        if m is None:
            break
        p = m.start()
        out.append(text[start:p])
        start = p
    out.append(text[start:])
    return out


def install():
    # the pool is built at its first use, which comes after this (the first request's tokenization)
    if THREADS > 0:
        os.environ.setdefault("RAYON_NUM_THREADS", str(THREADS))
    from vllm.renderers import inkling as R

    cls = R._HfBackedTmlTokenizer
    if getattr(cls, "_ink2_tokpar", False):
        return
    orig_init = cls.__init__
    orig_encode = cls.encode_text

    def __init__(self, tokenizer, split_special_tokens=False):
        orig_init(self, tokenizer, split_special_tokens)
        self._ink2_fast = None
        if not split_special_tokens:
            return
        try:
            from tokenizers import Tokenizer
            fast = Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
            fast.encode_special_tokens = True
        except Exception:
            return
        self._ink2_fast = fast

    def encode_text(self, text):
        fast = getattr(self, "_ink2_fast", None)
        if fast is None or len(text) < MIN_SPLIT:
            return orig_encode(self, text)
        ids = []
        for e in fast.encode_batch_fast(pieces(text), add_special_tokens=False):
            ids.extend(e.ids)
        return ids

    cls.__init__ = __init__
    cls.encode_text = encode_text
    cls._ink2_tokpar = True
    print(f"ink2: INK2_TOKPAR on (blocks of {MIN_SPLIT:,}+ characters tokenized in pieces of about {PIECE:,} on "
          f"{os.environ.get('RAYON_NUM_THREADS', 'all')} threads)", flush=True)
