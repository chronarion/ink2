"""The first token of a long prompt's answer turned into text without decoding the whole prompt (INK2_DETOK=1).

The image's incremental detokenizer primes the tokenizer library's decode stream with every token of the prompt
(`DecodeStream(ids=prompt_token_ids)`), and the stream's first step then decodes all of them to find where the new
text starts: 82 ms of the API server's main thread for a 231K-token prompt (20 ms at 60K), before the first token of
every request with such a prompt reaches the client, a third of the time to the first token when a long conversation
comes back with its KV cache in GPU memory.

Here the stream is primed with the shortest suffix of 4 to 23 prompt tokens that decodes without a replacement
character, as vLLM's detokenizer did before it primed with the whole prompt. Such a suffix starts on a character
boundary, so the text of the prompt before it and the text after it decode separately: every step returns what the
whole-prompt stream returns. A prompt with no such suffix (one that ends inside a character, or whose last tokens
decode to replacement characters anyway) keeps the whole-prompt stream; so do prompts of up to INK2_DETOK_MIN tokens.
"""
import os

MIN_TOKENS = int(os.environ.get("INK2_DETOK_MIN", "64"))


def clean_suffix(tokenizer, ids):
    """the shortest suffix of 4-23 tokens of ids whose text has no replacement character, or None"""
    for i in range(4, min(len(ids) + 1, 24)):
        s = ids[-i:]
        if "�" not in tokenizer.decode(s):
            return s
    return None


class _Prompt:
    """the request as the detokenizer sees it, with a shorter prompt"""
    __slots__ = ("_r", "prompt_token_ids")

    def __init__(self, request, ids):
        self._r = request
        self.prompt_token_ids = ids

    def __getattr__(self, name):
        return getattr(self._r, name)


def install():
    from vllm.v1.engine import detokenizer as D

    cls = D.FastIncrementalDetokenizer
    if getattr(cls, "_ink2_detok", False):
        return
    orig_init = cls.__init__

    def __init__(self, tokenizer, request):
        ids = request.prompt_token_ids
        if ids is not None and len(ids) > MIN_TOKENS:
            s = clean_suffix(tokenizer._tokenizer, list(ids[-23:]))
            if s is not None:
                request = _Prompt(request, s)
        orig_init(self, tokenizer, request)

    cls.__init__ = __init__
    cls._ink2_detok = True
    print(f"ink2: INK2_DETOK on (prompts of more than {MIN_TOKENS} tokens prime the decode stream with a short clean "
          f"suffix)", flush=True)
