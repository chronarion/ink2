"""Page-in at arrival, the API server's side (KV_HOST_GB with INK2_KV_HOST_PAGEIN=1; sitecustomize.py has the
engine's side and the reasons).

The API server keeps, per conversation, the token ids of its last prompt, found again by a hash of the request's
messages (chat) or of its text (completions). When a request arrives that continues a known conversation, and enough
other prompts have been computed since that the conversation's blocks may have left GPU memory, the ids go to the
engine as a page-in request before the new prompt is rendered and tokenized: the copy from the host store then runs
beside that work instead of after it. Nothing here changes what a request computes: a page-in request only makes the
blocks of a prefix resident, and a wrong guess (another conversation's ids, a conversation that is still resident)
costs the engine one lookup.

  INK2_KV_HOST_PAGEIN_MIN (8192)       conversations shorter than this many tokens are not paged in ahead
  INK2_KV_HOST_PAGEIN_VOLUME (0.5)     prompt tokens others must have had computed since the conversation's last
                                       request, as a share of the GPU KV cache, before it counts as possibly gone
  INK2_KV_HOST_PAGEIN_KEEP (33554432)  token ids kept in all (4 bytes each); the least recently used conversations go
  INK2_KV_HOST_PAGEIN_POOL (98304)     with INK2_GROW_POOL=1 (ink2/pool.py: the KV cache lends its free units to the
                                       experts, so a conversation's blocks leave GPU memory soon after the pool's
                                       hold on them ends): the cache counts as this many tokens for a conversation
                                       whose last request arrived longer ago than the hold (INK2_GROW_POOL_HOLD)
  INK2_KV_HOST_PAGEIN_TIMEOUT (15)     seconds after which a page-in request is given up
  request header x-ink2-pagein: 1 | 0  (tests) page this request's conversation in whatever the volume / never
"""
import asyncio
import contextvars
import hashlib
import json
import os
import sys
import time
import uuid
from array import array
from collections import OrderedDict

_E = os.environ.get
TAG = "ink2-pagein-"
MIN_TOKENS = int(_E("INK2_KV_HOST_PAGEIN_MIN", "8192"))
VOLUME = float(_E("INK2_KV_HOST_PAGEIN_VOLUME", "0.5"))
KEEP = int(_E("INK2_KV_HOST_PAGEIN_KEEP", str(32 << 20)))
TIMEOUT = float(_E("INK2_KV_HOST_PAGEIN_TIMEOUT", "15"))
TRACE = _E("INK2_KV_HOST_TRACE", "0") == "1"
POOL = _E("INK2_GROW_POOL", "0") == "1"
POOL_HOLD = float(_E("INK2_GROW_POOL_HOLD", "30"))
POOL_TOKENS = int(_E("INK2_KV_HOST_PAGEIN_POOL", "98304"))
CHUNK = 4096                    # completions: a text is looked up at these character boundaries
_LOG = lambda m: sys.stderr.write(f"INK2_PAGEIN {m}\n")
_CONV = OrderedDict()           # key -> (ids, cache salt, volume when last used, (length, hash) of a text | None, when)
_S = {"tokens": 0, "volume": 0, "sent": 0, "tasks": set(), "said": 0}
_CTX = contextvars.ContextVar("ink2_pagein", default=None)


def _h():
    return hashlib.blake2b(digest_size=16)


def chat_keys(request):
    """one key per prefix of the request's messages (what decides the rendered prompt comes first: model, tools,
    template options)"""
    h = _h()
    head = [getattr(request, "model", None), getattr(request, "tools", None),
            getattr(request, "chat_template_kwargs", None), getattr(request, "reasoning_effort", None),
            getattr(request, "cache_salt", None)]
    h.update(json.dumps(head, sort_keys=True, default=str).encode())
    keys = []
    for m in request.messages:
        if not isinstance(m, dict):
            m = m.model_dump() if hasattr(m, "model_dump") else dict(m)
        content = m.get("content")
        h.update(b"\x00" + str(m.get("role")).encode() + b"\x01")
        if isinstance(content, str):
            h.update(content.encode("utf-8", "surrogatepass"))
        elif content is not None:
            h.update(json.dumps(content, sort_keys=True, default=str).encode())
        rest = {k: v for k, v in m.items() if k not in ("role", "content") and v is not None}
        if rest:
            h.update(b"\x02" + json.dumps(rest, sort_keys=True, default=str).encode())
        keys.append(h.copy().digest())
    return keys


def text_keys(request):
    """completions with one text prompt: (keys at every CHUNK characters, the text), or None"""
    prompt = getattr(request, "prompt", None)
    if not isinstance(prompt, str) or len(prompt) < CHUNK:
        return None
    h = _h()
    h.update(json.dumps([getattr(request, "model", None), getattr(request, "cache_salt", None)], default=str).encode())
    keys = []
    for a in range(0, len(prompt) - CHUNK + 1, CHUNK):
        h.update(prompt[a:a + CHUNK].encode("utf-8", "surrogatepass"))
        keys.append(h.copy().digest())
    return keys, prompt


def _text_hash(text, n):
    h = _h()
    h.update(text[:n].encode("utf-8", "surrogatepass"))
    return h.digest()


def find(keys, text=None):
    """the longest known prefix of this request: (key, entry) or None"""
    for k in reversed(keys):
        e = _CONV.get(k)
        if e is None:
            continue
        if e[3] is not None:                        # a text: its whole length must be this text's beginning
            n, digest = e[3]
            if text is None or len(text) < n or _text_hash(text, n) != digest:
                continue
        return k, e
    return None


def _capacity(serving):
    try:
        n = serving.engine_client.vllm_config.cache_config.kv_cache_size_tokens
    except Exception:  # noqa: BLE001
        n = None
    return int(n) if n else 1 << 20


def arrival(serving, keys, raw_request=None, text=None):
    """a request has arrived: start the page-in of the conversation it continues, if it may have left GPU memory.
    Returns the matched entry's key and token count (for the volume the request adds)."""
    hit = find(keys, text)
    if hit is None:
        return None, 0
    key, (ids, salt, mark, _, when) = hit
    _CONV.move_to_end(key)
    force = None
    if raw_request is not None:
        try:
            force = raw_request.headers.get("x-ink2-pagein")
        except Exception:  # noqa: BLE001
            force = None
    gone = _S["volume"] - mark >= VOLUME * _capacity(serving)
    if not gone and POOL:                           # (the pool lends what the cache does not hold: see the module's text)
        gone = _S["volume"] - mark >= VOLUME * POOL_TOKENS and time.monotonic() - when >= POOL_HOLD
    if force != "0" and len(ids) >= MIN_TOKENS and (gone or force == "1"):
        task = asyncio.get_running_loop().create_task(_send(serving.engine_client, ids, salt))
        _S["tasks"].add(task)
        task.add_done_callback(_S["tasks"].discard)
    return key, len(ids)


async def _drain(gen):
    async for _ in gen:
        pass


async def _send(client, ids, salt):
    """the conversation's last prompt as a page-in request (the engine ends it when its blocks are resident; it is
    given up here after TIMEOUT seconds, which also ends it there)"""
    try:
        from vllm.inputs.engine import tokens_input
        from vllm.sampling_params import RequestOutputKind, SamplingParams
        rid = TAG + uuid.uuid4().hex[:12]
        params = SamplingParams(max_tokens=1, temperature=0.0, detokenize=False, output_kind=RequestOutputKind.FINAL_ONLY)
        _S["sent"] += 1
        if TRACE or _S["sent"] in (1, 10, 100) or _S["sent"] % 1000 == 0:
            _LOG(f"page-in {_S['sent']}: {len(ids)} tokens ({len(_CONV)} conversations known, {_S['tokens']} token ids)")
        gen = client.generate(tokens_input(ids.tolist(), cache_salt=salt), params, rid)
        await asyncio.wait_for(_drain(gen), TIMEOUT)
    except asyncio.TimeoutError:
        pass                                        # (the usual end: the engine finished it without an output)
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001
        _S["said"] += 1
        if _S["said"] <= 3:
            _LOG(f"a page-in request failed ({e!r}); requests are served as without it")


def remember(key, engine_input, old_key=None, old_tokens=0, text=None):
    """the request's prompt is rendered: keep its token ids under its key, and count the tokens it adds to what
    others have had computed. Earlier turns of the conversation keep their entries (a request may continue any of
    them) until the least recently used ones make room."""
    try:
        ids = engine_input.get("prompt_token_ids") if engine_input.get("type") == "token" else None
    except Exception:  # noqa: BLE001
        ids = None
    if not ids:
        return
    _S["volume"] += max(0, len(ids) - old_tokens)
    prev = _CONV.pop(key, None)
    if prev is not None:
        _S["tokens"] -= len(prev[0])
    if len(ids) < MIN_TOKENS:
        return
    _CONV[key] = (array("i", ids), engine_input.get("cache_salt"), _S["volume"],
                  None if text is None else (len(text), _text_hash(text, len(text))), time.monotonic())
    _S["tokens"] += len(ids)
    while _S["tokens"] > KEEP and len(_CONV) > 1:
        _, old = _CONV.popitem(last=False)
        _S["tokens"] -= len(old[0])


def _later(*args, **kwargs):
    """remember() once the handler has returned (the token ids of a long prompt take a few milliseconds to copy)"""
    def run():
        try:
            remember(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            _S["said"] += 1
            if _S["said"] <= 3:
                _LOG(f"a prompt was not kept ({e!r}); requests are served as without it")
    asyncio.get_running_loop().call_soon(run)


def _capture(result, single):
    slot = _CTX.get()
    if slot is None:
        return
    inputs = result[1] if (single is False and isinstance(result, tuple)) else result
    if isinstance(inputs, (list, tuple)) and len(inputs) == 1 and isinstance(inputs[0], dict):
        slot["input"] = inputs[0]


def patch_chat(module):
    cls = module.OpenAIServingChat
    render, create = cls.render_chat_request, cls._create_chat_completion

    async def render_chat_request(self, request):
        result = await render(self, request)
        _capture(result, False)                     # (conversation, engine inputs)
        return result

    async def _create_chat_completion(self, request, raw_request=None):
        slot, old = {}, (None, 0)
        try:
            keys = chat_keys(request)
            old = arrival(self, keys, raw_request)
        except Exception as e:  # noqa: BLE001
            keys = None
            _S["said"] += 1
            if _S["said"] <= 3:
                _LOG(f"arrival hook failed ({e!r}); requests are served as without it")
        token = _CTX.set(slot)
        try:
            return await create(self, request, raw_request)
        finally:
            _CTX.reset(token)
            if keys and "input" in slot:
                _later(keys[-1], slot["input"], *old)
    cls.render_chat_request, cls._create_chat_completion = render_chat_request, _create_chat_completion
    _LOG(f"on: conversations of {MIN_TOKENS}+ tokens are paged in at arrival once {VOLUME:g} of the GPU KV cache has "
         f"been computed by other requests")


def patch_completion(module):
    cls = module.OpenAIServingCompletion
    render, create = cls.render_completion_request, cls._create_completion

    async def render_completion_request(self, request):
        result = await render(self, request)
        _capture(result, True)                      # engine inputs
        return result

    async def _create_completion(self, request, raw_request=None):
        slot, old, tk = {}, (None, 0), None
        try:
            tk = text_keys(request)
            if tk is not None:
                old = arrival(self, tk[0], raw_request, tk[1])
        except Exception as e:  # noqa: BLE001
            tk = None
            _S["said"] += 1
            if _S["said"] <= 3:
                _LOG(f"arrival hook failed ({e!r}); requests are served as without it")
        token = _CTX.set(slot)
        try:
            return await create(self, request, raw_request)
        finally:
            _CTX.reset(token)
            if tk is not None and tk[0] and "input" in slot:
                _later(tk[0][-1], slot["input"], *old, text=tk[1])
    cls.render_completion_request, cls._create_completion = render_completion_request, _create_completion
