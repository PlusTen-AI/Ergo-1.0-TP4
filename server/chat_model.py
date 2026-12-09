"""The model's part of the chat side (server/chat.py is the common frame, docs/iface.md §2). Ergo's prompt is encoded
straight to token ids, as the model maker's serving code does, so this file gives the frame its own Chat (chat.py:
chat_model.Chat), message normalisation and Parser.

Rendering: vLLM's encode_ergo_messages (vllm/renderers/ergo.py:156-213 @ b338d208; SGLang's serving_ergo.py
encode_messages is the same; both follow the checkpoint's chat_template.jinja, server/proto/, the format's source).
A turn is `Label<ctrl0>body<ctrl100>`, turns are joined by "\\n"; labels System (system, developer), User, Assistant,
CodeExecutor (tool, function). Without a system / developer message the default system prompt comes first. The tool
definitions close the first system turn ("\\nThe tool definition is:\\n\\n```json\\n[…]\\n```": compact JSON in client
key order, a missing root type / properties added, description "" when none). Every assistant turn writes its
reasoning block (<ctrl1>reasoning<ctrl2>, empty when none: past reasoning is kept), its content, then each call
<ctrl3>{"name":…,"arguments":{…}}<ctrl4>. The tool results after an assistant turn follow the order of its calls (by
tool_call_id; unmatched ones last). The generation prompt is "\\nAssistant<ctrl0><ctrl1>", + <ctrl2> with thinking off.

Tokens: each text piece is encoded alone (vLLM's segments) by tokenizer.json without its special added tokens — the
ids of the checkpoint's SentencePiece tokenizer.model, whose CONTROL pieces (<pad> <eos> <bos> <ctrl0…100>; <unk>) no
text encodes to, while its user-defined pieces (runs of "\\n", spaces and tabs, <mask>, <start_of_turn> …) are matched
in any text (engine/tests/chat_check.py compares the two). So client text spelling a control piece stays text, as in
vLLM and SGLang (server.plain_specials false: it becomes the token, as Hugging Face without sanitize_control_tokens).

Efforts: Ergo has one reasoning effort (model card: "Fixed reasoning effort"); its only switch is thinking on / off
(the template's enable_thinking; vLLM / SGLang also read chat_template_kwargs "thinking", vllm/tokenizers/ergo.py:260).
none / no_think / enable_thinking false / thinking false → off: the prompt closes the reasoning block and the reply
starts in content. A named effort picks only the [thinking] budget level: minimal / low → low, medium, high / xhigh /
max → high; none named → high — every level's budget 0 in serve.model.toml, so thinking is simply on (the model's
default, no budget).

Parser: vLLM's ergo parser (vllm/parser/ergo.py:54-95) = SGLang's ErgoOutputParser (serving_ergo.py:438-606): the
reply starts in reasoning (the prompt ends with <ctrl1>); <ctrl2> ends it; in content <ctrl1> reopens reasoning and
<ctrl3>…<ctrl4> is a call whose body is JSON {"name": str, "arguments": {…}} (arguments re-serialised as
json.dumps(…, ensure_ascii=False); {} when absent); a body that is not that, a cut-off call, or a call when no tools
are offered comes back as its text in content. Stray control tokens are dropped (reasoning: <ctrl1> <ctrl3> <ctrl4>;
content: <ctrl2> <ctrl4>; others are special and never decoded). Text is kept as generated (no whitespace trimming)
and text after the calls is kept. <ctrl100> and <eos> end the reply (generation_config eos [1, 248]: the scheduler
stops there). Not ported: vLLM's generic schema coercion of string argument values (parser_engine.py:481-506; SGLang
has none) and its literal-text match of "<ctrlN>" written as plain pieces (the ids decide here, as in SGLang).

Not in the chat side (sampler, docs/model.md "Strict thinking"): the official servers mask, while the reply reasons,
every special id but <ctrl2>, and <ctrl2> itself as the first reasoning token.

tool_choice required / named (P808 tool_grammar, server/grammar.py): the call decoded under vLLM's Ergo grammar
(vllm/tool_parsers/ergo_engine_tool_parser.py get_structural_tag, the replay rust/src/chat/tests/grammar_replay/
Ergo.txt): <ctrl3> {"name":NAME,"arguments": + the tool's parameters JSON schema ({"type":"object","properties":{}}
when none) + } <ctrl4>, the call markers matched by id; required: one or more calls back to back, then the end;
named or parallel_tool_calls false: one. The vocabulary as vLLM's ErgoTokenizer.xgrammar_tokenizer_info: byte pieces as
their byte, the special ids as bytes no text matches, the rest as their piece text (▁ = space); ends <eos> and
<ctrl100>. The reasoning before it is not part of this grammar (strict thinking covers it)."""
import dataclasses
import json
import os

from proto.stream import Detok, add_call, qlog

# ---- the frame's names (chat.py, proto/render.py; the Jinja path is not used) ----------------------------------------
OPEN, THINK, THINK_END, CALL, CALL_END, TURN_END = "<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl100>"
CALLS = CALLS_END = ""
GRAMMAR = ()
KNOWN_ROLES = ("system", "developer", "user", "assistant", "tool", "function")
KWARGS = ()
MSG_STARTS = (OPEN,)  # P146: <ctrl0> opens every turn (after its label); the last one opens the reply


def prepare_message(m):
    return m


# ---- efforts ---------------------------------------------------------------------------------------------------------
EFFORT_LEVEL = {"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}
EFFORT_DEFAULT = "high"
OFF_CLOSES_THINK = False  # (the renderer closes the block itself with thinking off)


def template_vars(thinking, level):
    """The thinking decision as the template's variable (the renderer reads it; level picks only the budget)."""
    return {"enable_thinking": bool(thinking)}


def tool_kwargs(body, kw):
    return kw


# ---- the renderer (vllm/renderers/ergo.py) ---------------------------------------------------------------------------
DEFAULT_SYSTEM_PROMPT = ("You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. "
                         "Do not present yourself as a real human being; act as a helpful assistant.")
LABELS = {"system": "System", "developer": "System", "user": "User", "assistant": "Assistant", "tool": "CodeExecutor",
          "function": "CodeExecutor"}
TEXT_PART_KEYS = {"text": "text", "input_text": "text", "output_text": "text", "refusal": "refusal"}
BILLING_HEADER = "x-anthropic-billing-header"  # the frame's rule: the first line of a system text with it is dropped


class TemplateError(ValueError):
    pass


def _text(i, content):
    """vllm/renderers/ergo.py:60-74: a string, or text parts joined with no separator (the template's text_of)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError(f"messages[{i}].content must be a string or an array of content parts")
    parts = []
    for p in content:
        if isinstance(p, str):
            parts.append(p)
            continue
        kind = p.get("type") if isinstance(p, dict) else None
        if kind not in TEXT_PART_KEYS:
            raise ValueError(f"messages[{i}]: Ergo chat messages accept only text content parts, got type {kind!r}")
        t = p.get(TEXT_PART_KEYS[kind])
        if not isinstance(t, str):
            raise ValueError(f"messages[{i}]: text parts need a string")
        parts.append(t)
    return "".join(parts)


def _arguments(i, a):
    """vllm/renderers/ergo.py:140-153: None → {}, a JSON string parsed ("" → {}), and an object it must be."""
    if a is None:
        return {}
    if isinstance(a, str):
        try:
            a = json.loads(a) if a.strip() else {}
        except ValueError as e:
            raise ValueError(f"messages[{i}]: tool-call arguments are not valid JSON: {e}") from e
    if not isinstance(a, dict):
        raise ValueError(f"messages[{i}]: Ergo tool-call arguments must be a JSON object")
    return a


def normalize_messages(messages):
    """OpenAI chat messages → what encode_ergo_messages reads: content as one string (parts joined with ""), reasoning
    (reasoning_content or reasoning), tool calls with object arguments, roles as sent (developer kept: its label is
    System; nothing merged). A system / developer text's billing-header line goes (the frame's rule)."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    out = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or not isinstance(m.get("role"), str):
            raise ValueError(f"messages[{i}] must be an object with a role")
        role = m["role"]
        if role not in LABELS:
            raise ValueError(f"Ergo chat does not support role {role!r}")
        text = _text(i, m.get("content"))
        if role in ("system", "developer") and text.startswith(BILLING_HEADER):
            text = text.partition("\n")[2]
        n = {"role": role, "content": text}
        if role == "assistant":
            rs = m.get("reasoning_content") or m.get("reasoning") or ""
            if not isinstance(rs, str):
                raise ValueError(f"messages[{i}].reasoning must be a string")
            n["reasoning"] = n["reasoning_content"] = rs
            calls = m.get("tool_calls") or []
            if not isinstance(calls, list):
                raise ValueError(f"messages[{i}].tool_calls must be an array")
            n["tool_calls"] = []
            for tc in calls:
                f = tc.get("function") if isinstance(tc, dict) else None
                if not isinstance(f, dict) or not isinstance(f.get("name"), str):
                    raise ValueError(f"messages[{i}].tool_calls: each call needs function.name")
                fn = {"name": f["name"], "arguments": _arguments(i, f.get("arguments"))}
                n["tool_calls"].append({"id": tc.get("id"), "type": "function", "function": fn})
        elif role in ("tool", "function") and m.get("tool_call_id") is not None:
            n["tool_call_id"] = m["tool_call_id"]
        out.append(n)
    return out


def _tool_definition(tool):
    """vllm/renderers/ergo.py:77-101: name, description ("" when none) and the full parameters schema in client key
    order, a missing root type added first and a missing properties right after type."""
    f = tool.get("function", tool)
    params = f.get("parameters")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise ValueError(f"tool {f.get('name')!r}: parameters must be a JSON object")
    if "type" not in params:
        params = {"type": "object", **params}
    if "properties" not in params:
        items, at = list(params.items()), list(params).index("type") + 1
        params = dict([*items[:at], ("properties", {}), *items[at:]])
    return {"type": "function", "function": {"name": f.get("name"), "description": f.get("description") or "",
                                             "parameters": dict(params)}}


def _tool_block(tools):
    payload = json.dumps([_tool_definition(t) for t in tools], ensure_ascii=False, separators=(",", ":"))
    return f"\nThe tool definition is:\n\n```json\n{payload}\n```"


def _order_tool_results(msgs):
    """vllm/renderers/ergo.py:113-137: each run of tool results after an assistant turn with calls, stably sorted by
    the position of its tool_call_id among the calls' ids (unmatched last)."""
    out, i = [], 0
    while i < len(msgs):
        m = msgs[i]
        out.append(m)
        i += 1
        if m["role"] != "assistant" or not m.get("tool_calls"):
            continue
        ids = [c.get("id") for c in m["tool_calls"]]
        end = i
        while end < len(msgs) and msgs[end]["role"] in ("tool", "function"):
            end += 1
        out.extend(sorted(msgs[i:end], key=lambda r: ids.index(r.get("tool_call_id"))
                          if r.get("tool_call_id") in ids else len(ids)))
        i = end
    return out


def _call_payload(call):
    return json.dumps({"name": call["function"]["name"], "arguments": call["function"]["arguments"]},
                      ensure_ascii=False, separators=(",", ":"))


def render_runs(messages, tools=None, thinking=True, add_generation_prompt=True):
    """encode_ergo_messages (vllm/renderers/ergo.py:156-213) with its enc() calls kept as text runs: a list of control
    piece names (str in CONTROL) and ("text", s) runs, each run encoded alone."""
    msgs = [dict(m) for m in messages]
    if not any(m["role"] in ("system", "developer") for m in msgs):
        msgs.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
    msgs = _order_tool_results(msgs)
    block = _tool_block(tools) if tools else None
    runs = []
    for i, m in enumerate(msgs):
        role = m["role"]
        if i > 0:
            runs.append(("text", "\n"))
        runs += [("text", LABELS[role]), OPEN]
        if role == "assistant":
            runs += [THINK, ("text", m.get("reasoning_content") or m.get("reasoning") or ""), THINK_END,
                     ("text", m.get("content") or "")]
            for c in m.get("tool_calls") or []:
                runs += [CALL, ("text", _call_payload(c)), CALL_END]
        else:
            text = m.get("content") or ""
            if block is not None and role in ("system", "developer"):
                text, block = text + block, None  # one string: a trailing "\n" merges with the block's, as in training
            runs.append(("text", text))
        runs.append(TURN_END)
    if not add_generation_prompt:
        return runs
    runs += [("text", "\nAssistant"), OPEN, THINK]
    if not thinking:
        runs.append(THINK_END)
    return runs


@dataclasses.dataclass(frozen=True)
class Rendered:
    """runs: render_runs' list; reasoning: the reply starts inside the reasoning block (the parser's and the
    scheduler's thinking state)."""
    runs: tuple
    reasoning: bool = False
    media: tuple = ()


def _off(v):
    return v in (False, 0, "false")


class Chat:
    media_tokens = 0  # (no media: text only)

    def __init__(self, model_dir, plain_specials=True):
        from tokenizers import Tokenizer
        self.model_dir, self.plain = model_dir, plain_specials
        path = os.path.join(model_dir, "tokenizer.json")
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
        self.special = {t["content"]: t["id"] for t in cfg["added_tokens"] if t.get("special")}
        cfg["added_tokens"] = [t for t in cfg["added_tokens"] if not t.get("special")]
        cfg["padding"] = cfg["truncation"] = None
        self.text_tok = Tokenizer.from_str(json.dumps(cfg))  # = SentencePiece: user-defined pieces kept, no control
        self.tok = Tokenizer.from_file(path)  # all added tokens (ids ↔ text; decoding, raw prompts with plain off)
        self.ctrl = {s: self.special[s] for s in (OPEN, THINK, THINK_END, CALL, CALL_END, TURN_END)}
        self.think, self.think_end = self.ctrl[THINK], self.ctrl[THINK_END]
        self.calls = self.calls_end = None
        self.call, self.call_end = self.ctrl[CALL], self.ctrl[CALL_END]
        self.markers = {self.think, self.think_end, self.call, self.call_end}
        self.msg_start = {self.ctrl[s] for s in MSG_STARTS}
        own, ours = os.path.join(model_dir, "chat_template.jinja"), os.path.join(os.path.dirname(
            os.path.abspath(__file__)), "proto", "chat_template.jinja")
        if qlog and os.path.exists(own) and os.path.exists(ours):  # the renderer ports this template: say if it moved
            with open(own, encoding="utf-8") as f, open(ours, encoding="utf-8") as g:
                if f.read() != g.read().split("\n", 1)[1]:
                    qlog.warn("chat", f"{own} differs from server/proto/chat_template.jinja (the renderer follows the "
                                      f"latter)")
        with open(os.path.join(model_dir, "generation_config.json")) as f:
            gc = json.load(f)
        eos = gc.get("eos_token_id", [])
        self.eos = set(eos if isinstance(eos, list) else [eos])  # 1 <eos>, 248 <ctrl100>
        self.defaults = {"temperature": gc.get("temperature", 1.0), "top_k": gc.get("top_k", -1),
                         "top_p": gc.get("top_p", 1.0)}  # T 1.0, top_p 0.99 (the model card's)

    def template_vars(self, thinking, level):
        return template_vars(thinking, level)

    def template_kwargs(self, body):
        """The client's chat_template_kwargs (the renderer reads "thinking" from it, as vLLM's resolve_thinking)."""
        return dict(body.get("chat_template_kwargs") or {})

    def render(self, messages, tools=None, thinking=True, level=EFFORT_DEFAULT, kwargs=None,
               add_generation_prompt=True):
        """→ Rendered. thinking: the frame's decision (chat.thinking_mode); chat_template_kwargs "thinking" false turns
        it off too (SGLang's and vLLM's switch)."""
        kw = kwargs or {}
        if "thinking" in kw and _off(kw["thinking"]):
            thinking = False
        try:
            runs = render_runs(messages, tools, bool(thinking), add_generation_prompt)
        except (TypeError, KeyError, AttributeError, ValueError) as e:
            raise TemplateError(f"the conversation cannot be rendered: {e}") from e
        return Rendered(tuple(runs), bool(thinking) and add_generation_prompt)

    def _split(self, text):
        """Text that may hold control pieces (server.plain_specials false) → runs, the control pieces as tokens."""
        out, at, n = [], 0, len(text)
        while at < n:
            j = text.find("<", at)
            if j < 0:
                break
            k = text.find(">", j)
            piece = text[j:k + 1] if k > 0 else ""
            if piece in self.special:
                if j > at:
                    out.append(("text", text[at:j]))
                out.append(piece)
                at = k + 1
            else:
                if j + 1 > at:
                    out.append(("text", text[at:j + 1]))
                at = j + 1
        if at < n:
            out.append(("text", text[at:]))
        return out

    def encode_chat(self, rendered):
        runs = rendered.runs
        if not self.plain:  # client text may hold the control tokens (as Hugging Face without sanitising)
            runs = [r for x in runs for r in (self._split(x[1]) if isinstance(x, tuple) else [x])]
        texts = [r[1] for r in runs if isinstance(r, tuple) and r[1]]
        enc = iter(self.text_tok.encode_batch(texts, add_special_tokens=False) if texts else ())
        ids = []
        for r in runs:
            if isinstance(r, str):
                ids.append(self.special[r])
            elif r[1]:
                ids.extend(next(enc).ids)
        return ids

    def force_ids(self, named=None):
        """tool_choice forcing: required → <ctrl3>; named → and the call's opening '{"name":"NAME' as the model writes
        it (the tokens it shares with the whole call's encoding: a last name piece that would merge with the closing
        quote is left to the model)."""
        ids = [self.call]
        if named:
            whole = self.encode_text(json.dumps({"name": named, "arguments": {}}, ensure_ascii=False,
                                                separators=(",", ":")))
            head = self.encode_text('{"name":' + json.dumps(named, ensure_ascii=False)[:-1])
            k = 0
            while k < min(len(whole), len(head)) and whole[k] == head[k]:
                k += 1
            ids += whole[:k]
        return ids

    def encode_text(self, text):
        return self.text_tok.encode(text, add_special_tokens=False).ids

    def call_grammar(self, tools, named=None, one=False, auto=False):
        """P808: the reply's calls from their first token (<ctrl3>, force_ids' first) as an xgrammar structural tag:
        named → that tool once; required → any of the tools, one or more (one: parallel_tool_calls false); auto → one
        call that the model opened itself, as vLLM's Ergo parser at its default --tool-strict-level function (the
        recipe's): a declared name, arguments any JSON object — the tool's schema only when it says strict: true."""
        tags = []
        for t in tools:
            f = t.get("function", t)
            if named is not None and f.get("name") != named:
                continue
            head = '{"name":' + json.dumps(f["name"], ensure_ascii=False) + ',"arguments":'
            schema = (f.get("parameters") or {"type": "object", "properties": {}}) \
                if not auto or f.get("strict") is True else {"type": "object"}
            tags.append({"type": "tag", "begin": {"type": "token", "token": self.call},
                         "content": {"type": "sequence", "elements": [
                             {"type": "const_string", "value": head},
                             {"type": "json_schema", "json_schema": schema, "style": "json"},
                             {"type": "const_string", "value": "}"}]},
                         "end": {"type": "token", "token": self.call_end}})
        return {"type": "structural_tag", "format": {"type": "tags_with_separator", "tags": tags, "separator": "",
                                                     "at_least_one": True,
                                                     "stop_after_first": bool(named is not None or one or auto)}}

    def grammar_vocab(self):
        """P808: (each token id's bytes for xgrammar's raw vocabulary, the end ids)"""
        if getattr(self, "_gvocab", None) is None:
            with open(os.path.join(self.model_dir, "tokenizer.json"), encoding="utf-8") as f:
                vocab = json.load(f)["model"]["vocab"]
            special = set(self.special.values())
            enc = [b""] * len(vocab)
            for piece, i in vocab.items():
                if i in special:
                    enc[i] = b"\xff" + str(i).encode()
                elif len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
                    enc[i] = bytes([int(piece[3:5], 16)])
                else:
                    enc[i] = piece.replace("\u2581", " ").encode()
            self._gvocab = enc
        return self._gvocab, sorted(self.eos)

    def encode(self, text):
        """A raw prompt (/v1/completions, /tokenize): as vLLM's ErgoTokenizer, text never becomes a control token
        (server.plain_specials false: the tokenizer with its added tokens)."""
        tk = self.text_tok if self.plain else self.tok
        return tk.encode_batch([text], add_special_tokens=False)[0].ids

    def decode(self, ids, skip_special_tokens=True):
        return self.tok.decode(list(ids), skip_special_tokens=skip_special_tokens)


# ---- the reply -------------------------------------------------------------------------------------------------------
def parse_call(text):
    """A call's body → (name, arguments dict), or None (vllm/parser/ergo.py:42-47 with SGLang's checks,
    serving_ergo.py:570-582): a JSON object with a string name and an object "arguments" ({} when absent)."""
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not obj["name"]:
        return None
    args = obj.get("arguments", {})
    return (obj["name"], args) if isinstance(args, dict) else None


class Parser:
    """Token ids of a reply → events (kind, value): ("reasoning", text), ("content", text), ("tool_delta", chunk),
    ("tool", call). thinking: the reply starts in the reasoning block. tools: the request's tool list (None: a call's
    body is content text); suppress: tool_choice "none" (a call the model writes anyway is dropped); max_calls:
    parallel_tool_calls false / named → the first call only."""

    def __init__(self, chat, thinking, tools=None, suppress=False, max_calls=None):
        self.c, self.tools, self.suppress = chat, (tools or None), bool(tools) and suppress
        self.state = "reasoning" if thinking else "content"
        self.det = Detok(chat)
        self.body, self.ncall, self.max_calls = [], 0, max_calls

    def _out(self, ev, kind, txt):
        if txt:
            if ev and ev[-1][0] == kind:
                ev[-1] = (kind, ev[-1][1] + txt)
            else:
                ev.append((kind, txt))

    def _call(self, ev, cut=False):
        body, self.body = self.body, []
        text = self.c.decode(body)
        call = None if cut or self.tools is None else parse_call(text)
        if call is None:
            if self.tools is not None and not cut and qlog:
                qlog.warn("parse", "malformed tool call kept as text")
            if not self.suppress:
                self._out(ev, "content", text)
            return
        if self.suppress or (self.max_calls is not None and self.ncall >= self.max_calls):
            return
        add_call(ev, self.ncall, call[0], call[1])
        self.ncall += 1

    def feed(self, ids, final=False):
        c, ev = self.c, []
        for t in ids:
            st = self.state
            if st == "call":
                if t == c.call_end:
                    self._call(ev)
                    self.state = "content"
                else:
                    self.body.append(t)
            elif st == "reasoning":
                if t == c.think_end:
                    self._out(ev, "reasoning", self.det.flush())
                    self.state = "content"
                elif t not in c.markers:
                    self._out(ev, "reasoning", self.det.add([t]))
            elif t == c.think:  # content: <ctrl1> reopens the reasoning
                self._out(ev, "content", self.det.flush())
                self.state = "reasoning"
            elif t == c.call:
                self._out(ev, "content", self.det.flush())
                self.state = "call"
            elif t not in c.markers:
                self._out(ev, "content", self.det.add([t]))
        if final:
            if self.state == "call":  # cut off inside a call (length): the client gets the text
                self._call(ev, cut=True)
            else:
                self._out(ev, self.state, self.det.flush())
        return ev
