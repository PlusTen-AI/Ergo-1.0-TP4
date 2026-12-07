#!/usr/bin/env python3
"""prompts.py — the correctness gate's prompts for Ergo as token ids, and the rows of the routing statistics.

Rendered with the checkpoint's chat_template.jinja through transformers' own path (AutoTokenizer → ErgoTokenizer,
apply_chat_template(..., tokenize=False)), then encoded without special tokens (the template writes no BOS,
add_bos_token is false); every encoding is checked against tokenizers' Tokenizer.from_file(tokenizer.json). No system
message: the template puts its default one in (with the tool definitions at its end when tools are given). A prompt
ends with the generation prompt 'Assistant<ctrl0><ctrl1>' (thinking on, the template's default).
  python3 tools/ref/prompts.py <model_dir> <out.json> [--rows <rows.jsonl> --rows-out <routing_rows.json>]
Prompts (each ≤ 512 tokens but long):
  code    a Python task
  reason  a word problem, step by step
  tools   a tools list (two functions), the user's question, the assistant's two tool calls and their results: the
          model answers from them
  long    ~4K tokens: transformers' modeling_ergo.py source (whole lines, as installed) and a question — the sliding
          layers see far more than their 512-token window
Routing rows (--rows, calibration chat rows, jsonl): each row's whole conversation (user,
assistant with its reasoning, tool calls and results; the row's tools) rendered without a generation prompt, cut to
--row-tokens tokens."""
import argparse
import hashlib
import json
import os

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city: temperature, conditions, wind and humidity.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name, optionally with the country, e.g. 'Paris, FR'."},
            "unit": {"type": "string", "enum": ["c", "f"], "description": "Temperature unit."}},
            "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "convert_currency", "description": "Convert an amount between two currencies at today's rate.",
        "parameters": {"type": "object", "properties": {
            "amount": {"type": "number"}, "from": {"type": "string", "description": "ISO 4217 code."},
            "to": {"type": "string", "description": "ISO 4217 code."}}, "required": ["amount", "from", "to"]}}},
]

WEATHER = {"city": "Paris, FR", "unit": "c", "observed_at": "2026-11-27T09:00:00+01:00", "temperature": 6.5,
           "feels_like": 3.9, "conditions": "light rain", "wind_kph": 18, "wind_dir": "SW", "humidity": 87}

CONVS = {
    "code": dict(messages=[{"role": "user", "content":
        "Write a Python function `merge_intervals(intervals)` that takes a list of (start, end) tuples, merges every "
        "pair that overlaps or touches, and returns the merged intervals sorted by start. Use type hints, a short "
        "docstring, and add three asserts that test it, including an empty list."}]),
    "reason": dict(messages=[{"role": "user", "content":
        "A train leaves city A at 9:00 at 80 km/h toward city B, 300 km away. A second train leaves B at 10:00 toward "
        "A at 100 km/h. At what time do they meet, and how far from A? Reason step by step, then give the answer in "
        "one line."}]),
    "tools": dict(tools=TOOLS, messages=[
        {"role": "user", "content": "I'm in Paris today. What's the weather right now in celsius, and how much is 50 "
                                    "euros in US dollars?"},
        {"role": "assistant", "reasoning_content": "Two tools: the weather and the conversion. I can call both.",
         "content": "",
         "tool_calls": [
             {"id": "call_1", "type": "function", "function": {"name": "get_weather",
                                                                "arguments": {"city": "Paris, FR", "unit": "c"}}},
             {"id": "call_2", "type": "function", "function": {"name": "convert_currency",
                                                                "arguments": {"amount": 50, "from": "EUR",
                                                                              "to": "USD"}}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(WEATHER, ensure_ascii=False)},
        {"role": "tool", "tool_call_id": "call_2",
         "content": json.dumps({"amount": 50, "from": "EUR", "to": "USD", "rate": 1.0812, "result": 54.06})}]),
}
LONG_QUESTION = ("\n```\n\nRead the source above and explain, step by step, what one ErgoDecoderLayer does to the hidden "
                 "states, from input_layernorm to feedforward_residual_gate.")


def row_messages(row):
    """A calibration row's messages in the template's field names (reasoning → reasoning_content)."""
    out = []
    for m in row["messages"]:
        m = dict(m)
        if "reasoning" in m:
            m["reasoning_content"] = m.pop("reasoning")
        out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--long-tokens", type=int, default=4096)
    ap.add_argument("--rows", default="")
    ap.add_argument("--rows-out", default="")
    ap.add_argument("--row-tokens", type=int, default=400)
    a = ap.parse_args()

    import transformers
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    from transformers.models.ergo import modeling_ergo

    tpath = os.path.join(a.model, "chat_template.jinja")
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]  # noqa: E731
    print(f"[prompts] transformers {transformers.__version__} · template sha256 {sha(tpath)} · tokenizer.json sha256 "
          f"{sha(os.path.join(a.model, 'tokenizer.json'))}")
    tok = AutoTokenizer.from_pretrained(a.model)
    raw = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))

    def enc(text):
        ids = tok(text, add_special_tokens=False)["input_ids"]
        assert ids == raw.encode(text, add_special_tokens=False).ids, "transformers and tokenizers disagree"
        return ids

    def render(messages, tools=None, gen=True):
        return tok.apply_chat_template(messages, tools=tools, add_generation_prompt=gen, tokenize=False)

    res = {}
    for name, kw in CONVS.items():
        res[name] = enc(render(kw["messages"], kw.get("tools")))
    # long: the longest whole-line prefix of modeling_ergo.py that keeps the prompt within --long-tokens
    lines = open(modeling_ergo.__file__, encoding="utf-8").read().split("\n")
    text = lambda n: render([{"role": "user", "content": "```python\n" + "\n".join(lines[:n]) + LONG_QUESTION}])  # noqa: E731
    lo, hi = 1, len(lines)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if len(enc(text(mid))) <= a.long_tokens else (lo, mid - 1)
    res["long"] = enc(text(lo))
    for name, ids in res.items():
        print(f"[prompts] {name}: {len(ids)} tokens · head {tok.decode(ids[:6])!r} · tail {tok.decode(ids[-12:])!r}")
    assert all(len(res[n]) <= 512 for n in CONVS) and len(res["long"]) > 2048
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"))

    if a.rows:
        rows = [json.loads(line) for line in open(a.rows)]
        out = {"ids": [], "rows": [], "row_tokens": a.row_tokens}
        for r in rows:
            ids = enc(render(row_messages(r), r.get("tools"), gen=False))[:a.row_tokens]
            out["ids"].append(r["id"])
            out["rows"].append(ids)
        n = sum(len(x) for x in out["rows"])
        print(f"[prompts] routing rows: {len(rows)} rows, {n} tokens ({min(len(x) for x in out['rows'])}–"
              f"{max(len(x) for x in out['rows'])} a row)")
        json.dump(out, open(a.rows_out, "w"))


if __name__ == "__main__":
    main()
