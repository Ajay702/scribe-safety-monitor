"""One structured LLM call, cached on disk.

Two backends, same output:
- ANTHROPIC_API_KEY set -> the Messages API (stdlib urllib, tool-forced JSON).
- otherwise            -> the `claude` CLI in print mode (`claude -p --json-schema`).

Every answer is cached under cache/ by a hash of (model, system, prompt, schema), so re-running the evaluation or
rebuilding the dashboard never pays twice and the shipped results are reproducible.
"""
import hashlib, json, os, re, subprocess, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")
MODELS = {"sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5", "haiku": "claude-haiku-5-5"}


def _key(*parts):
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:24]


def call(prompt, *, system, schema, model="sonnet", tag="llm"):
    os.makedirs(CACHE, exist_ok=True)
    s = json.dumps(schema, sort_keys=True)
    path = os.path.join(CACHE, f"{tag}-{_key(model, system, prompt, s)}.json")
    if os.path.exists(path):
        return json.load(open(path))
    out = _api(prompt, system, schema, model) if os.environ.get("ANTHROPIC_API_KEY") else _cli(prompt, system, schema, model)
    json.dump(out, open(path, "w"), indent=1)
    return out


def _api(prompt, system, schema, model):
    body = {"model": MODELS.get(model, model), "max_tokens": 8000, "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "tools": [{"name": "answer", "description": "Return the answer", "input_schema": schema}],
            "tool_choice": {"type": "tool", "name": "answer"}}
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=json.dumps(body).encode(), headers={
        "x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01", "content-type": "application/json"})
    for i in range(4):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=300))
            return next(c["input"] for c in r["content"] if c["type"] == "tool_use")
        except Exception:
            if i == 3: raise
            time.sleep(10 * (i + 1))


def _cli(prompt, system, schema, model):
    cmd = ["claude", "-p", "--model", model, "--output-format", "json", "--no-session-persistence",
           "--system-prompt", system, "--json-schema", json.dumps(schema), "--tools", ""]
    err = ""
    for i in range(3):
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=900)
        try:
            out = json.loads(r.stdout)
            if out.get("is_error"): raise ValueError(str(out.get("result"))[:300])
            res = out.get("structured_output")
            if res is None:
                t = re.sub(r"^```(?:json)?|```$", "", out.get("result", "").strip(), flags=re.M).strip()
                res = json.JSONDecoder().raw_decode(t[t.index("{"):])[0]
            return res
        except Exception as e:
            err = f"{e} {r.stderr[-300:]}"
            time.sleep(15 * (i + 1))
    raise RuntimeError(f"claude -p failed: {err}")
