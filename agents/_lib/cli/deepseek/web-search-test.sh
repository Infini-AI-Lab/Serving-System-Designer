#!/bin/bash
# The patched web-search provider against a fake OpenRouter, offline: `web-search-test.sh [<dsh package dir>]`.
# The provider package is copied and patched (patch_dsh.py's search patches only); the package given is never changed.
# Default dir: the installed dsh, `$(npm root -g)/@deepseek-ai/dsh` (in the image). Needs node and python3.
# Checks: the profile's row loads under the patched schema; a search posts the query, model, key and web plugin to
# {baseURL}/chat/completions and maps url_citation annotations to sources and the text to the answer; each search is a
# line of $AGENT_LOGS/web-searches.jsonl without the key; past web_search_max a search is refused unsent; HTTP errors
# and a reply with no annotations are WEB_PROVIDER_ERROR; the default api still posts dsh's own /messages request.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PKG=${1:-$(npm root -g 2>/dev/null)/@deepseek-ai/dsh}
SRC="$PKG/node_modules/@deepseek-ai"
[ -d "$SRC/dsh-web-search-deepseek" ] || SRC="$(dirname "$PKG")"   # a global install keeps its dependencies beside it
[ -f "$SRC/dsh-web-search-deepseek/lib/index.js" ] || { echo "FAIL: no dsh-web-search-deepseek under $PKG"; exit 1; }
W=$(mktemp -d); FAKE=""
trap '[ -n "$FAKE" ] && kill "$FAKE" 2> /dev/null; rm -rf "$W"' EXIT
mkdir -p "$W/node_modules/@deepseek-ai" "$W/logs"
cp -r "$SRC/dsh-web-search-deepseek" "$W/node_modules/@deepseek-ai/"
for dep in schemastery dsh-credentials dsh-launch-environment dsh-web; do
  ln -s "$SRC/$dep" "$W/node_modules/@deepseek-ai/$dep"
done
python3 - "$HERE/patch_dsh.py" "$W" <<'PY' > /dev/null
import importlib.util, sys
spec = importlib.util.spec_from_file_location("pd", sys.argv[1]); mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.main(sys.argv[2], [p for p in mod.PATCHES if p["file"] == mod.SEARCH])
PY

# The fake: chat completions with two annotations (one repeated, one with a long body), a 402 for "fail me", none for
# "nothing", and an Anthropic body with a web_search_tool_result on /messages. Each request is logged, its key as a match.
cat > "$W/fake.py" <<'PY'
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
LOG = sys.argv[1]
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with open(LOG, "a") as f:
            f.write(json.dumps({"path": self.path, "auth_ok": self.headers.get("Authorization") == "Bearer sk-fake-key",
                                "body": body}) + "\n")
        text = json.dumps(body)
        if self.path.endswith("/messages"):
            code, out = 200, {"content": [{"type": "web_search_tool_result", "content": [
                {"type": "web_search_result", "url": "https://m.example/a", "title": "M"}]}]}
        elif "fail me" in text:
            code, out = 402, {"error": {"message": "Insufficient credits", "code": 402}}
        elif "nothing" in text:
            code, out = 200, {"choices": [{"message": {"role": "assistant", "content": "I found nothing."}}]}
        else:
            note = lambda u, t, c: {"type": "url_citation", "url_citation": {"url": u, "title": t, "content": c,  # noqa: E731
                                                                             "start_index": 0, "end_index": 1}}
            code, out = 200, {"choices": [{"message": {"role": "assistant", "content": "  FlashInfer added it [a].  ",
                "annotations": [note("https://a.example/1", "Page A", "  first page body  "),
                                note("https://a.example/1", "Page A again", "dup"),
                                note("https://b.example/2", "Page B", "x" * 5000)]}}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 20, "cost": 0.0071}}
        data = json.dumps(out).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
print(srv.server_address[1], flush=True)
srv.serve_forever()
PY
python3 "$W/fake.py" "$W/requests.jsonl" > "$W/port" & FAKE=$!
for _ in $(seq 50); do [ -s "$W/port" ] && break; sleep 0.1; done
PORT=$(cat "$W/port")

# The provider's row as profile.py writes it for an OpenRouter run, pointed at the fake.
AGENT_CONFIG='{"model": "deepseek/deepseek-v4.1-flash-1017", "base_url": "https://openrouter.ai/api", "effort": "max", "web_search_max": 2}' \
  python3 "$HERE/profile.py" <(echo x) /dev/null | python3 -c '
import json, sys
rows = {r.get("id"): r for r in json.load(sys.stdin)}
row = rows["web-search-deepseek"]["config"]
assert row["baseURL"] == "https://openrouter.ai/api/v1", row
row["baseURL"] = "http://127.0.0.1:" + sys.argv[1] + "/api/v1"
print(json.dumps(row))' "$PORT" > "$W/row.json"

cat > "$W/drive.mjs" <<'JS'
import fs from "node:fs";
const [row, logs] = [JSON.parse(fs.readFileSync(process.argv[2], "utf8")), process.argv[3]];
const mod = await import("@deepseek-ai/dsh-web-search-deepseek");
const fail = (why) => { console.log("FAIL: web search: " + why); process.exit(1); };
function provider(raw) {
	const config = mod.Config(raw);         // the patched schema must accept the profile's row; volatile fields have get()
	if (raw.api !== undefined && config.api?.get() !== raw.api) fail("the schema dropped the api setting");
	let registered;
	mod.apply({ get: () => undefined, web: { registerSearchProvider: (p) => { registered = p; } } }, config);
	return registered;
}
const p = provider(row);
if (p.id !== "deepseek-official" || !p.available()) fail("the provider is not registered as deepseek-official, available");
const r = await p.search({ query: "flashinfer sm90 decode", maxResults: 5 });
if (r.content !== "FlashInfer added it [a].") fail("the answer is not the message text: " + JSON.stringify(r.content));
if (r.sources.length !== 2) fail(`${r.sources.length} sources, not 2 (deduplicated by url)`);
const [a, b] = r.sources;
if (a.url !== "https://a.example/1" || a.title !== "Page A" || a.snippet !== "first page body") fail("source A: " + JSON.stringify(a));
if (b.snippet.length !== 2001 || !b.snippet.endsWith("…")) fail("a long page is not trimmed to 2000 characters");
async function code(query) {
	try { await p.search({ query, maxResults: 5 }); } catch (e) { return [e.code, String(e.message)]; }
	return ["no error", ""];
}
const [c402, m402] = await code("fail me");
if (c402 !== "WEB_PROVIDER_ERROR" || !m402.includes("HTTP 402") || !m402.includes("Insufficient credits")) fail(`a 402 is ${c402}: ${m402}`);
const [cCap, mCap] = await code("one too many");
if (cCap !== "WEB_SEARCH_BUDGET_SPENT" || !mCap.includes("2 searches")) fail(`the third search is ${cCap}: ${mCap}`);
process.env.AGENT_CONFIG = JSON.stringify({ web_search_max: 10 });
const [cNone] = await code("nothing");
if (cNone !== "WEB_PROVIDER_ERROR") fail(`a reply without annotations is ${cNone}`);
const own = provider({ ...row, api: undefined, apiKeyEnv: "AGENT_API_KEY" });
const m = await own.search({ query: "messages path", maxResults: 5 });
if (m.sources[0]?.url !== "https://m.example/a") fail("the default api lost dsh's own Messages path");
console.log("driver done");
JS
cd "$W"
AGENT_LOGS="$W/logs" AGENT_API_KEY=sk-fake-key AGENT_CONFIG='{"web_search_max": 2}' \
  node "$W/drive.mjs" "$W/row.json" "$W/logs" | tee "$W/out"
grep -q "driver done" "$W/out" || exit 1
python3 - "$W/requests.jsonl" "$W/logs/web-searches.jsonl" <<'PY'
import json, sys
reqs = [json.loads(l) for l in open(sys.argv[1])]
log_text = open(sys.argv[2]).read()
log = [json.loads(l) for l in log_text.splitlines()]
def need(ok, why):
    if not ok: sys.exit("FAIL: web search: " + why)
need([r["path"] for r in reqs] == ["/api/v1/chat/completions"] * 3 + ["/api/v1/messages"],
     f"requests went to {[r['path'] for r in reqs]}; the capped search must not be sent")
first = reqs[0]["body"]
need(all(r["auth_ok"] for r in reqs), "the key from AGENT_API_KEY was not sent as a Bearer token")
need(first["model"] == "deepseek/deepseek-v4.1-flash-1017" and first["max_tokens"] == 1024, f"model or max_tokens: {first}")
need(first["plugins"] == [{"id": "web", "max_results": 5}], f"plugins: {first['plugins']}")
need("flashinfer sm90 decode" in first["messages"][0]["content"], "the query is not in the request")
need("sk-fake-key" not in log_text, "the key is in the search log")
need([(e["query"], e["ok"], e["sources"], e.get("refused", False)) for e in log] ==
     [("flashinfer sm90 decode", True, 2, False), ("fail me", False, 0, False), ("one too many", False, 0, True),
      ("nothing", False, 0, False)], f"the log: {log}")
need(log[0]["cost"] == 0.0071 and "time" in log[0] and "HTTP 402" in log[1]["error"], f"log fields: {log[0]}, {log[1]}")
print("ok: web search through OpenRouter maps annotations to sources, logs each search without the key, refuses past "
      "web_search_max, names HTTP errors, and leaves dsh's own Messages path working")
PY
