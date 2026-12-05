#!/usr/bin/env python3
"""The dsh profile patch for one run: `profile.py <always-on file> <hooks file>` prints it as JSON, which YAML reads.

What dsh must be told that the other CLIs are not:

* The endpoint goes through the gateway adapter, not dsh's own DeepSeek one. That one speaks Messages and sends
  `thinking: enabled` with no budget, which Fireworks refuses (400 "thinking.enabled.budget_tokens: Field required").
  `thinkingFormat: deepseek` is how dsh's guide says to carry DeepSeek V4 reasoning through a chat-completions gateway.
* The always-on layer goes in the system prompt, not in AGENTS.md. dsh keeps AGENTS.md as ordinary history that
  compaction folds away, and S800's whole reason for the layer is that it survives compaction.
* A foreground command moves to a background job after a few seconds, the setting dsh-superagent's workers use. Job
  waits keep dsh's default instead of Superagent's 5 s: its workers are woken by a finished job, while S800's Stop gate
  keeps a turn going, so a short wait here would be a model call every few seconds for the length of a measurement.
* A tool result is trimmed only above PRUNE_CHARS, not dsh's 8192, so a loaded skill or a companion page stays whole.
* Compaction uses dsh's built-in default (80% of the window, keeping the newest 16% verbatim), matching the context
  management threshold in the DeepSeek-V3.2 technical report.
* The skill catalog keeps CATALOG_CHARS of each description, not dsh's 500: most S800 descriptions run past 500, and
  the part cut is the "Load when ..." sentence that says when the skill is needed.
* web_search goes through OpenRouter (patch_dsh.py), with the run's model and key, when the endpoint is OpenRouter and the
  harness sets a budget (web_search_max): dsh's own provider needs a key of DeepSeek's API, which no run has.
* Tools that need a person, or that have no use in one unattended engagement, are off. This is the list dsh-superagent
  drops from its workers, and an unanswered ask_user_question would otherwise hold a run until the deadline.
"""
import json
import os
import sys

UNUSED = ["tool-plugin-manager", "plan-mode", "goal", "goal-round-driver", "command-goal", "tool-goal", "tool-workflow",
          "workflow-ptc", "tool-subagent-fork", "subagent-fork-in-process", "command-feedback", "session-title-llm"]
PRUNE_CHARS = 36000      # a tool result over this is trimmed under pressure; the largest skill page must fit (selftest)
JOB_WAIT_MS = 120000     # tool-jobs' default wait, and how long a look at a running job waits for it
CATALOG_CHARS = 1536     # of each skill description in the catalog: Claude Code's cap, so both CLIs show the same text
EFFORTS = {"off": None, "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "max"}
SEARCH_RESULTS = 5       # sources per search; OpenRouter prices its web plugin per result
SEARCH_MAX_TOKENS = 1024  # the search call's own answer: three sentences from the results


def search_budget(cfg):
    """Searches this run may make, 0 for none. Off unless the endpoint is OpenRouter: the patched provider speaks its
    chat-completions web plugin, and any other endpoint would need a search API of its own. Off when the harness sets no
    web_search_max, so a harness whose instructions say there is no search (s800-minimal) keeps none."""
    if "openrouter.ai" not in str(cfg.get("base_url", "")):
        return 0
    return max(0, int(cfg.get("web_search_max") or 0))


def main():
    cfg = json.loads(os.environ["AGENT_CONFIG"])
    if sys.argv[1:] == ["--search-budget"]:      # for the adapter's preface: 0 when this run has no web_search
        print(search_budget(cfg))
        return
    context, hooks = open(sys.argv[1]).read(), sys.argv[2]
    model, base = cfg["model"], str(cfg["base_url"]).rstrip("/")
    window = int(cfg.get("context_window") or 0)
    # dsh compacts only below the window less a request's output reservation and its own compaction headroom, both
    # 65536 by default: at a window of 131072 that leaves nothing, and dsh never compacts at all (one warning, no error).
    # On a window that small both scale down to an eighth of it; a 1M window keeps dsh's defaults.
    reserve = min(65536, window // 8) if window else 65536
    # Compaction uses dsh's default (packages/compaction/compaction-basic): at floor(min(0.8 W, W - O - headroom)), keeping
    # the newest 16% of W - O verbatim and summarizing the rest. On a 1,048,576-token window that triggers at 838,860 tokens
    # with a ~157k verbatim tail, avoiding excessive per-call context re-read costs before compaction fires.
    headroom = reserve      # dsh's 65536 on a 1M window; scaled with the reservation on a small one, as above
    entry = {"id": model, "maxTokens": reserve, "reasoningEfforts": EFFORTS,
             "compat": {"supportsDeveloperRole": False, "maxTokensField": "max_tokens"}}
    if "deepseek" in model.lower():
        entry["compat"]["thinkingFormat"] = "deepseek"
    # OpenRouter's provider routing (patch_dsh.py offers the field): one provider keeps the prompt cache and the weights
    # the same all run, instead of whichever of 50-odd providers OpenRouter picks per call.
    routing = cfg.get("openrouter_routing")
    if routing and "openrouter.ai" in base:
        entry["compat"]["openRouterRouting"] = routing
    if window:
        entry["contextWindow"] = window
    foreground_ms = int(float(cfg.get("dsh_foreground_s") or 5) * 1000)
    job_wait_max_ms = int(float(cfg.get("job_wait_max_s") or 600) * 1000)
    v1 = base if base.endswith("/v1") else base + "/v1"
    searches = search_budget(cfg)
    patch = [
        {"id": "llm-pi-ai", "config": {"providers": {"gateway": {
            "apiKeyEnv": "AGENT_API_KEY", "api": "openai-completions",
            "baseURL": v1, "models": [entry]}}}},
        {"id": "agent-default-model", "config": {"provider": "gateway", "model": model,
                                                 "reasoningEffort": cfg["effort"]}},
        # {{...}} is dsh's template syntax, and an unknown name in a persona is an error.
        {"id": "system-prompt", "config": {
            "personaPrefix": "You are a coding agent powered by the {{model}} model.",
            "personaSuffix": context.replace("{{", "{ {")}},
        {"id": "bash-sandbox", "config": {"timeoutMs": foreground_ms, "maxTimeoutMs": foreground_ms}},
        # A wait with no timeout_ms, and a look at a running job with nothing new (patch_dsh.py), waits this long: two
        # minutes, the hook's limit on an idle call, instead of dsh's 30 s. The cap is the driver's job_wait_max_s, the
        # value the s800 hook judges a read by: dsh cuts a longer timeout_ms to it.
        {"id": "tool-jobs", "config": {"waitTimeoutMs": JOB_WAIT_MS, "maxWaitTimeoutMs": job_wait_max_ms}},
        # web_search: one OpenRouter chat completion with its web plugin per query, through the patched dsh provider
        # (patch_dsh.py), which logs each to $AGENT_LOGS/web-searches.jsonl and refuses past web_search_max. The key
        # is the run's own, by its variable's name. A run on another endpoint has no search API and keeps search off.
        {"id": "tool-web", "config": {"search": searches > 0, "fetch": True, "searchMaxResults": SEARCH_RESULTS}},
        *([{"id": "web", "config": {"searchProvider": "deepseek-official", "fetchProvider": "http"}},
           {"id": "web-search-deepseek", "config": {"api": "openrouter-chat", "apiKeyEnv": "AGENT_API_KEY",
                                                    "baseURL": v1, "model": model, "maxTokens": SEARCH_MAX_TOKENS}}]
          if searches else []),
        # By default dsh trims any tool result over 8,192 characters to its first 4,096 and last 1,024 characters once
        # context pressure rises, with no per-tool exemption. Raise the threshold to PRUNE_CHARS so loaded SKILL.md
        # files (8k-19k chars) and companion reference pages (up to 35k chars) are not truncated mid-document.
        {"id": "tool-result-pruner", "config": {"thresholdChars": PRUNE_CHARS, "headChars": PRUNE_CHARS * 3 // 4,
                                                "tailChars": PRUNE_CHARS // 8}},
        {"id": "tool-skill", "config": {"catalogDescriptionMaxLength": CATALOG_CHARS}},
        # The summary's own output cap would follow the 16k headroom, and DeepSeek's reasoning counts against it: a summary
        # cut short fails, and dsh then carries the full history on. It gets the model's whole output reservation instead,
        # which fits: at most the trigger less the retained tail is summarized (946k + 65k of a 1,048,576 window).
        {"id": "compaction-basic", "config": {"thresholdRatio": 0.8, "headroomTokens": headroom, "retainRatio": 0.16,
                                              "maxTokens": reserve}},
        *({"id": row, "disabled": True} for row in UNUSED),
        {"insert": [{"id": "hooks-claude-code", "name": "@deepseek-ai/dsh-hooks-claude-code",
                     "config": {"configPath": hooks}}]},
    ]
    print(json.dumps(patch, indent=1))


if __name__ == "__main__":
    main()
