#!/usr/bin/env python3
"""`patch_dsh.py <dsh package dir>`: the fixes S800 needs in dsh itself, applied to the installed package.

Each patch replaces one exact anchor of the pinned version (harness.toml dsh_version). A version where an anchor is not
found exactly once fails the image build rather than shipping unpatched, and running this again on a patched package does
nothing. End to end, in the image: jobs-limit-test.sh and skills-test.sh.

* bash at the job limit. With a job registry, dsh registers every foreground command as a job so that one outliving its
  timeout moves to the background. When the registry refuses the job because the agent already has
  `maxConcurrentJobsPerOwner` (10) running, dsh logs a warning the model never sees and runs the command under the
  executor's deadline kill, at the same timeoutMs that was meant to background it: 5 s here (dsh_foreground_s). The model
  gets a half-run command and `[timed out after 5000ms] [killed by signal: SIGTERM]`, with nothing saying why.
  Patched, at the job limit the tool runs nothing and returns the registry's own error, which names the limit and says to
  free a slot; any other refusal keeps dsh's fallback.

* The skill catalog without a file watcher. dsh tells the model which skills exist in a catalog message, sent only when
  skill discovery is "complete", and discovery counts as incomplete whenever the watcher on a skill root fails to start.
  inotify instances are counted per user across the whole kernel, and a container's root is the host's root: on a shared
  host they can run out (`fs.inotify.max_user_instances`), `watch` fails with EMFILE, and dsh sends no catalog at all, with
  nothing logged. The watcher only notices skills edited mid-session, whereas skills are installed before the session
  starts; patched, a failed watcher logs a warning and still sends the catalog.

* Web search through OpenRouter. dsh's only search provider, web-search-deepseek, asks DeepSeek's Anthropic Messages API
  for its native web_search tool and requires the web_search_tool_result blocks it answers with. Runs reach their model
  through OpenRouter, whose Messages endpoint does run the search but returns only server_tool_use and text blocks, so
  that provider fails there. Patched, the provider takes an `api` setting: "openrouter-chat" (profile.py sets it) sends
  the query to {baseURL}/chat/completions with OpenRouter's web plugin and maps its url_citation annotations to sources
  and its text to the answer; the default, "messages", is dsh's own path, unchanged. Each search is one line of
  $AGENT_LOGS/web-searches.jsonl, and past AGENT_CONFIG's web_search_max a search is refused with an error that says the
  run's budget is spent. The client is web_search_openrouter.js; against the package itself: web-search-test.sh.

* OpenRouter provider routing. pi-ai sends `provider` (OpenRouter's routing: order, fallbacks, quantizations) from a
  model's compat.openRouterRouting, and dsh withholds that field from its config. Without explicit routing, OpenRouter
  distributes requests across providers with varying quantizations (FP4 to FP8) and pricing, and each provider switch
  invalidates the prompt cache so the full context is re-read uncached. Patched, the field is offered; profile.py sets it
  from AGENT_CONFIG's openrouter_routing on an OpenRouter endpoint. End to end: routing-test.sh.

* Blocking `job_output` when polling a running job. `job_output` without `wait` returns immediately, so a model polling a
  running job without `wait: true` triggers repeated full-context inference calls that return `(no new output) [status:
  running]`. Because dsh's hook bridge does not support `updatedInput`, a hook cannot rewrite a poll into a blocking wait.
  Patched, a `job_output` call that finds no new output on a running job waits up to the configured default wait
  (profile.py: tool-jobs waitTimeoutMs), while a call with new output or on a finished job returns immediately.
  End to end: peek-test.sh.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
SEARCH = "dsh-web-search-deepseek/lib/index.js"

PATCHES = [
    {"name": "bash job limit", "file": "dsh-tool-bash/lib/index.js",
     "anchor": """\t\t\t\t\t} catch (error) {
\t\t\t\t\t\tctx.logger.warn(`bash: job registration refused, running in the foreground with the timeout kill instead: ${String(error)}`);
\t\t\t\t\t}""",
     "patch": """\t\t\t\t\t} catch (error) {
\t\t\t\t\t\t/* ssd patch_dsh.py: at the job limit, refuse instead of running under the timeout kill */
\t\t\t\t\t\tif (/job limit/.test(String(error))) throw new Error(`${String(error?.message ?? error)}. This command was not run: every command is a job, and without a free place it would be killed at its ${spec.timeoutMs}ms timeout. job_list shows the running jobs.`);
\t\t\t\t\t\tctx.logger.warn(`bash: job registration refused, running in the foreground with the timeout kill instead: ${String(error)}`);
\t\t\t\t\t}"""},
    {"name": "skill catalog without a watcher", "file": "dsh-skill-filesystem/lib/index.js",
     "anchor": """\t\t} catch (error) {
\t\t\tif (this.disposal !== void 0) throw error;
\t\t\tcomplete = false;
\t\t}""",
     "patch": """\t\t} catch (error) {
\t\t\tif (this.disposal !== void 0) throw error;
\t\t\t/* ssd patch_dsh.py: a skill root that cannot be watched is still listed, so the catalog is sent */
\t\t\tthis.ctx.logger.warn(`skill roots are not watched, so a skill edited during the session is not noticed: ${String(error)}`);
\t\t}"""},
    {"name": "search api setting", "file": SEARCH,
     "anchor": """\tmaxUses: z.number().step(1).min(1).default(5).volatile()
});""",
     "patch": """\tmaxUses: z.number().step(1).min(1).default(5).volatile(),
\t/* ssd patch_dsh.py: "openrouter-chat" searches through OpenRouter's chat completions */
\tapi: z.string().default("messages").volatile()
});"""},
    {"name": "search api option", "file": SEARCH,
     "anchor": """\t\tmaxUses: config.maxUses,
\t\trecordRequest: (request) => {""",
     "patch": """\t\tmaxUses: config.maxUses,
\t\tapi: config.api /* ssd patch_dsh.py */,
\t\trecordRequest: (request) => {"""},
    {"name": "search api read", "file": SEARCH,
     "anchor": """\t\tmaxUses: config.maxUses.get()
\t})));""",
     "patch": """\t\tmaxUses: config.maxUses.get(),
\t\tapi: config.api.get() /* ssd patch_dsh.py */
\t})));"""},
    {"name": "search through openrouter", "file": SEARCH,
     "anchor": """\tasync search(request, signal) {
\t\tconst options = this.resolveOptions();
\t\tconst endpoint = `${options.baseURL}/messages`;""",
     "patch": """\tasync search(request, signal) {
\t\tconst options = this.resolveOptions();
\t\t/* ssd patch_dsh.py: OpenRouter's Messages endpoint returns no web_search_tool_result blocks */
\t\tif (options.api === "openrouter-chat") return await ssdOpenRouterSearch(this, options, request, signal);
\t\tconst endpoint = `${options.baseURL}/messages`;"""},
    {"name": "openrouter search client", "file": SEARCH,
     "anchor": """function isPositiveInteger(value) {
\treturn Number.isInteger(value) && value > 0;
}""",
     "patch": """function isPositiveInteger(value) {
\treturn Number.isInteger(value) && value > 0;
}
""" + (HERE / "web_search_openrouter.js").read_text()},
]
PATCHES.append(
    {"name": "openrouter routing offered", "file": "dsh-llm-pi-ai/lib/index.js",
     "anchor": """\topenRouterRouting: "withhold",\n\tvercelGatewayRouting: "withhold",""",
     "patch": """\topenRouterRouting: "offer" /* ssd patch_dsh.py: OpenRouter provider routing */,\n\tvercelGatewayRouting: "withhold","""})
PATCHES.append(
    {"name": "a look at a running job waits", "file": "dsh-tool-jobs/lib/index.js",
     "anchor": """\t\t\tif (args.wait === true) await jobs.wait(id, Math.min(args.timeout_ms ?? waitDefault, waitCap), exec.agent?.id, exec.signal);
\t\t\treturn readBody(jobs.read(id, exec.agent?.id));""",
     "patch": """\t\t\tif (args.wait === true) await jobs.wait(id, Math.min(args.timeout_ms ?? waitDefault, waitCap), exec.agent?.id, exec.signal);
\t\t\telse {
\t\t\t\t/* ssd patch_dsh.py: a look that finds nothing new on a running job waits for it, up to the default wait */
\t\t\t\tconst look = readBody(jobs.read(id, exec.agent?.id));
\t\t\t\tif (look.text.length > 0 || look.job.status !== "running") return look;
\t\t\t\tawait jobs.wait(id, waitDefault, exec.agent?.id, exec.signal);
\t\t\t}
\t\t\treturn readBody(jobs.read(id, exec.agent?.id));"""})
MARK = "ssd patch_dsh.py"


def main(root=None, patches=PATCHES):
    root = pathlib.Path(root or sys.argv[1])
    for p in patches:
        found = sorted(root.rglob(p["file"]))
        if not found:
            sys.exit(f"patch_dsh: {p['name']}: no {p['file']} under {root}")
        for path in found:
            text = path.read_text()
            if p["patch"] in text:
                print(f"patch_dsh: {p['name']}: {path} already patched")
            elif text.count(p["anchor"]) == 1:
                path.write_text(text.replace(p["anchor"], p["patch"]))
                print(f"patch_dsh: {p['name']}: patched {path}")
            else:
                sys.exit(f"patch_dsh: {p['name']}: {path} has {text.count(p['anchor'])} copies of the anchor (want 1); "
                         "dsh changed, re-read that code before pinning this version")


if __name__ == "__main__":
    main()
