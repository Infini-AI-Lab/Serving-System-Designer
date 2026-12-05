# The CLI drivers

A method (`agents/s800-ssd`, `agents/s800-old`, `agents/s800-minimal`) is the skills, the always-on
text, the subagents, the hooks and the session loop. A driver is the CLI that runs it, held fixed: its install and version
pins, its fixes, its settings and its words. Choosing one is a setting, and nothing in the method changes:

```bash
.venv/bin/python runner/run.py --env serving --task <task> --agent s800-ssd                         # Claude Code (default)
.venv/bin/python runner/run.py --env serving --task <task> --agent s800-ssd --set harness=deepseek  # DeepSeek Harness (dsh)
.venv/bin/python runner/run.py --env serving --task <task> --agent s800-ssd --set harness=codex     # OpenAI Codex CLI
```

The split mirrors hermit's adapter and host (hermit/adapter/manifest.py, hermit/hosts/): the method never names a CLI,
its hooks are in Claude Code's schema, and the driver places each part where its CLI reads it. hermit itself is not a
dependency: this runs in the task image, on whatever Python it has, with the standard library only.

## What a driver owns

`agents/_lib/cli/<name>/`, in every image already (the runner copies `agents/_lib`):

| file | what it holds |
|---|---|
| `driver.json` | the data: its process name; `config`, the pins and settings the runner merges under the agent's own (`version`, `codex_version`, `dsh_version`, `dsh_foreground_s`, `web_search_max`, `context_window`); its home and the roots it reads; the always-on file; where subagents go and in what form; how hooks reach it; the preflight; the `process_safety.md` rewrite; its `preface.md`; its skill-name rule; its `capabilities`; its `vocab`, the words for the few places where the method's text differs by CLI; `notes`, why, with the version each was measured on |
| `driver.sh` | the actions, sourced by the method's run.sh through `cli.sh`: `driver_setup`, `driver_configure` (endpoint, model, effort, env, the hook file), `driver_preflight` (optional), `driver_has_session`, `driver_restart_note`, `driver_session <prompt> [--continue]`, `driver_preface_facts` (optional) |
| `install.sh` | the image layer: the CLI at its pin (AGENT_CONFIG's, else driver.json's) |
| `activity.py` | the CLI's event stream into `transcript.jsonl` and `activity.log`; the session id, the failure the loop reads, and (dsh) `context.json` |
| `preface.md` | codex, deepseek: what goes before the always-on layer, mapping Claude Code's tool names onto this CLI's |
| the rest | its fixes and their tests: deepseek's `patch_dsh.py` + `web_search_openrouter.js`, `profile.py` (each setting's reason is there), `skill_names.py`, `fake_model.py` and the in-image tests; codex's `subagent.py`; claude-code's `skills-test.sh` |

Shared by the drivers: `cli.py` (resolves a driver for a run into `$AGENT_LOGS/cli.json`, which the method's hooks and tools
read), `cli.sh` (the shell side), `render.py` (a page in this CLI's words), `install_method.py` (a method into the CLI's
roots), `main_only.py` (a CLI that fires Stop for subagents gets the hooks through it), `process_safety.md`, `selftest.sh`.

## What the method owns

`agents/<method>/method.json` names what the method installs, with hermit's export names where they map: `context` (the
always-on text, `CLAUDE.md` whatever the CLI), `skills`, `external_skills` (KDA's), `skill_names` (the names a CLI may
rename), `agents` (subagent role pages, with the config key that turns roles off), `overlay` (the learned layer), `tools`
and `bin` (put on PATH), `hooks` (its program, in Claude Code's schema), `memory_trace`, the `preface` words and notes,
and `vocab`: clauses it states only on a CLI with, or without, a capability. Its run.sh composes the always-on file and
runs its services and its session loop; its hooks.py and tools read `cli.json` for the CLI's words.

The method's pages speak Claude Code's vocabulary. Where the meaning differs by CLI, and only there, a page holds a
placeholder, filled at install for the CLI and the root (render.py has the grammar):

| placeholder | claude-code | deepseek |
|---|---|---|
| `{{cli:skills_dir}}` | `~/.claude/skills/` (and the second root's own path) | `$DSH_HOME/skills/` |
| `{{cli:skill KernelWiki}}` | `KernelWiki` | `kernel-wiki` |
| `{{cli:report_filing by=...}}` (method clause, `unless: subagent_events`) | nothing | "On dsh nothing is filed for you: end by running `explore report ...`" |

A clause needed only on some CLIs drops out of the others, so a page never costs a CLI the words meant for another. Codex
has Claude Code's wording throughout (its own spawn wording would need a live run).

## How the three differ

| | `claude-code` | `codex` | `deepseek` |
|---|---|---|---|
| wire protocol | Messages | Responses | chat completions |
| always-on layer | `CLAUDE.md` | `AGENTS.md` | the system prompt: dsh compacts `AGENTS.md` away |
| skills | Skill tool | read from its list | `skill` tool, lowercase-hyphen names |
| subagents | named agents | custom agents, converted to TOML | role files that its `subagent` tool is told to read |
| hooks | native, `--settings` | native, same shape, through `main_only.py` | `dsh-hooks-claude-code`, through `main_only.py` |
| re-orientation after a compaction | `SessionStart` hook | `AGENTS.md` | a preface note, and `context.json` read by the hooks: dsh has no compaction event |
| spending limit | `max_budget_usd` | none: only the deadline | none: only the deadline |

`max_budget_usd` is the one setting only Claude Code enforces. On the other two, `activity.log` records token counts.

Claude Code can also drive non-Anthropic models through an Anthropic-compatible endpoint. For models outside its
built-in catalog, the claude-code driver configures the price (`price_usd_per_mtok`,
as `modelPricing`), the window (`context_window`, as `CLAUDE_CODE_MAX_CONTEXT_TOKENS`), the output limit of a request
(`max_output_tokens`, as `CLAUDE_CODE_MAX_OUTPUT_TOKENS`: Claude Code asks an unknown model for 32,000 tokens, thinking
included), the model for every alias and subagent, and on OpenRouter the provider routing (`openrouter_routing`, as
`CLAUDE_CODE_EXTRA_BODY`). The S800 profile is picked by the model, so DeepSeek keeps its own on any CLI.
`claude-code/model-test.sh` checks the price, window and routing against the pinned CLI and a scripted model.

**Upgrading Claude Code** is one pin (`config.version` in `claude-code/driver.json`; no arm or pipeline names a
version) and one check: `bash agents/_lib/cli/claude-code/upgrade-check.sh <version>` installs it in a throwaway image
and runs the four real-CLI tests against a scripted model. `contract-test.sh` among them asks the CLI for everything the
hooks, the driver and the activity filter assume of it (tools, hook payloads, a deny, a note, subagent ids,
SubagentStop, a Stop block, the stream), so a failure names the assumption a new version broke.

The effort is given on the command line only (`--effort`), so a role page may set its own (`effort:` in its frontmatter;
S800's reviewer runs at `medium` and without the always-on file, `omitClaudeMd`). `CLAUDE_CODE_EFFORT_LEVEL` would
override the page, so the driver unsets it. `claude-code/effort-test.sh` checks this and the output limit on the pinned
CLI, for a Claude model and for one Claude Code does not know.

From [dsh-superagent](https://github.com/deepseek-ai/dsh-superagent-prototype) the deepseek driver takes the settings that
suit an unattended worker: a foreground command moves to a background job after `dsh_foreground_s`, the tools a run with
no person cannot use are off, and a restart prompt says not to repeat finished work. Its 5-second cap on job waits is left
out on purpose: its workers are woken by a finished job, while S800's Stop gate keeps a turn going.

## Adding a CLI

1. Copy `codex/` to `<name>/`. In `driver.json` give its process, `config` (the pin key, `context_window`), home and roots,
   always-on file, subagent form, hook wiring (`main_only` if it fires Stop for subagents), preflight path and shape,
   the `process_safety.md` rewrite, `capabilities`, and a `vocab` entry for every key the methods' pages use
   (`selftest.sh` fails on a missing one).
2. Write `preface.md` for its tool names, `driver.sh` for its actions, `install.sh`, and `activity.py` for its stream.
3. Add it to a method's `clis`, then run `selftest.sh`, `test_render_golden.sh --update` (and read the diff), and a short
   live run on a real task.

## Checking

`selftest.sh` (run by agents/s800-old/selftest.sh) drives s800-old on each CLI against stub CLIs: no model, no sandbox.
`test_render_golden.sh` renders s800-old, s800-minimal and s800-ssd on each CLI the same way and compares what the
drivers wrote with `golden/`; after an intended change to a page, a preface or a driver, `--update` and commit the diff.
The deepseek tests marked "in the image" need an image with dsh installed (their headers say how to run them).
