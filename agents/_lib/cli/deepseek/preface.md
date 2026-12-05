# How this session is wired

You are running on DeepSeek Harness. {{method:texts}} name tools in another CLI's vocabulary. In this session:

| the {{method:texts_noun}} say | here it is |
|---|---|
| `CLAUDE.md` | these instructions, which are in your system prompt and survive compaction |
| the Skill tool | your `skill` tool |
| `Read`, `Write`, `Edit`, `Grep`, `Glob` | your `read`, `write`, `edit`, `grep`, `glob` tools |
{{if method:long_commands}}
| `Bash` | your `bash` tool |
{{else}}
| the Bash tool, and its `run_in_background` | your `bash` tool: a command still running after a few seconds becomes a background job by itself, a notice on your next step says when it finishes ("background job <id> finished"), and `job_output` reads it. There is nothing to poll: do not watch a run with `sleep` loops |
{{end}}
| `WebSearch`, `WebFetch` | {{if cli:searches}}your `web_search` tool (at most {{cli:searches}} searches this run{{if method:subagents}}, subagents' included{{end}}), `web_fetch` for a known URL{{if method:pr_search}}, and {{method:pr_search}} for pull requests{{end}}{{else}}there is no search here: {{if method:pr_search}}use {{method:pr_search}} for pull requests and {{end}}`web_fetch` for a known URL{{end}} |
{{if method:subagents}}
| a subagent such as {{method:subagent_examples}} | your `subagent` tool, as described below |
{{end}}
{{cli:renamed_skills}}

{{if method:subagents}}
**Asking a subagent.** Each one is a role file, `{{cli:home}}/subagents/<name>.md`. Call `subagent` with a prompt that
opens "Read <that file> and act as that role", then gives the question. It cannot see this conversation, so include
everything it needs. `subagent` returns at once and its answer arrives by itself on a later step, so carry on with
other work rather than polling for it.

{{end}}
{{if method:long_commands}}
**Long commands.** A foreground command moves to a background job after a few seconds and you get its job id. That is
normal: keep working. **When a job finishes, a notice says so on your next step** ("background job <id> finished"), so
there is nothing to poll: never watch a run with `sleep` loops or repeated `tail`s, which spend a model call and wall-clock
time each and are refused after a few in a row. A `sleep` in a bash command does not wait either: the command goes to the
background and the call returns. Start the run, write the next change, and read the result with `job_output` when the
notice comes; to wait for a job, `job_output` with wait true blocks until it ends, up to {{cli:job_wait_max_s}} s a read (a
longer timeout_ms waits that long; repeat it for a longer job; it is never refused). For a run or a server you started
detached, `wait-for file|pid|server` is the job to wait on. A finished subagent's jobs are killed, so a subagent must wait for its own.
You have 10 places for running jobs, and every command takes one while it runs; when all are taken a new command is
refused, not run. Start a server detached, with `setsid` as `{{cli:home}}/process_safety.md` does, so its command returns
at once, its PID file names its process group, and it outlives the session; start a traffic run as an ordinary background
job (not setsid), so its finish notice reaches you. `job_kill` a job you no longer need.

{{end}}
{{method:notes}}
