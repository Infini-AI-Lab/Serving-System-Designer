# How this session is wired

You are running on the Codex CLI. {{method:texts}} name tools in another CLI's vocabulary. In this session:

| the {{method:texts_noun}} say | here it is |
|---|---|
| `CLAUDE.md` | this file, `AGENTS.md`, which stays in your context after a compaction |
| the Skill tool | open the skill's `SKILL.md` from the list in your context |
| `Read`, `Grep`, `Glob` | your shell: `sed -n`, `rg`, `find` |
| `Write`, `Edit` | your file-editing tool |
| `Bash` | your shell tool |
{{if method:subagents}}
| a subagent such as {{method:subagent_examples}} | a custom agent of that name: spawn it by agent type |
{{end}}

{{method:notes}}
