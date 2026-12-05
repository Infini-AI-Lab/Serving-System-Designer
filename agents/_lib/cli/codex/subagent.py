#!/usr/bin/env python3
"""`subagent.py <role.md> <out.toml>`: one S800 subagent as a Codex custom agent. JSON strings are valid TOML strings."""
import json
import re
import sys

text = open(sys.argv[1]).read()
found = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S)
head = dict(line.split(":", 1) for line in found.group(1).splitlines() if ":" in line)
fields = {"name": head["name"].strip(), "description": head["description"].strip(),
          "developer_instructions": found.group(2).strip()}
with open(sys.argv[2], "w") as out:
    out.writelines(f"{key} = {json.dumps(value)}\n" for key, value in fields.items())
