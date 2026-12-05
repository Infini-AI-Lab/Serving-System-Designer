#!/bin/bash
# End to end, in an image that has dsh (install.sh): the skills a run installs reach the model whole. The first request
# must carry dsh's skill catalog naming every skill with its whole description, and the `skill` tool must return every
# SKILL.md body whole. Run inside the image, with the drivers and agents/s800-old mounted:
#   docker run --rm --network none -v $PWD/agents/_lib/cli:/cli:ro -v $PWD/agents/s800-old:/s800:ro --entrypoint bash <image> \
#     /cli/deepseek/skills-test.sh [--unpatched]
# --unpatched skips patch_dsh.py and skill_names.py, to show what dsh does by itself. Without the patch the catalog is
# missing only where the skill watcher cannot start, which is a host out of inotify instances; the test prints which.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
W=$(mktemp -d); PORT=18767
export DSH_HOME=$W/dsh AGENT_API_KEY=stub
mkdir -p "$DSH_HOME/profiles" "$DSH_HOME/skills"; cp -r /opt/dsh-home/profiles/headless "$DSH_HOME/profiles/"
if [ "${1:-}" != "--unpatched" ]; then
  python3 "$HERE/patch_dsh.py" "$(npm root -g)/@deepseek-ai/dsh" > /dev/null || exit 1
  # As agents/s800-old/run.sh installs them: the method's skills and KDA's, rendered for dsh and given its names
  # (agents/_lib/cli/install_method.py), into $W/dsh.
  AGENT_LOGS="$W" AGENT_CONFIG='{"harness":"deepseek"}' python3 "$HERE/../cli.py" resolve /s800 > /dev/null \
    && AGENT_LOGS="$W" AGENT_CONFIG='{"harness":"deepseek"}' python3 "$HERE/../install_method.py" /s800 || exit 1
else
  cp -r /s800/skills/. "$DSH_HOME/skills/"                                # the source, as dsh would see it unaided
  cp -r /s800/adapter/skills/. "$DSH_HOME/skills/"                        # (the pages are in S800's adapter, the tools beside it)
  [ -d /opt/kda-skills ] && cp -r /opt/kda-skills/. "$DSH_HOME/skills/"
fi
echo "Test agent." > "$W/always-on.md"; echo '{"hooks": {}}' > "$W/hooks.json"
AGENT_CONFIG='{"model": "fake", "base_url": "http://127.0.0.1:'$PORT'", "effort": "low"}' \
  python3 "$HERE/profile.py" "$W/always-on.md" "$W/hooks.json" > "$DSH_HOME/profiles/headless/cordis.patch.yml" || exit 1
python3 - "$DSH_HOME/skills" "$W/expected.json" "$W/script.json" <<'PY' || exit 1
import json, pathlib, re, sys
skills = {}
for page in sorted(pathlib.Path(sys.argv[1]).glob("*/SKILL.md")):
    head, body = re.match(r"\A---\n(.*?)\n---\n?(.*)\Z", page.read_text(), re.S).groups()
    name = re.search(r"^name:[ \t]*['\"]?([^'\"\n]+?)['\"]?[ \t]*$", head, re.M).group(1)
    desc = re.search(r"^description:\s*(.*?)(?=\n[a-z_-]+:|\Z)", head, re.S | re.M).group(1).strip()
    if desc[:1] in "\"'": desc = desc[1:-1]
    skills[name] = {"description": re.sub(r"\s+", " ", desc), "body": body.strip()}
json.dump(skills, open(sys.argv[2], "w"))
json.dump([[{"name": "skill", "arguments": {"name": n}} for n in skills], "done"], open(sys.argv[3], "w"))
PY
python3 "$HERE/fake_model.py" $PORT "$W/script.json" & FAKE=$!
trap 'kill $FAKE 2> /dev/null; rm -rf "$W"' EXIT
sleep 1; mkdir -p /workspace; cd /workspace
echo "start" | timeout 180 dsh --profile headless --json - > "$W/out.jsonl" 2> "$W/err.log"
echo "dsh exited $?"
python3 - "$W/expected.json" "$W/script.json.requests.jsonl" "${1:-}" <<'PY'
import ctypes, json, os, re, sys
libc = ctypes.CDLL(None); fd = libc.inotify_init()
print("inotify instance free for this user:", "yes" if fd >= 0 else "no (the skill watcher cannot start here)")
if fd >= 0: os.close(fd)
skills = json.load(open(sys.argv[1]))
reqs = [json.loads(l) for l in open(sys.argv[2])]
text = lambda m: m["content"] if isinstance(m["content"], str) else "".join(b.get("text", "") for b in m["content"])
first = "\n".join(text(m) for m in reqs[0]["messages"])
bad = []
if "<available_skills>" not in first:
    bad.append("the first request has no skill catalog")
else:
    listed = dict(re.findall(r"^- `([^`]+)`: (.*)$", first.split("<available_skills>")[1].split("</available_skills>")[0], re.M))
    for name, s in skills.items():
        if name not in listed: bad.append(f"{name} is not in the catalog")
        elif listed[name].replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&") != s["description"]:
            bad.append(f"{name}'s description is cut in the catalog ({len(listed[name])} of {len(s['description'])} chars)")
results = {}
for m in reqs[-1]["messages"]:
    if m["role"] == "tool":
        t = text(m); n = re.search(r'<skill_content name="([^"]+)"', t)
        results[n.group(1) if n else t[:80]] = t
for name, s in skills.items():
    got = results.get(name)
    if got is None: bad.append(f"{name} did not load: {[k for k in results if name.lower() in k.lower()]}")
    elif s["body"] not in got: bad.append(f"{name} came back without its whole SKILL.md")
print(f"{len(skills)} skills: " + ", ".join(skills))
for b in bad: print("  -", b)
if sys.argv[3] == "--unpatched":
    print("unpatched dsh:", f"{len(bad)} problem(s)" if bad else "no problem on this host"); sys.exit(0)
print("ok: the catalog names every skill with its whole description, and every skill loads whole" if not bad else "FAIL")
sys.exit(1 if bad else 0)
PY
