#!/usr/bin/env python3
"""Which CLI runs a method, and what its driver says about it. Stdlib only: it runs in every task image.

    cli.py resolve METHOD_DIR        write $AGENT_LOGS/cli.json for the CLI AGENT_CONFIG's `harness` names, and print the
                                     shell variables agents/_lib/cli/cli.sh evals; exit 1, saying why, when there is no
                                     driver for it or the method does not run on it
    cli.py get KEY                   a value of cli.json (a dotted path: capabilities.subagent_events)
    cli.py vocab KEY [k=v ...]       the driver's wording for KEY, with its {placeholders} filled
    cli.py hooks METHOD_DIR SETTINGS write the driver's hook file from the method's (Claude Code's schema), through
                                     main_only.py when the CLI fires Stop for subagents too
    cli.py setting DRIVER_DIR KEY    AGENT_CONFIG[KEY], or the driver's default for it (install.sh, at image build)
    cli.py method METHOD_DIR KEY     one list of the method's manifest (method.json), an item per line

A driver is agents/_lib/cli/<name>/driver.json (data) and driver.sh (actions); README.md beside this file says what
each holds. cli.json is driver.json with its paths resolved for this run and its `config` defaults under AGENT_CONFIG:
the hooks and `explore` read it to word things in this CLI's vocabulary, so nothing in the method tests a CLI's name.
"""
import json
import os
import re
import shlex
import sys
from pathlib import Path

LIB = Path(__file__).resolve().parent
DEFAULT = "claude-code"


def agent_config():
    try:
        return json.loads(os.environ.get("AGENT_CONFIG") or "{}") or {}
    except ValueError:
        return {}


def driver(name):
    """driver.json of the named CLI, or None when there is no such driver."""
    path = LIB / str(name) / "driver.json"
    if not name or "/" in str(name) or not path.is_file():
        return None
    return json.loads(path.read_text())


def method(method_dir):
    path = Path(method_dir) / "method.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def _expand(text, env):
    for var in sorted(env, key=len, reverse=True):          # $AGENT_LOGS before a shorter name it starts with
        text = text.replace("$" + var, env[var])
    return text


def resolve(name, config=None, environ=None, method_dir=None):
    """The driver of `name` with its paths resolved for this run: what cli.json holds. None for an unknown CLI."""
    spec = driver(name)
    if spec is None:
        return None
    environ = os.environ if environ is None else environ
    config = agent_config() if config is None else config
    env = {"AGENT_LOGS": environ.get("AGENT_LOGS", "/tmp"), "HOME": environ.get("HOME", "/root")}
    home = os.path.normpath(_expand(spec["home"]["path"], env))
    roots = []
    for root in spec["roots"]:
        path = os.path.normpath(_expand(root["path"], env).replace("{home}", home))
        roots.append({"path": path, "shown": root.get("shown", path)})
    out = dict(spec)
    out.update(home=home, roots=roots, lib=str(LIB), driver_dir=str(LIB / spec["name"]),
               config={**spec.get("config", {}), **config})
    if method_dir:
        out["method_dir"] = str(Path(method_dir).resolve())
    return out


def load(environ=None):
    """This run's CLI: $AGENT_LOGS/cli.json, unless AGENT_CONFIG names another CLI (a test reusing a directory), in which
    case that one's driver; with neither, Claude Code's. None only when AGENT_CONFIG names a CLI with no driver."""
    environ = os.environ if environ is None else environ
    try:
        config = json.loads(environ.get("AGENT_CONFIG") or "{}") or {}
    except ValueError:
        config = {}
    named = config.get("harness")
    try:
        cli = json.loads((Path(environ.get("AGENT_LOGS", "/tmp")) / "cli.json").read_text())
        if not named or named == cli.get("name"):
            return cli
    except (OSError, ValueError):
        pass
    return resolve(named or DEFAULT, config, environ)


def fill(text, **args):
    """Put each given value in for its {name}, in one pass; any other brace is left as it is."""
    return re.sub(r"\{(\w+)\}", lambda m: str(args[m.group(1)]) if m.group(1) in args else m.group(0), text)


def vocab(cli, key, **args):
    """The driver's wording for `key`, filled in. `role_file` is the path of the named subagent's role page."""
    words = (cli or {}).get("vocab", {})
    if key not in words:
        raise KeyError(key)
    if "name" in args and "role_file" in words:
        args.setdefault("role_file", fill(words["role_file"], home=cli["home"], name=args["name"]))
    return fill(words[key], home=(cli or {}).get("home", ""), **args)


def capable(cli, name):
    return bool((cli or {}).get("capabilities", {}).get(name))


def skill_name(cli, name):
    """The name this CLI loads a skill by (dsh: lowercase words joined by hyphens; agents/_lib/cli/deepseek/skill_names.py)."""
    script = (cli or {}).get("skill_names")
    if not script:
        return name
    import importlib.util
    spec = importlib.util.spec_from_file_location("skill_names", Path(cli["driver_dir"]) / script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return name if mod.VALID.match(name) else mod.dsh_name(name)


def hook_file(cli, method_dir, settings):
    """The method's hook settings (Claude Code's schema, from its hooks program) as this CLI's hook file. A CLI that fires
    Stop for subagents too, and runs hooks on their tool calls, gets each command through main_only.py (which says why)."""
    text = Path(settings).read_text()
    hooks = method(method_dir).get("hooks", {})
    program = str(Path(method_dir).resolve() / hooks.get("program", "hooks.py"))
    if cli.get("hooks", {}).get("main_only"):
        flag = " --subagent-tool-use" if hooks.get("subagent_tool_use") else ""
        text = text.replace(program, f"{LIB / 'main_only.py'}{flag} {program}")
    return text


def shell(cli, manifest):
    """The variables a method's run.sh uses, as shell assignments."""
    q = shlex.quote
    out = {"CLI": cli["name"], "DRIVER": cli["driver_dir"], "CLI_NAME": cli["process"], "CLI_HOME": cli["home"],
           "ALWAYS_ON": cli["always_on"]["file"], "ALWAYS_ON_NAME": cli["always_on"]["name"],
           "PREFLIGHT_PATH": cli["preflight"]["path"], "PREFLIGHT_SHAPE": cli["preflight"]["shape"],
           "KEY_ENV": cli.get("key_env", "AGENT_API_KEY"),
           "MEMORY_TRACE": str(Path(cli["method_dir"]) / manifest["memory_trace"]) if manifest.get("memory_trace") else ""}
    lines = [f"{k}={q(v)}" for k, v in out.items()]
    lines.append("INSTALL_ROOTS=(" + " ".join(q(r["path"]) for r in cli["roots"]) + ")")
    return "\n".join(lines)


def main(argv):
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd == "resolve":
        method_dir = argv[2]
        manifest = method(method_dir)
        config = agent_config()
        name = config.get("harness") or manifest.get("default_cli") or DEFAULT
        cli = resolve(name, config, method_dir=method_dir)
        if cli is None:
            sys.exit(f"no driver for harness '{name}' in {LIB}")
        if manifest.get("clis") and name not in manifest["clis"]:
            sys.exit(f"{Path(method_dir).name} does not run on harness '{name}' ({' or '.join(manifest['clis'])})")
        logs = Path(os.environ["AGENT_LOGS"])
        logs.mkdir(parents=True, exist_ok=True)
        (logs / "cli.json").write_text(json.dumps(cli, indent=1) + "\n")
        print(shell(cli, manifest))
    elif cmd == "get":
        value = load()
        for part in argv[2].split("."):
            value = (value or {}).get(part) if isinstance(value, dict) else None
        print("" if value is None else value if isinstance(value, str) else json.dumps(value))
    elif cmd == "vocab":
        args = dict(a.split("=", 1) for a in argv[3:])
        print(vocab(load(), argv[2], **args))
    elif cmd == "hooks":
        cli = load()
        target = Path(fill(cli["hooks"]["file"], home=cli["home"]))
        target.write_text(hook_file(cli, argv[2], argv[3]))
    elif cmd == "setting":
        spec = json.loads((Path(argv[2]) / "driver.json").read_text())
        value = agent_config().get(argv[3])
        print(spec.get("config", {}).get(argv[3], "") if value in (None, "") else value)
    elif cmd == "method":
        for item in method(argv[2]).get(argv[3]) or []:
            print(item)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
