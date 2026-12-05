#!/usr/bin/env python3
"""The bank: what earlier engagements' harness adaptation proposed, and what was read of it afterwards.

    python3 agents/s800-old/hermit/bank.py record --run runs/<id> [--bank FILE]       fold one finished engagement in
    python3 agents/s800-old/hermit/bank.py record --all                               every run under runs/ not yet folded in
    python3 agents/s800-old/hermit/bank.py record --stream DIR --label NAME           a host replay's stream directory
    python3 agents/s800-old/hermit/bank.py list [--bank FILE]

One engagement gives a revision one trial; RRSI gets its confidence from many candidates over many rounds. Across
engagements the stream has both: every run's revisions are trials of those revisions, and every refusal is a
candidate that did not hold up. The bank (bank/bank.json beside this file) keeps them:

  entries   a revision or a reminder some engagement deployed: the file, the changed blocks, the statement that came
            with it (the failure, when it applies, what the agent should then do, what would contradict it), and for
            every engagement that deployed it: what its replay showed and what the analysts later read (observed,
            contradicted, not exercised), or that it was rolled back.
              candidate  deployed somewhere, not yet shown to hold in two engagements
              trusted    deployed in at least two engagements, read `observed` in at least one, contradicted or rolled
                         back in none
              retired    contradicted or rolled back at least as often as it was observed, and at least once
  refused   a failure the analysts named whose change was refused (by the replay and the critic), or on which the two
            analysts did not agree: what it was, where, and why it did not hold up.

How the stream uses it (evolver/streaming_rrsi.py). The analysts are shown the refusals and the retired entries, so
that the same unsupported failure is not argued again. The proposer is shown the candidate and trusted entries for
the file it is to change whose old text still stands in the page, with each one's record, and takes one that fits
the failure before it writes a change of its own. A change from the bank goes through this engagement's own decision
replay and critic like any other: the bank raises the prior, it does not replace the test.

What may enter. Only an engagement that is eligible for lessons: evaluation_results/harvest_negatives.py's rule
(a full engagement, not on a held-out task). The changed text of a revision passed the adapter's check where it was
deployed, which refuses task identities and constants. A failure's description names its own run's records; it is
kept as provenance and shown as such.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BANK = HERE / "bank" / "bank.json"
OFFER_MAX, REFUSED_MAX = 6, 10


def load(path=None):
    """The bank, or an empty one when there is none (a missing or unreadable bank offers nothing)."""
    try:
        bank = json.loads(Path(path or BANK).read_text())
    except (OSError, ValueError, TypeError):
        bank = {}
    return {"version": 1, "entries": [], "refused": [], "runs": [], **(bank if isinstance(bank, dict) else {})}


def flat(text):
    return " ".join(str(text or "").split())


def key_of(file, instruction):
    return hashlib.sha1((str(file) + "\0" + flat(instruction)).encode()).hexdigest()[:16]


def tally(entry):
    """How an entry fared: in how many engagements it was deployed, and what was read of it."""
    seen = entry.get("seen") or []
    return {"engagements": len({s.get("run") for s in seen}), "observed": sum(1 for s in seen if s.get("outcome") == "observed"),
            "contradicted": sum(1 for s in seen if s.get("outcome") == "contradicted"),
            "not_exercised": sum(1 for s in seen if s.get("outcome") in (None, "not_exercised") and s.get("status") != "rolled_back"),
            "rolled_back": sum(1 for s in seen if s.get("status") == "rolled_back")}


def status_of(entry):
    t = tally(entry)
    bad = t["contradicted"] + t["rolled_back"]
    if bad and bad >= t["observed"]:
        return "retired"
    return "trusted" if t["engagements"] >= 2 and t["observed"] >= 1 and not bad else "candidate"


def record_text(entry):
    t = tally(entry)
    return (f"{status_of(entry)}; deployed in {t['engagements']} engagement(s): read observed {t['observed']}, contradicted "
            f"{t['contradicted']}, not exercised {t['not_exercised']}, rolled back {t['rolled_back']}")


def parts_of(entry):
    """An entry's change, file by file: [{"file", "blocks"}]. One made before changes had parts has its one file."""
    return entry.get("parts") or [{"file": entry.get("file"), "blocks": entry.get("blocks") or []}]


def offered(bank, file, pages):
    """The entries a proposer may take for `file`: candidate or trusted, and applicable to the adapter as it stands (in
    every file the entry changes, each block's old text is there and its new text is not; a reminder's sentence is in
    its page). `pages` is {path: text}, or the text of `file` alone. Trusted first, then by how often they were observed."""
    pages = pages if isinstance(pages, dict) else {file: pages}
    out = []
    for e in bank.get("entries") or []:
        if e.get("file") != file or status_of(e) == "retired" or e.get("kind") == "extension":
            continue                                    # an extension is one task's example: it is not offered as a lesson
        if e.get("kind") == "reminder":
            fits = flat(e.get("instruction")) in flat(pages.get(file))
        else:
            parts = parts_of(e)
            fits = any(flat(new) for part in parts for _, new in part["blocks"]) and all(
                part["file"] in pages and (not old.strip() or flat(old) in flat(pages[part["file"]])) and flat(new) not in flat(pages[part["file"]])
                for part in parts for old, new in part["blocks"] if flat(new))
        if fits:
            out.append(e)
    out.sort(key=lambda e: (status_of(e) != "trusted", -tally(e)["observed"], e.get("id", "")))
    return out[:OFFER_MAX]


def offered_text(entries):
    if not entries:
        return "(the bank holds no entry for this file that applies to the page as it stands)"
    out = []
    for e in entries:
        out.append(f"- {e['id']} [{record_text(e)}]\n  the failure it answered (in the engagement it came from): {flat(e.get('failure'))[:300]}\n"
                   f"  it applies when: {flat(e.get('applies_when'))[:240]}\n"
                   + "".join(f"  in `{part['file']}` replace: {json.dumps(old)[:500]}\n  with:    {json.dumps(new)[:900]}\n"
                             for part in parts_of(e) for old, new in part["blocks"])
                   + (f"  a reminder of the page's own sentence: {flat(e.get('instruction'))[:400]}\n" if e.get("kind") == "reminder" else ""))
    return "\n".join(out)


def used(entries, bank_id, after):
    """The entry a proposal says it took, when the files as changed really hold that entry's new text; else None.
    `after` is {path: text}, or the text of the entry's own file."""
    entry = next((e for e in entries if e.get("id") == bank_id), None) if bank_id else None
    if not entry or entry.get("kind") == "reminder":
        return None
    after = after if isinstance(after, dict) else {entry.get("file"): after}
    return entry if all(flat(new) in flat(after.get(part["file"])) for part in parts_of(entry) for _, new in part["blocks"] if flat(new)) else None


def lessons_text(bank, n=6):
    """For the analysts: the lessons earlier engagements deployed that are still standing (trusted first), so that a
    review can say when one bears on the decision the agent is at."""
    live = [e for e in bank.get("entries") or [] if status_of(e) != "retired" and e.get("kind") != "extension"]
    live.sort(key=lambda e: (status_of(e) != "trusted", -tally(e)["observed"], e.get("id", "")))
    rows = [f"- {e['id']} [{record_text(e)}] in `{e.get('file')}`, when {flat(e.get('applies_when'))[:200]}: {flat(e.get('instruction'))[:360]}" for e in live[:n]]
    return "\n".join(rows) if rows else "(none on record)"


def refused_text(bank):
    """For the analysts: failures earlier engagements named that did not hold up, and retired entries."""
    rows = [f"- in `{r.get('file')}`: {flat(r.get('failure'))[:260]} Refused because: {flat(r.get('reason'))[:260]}" for r in (bank.get("refused") or [])[-REFUSED_MAX:]]
    rows += [f"- in `{e.get('file')}` (deployed and then {record_text(e)}): {flat(e.get('failure'))[:260]}" for e in bank.get("entries") or [] if status_of(e) == "retired"]
    return "\n".join(rows) if rows else "(none on record)"


# ------------------------------------------------------------------------------------------------ folding a run in
def fold(bank, stream, label, when=None):
    """Fold one engagement's stream directory into the bank: its revisions as trials of entries (new entries for new
    text), its refusals as refusals. Returns (entries touched, refusals added). Folding the same label twice changes
    nothing."""
    stream = Path(stream)
    if label in bank["runs"]:
        return 0, 0
    try:
        revisions = json.loads((stream / "revisions.json").read_text())
    except (OSError, ValueError):
        revisions = []
    updates = []
    if (stream / "updates.jsonl").is_file():
        for line in (stream / "updates.jsonl").read_text().splitlines():
            try:
                updates.append(json.loads(line))
            except ValueError:
                continue
    when = when or time.strftime("%Y-%m-%d")
    touched = 0
    by_key = {e["key"]: e for e in bank["entries"]}
    by_id = {e["id"]: e for e in bank["entries"]}
    for r in revisions:
        if not r.get("file") or not flat(r.get("instruction")):
            continue
        entry = by_id.get(r.get("bank")) or by_key.get(key_of(r["file"], r["instruction"]))
        if entry is None:
            entry = {"id": f"B{len(bank['entries']) + 1}", "key": key_of(r["file"], r["instruction"]), "file": r["file"],
                     "kind": r.get("kind") or "revision", "blocks": r.get("blocks") or [], "instruction": r["instruction"],
                     "parts": [{"file": x.get("file"), "blocks": x.get("blocks") or []} for x in r.get("parts") or []],
                     **{k: r.get(k) for k in ("failure", "failure_kind", "hypothesis", "summary", "applies_when", "applies_at",
                                              "expected_behavior", "contradicting_observation")},
                     "from": label, "added": when, "seen": []}
            bank["entries"].append(entry)
            by_key[entry["key"]] = by_id[entry["id"]] = entry
        entry["seen"].append({"run": label, "date": when, "status": r.get("status"), "outcome": r.get("outcome"),
                              "readings": [o.get("outcome") for o in r.get("outcomes") or []], "replay": r.get("replay") or [],
                              "defect": r.get("defect")})
        touched += 1
    added = 0
    for u in updates:
        refused = u.get("refused")
        if u.get("result") == "skipped" and isinstance(refused, dict) and flat(refused.get("failure")):
            bank["refused"].append({"run": label, "date": when, "file": refused.get("file"), "failure": flat(refused["failure"])[:600],
                                    "summary": flat(refused.get("summary"))[:300], "instruction": str(refused.get("instruction") or "")[:1200],
                                    "reason": flat(u.get("reason"))[:500], "bank": refused.get("bank")})
            added += 1
    bank["refused"] = bank["refused"][-200:]
    bank["runs"].append(label)
    return touched, added


def eligible(run):
    """(may this run's stream enter the bank?, why not). The rule for every lesson S800 takes from a run: a full
    engagement, not on a held-out task (evaluation_results/harvest_negatives.py)."""
    try:
        record = json.loads((Path(run) / "run.json").read_text())
    except (OSError, ValueError):
        return False, "it has no readable run.json"
    eval_dir = REPO / "evaluation_results"
    if not (eval_dir / "harvest_negatives.py").is_file():
        return False, "harvest_negatives.py is not installed in this checkout"
    if str(eval_dir) not in sys.path:
        sys.path.insert(0, str(eval_dir))
    try:
        import harvest_negatives
        ok, why = harvest_negatives.eligibility(record)
    except Exception as e:  # noqa: BLE001  without the rule nothing enters
        return False, f"the eligibility rule could not be read ({type(e).__name__}: {e})"
    return ok, why


def save(bank, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".new")
    tmp.write_text(json.dumps(bank, indent=1, default=str) + "\n")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("--run", action="append", default=[])
    rec.add_argument("--all", action="store_true")
    rec.add_argument("--stream")
    rec.add_argument("--label")
    rec.add_argument("--bank", default=str(BANK))
    ls = sub.add_parser("list")
    ls.add_argument("--bank", default=str(BANK))
    a = ap.parse_args()
    bank = load(a.bank)
    if a.command == "list":
        print(f"{len(bank['entries'])} entries, {len(bank['refused'])} refusals, from {len(bank['runs'])} engagement(s)")
        for e in bank["entries"]:
            print(f"  {e['id']} `{e['file']}` [{record_text(e)}] {flat(e.get('summary'))[:140]}")
        for r in bank["refused"][-REFUSED_MAX:]:
            print(f"  refused, `{r.get('file')}`: {r['failure'][:120]} ({r['reason'][:100]})")
        return 0
    runs = list(a.run)
    if a.all:
        runs += [str(p.parent.parent.parent.parent) for p in sorted((REPO / "runs").glob("*/files/agent-logs/hermit/updates.jsonl"))]
    done = 0
    for run in runs:
        label = Path(run).name
        ok, why = eligible(run)
        if not ok:
            print(f"{label}: not folded in: {why}")
            continue
        touched, added = fold(bank, Path(run) / "files" / "agent-logs" / "hermit", label)
        print(f"{label}: {touched} revision(s), {added} refusal(s)" if touched or added or label == bank["runs"][-1:] else f"{label}: already in the bank, or nothing to fold in")
        done += 1
    if a.stream:
        if not a.label:
            ap.error("--stream needs --label, the name the engagement is kept under")
        touched, added = fold(bank, a.stream, a.label)
        print(f"{a.label}: {touched} revision(s), {added} refusal(s)")
        done += 1
    if done:
        save(bank, a.bank)
    return 0


if __name__ == "__main__":
    sys.exit(main())
