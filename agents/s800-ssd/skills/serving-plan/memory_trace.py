"""Automatic memory provenance and documentation-cost measurements. No model calls."""
import copy
import datetime
import fcntl
import json
import os
import re
import time
from pathlib import Path

REASON_CHARS = 600
REASON_WORDS = 85
WRITE_COMMANDS = {'add', 'idea', 'step', 'fact', 'fail', 'log', 'property', 'code', 'now', 'done', 'work', 'file', 'estimate',
                  'contract', 'note', 'close', 'resolve', 'archive', 'restore', 'reopen', 'cancel', 'edit', 'delete', 'batch',
                  'leap', 'verify'}       # explore's own authored commands (change_context), and batch


def short_reason(text):
    """A short decision summary; retain detailed observations in their original records and evidence files."""
    text = ' '.join(str(text or '').split())
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)[:3]
    return ' '.join(' '.join(sentences).split()[:REASON_WORDS])[:REASON_CHARS]


def evidence_refs(*values):
    refs = []
    for value in values:
        if isinstance(value, (list, tuple)):
            refs.extend(evidence_refs(*value))
            continue
        text = str(value or '')
        refs += re.findall(r'\b[PISFXDRM]\d+\b|(?<!\w)#[0-9]+\b|https?://[^\s,;]+|(?:/[\w.-]+){2,}(?::[0-9-]+)?|[\w./-]+\.(?:py|sh|json|jsonl|md|cu|cuh|log)(?::[0-9-]+)?', text)
    return list(dict.fromkeys(refs))


def append_text(path, text):
    """Share an append lock with the CLI's transcript writer, so concurrent agents cannot mix JSON lines."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(text)
        stream.flush()


def append_event(path, event):
    append_text(path, json.dumps(event, ensure_ascii=False, separators=(',', ':')) + '\n')


def snapshot(memory):
    measurements = {m['id']: {k: v for k, v in m.items() if k not in ('hw', 'map')}
                    for m in memory.get('measurements', [])}
    for m in memory.get('measurements', []):
        if 'hw' in m:
            measurements[m['id']]['hardware'] = {k: m['hw'].get(k) for k in ('seconds', 'binding')}
    return copy.deepcopy({
        'plans': memory.get('points', {}), 'records': {r['id']: r for r in memory.get('records', [])},
        'measurements': measurements,
        'state': {k: memory.get(k) for k in ('active', 'now', 'planned', 'baseline', 'pending', 'engine_now', 'unclaimed', 'evicted')},
    })


def changes(before, after):
    """Field-level deltas, rather than repeatedly copying the entire memory into a trajectory."""
    result = []
    for collection in ('plans', 'records', 'measurements', 'state'):
        old, new = before.get(collection, {}), after.get(collection, {})
        for identity in sorted(old.keys() | new.keys()):
            a, b = old.get(identity), new.get(identity)
            if a == b:
                continue
            if isinstance(a, dict) and isinstance(b, dict):
                keys = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
                a, b = {k: a.get(k) for k in sorted(keys)}, {k: b.get(k) for k in sorted(keys)}
            result.append({'collection': collection, 'id': identity, 'before': a, 'after': b})
    return result


def export_change(store, change):
    """Both the native trajectory and a dedicated, easily collected stream receive the same transaction ID."""
    append_event(Path(store) / 'trajectory.jsonl', change)
    # Small parts remain collectable even if a full twelve-hour CLI transcript exceeds the runner's file-size limit.
    part = f"part-{int(change['seq']) // 100:06d}.jsonl"
    append_event(Path(store) / 'trajectory' / part, change)
    logs = os.environ.get('AGENT_LOGS')
    if logs:
        append_event(Path(logs) / 'memory-changes' / part, change)
        append_event(Path(logs) / 'transcript.jsonl', change)


def documentation_call(command):
    """Only an exclusive explore command is charged as documentation wall time. Mixed work is counted separately."""
    matches = list(re.finditer(r'(?<![\w/])explore\s+([a-z-]+)\b', command or ''))
    if not matches or not any(m.group(1) in WRITE_COMMANDS for m in matches):
        return None
    # Shell work before/after the command makes latency ambiguous. Avoid charging a benchmark's runtime to notes. A `cd`,
    # an `export`, or a pipe inside a quoted argument is not work, so a call made of those and explore lines is pure.
    bare = re.sub(r'"(?:[^"\\]|\\.)*"|\'[^\']*\'', '""', (command or '').strip())
    parts = [p.strip() for p in re.split(r';|\n|&&|\|\|', bare) if p.strip()]
    trivial = re.compile(r'^(cd|export|set|true|echo)\b|^[A-Z_]+=\S*$')
    real = [p for p in parts if not trivial.match(p)]
    pure = bool(real) and all(re.match(r'^explore\s+', p) and '|' not in p and not re.search(r'\$\(|`', p) for p in real)
    return {'mode': 'pure' if pure else 'mixed', 'characters': len(command),
            'commands': [m.group(1) for m in matches]}


class DocumentationTracker:
    """Observed tool latency and reported model output tokens; neither is called exact model authoring time."""
    def __init__(self, logs):
        self.logs = Path(logs)
        self.path = self.logs / 'documentation-effort.json'
        try:
            self.data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            self.data = {'started_at': time.time(), 'pure_calls': 0, 'mixed_calls': 0,
                         'observed_doc_tool_s': 0.0, 'doc_command_characters': 0,
                         'reported_doc_message_output_tokens': 0, 'actors': {}, 'warnings': [], 'target_time_fraction': 0.01}
        self.pending, self.messages, self.seen_calls = {}, {}, set()

    @staticmethod
    def event_time(event):
        try:
            return datetime.datetime.fromisoformat(event['timestamp'].replace('Z', '+00:00')).timestamp()
        except (KeyError, TypeError, ValueError):
            return time.time()

    def save(self):
        elapsed = max(1, time.time() - self.data['started_at'])
        self.data['observed_doc_tool_fraction'] = self.data['observed_doc_tool_s'] / elapsed
        self.data['updated_at'] = time.time()
        try:
            store = Path(os.environ.get('TASK_WORKDIR', '/workspace')) / 'explore' / 'memory.json'
            self.data['memory_collection'] = json.loads(store.read_text()).get('documentation', {})
        except (OSError, ValueError):
            pass
        self.logs.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.data, indent=1) + '\n')
        os.replace(tmp, self.path)

    def observe(self, event):
        dirty = False
        actor = event.get('agent_id') or event.get('parent_tool_use_id') or 'main'
        if event.get('type') == 'assistant':
            message = event.get('message') or {}
            content = message.get('content') or []
            tools = [b for b in content if isinstance(b, dict) and b.get('type') == 'tool_use']
            doc_only = bool(tools)
            for block in tools:
                info = documentation_call(str((block.get('input') or {}).get('command') or ''))
                doc_only = doc_only and bool(info and info['mode'] == 'pure')
                identity = block.get('id')
                if info and identity and identity not in self.seen_calls:
                    self.seen_calls.add(identity)
                    self.pending[identity] = {**info, 't': self.event_time(event), 'actor': actor}
                    key = info['mode'] + '_calls'
                    self.data[key] += 1
                    self.data['doc_command_characters'] += info['characters']
                    self.data['actors'][actor] = self.data['actors'].get(actor, 0) + 1
                    dirty = True
            identity = message.get('id')
            if identity and (tools or identity in self.messages):
                count = (message.get('usage') or {}).get('output_tokens') or 0
                previous = self.messages.get(identity, {'count': 0, 'eligible': True})
                eligible = previous['eligible'] and (doc_only if tools else True)
                current = max(previous['count'], count) if eligible else 0
                self.data['reported_doc_message_output_tokens'] += current - previous['count']
                self.messages[identity] = {'count': current, 'eligible': eligible}
                dirty = True
        elif event.get('type') == 'user':
            content = (event.get('message') or {}).get('content') or []
            for block in content if isinstance(content, list) else []:
                if not isinstance(block, dict) or block.get('type') != 'tool_result':
                    continue
                info = self.pending.pop(block.get('tool_use_id'), None)
                if info and info['mode'] == 'pure':
                    self.data['observed_doc_tool_s'] += max(0, self.event_time(event) - info['t'])
                    dirty = True
        if dirty:
            self.save()

    def warning(self):
        elapsed = time.time() - self.data['started_at']
        if elapsed < 600 or self.data['observed_doc_tool_s'] < max(30, elapsed * self.data['target_time_fraction']):
            return None
        if self.data.get('last_warning_at', 0) > time.time() - 600:
            return None
        self.data['last_warning_at'] = time.time()
        note = 'Documentation tool latency is above the 1% target. Batch memory updates, use one short reason plus an evidence ID, and return to engineering; no extra report is needed.'
        self.data['warnings'] = (self.data['warnings'] + [{'at': time.time(), 'text': note}])[-12:]
        self.save()
        return note
