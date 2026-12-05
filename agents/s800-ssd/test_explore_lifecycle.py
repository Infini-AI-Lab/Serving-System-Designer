#!/usr/bin/env python3
"""Regression tests for the design manager's memory lifecycle. No GPU, model or network."""
import argparse
import contextlib
from contextlib import redirect_stdout
import importlib.machinery
import io
import importlib.util
import json
import os
import socket
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'skills/serving-plan/explore'


def module(path, name):
    if not Path(path).is_file():
        raise unittest.SkipTest(f"{path} is not present in this checkout")
    spec = importlib.util.spec_from_loader(name, importlib.machinery.SourceFileLoader(name, str(path)))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class Lifecycle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.x = module(SOURCE, 'explore_regression')
        x = self.x
        x.WORKDIR = self.root
        x.STORE = self.root / 'explore'
        x.MEMORY = x.STORE / 'memory.json'
        x.JOURNAL = x.STORE / 'journal.jsonl'
        x.PLAN_MD = x.STORE / 'plan.md'
        x.PLAN_JSON = x.STORE / 'plan.json'
        x.ARCHIVE = x.STORE / 'archive'
        x.ENGINE = self.root / 'missing-engine'
        x.AGENT_LOGS = self.root / 'agent-logs'     # never the logs of whatever runs this suite (a selftest, a live run)
        x.REPORTS = x.STORE / 'reports'
        x.STACK_MD, x.STACK_SVG = x.STORE / 'stack.md', x.STORE / 'stack.svg'
        x.server = lambda: None
        x.server_pid = lambda: None
        x.engine_digest = lambda: 'stock'
        x.snapshot_at = lambda *a: {'serve': 'stock', 'engine': 'stock', 'command': ''}
        with x.memory() as mem:
            mem['stock_engine'] = 'stock'
            mem['began'] = 0

    def add(self, title='plan', layer='config', **extra):
        with self.x.memory() as mem:
            return self.x.new_point(mem, title, layer, (1, 2), 'measured motivation', 'test', source='this run', **extra)

    def result(self, pid, gate=1):
        path = self.root / 'result.json'
        path.write_text(json.dumps({'gate': gate, 'metrics': {
            'income_per_gpu_hour': 10, 'duration_s': 900, 'seed': 1, 'concurrency': 4,
            'requests_completed': 10, 'requests_failed': 0, 'input_tokens': 100,
        }}))
        # Synthetic results finish after their gate call even on filesystems with coarse mtime resolution.
        os.utime(path, (time.time() + 1, time.time() + 1))
        with self.x.memory() as mem:
            return self.x.file_result(mem, path, pid)['id']

    def close(self, pid):
        with self.x.memory() as mem:
            self.x.finish_point(mem, pid, 'completed', 'seed 1', 'measured')

    def test_a_subagents_direct_gpu_window_has_the_queued_windows_limit(self):
        """A subagent's direct `explore gpu` window (no --wait) gets the queued windows' time limit, so the hold it puts
        on the main agent's next server always says how long it lasts (never "at most ? min")."""
        x = self.x
        x.wait_gpu_released = lambda: None
        waited = []

        class Proc:
            pid = os.getpid()
            def wait(self, timeout=None):
                waited.append(timeout)
                return 0
            def poll(self):
                return 0
        for by, minutes, want in (('sglang-engineer', None, 600), ('kda', 40, 60 * x.GPU_WINDOW_MAX_MIN), ('main', None, None)):
            with patch.object(x.subprocess, 'Popen', return_value=Proc()), self.assertRaises(SystemExit):
                x.cmd_gpu(argparse.Namespace(by=by, design='P13', minutes=minutes, wait=False, requests=False,
                                             command=['--', 'true']))
            self.assertEqual(waited[-1], want, by)

    def test_a_micro_benchmark_is_priced_as_income_and_the_price_is_checked_by_its_run(self):
        """A design's benefit is measured, not guessed. What a micro-benchmark measured (a scale on decode, on
        prefill, a pool, a hit rate) is priced by the replay simulator on the newest run's traffic; when the design's
        traffic run is filed, what it measured against that price is the engagement's transfer, and the next price is
        weighed by it. (The agent's own estimate was below its range in 55 of 71 recorded engine runs.)"""
        x = self.x
        clock = [1000.0]
        def run(pid, income, attempt, engine='stock', load=4):
            clock[0] += 600
            x.snapshot_at = lambda *a: {'serve': attempt, 'engine': engine, 'command': attempt}
            x.engine_digest = lambda: engine
            with x.memory() as mem:
                x.activate(mem, pid)
                x.set_attempt(mem, pid, attempt, 1)
            path = self.root / 'result.json'
            path.write_text(json.dumps({'gate': 1, 'metrics': {'income_per_gpu_hour': income, 'duration_s': 900, 'seed': 1, 'concurrency': load,
                                                               'requests_completed': 10, 'requests_failed': 0, 'input_tokens': 100}}))
            os.utime(path, (clock[0], clock[0]))
            with patch.object(x.time, 'time', return_value=clock[0]), x.memory() as mem:
                m = x.file_result(mem, path, pid)
                return m['id'], m.get('notes') or []
        def say(fn, **kw):
            out = io.StringIO()
            with patch.object(x.time, 'time', return_value=clock[0] + 60), contextlib.redirect_stdout(out):
                fn(argparse.Namespace(**kw))
            return out.getvalue()
        # A stand-in for the simulator: it prices decode=0.9 at +10% on the run it is asked about, and refuses a move it does not know.
        fake = self.root / 'simulate'
        fake.write_text('import json, sys\nargs = sys.argv[1:]\nif args[0] == "calibrate":\n    sys.exit(0)\n'
                        'src, moves = args[args.index("--from") + 1], args[args.index("--moves") + 1]\n'
                        'if "speed" in moves:\n    sys.exit("`speed` is not something the simulator can move")\n'
                        'print(json.dumps({"from": src, "load": 4, "seed": 1, "moves": {"decode_scale": 0.9}, "base_income": 10.0, "income": 11.0, '
                        '"gain": 0.10, "calibration_error": 0.02}))\n')
        base, a, b = self.add(first=True), self.add('a kernel change', 'kernel'), self.add('a cache change', 'cache')
        run(base, 10, 'baseline')
        say(x.cmd_loop, text='decode is 70% of request time', source='M1', signal=None)
        say(x.cmd_rank, designs=[a, b], why='M1: decode binds')
        with self.assertRaises(SystemExit):                              # neither what it measured nor what it decides
            x.cmd_bench(argparse.Namespace(point=a, says=None, number=None, source='M1', moves=None))
        with patch.dict(os.environ, {'S800_SIMULATE': str(fake)}):
            priced = say(x.cmd_bench, point=a, says=None, number='verify kernel 9.1 -> 8.2 ms', source='M1', moves='decode=0.9')
            self.assertIn("Priced on M1's traffic: decode=0.9 is worth +10.0% income", priced)
            self.assertIn('expect about +5.0%', priced)                  # no run of this engagement says yet what a price delivers: half
            self.assertIn(f'micro-benchmark of {a}: go', priced)
            self.assertIn('Build it out', priced)
            unpriced = say(x.cmd_bench, point=b, says='go', number='hit rate 0.4 -> 0.8', source='M1', moves='speed=2')
            self.assertIn('Not priced: `speed` is not something the simulator can move', unpriced)
        mem = x.load()
        self.assertEqual(mem['loops'][0]['bench'][a]['priced']['gain'], 0.10)
        self.assertEqual([(r['design'], r['priced'], r['realized']) for r in mem['priced']], [(a, 0.10, None)])
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            x.cmd_next(argparse.Namespace(json=False)) if hasattr(x, 'cmd_next') else None
        self.assertIn('[priced +10.0% on M1, expected +5.0% on traffic]', '\n'.join(x.loop_lines(mem)))
        # No pricing nag when a run is planned: said once a run, it changed no plan.
        mid, notes = run(a, 10.8, 'the kernel change', engine='e1')       # the traffic run: +8% where +10% was priced
        told = ' '.join(notes)
        self.assertIn(f"{a}'s micro-benchmark priced it at +10.0% on M1; {mid} measured +8.0%", told)
        self.assertIn('delivered 0.60 of their price in this engagement (1 run)', told)          # (0.5 * 2 + 0.8) / 3
        mem = x.load()
        self.assertEqual([(r['run'], r['realized'], r['same_point']) for r in mem['priced']], [(mid, 0.08, True)])
        # The run's post-mortem: where its change came from, part by part. A part that paid while another took it back is a defect to fix.
        fake.write_text('import json, sys\nargs = sys.argv[1:]\n'
                        'if args[0] == "diff":\n'
                        '    print(json.dumps({"base": args[1], "new": args[2], "load": 4, "seed": 1, "measured_change": 0.08, "modelled_change": 0.07, '
                        '"parts": {"decode": 0.15, "prefill": 0.0, "cache": -0.07}, "interaction": -0.01, '
                        '"before": {"prefill_ms_per_1k_uncached": 50, "decode_ms_per_step": 9.0, "decode_tokens_per_step": 3.5, "cache_capacity_tokens": 1000000, "cache_hit": 0.93}, '
                        '"after": {"prefill_ms_per_1k_uncached": 50, "decode_ms_per_step": 7.6, "decode_tokens_per_step": 3.5, "cache_capacity_tokens": 800000, "cache_hit": 0.85}}))\n'
                        '    sys.exit(0)\n'
                        'if args[0] == "calibrate":\n    sys.exit(0)\n'
                        'src = args[args.index("--from") + 1]\n'
                        'print(json.dumps({"from": src, "load": 4, "seed": 1, "moves": {"decode_scale": 0.9}, "base_income": 10.0, "income": 11.0, "gain": 0.10, "calibration_error": 0.02}))\n')
        with x.memory() as mem:
            for r in mem['measurements']:
                r['trace'] = '/workspace/explore/traces/' + r['id'] + '.json.gz'
        with patch.dict(os.environ, {'S800_SIMULATE': str(fake)}):
            mem = x.load()
            told = x.postmortem(mem, mem['measurements'][-1])
        self.assertIn(f"Where {mid}'s change from M1 came from", told)
        self.assertIn('cache -7.0% (cache hit 0.93 -> 0.85', told)
        self.assertIn('decode +15.0%', told)
        self.assertIn('One part paid and another took it back: decode is worth +15.0% if cache is brought back', told)
        self.assertIn('not the design\'s verdict', told)
        self.assertEqual(x.postmortem(mem, mem['measurements'][0]), '')       # the baseline is no candidate
        # Parts inside what two runs of one system differ by are not told as parts that moved (14 recorded repeats).
        small = fake.read_text().replace('"decode": 0.15, "prefill": 0.0, "cache": -0.07', '"decode": 0.044, "prefill": 0.008, "cache": 0.007')
        fake.write_text(small.replace('"interaction": -0.01', '"interaction": 0.0'))
        with patch.dict(os.environ, {'S800_SIMULATE': str(fake)}):
            quiet = x.postmortem(mem, mem['measurements'][-1])
        self.assertIn('this split shows no part that moved', quiet)
        self.assertNotIn('is worth', quiet)
        self.assertNotIn('The loss is in', quiet)
        fake.write_text(fake.read_text().replace('"decode": 0.044, "prefill": 0.008, "cache": 0.007', '"decode": 0.15, "prefill": 0.0, "cache": -0.07').replace('"interaction": 0.0', '"interaction": -0.01'))
        # When the model does not reproduce the measured change, the parts are told as directions and no size is promised.
        fake.write_text(fake.read_text().replace('"measured_change": 0.08, "modelled_change": 0.07', '"measured_change": -0.08, "modelled_change": 0.04'))
        with patch.dict(os.environ, {'S800_SIMULATE': str(fake)}):
            off = x.postmortem(mem, mem['measurements'][-1])
        self.assertIn('The model does not reproduce this change, so read the parts as directions, not sizes: decode moved the right way and cache the wrong way', off)
        self.assertNotIn('is worth', off)
        with patch.dict(os.environ, {'S800_SIMULATE': str(fake)}):
            again = say(x.cmd_bench, point=b, says=None, number=None, source=mid, moves='decode=0.9')
        self.assertIn('expect about +6.0%', again)
        self.assertIn('in this engagement (1 run)', again)
        # A priced design run at a load no earlier run had settles nothing: the load's part is in what it measured
        # (e.g. priced +2.3% at c=16 but run at c=8, it would read as +18.7% "delivered" and double the next price).
        moved, notes = run(b, 14.0, 'the cache change at c=8', engine='e2', load=8)
        self.assertIn(f'{moved} ran it at c=8, where no earlier run is', ' '.join(notes))
        mem = x.load()
        self.assertIsNone([r for r in mem['priced'] if r['design'] == b][-1]['realized'])
        self.assertEqual(x.transfer(mem), (0.6, 1))
        back, notes = run(b, 11.34, 'the cache change at c=4', engine='e2')
        self.assertIn(f"priced it at +10.0% on {mid}; {back} measured +5.0%", ' '.join(notes))
        mem = x.load()
        self.assertEqual([(r['run'], r['realized'], r['against']) for r in mem['priced'] if r['design'] == b][-1], (back, 0.05, mid))
        self.assertEqual(x.transfer(mem)[1], 2)
        # The post-mortem of a run at a load no earlier run had is words with no split, kept on the run; one worked out
        # for the harness (--tell) is left for the hook to say with the agent's next call.
        with x.memory() as mem:
            for r in mem['measurements']:
                r['trace'] = '/workspace/explore/traces/' + r['id'] + '.json.gz'
        with patch.dict(os.environ, {'S800_SIMULATE': str(fake)}):
            words = x.postmortem_filed(moved)
            self.assertIn('cannot be split into what the engine did and what the load did', words)
            (x.STORE / 'news-pending.json').unlink(missing_ok=True)
            x.cmd_postmortem(argparse.Namespace(run=mid, tell=True))
        mem = x.load()
        kept = {m['id']: m for m in mem['measurements']}
        self.assertNotIn('postmortem', kept[moved])
        self.assertIn(words, kept[moved]['notes'])
        self.assertEqual(kept[mid]['postmortem']['base'], 'M1')
        self.assertIn(f"Where {mid}'s change from M1 came from", json.loads((x.STORE / 'news-pending.json').read_text())[0]['text'])

    def test_the_loop_is_recorded_and_the_three_numbers_are_read_from_it(self):
        """The work is one loop (what binds -> candidates in the agent's order -> a micro-benchmark of the first
        -> build and verify), and the harness is judged by three numbers read from the record: the loop, the speedup, and
        how often the first proposal worked. A no-go at the micro-benchmark is a miss that cost no traffic window."""
        x = self.x
        clock = [1000.0]
        def run(pid, income, attempt, engine='stock'):
            clock[0] += 600
            x.snapshot_at = lambda *a: {'serve': attempt, 'engine': engine, 'command': attempt}
            x.engine_digest = lambda: engine
            with x.memory() as mem:
                x.activate(mem, pid)
                x.set_attempt(mem, pid, attempt, 1)
            path = self.root / 'result.json'
            path.write_text(json.dumps({'gate': 1, 'metrics': {'income_per_gpu_hour': income, 'duration_s': 900, 'seed': 1, 'concurrency': 4,
                                                               'requests_completed': 10, 'requests_failed': 0, 'input_tokens': 100}}))
            os.utime(path, (clock[0], clock[0]))
            with patch.object(x.time, 'time', return_value=clock[0]), x.memory() as mem:
                m = x.file_result(mem, path, pid)
                return m['id'], m['kind'], m.get('notes') or []
        def say(fn, **kw):
            out = io.StringIO()
            with patch.object(x.time, 'time', return_value=clock[0] + 60), contextlib.redirect_stdout(out):
                fn(argparse.Namespace(**kw))
            return out.getvalue()
        base, a, b = self.add(first=True), self.add('a scheduler change', 'scheduler'), self.add('a cache change', 'cache')
        run(base, 10, 'baseline')
        with self.assertRaises(SystemExit):                              # a loop starts from a measurement
            x.cmd_loop(argparse.Namespace(text='cold prefill is 30% of request time', source='M77', signal=None))
        self.assertIn('L1 opened', say(x.cmd_loop, text='cold prefill is 30% of request time', source='M1', signal=None))
        ranked = say(x.cmd_rank, designs=[a, b], why='M1: the scheduler holds cold work behind warm')
        self.assertIn(f'1. {a}', ranked)
        self.assertIn(f'explore bench {a}', ranked)
        self.assertNotIn('Earlier engagements of this harness', ranked)           # S800 as it ships has no such record
        x.PRIORS = self.root / 'priors.json'
        x.PRIORS.write_text(json.dumps({'rows': [{'gap': 'any', 'layer': 'scheduler', 'first': 4, 'first_worked': 1, 'passes': 6, 'paid': 2, 'gains': [0.08, 0.12]}]}))
        again = say(x.cmd_rank, designs=[a, b], why='M1: the scheduler holds cold work behind warm')
        self.assertIn('a first proposal like it set a new best 1 of 4 times; 2 of 6 runs paid, median gain +12%', again)
        self.assertIn('not a rank', again)
        self.assertIn(f"Next in L1's order: {b}", say(x.cmd_bench, point=a, says='no-go', number='chunk time 12 -> 12 ms', source='M1'))
        self.assertIn('Build it out', say(x.cmd_bench, point=b, says='go', number='hit rate 0.4 -> 0.8', source='M1'))
        mid, kind, notes = run(b, 13, 'the cache change', engine='e1')
        self.assertEqual(kind, 'engine')
        self.assertTrue(any('L1 is closed by' in n and f'your first choice was {a}' in n for n in notes), notes)
        mem = x.load()
        self.assertEqual(mem['loops'][0]['closed'], mid)
        self.assertEqual([r['text'] for r in mem['records'] if r['kind'] == 'fact' and 'micro-benchmark' in r['text']][0],
                         f'micro-benchmark of {a} (L1): chunk time 12 -> 12 ms: no-go')
        # a second loop: the first choice is run and pays
        say(x.cmd_loop, text='decode waits on the host between steps', source=mid, signal=None)
        say(x.cmd_rank, designs=[a], why='the profile of the newest run')
        _, _, notes = run(a, 15, 'the scheduler change', engine='e2')
        self.assertTrue(any('L2 is closed by' in n and '(your first choice)' in n for n in notes), notes)
        numbers = x.loop_metrics(x.load())
        first = numbers['first_proposal']
        self.assertEqual((first['worked'], first['of'], first['caught_at_micro_benchmark'], first['ranked']), (1, 2, 1, 2))
        self.assertEqual((numbers['loop']['closed'], numbers['loop']['passes'], numbers['loop']['minutes_median']), (2, 2, 10.0))
        self.assertAlmostEqual(numbers['speedup']['final'], 1.5)
        self.assertTrue(1.0 < numbers['speedup']['accumulated'] < 1.5)
        self.assertEqual(numbers['loops'][0]['first'], {'design': a, 'worked': False, 'caught_at': 'micro-benchmark', 'kind': 'engine', 'ranked': True})
        table = say(x.cmd_loops, json=False)
        self.assertIn('First proposal worked in 1 of 2 loops', table)
        self.assertIn('caught at its micro-benchmark', table)
        # without a loop opened, the numbers are read from the runs alone: the candidate run first is the first proposal
        _, _, notes = run(b, 15.2, 'a variant of the cache change', engine='e3')
        self.assertFalse(any(n.startswith('L') for n in notes), notes)
        numbers = x.loop_metrics(x.load())
        self.assertEqual((numbers['first_proposal']['worked'], numbers['first_proposal']['of'], numbers['loop']['open']), (1, 3, 1))
        self.assertIn('No loop is open', say(x.cmd_next))
        # Several loops may be open: an agent with builders is on more than one bottleneck. An order names its loop, a
        # micro-benchmark and a run go to the loop that holds their design, and a loop that no longer binds can be left.
        c = self.add('a kernel change', 'kernel')
        say(x.cmd_loop, text='cache thrash at the next load step', source='M4', signal=None)
        opened = say(x.cmd_loop, text='the decode step waits on one kernel', source='M4', signal=None)
        self.assertIn('L4 opened', opened)
        self.assertIn('Open beside it: L3', opened)
        self.assertEqual([l['id'] for l in x.open_loops(x.load())], ['L3', 'L4'])
        with self.assertRaises(SystemExit) as refused:
            x.cmd_rank(argparse.Namespace(designs=[b], why='w'))
        self.assertIn('--loop L3', str(refused.exception))
        say(x.cmd_rank, designs=[b], why='the cache design for the thrash', loop='L3')
        say(x.cmd_rank, designs=[c], why='the kernel for the decode step', loop='L4')
        self.assertIn("No other candidate is in L4's order", say(x.cmd_bench, point=c, says='no-go', number='kernel 9 -> 9 ms', source='M4'))
        self.assertEqual(x.load()['loops'][3]['bench'][c]['says'], 'no-go')
        self.assertIn('what binds: cache thrash', say(x.cmd_get, id='L3', json=False).replace('bottleneck: ', 'what binds: '))
        _, _, notes = run(b, 18, 'the cache change again', engine='e4')
        self.assertTrue(any(n.startswith('L3 is closed by') for n in notes), notes)
        self.assertEqual([l['id'] for l in x.open_loops(x.load())], ['L4'])
        self.assertIn('L4 is left', say(x.cmd_loop, text='the step no longer waits on it', source=None, signal=None, close='L4'))
        self.assertEqual(x.open_loops(x.load()), [])
        self.assertNotIn('No other candidate', say(x.cmd_bench, point=c, says='no-go', number='kernel 9 -> 9 ms again', source='M4'))
        # No "planned outside any loop" nag: the harness opens and ranks its loops itself.
        say(x.cmd_loop, text='the kernel again', source='M4', signal=None)
        say(x.cmd_rank, designs=[a], why='w')
        say(x.cmd_loop, text='done with it', source=None, signal=None, close='L5')
        # The agent's own benchmark windows may not keep traffic off the GPU unnoticed: a note, once, when no run has been
        # in flight for a quarter of an hour and most of that was its own windows.
        with x.memory() as mem:
            last = max(float(m.get('t_end') or m['t']) for m in mem['measurements'])
            mem['main_windows'] = [[last + 60, last + 600], [last + 660, last + 1200]]
        with patch.object(x.time, 'time', return_value=last + 1300), x.memory() as mem:
            note = x.traffic_gap_note(mem)
            self.assertIn('no traffic run has been in flight for 22 min, 18 of them in your own benchmark windows', note)
            self.assertEqual(x.traffic_gap_note(mem), '')
        with patch.object(x.time, 'time', return_value=last + 5000), x.memory() as mem:
            mem['main_windows'] = []
            self.assertEqual(x.traffic_gap_note(mem), '')

    def test_designs_from_earlier_engagements_are_a_catalog_until_taken_up(self):
        """Designs earlier engagements left open are not put into the plan at the start (put there, 10 of 119 ever
        ran). They are candidates: listed by `explore catalog`, named by a loop on the loss they attack, and designs
        once taken up."""
        x = self.x
        brief = self.root / 'brief.md'
        brief.write_text('# Engagement brief: serve Qwen3.8-27B-FP8 on 1 GPU\n')
        (x.STORE / 'memory.json').unlink()
        with patch.dict(os.environ, {'TASK_INSTRUCTION': str(brief)}), contextlib.redirect_stdout(io.StringIO()) as out:
            x.cmd_init(argparse.Namespace())
        mem = x.load()
        self.assertEqual([p['layer'] for p in mem['points'].values()], ['config', 'config'])
        self.assertTrue(len(mem['catalog']) >= 6 and all(c['layer'] != 'config' for c in mem['catalog']))
        self.assertIn('in the catalog', out.getvalue())
        self.assertEqual(x.untested(mem), [])
        def say(fn, **kw):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                fn(argparse.Namespace(**kw))
            return buf.getvalue()
        listing = say(x.cmd_catalog, words=[], json=False)
        entry = next(c for c in mem['catalog'] if c.get('gap') == 'decode')
        self.assertIn(entry['id'], listing)
        self.assertIn('stopped before', say(x.cmd_catalog, words=[entry['id']], json=False))
        self.result(next(iter(mem['points'])))
        opened = say(x.cmd_loop, text='decode is 70% of request time', source='M1', signal=None)
        self.assertIn(f"{entry['id']} [", opened)
        added = say(x.cmd_add, title=None, layer=None, gain=None, basis=None, next=None, mechanism=None, gap=None, idea=None, exploits=None,
                    beats=None, unlocks=None, signal=None, signal_from=None, catalog=entry['id'])
        pid = added.split()[0]
        mem = x.load()
        self.assertEqual((mem['points'][pid]['title'], mem['points'][pid]['source'], mem['points'][pid]['catalog']),
                         (entry['title'], 'an earlier engagement', entry['id']))
        self.assertEqual(next(c for c in mem['catalog'] if c['id'] == entry['id'])['taken'], pid)
        self.assertNotIn(entry['id'] + ' [', say(x.cmd_loop, text='decode is 70% of request time', source='M1', signal=None))
        with self.assertRaises(SystemExit):
            x.cmd_add(argparse.Namespace(title=None, layer=None, gain=None, basis=None, next=None, mechanism=None, gap=None, idea=None, exploits=None,
                                         beats=None, unlocks=None, signal=None, signal_from=None, catalog=entry['id']))

    def test_a_stream_that_is_not_kept_alive_is_triggered_and_read_by_its_times(self):
        """The stream starts only when triggered. The design manager runs the command it left, detached and
        at most every 45 s, and reads from its file from when to when it takes a review or a question."""
        x = self.x
        here = self.root / 'skills'
        here.mkdir()
        with patch.object(x, '__file__', str(here / 'explore')):
            self.assertFalse(x.stream_says('review'))
            now = time.time()
            said = {'mode': 'trigger', 'open': True, 'review_from': now - 10, 'ask_from': now + 600, 'until': now + 3600}
            (here / 'stream.json').write_text(json.dumps(said))
            self.assertTrue(x.stream_says('review'))
            self.assertFalse(x.stream_says('ask'))                       # its gap after the last update has not passed
            (here / 'stream.json').write_text(json.dumps({**said, 'ask_from': now - 1, 'until': now - 1}))
            self.assertFalse(x.stream_says('ask'))                       # past its freeze
            (here / 'stream.json').write_text(json.dumps({**said, 'open': False}))
            self.assertFalse(x.stream_says('review'))
            os.utime(here / 'stream.json', (now - 7200, now - 7200))
            (here / 'stream.json').write_text(json.dumps({'review': True, 'ask': True}))
            self.assertTrue(x.stream_says('ask'))                        # a stream that is kept running: fresh, and it says so
            x.stream_trigger()                                           # no trigger beside it: nothing happens
            out = self.root / 'triggered'
            (here / 'stream-trigger.json').write_text(json.dumps({'cmd': ['sh', '-c', f'echo once >> {out}'], 'log': str(self.root / 'trigger.log'), 'gap_s': 45}))
            x.stream_trigger()
            x.stream_trigger()                                           # inside the gap: not started again
            for _ in range(50):
                if out.is_file():
                    break
                time.sleep(0.1)
            time.sleep(0.3)
            self.assertEqual(out.read_text(), 'once\n')

    def test_baseline_completion_and_followup_steps(self):
        p = self.add(first=True)
        with self.x.memory() as mem:
            s = self.x.add_record(mem, 'step', 'run the baseline', p)
            s['on_run'] = True
            follow = self.x.add_record(mem, 'step', 'analyze the baseline', p)['id']
            self.x.activate(mem, p)
            self.x.set_attempt(mem, p, 'baseline', 1)
            mem['now'] = {'text': 'baseline running', 'design': p, 't': 0}
        mid = self.result(p)
        mem = self.x.load()
        self.assertEqual(mem['points'][p]['status'], 'completed')
        self.assertEqual(mem['points'][p]['closure']['measurements'], [mid])
        self.assertIsNone(mem['active'])
        self.assertIsNone(mem['planned'])
        self.assertIsNone(mem['now'])
        self.assertEqual(self.x.find_record(mem, s['id'])['status'], 'done')
        self.assertEqual(self.x.find_record(mem, follow)['status'], 'todo')
        self.assertIsNone(self.x.find_record(mem, follow)['design'])

    def test_failed_baseline_does_not_close(self):
        p = self.add(first=True)
        self.result(p, gate=0)
        self.assertEqual(self.x.load()['points'][p]['status'], 'open')

    def test_closed_plan_requires_explicit_reopen(self):
        p = self.add()
        self.close(p)
        with self.assertRaises(SystemExit), self.x.memory() as mem:
            self.x.activate(mem, p)
        self.x.cmd_reopen(argparse.Namespace(point=p, why='new evidence'))
        with self.x.memory() as mem:
            self.x.activate(mem, p)
        self.assertEqual(self.x.load()['points'][p]['closures'][0]['evidence'], 'measured')

    def test_archive_roundtrip_and_stable_ids(self):
        p = self.add('old plan')
        with self.x.memory() as mem:
            rid = self.x.add_record(mem, 'fact', 'the old finding', p)['id']
        self.close(p)
        with self.x.memory() as mem:
            self.x.archive_point(mem, p)
        mem = self.x.load()
        self.assertNotIn(p, mem['points'])
        self.assertNotIn(rid, [r['id'] for r in mem['records']])
        self.assertIn(rid, [r['id'] for r in self.x.documents(mem, include_archived=True)])
        self.assertNotIn('old finding', self.x.brief(mem))
        self.assertEqual(self.add('new plan'), 'P2')
        with self.x.memory() as mem:
            self.assertEqual(self.x.add_record(mem, 'fact', 'new finding')['id'], 'F2')
            self.x.restore_point(mem, p)
        mem = self.x.load()
        self.assertEqual(mem['points'][p]['status'], 'completed')
        self.assertEqual(self.x.find_record(mem, rid)['text'], 'the old finding')
        self.assertFalse((self.x.ARCHIVE / f'{p}.json').exists())
        events = [json.loads(l)['event'] for l in self.x.JOURNAL.read_text().splitlines()]
        self.assertIn('archive', events)
        self.assertIn('restore', events)

    def test_cap_archives_closed_but_never_discards_open(self):
        for i in range(25):
            self.add(str(i))
        before = self.x.MEMORY.read_bytes()
        with self.assertRaises(SystemExit):
            self.add('overflow')
        self.assertEqual(self.x.MEMORY.read_bytes(), before)
        self.close('P1')
        self.assertEqual(self.add('room after closure'), 'P26')
        self.assertEqual(len(self.x.load()['points']), 25)
        self.assertIn('P1', self.x.archived(self.x.load()))

    def test_open_plan_cannot_be_archived(self):
        p = self.add()
        with self.assertRaises(SystemExit), self.x.memory() as mem:
            self.x.archive_point(mem, p)
        self.assertIn(p, self.x.load()['points'])

    def test_interrupted_archive_keeps_original_until_memory_commit(self):
        p = self.add('retain this evidence')
        self.close(p)
        original = self.x.atomic_json
        def fail_memory(path, value):
            if path == self.x.MEMORY:
                raise OSError('simulated interrupted memory write')
            original(path, value)
        with patch.object(self.x, 'atomic_json', side_effect=fail_memory):
            with self.assertRaises(OSError), self.x.memory() as mem:
                self.x.archive_point(mem, p)
        self.assertIn(p, self.x.load()['points'])
        self.assertEqual(json.loads((self.x.ARCHIVE/f'{p}.json').read_text())['design']['title'], 'retain this evidence')
        self.assertNotIn(p, self.x.archived(self.x.load()))

    def test_archived_prototype_does_not_evade_finish_gate(self):
        p = self.add(layer='kernel')
        with self.x.memory() as mem:
            self.x.finish_point(mem, p, 'shipped', 'prototype', 'source only')
            self.x.archive_point(mem, p)
        self.assertIn(p, [pid for pid, _ in self.x.untested(self.x.load())])

    def test_infeasible_closes_only_on_a_recorded_failure_with_evidence(self):
        p = self.add(layer='engine')
        log = self.root / 'server.log'
        log.write_text('ValueError: two batch overlap requires attention DP\n')
        close = lambda **kw: self.x.cmd_close(argparse.Namespace(**{
            'point': p, 'verdict': 'infeasible', 'scope': 'one GPU, this build', 'evidence': 'the server refuses the flag',
            'measurement': None, 'prototype': None, 'done': None, 'reason': None, 'failure': None, **kw}))
        with self.assertRaises(SystemExit):
            close()                                              # no failure named
        with self.x.memory() as mem:
            bare = self.x.add_record(mem, 'fail', 'it would not start', design=p)['id']
            excuse = self.x.add_record(mem, 'fail', 'not enough time to build it', design=p, refs=str(log))['id']
            shown = self.x.add_record(mem, 'fail', 'the server refuses to start with the flag', design=p, refs=str(log))['id']
        for rid in (bare, excuse):
            with self.assertRaises(SystemExit):
                close(failure=rid)
        self.assertIn(p, [pid for pid, _ in self.x.untested(self.x.load())])
        close(failure=shown)
        mem = self.x.load()
        self.assertEqual(mem['points'][p]['status'], 'infeasible')
        self.assertNotIn(p, [pid for pid, _ in self.x.untested(mem)])

    def test_a_prototype_may_be_the_directory_of_what_was_built_and_a_refusal_says_why(self):
        p = self.add(layer='kernel')
        with self.x.memory() as mem:
            mem['began'] = time.time() - 600
        close = lambda **kw: self.x.cmd_close(argparse.Namespace(**{
            'point': p, 'verdict': 'parked', 'scope': 'step-0 microbenchmark', 'evidence': 'below its kill line',
            'measurement': None, 'prototype': None, 'done': None, 'reason': None, 'failure': None, **kw}))
        harness = self.root / 'profile' / 'p16' / 'harness'
        (harness / '__pycache__').mkdir(parents=True)
        (harness / '__pycache__' / 'driver.cpython-312.pyc').write_bytes(b'x')
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(SystemExit):
            close(prototype=str(harness))                       # only bytecode: nothing written counts
        self.assertIn('holds no file written since the engagement began', out.getvalue())
        old = harness / 'old.py'
        old.write_text('print(1)\n')
        os.utime(old, (1, 1))
        for path, why in ((self.root / 'nope', 'does not exist'), (Path('/etc'), 'not under the workspace'), (old, 'not written since')):
            out = io.StringIO()
            with redirect_stdout(out), self.assertRaises(SystemExit):
                close(prototype=str(path))
            self.assertIn(why, out.getvalue())
        (harness / 'driver.py').write_text('run the verify graph beside a capped prefill\n')
        self.assertTrue(self.x.built_here(self.x.load(), str(harness)))
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(SystemExit):
            close(prototype=str(harness))                       # past the prototype, to parking's own holds
        self.assertNotIn('closes on a measurement', out.getvalue())
        self.assertIn('attempt on a changed engine', out.getvalue())

    def test_existing_record_can_resolve_old_idea(self):
        with self.x.memory() as mem:
            old = self.x.add_record(mem, 'idea', 'draft KV might be stale')['id']
            new = self.x.add_record(mem, 'fact', 'draft KV is mirrored')['id']
        self.x.cmd_resolve(argparse.Namespace(record=old, replacement=new, reason='source confirms mirror'))
        mem = self.x.load()
        self.assertEqual(self.x.find_record(mem, old)['replaced_by'], new)
        self.assertNotIn(old, [r['id'] for r in self.x.live(mem)])
        self.assertEqual(self.x.find_record(mem, new)['was'][0]['text'], 'draft KV might be stale')

    def test_topic_updates_supersede_only_same_design(self):
        p, q = self.add(), self.add()
        def record(design, text):
            self.x.cmd_record(argparse.Namespace(cmd='fact', text=text, design=design, by='main', refs='none',
                                                topic='kv-pool', replaces=None))
        record(p, 'pool is 346k')
        record(q, 'other pool is 1M')
        record(p, 'pool is 1.65M')
        mem = self.x.load()
        self.assertEqual([r['id'] for r in self.x.live(mem, 'fact')], ['F2', 'F3'])

    def test_gpu_reservation_prevents_contaminated_traffic(self):
        p = self.add()
        with self.x.memory() as mem:
            self.x.activate(mem, p)
            self.x.set_attempt(mem, p, 'measure', 1)
            mem['gpu_lease'] = {'purpose': 'benchmark', 'by': 'kda', 'pid': os.getpid(),
                                'generation': self.x.process_generation(os.getpid())}
        with self.assertRaises(SystemExit) as error:
            self.x.cmd_gate(argparse.Namespace())
        self.assertEqual(error.exception.code, 3)
        self.assertEqual(self.x.load()['planned']['runs'], 1)
        with self.x.memory() as mem:
            mem['gpu_lease']['generation'] = 'old PID generation'
        self.x.cmd_gate(argparse.Namespace())
        self.result(p)
        self.assertIsNone(self.x.load()['gpu_lease'])

    def test_tests_take_the_gpu_and_wait_for_traffic(self):
        with self.x.memory() as mem:
            mem['gpu_lease'] = {'purpose': 'traffic', 'by': 'traffic', 'pid': os.getpid(),
                                'generation': self.x.process_generation(os.getpid())}
        with self.assertRaises(SystemExit) as error:
            self.x.cmd_test_gate(argparse.Namespace())
        self.assertEqual(error.exception.code, 3)
        with self.x.memory() as mem:
            mem['gpu_lease'] = None
        self.x.cmd_test_gate(argparse.Namespace())
        self.assertEqual(self.x.load()['gpu_lease']['purpose'], 'test')

    def test_a_hand_made_worktree_of_the_engine_gets_its_compiled_extensions(self):
        # A worktree made by hand with `git worktree add` lacks the ignored Rust extensions, so a paired check of a kernel
        # built there would silently take another code path. Any explore call installs the engine's hook.
        git = lambda cwd, *a: subprocess.run(['git', '-C', str(cwd), *a], capture_output=True, text=True, check=True)  # noqa: E731
        main, ref = self.root / 'main', self.root / 'ref'
        (main / 'python' / 'pkg').mkdir(parents=True)
        (main / '.gitignore').write_text('*.so\n')
        (main / 'python' / 'pkg' / 'a.py').write_text('x\n')
        git(main.parent, 'init', '-q', str(main))
        git(main, 'add', '-A'); git(main, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', 'init')
        git(main, 'worktree', 'add', '-q', '--detach', str(ref), 'HEAD')          # the engine is a linked worktree, as /ref/sglang is
        (ref / 'python' / 'pkg' / 'ext.cpython-312.so').write_text('bin')
        (ref / 'rust' / 'target' / 'release').mkdir(parents=True)
        (ref / 'rust' / 'target' / 'release' / 'libmacro.so').write_text('build output')
        env = {**os.environ, 'TASK_WORKDIR': str(self.root), 'TASK_ENGINE': str(ref)}
        r = subprocess.run([sys.executable, str(SOURCE), 'find', 'nothing'], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        git(main, 'worktree', 'add', '-q', '--detach', str(self.root / 'hand'), 'HEAD')
        self.assertEqual((self.root / 'hand' / 'python' / 'pkg' / 'ext.cpython-312.so').read_text(), 'bin')
        self.assertFalse((self.root / 'hand' / 'rust' / 'target').exists(), 'a build tree was copied')
        self.assertEqual(git(self.root / 'hand', 'status', '--short').stdout, '', 'the copy shows in git')
        hook = main / '.git' / 'hooks' / 'post-checkout'
        hook.write_text('#!/bin/sh\necho theirs\n')
        subprocess.run([sys.executable, str(SOURCE), 'find', 'nothing'], env=env, capture_output=True, text=True)
        self.assertEqual(hook.read_text(), '#!/bin/sh\necho theirs\n', "someone else's hook was replaced")


    def test_a_batch_one_loss_is_no_verdict_where_the_system_serves_batches(self):
        # a verify kernel can read -11% one request at a time and +20% at c=10 in its full run
        x = module(SOURCE, 'explore_batch_verdict')
        result = {"passed": False, "gain_pct": -11.0, "source": "quick/P10-quick.json", "t": 2.0}
        mem = {"measurements": [{"id": "M9", "load": 10, "income": 80.0, "gate": 1, "slo_met": True, "t": 1.0}],
               "points": {"P10": {"title": "verify kernel", "layer": "kernel", "status": "active",
                                  "verification": {"route": "single", "parent": "M9", "result": result}}}}
        with mock.patch.object(x, "best_run", return_value=mem["measurements"][0]):
            text = x.verification_advice(mem, "P10")
        self.assertIn("no verdict", text)
        self.assertIn("--route load", text)
        self.assertNotIn("take the next ranked design", text)
        with mock.patch.object(x, "best_run", return_value={**mem["measurements"][0], "load": 1}):
            self.assertIn("take the next ranked design", x.verification_advice(mem, "P10"), "at batch 1 the single check decides")

    def test_cli_archive_and_find(self):
        p = self.add('readable closed design')
        self.close(p)
        env = {**os.environ, 'TASK_WORKDIR': str(self.root), 'TASK_ENGINE': str(self.root/'missing-engine')}
        for args in [['archive', p], ['show', p], ['find', 'readable', '--archived', '--json']]:
            result = subprocess.run([sys.executable, str(SOURCE), *args], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(json.loads(result.stdout)[0]['archived'])

    def test_memory_deltas_and_reasons_are_in_both_trajectories(self):
        logs = self.root/'logs'
        env = {**os.environ, 'TASK_WORKDIR': str(self.root), 'TASK_ENGINE': str(self.root/'missing-engine'),
               'AGENT_LOGS': str(logs), 'AGENT_CONFIG': '{"memory_reason_required":true}', 'RUN_ID': 'trace-test'}
        result = subprocess.run([sys.executable, str(SOURCE), 'add', 'larger KV pool', '--layer', 'config', '--gain', '5-10',
                                 '--basis', 'F1 reports cache thrashing.', '--next', 'measure seed 1', '--refs', 'F1'],
                                env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        raw = [json.loads(l) for l in (logs/'transcript.jsonl').read_text().splitlines()]
        parts = [json.loads(l) for p in (logs/'memory-changes').glob('*.jsonl') for l in p.read_text().splitlines()]
        self.assertEqual(raw, parts)
        self.assertEqual(raw[0]['type'], 'memory_change')
        self.assertEqual(raw[0]['run_id'], 'trace-test')
        plan = next(c for c in raw[0]['changes'] if c['collection'] == 'plans')
        self.assertIsNone(plan['before'])
        self.assertEqual(plan['after']['last_change']['reason'], 'F1 reports cache thrashing.')
        self.assertIn('F1', plan['after']['last_change']['evidence_refs'])
        self.assertTrue(all(e['reason'] and e['evidence_refs'] and len(e['reason']) <= 600 for e in raw[0]['events']))
        result = subprocess.run([sys.executable, str(SOURCE), 'work', 'P1', '--try', 'stock /ref/launch.sh',
                                 '--why', 'Reproduce the reference before comparing changes.'],
                                env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        event = json.loads((logs/'transcript.jsonl').read_text().splitlines()[-1])
        self.assertIn('/ref/launch.sh', event['evidence_refs'])
        self.assertIn('P1', event['evidence_refs'])
        self.assertNotIn('hypothesis:not-yet-measured', event['evidence_refs'])

    def test_strict_lifecycle_reason_is_short_and_required(self):
        p = self.add()
        env = {**os.environ, 'TASK_WORKDIR': str(self.root), 'TASK_ENGINE': str(self.root/'missing-engine'),
               'AGENT_CONFIG': '{"memory_reason_required":true}'}
        before = self.x.MEMORY.read_bytes()
        for extra in [[], ['--why', 'too verbose ' * 100]]:
            result = subprocess.run([sys.executable, str(SOURCE), 'work', p, *extra], env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(before, self.x.MEMORY.read_bytes())

    def test_documentation_cost_excludes_mixed_engineering_waits(self):
        trace = module(HERE/'skills/serving-plan/memory_trace.py', 'doc_cost_test')
        tracker = trace.DocumentationTracker(self.root/'logs')
        def assistant(identity, command, t, tokens):
            return {'type':'assistant','timestamp':t,'message':{'id':identity,'usage':{'output_tokens':tokens},
                    'content':[{'type':'tool_use','id':identity,'name':'Bash','input':{'command':command}}]}}
        def done(identity, t):
            return {'type':'user','timestamp':t,'message':{'content':[{'type':'tool_result','tool_use_id':identity,'content':'ok'}]}}
        tracker.observe(assistant('a','explore fact "pool grew" --from M1','2026-11-03T00:00:00Z',20))
        tracker.observe(done('a','2026-11-03T00:00:02Z'))
        tracker.observe(assistant('b','explore now "test"; python3 bench.py','2026-11-03T00:00:03Z',30))
        tracker.observe(done('b','2026-11-03T00:10:03Z'))
        tracker.observe(assistant('a','explore fact "pool grew" --from M1','2026-11-03T00:00:00Z',20))
        self.assertEqual(tracker.data['pure_calls'], 1)
        self.assertEqual(tracker.data['mixed_calls'], 1)
        self.assertEqual(tracker.data['observed_doc_tool_s'], 2)
        self.assertEqual(tracker.data['reported_doc_message_output_tokens'], 20)

    def test_interrupted_benchmark_stops_child_before_releasing_gpu(self):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        marker = self.root/'child.pid'
        env = {**os.environ, 'TASK_WORKDIR': str(self.root), 'TASK_ENGINE': str(self.root/'missing-engine'), 'SE_PORT': str(port)}
        child_code = f"import os,time; from pathlib import Path; Path({str(marker)!r}).write_text(str(os.getpid())); time.sleep(60)"
        proc = subprocess.Popen([sys.executable, str(SOURCE), 'gpu', '--by', 'test', '--', sys.executable, '-c', child_code],
                                env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.time() + 5
            while not marker.exists() and proc.poll() is None and time.time() < deadline:
                time.sleep(0.02)
            self.assertTrue(marker.exists(), 'benchmark child did not start')
            pid = int(marker.read_text())
            proc.terminate()
            self.assertEqual(proc.wait(timeout=10), 143)
            self.assertFalse(Path(f'/proc/{pid}').exists(), 'benchmark child survived its reservation')
            self.assertIsNone(self.x.load()['gpu_lease'])
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if proc.stderr:
                proc.stderr.close()

    def test_patch_is_delivered_when_shown_running(self):
        # A patch delivered without ever starting a server can crash on first use after its builder has ended. A patch is
        # delivered when a proof of it as it is passed, or a counted run ran it.
        x = self.x
        with tempfile.TemporaryDirectory() as d:
            patch_file = Path(d) / 'P7.patch'
            patch_file.write_text('diff a')
            mem = {'points': {'P7': {'layer': 'cache', 'status': 'open', 'title': 'x', 'gain': [1, 2]}}, 'measurements': [],
                   'builders': {'P7': {'status': 'building', 'by': 'sglang-engineer', 'patch': str(patch_file), 't': 1.0}},
                   'records': [], 'stock_engine': 's'}
            with patch.object(x, 'journal'), patch.object(x, 'all_points', return_value=mem['points']):
                b = mem['builders']['P7']
                # No GPU proof is needed to deliver; the patch's first traffic run tests it, and the note says so
                self.assertTrue(x.deliver(mem, 'P7', b))
                self.assertEqual(b['status'], 'delivered')
                self.assertIn('not yet run on the GPU', mem['notices_pending'][-1])
                told = len(mem['notices_pending'])
                x.deliver(mem, 'P7', b)
                self.assertEqual(len(mem['notices_pending']), told)               # said once
                patch_file.write_text('diff b')                                    # a changed patch needs its own proof
                self.assertFalse(x.proven(mem, 'P7')[0])
                patch_file.write_text('diff a')
                # its first run broke the server: the builder goes back, with the run named
                b['delivered'] = 100.0
                mem['measurements'] = [{'id': 'M24', 'point': 'P7', 'engine': 'e', 't': 160.0,
                                        'gate': 0, 'income': 0.0, 'failed': 544, 'completed': 0, 'path': '/w/r.json'}]
                x.sync_builders(mem)
                self.assertEqual(b['status'], 'building')
                self.assertEqual(b['crash']['run'], 'M24')
                self.assertFalse(x.proven(mem, 'P7')[0])
                self.assertIn('M24, the first run of P7', mem['notices_pending'][-1])
                self.assertFalse(x.deliver(mem, 'P7', b))                         # the patch that broke, unchanged: not again
                # a slow patch that failed its SLO is a result, not a crash
                b2 = {'status': 'delivered', 'by': 'k', 'patch': str(patch_file), 't': 1.0, 'delivered': 2.0}
                mem['builders']['P8'] = b2
                mem['points']['P8'] = {'layer': 'kernel', 'status': 'open', 'title': 'y', 'gain': [1, 2]}
                mem['measurements'].append({'id': 'M25', 'point': 'P8', 'engine': 'f', 't': 100.0, 'gate': 0,
                                            'income': 0.0, 'failed': 0, 'completed': 300})
                x.sync_builders(mem)
                self.assertEqual(b2['status'], 'ended')
                self.assertEqual(b2['applied'], 'M25')
                # a counted traffic run of a building builder's design is its proof
                patch_file.write_text('diff c')
                mem['measurements'].append({'id': 'M26', 'point': 'P7', 'engine': 'g', 't': time.time() + 5, 'gate': 1,
                                            'income': 50.0})
                x.sync_builders(mem)
                self.assertEqual(b['status'], 'ended')
                self.assertEqual(b['applied'], 'M26')
                # a crash whose fix already ran and counted, filed in the same scan, sends nobody back
                b3 = {'status': 'ended', 'by': 'k', 'patch': str(patch_file), 't': 1.0, 'delivered': 2.0}
                mem['builders']['P9'] = b3
                mem['points']['P9'] = {'layer': 'kernel', 'status': 'open', 'title': 'z', 'gain': [1, 2]}
                mem['measurements'] += [{'id': 'M27', 'point': 'P9', 'engine': 'h', 't': 300.0, 'gate': 0, 'income': 0.0,
                                         'failed': 500, 'completed': 0},
                                        {'id': 'M28', 'point': 'P9', 'engine': 'i', 't': 400.0, 'gate': 1, 'income': 48.0}]
                x.sync_builders(mem)
                self.assertNotIn('crash', b3)
                self.assertEqual(b3['applied'], 'M27')

    def test_every_gate_refusal_reaches_the_agent(self):
        """A chained script's log is read late: the refusal is also a notice on the next call."""
        x = self.x
        with self.assertRaises(SystemExit):
            x.refuse_run("Refused: this traffic run is not in the plan.")
        self.assertIn('A traffic run was refused', x.load()['notices_pending'][-1])
        told = len(x.load()['notices_pending'])
        with self.assertRaises(SystemExit):
            x.refuse_run("Held: the build lane has 0 of 2 designs in hand.", queued=True)
        self.assertEqual(len(x.load()['notices_pending']), told)                       # already queued once

    def test_gate_refuses_a_run_with_no_server(self):
        x = self.x
        with patch.dict(os.environ, {'EXPLORE_REQUIRE_SERVER': '1'}), patch.object(x, 'server_pid', return_value=None):
            self.assertIn('nothing is listening', x.no_server_text())
        with patch.dict(os.environ, {'EXPLORE_REQUIRE_SERVER': '1'}), patch.object(x, 'server_pid', return_value=42):
            self.assertEqual(x.no_server_text(), '')

    def test_the_finish_phase_is_as_long_as_the_finish_work_measures(self):
        x = self.x
        with x.memory() as mem:
            self.assertEqual(x.finish_window_s(mem), x.FINISH_WINDOW_S)          # nothing measured yet
            mem['measurements'] = [{'id': 'M1', 'window_s': 900, 't_start': 0, 't_end': 1200, 'serve': 'a'},
                                   {'id': 'M2', 'window_s': 900, 't_start': 1500, 't_end': 2700, 'serve': 'b'}]
            x.full_window = lambda mem: 900
            # Two full-window runs with their restarts (an engagement of eight hours or more), the tests, the slack, a margin.
            want = x.tunable('finish_slack') * (x.tunable('finish_runs_long') * (1200 + 300) + x.TESTS_S) + 60 * x.tunable('finish_margin_min')
            self.assertAlmostEqual(x.finish_window_s(mem), want)
            mem['tests_s'] = 700                                                   # the tests as timed in this engagement
            self.assertAlmostEqual(x.finish_window_s(mem), want - x.tunable('finish_slack') * (x.TESTS_S - 700))
            mem['began'], mem['deadline'] = 1000.0, 1000.0 + 2 * 3600            # a two-hour engagement: one run
            self.assertAlmostEqual(x.finish_window_s(mem), want - x.tunable('finish_slack') * ((x.TESTS_S - 700) + (x.tunable('finish_runs_long') - 1) * 1500))
            # The finish phase is kept short: one run by default, about half an hour here, and never more than an hour
            # whatever the runs took.
            self.assertEqual(x.tunable('finish_runs_long'), 1)
            self.assertLessEqual(x.finish_window_s(mem), 3600)
            mem['measurements'] = [{'id': f'M{i}', 'window_s': 900, 't_start': 5000.0 * i, 't_end': 5000.0 * i + 4000, 'serve': str(i)} for i in range(1, 4)]
            self.assertEqual(x.finish_window_s(mem), 60 * x.tunable('finish_max_min'))
            # the tests are not in it when every test ran has passed on the configuration measured last
            mem['measurements'] = [{'id': 'M1', 'window_s': 900, 't_start': 0, 't_end': 1200, 'serve': 'a'},
                                   {'id': 'M2', 'window_s': 900, 't_start': 1500, 't_end': 2700, 'serve': 'b'}]
            mem['snapshots'] = [{'serve': 'sv', 'engine': 'en', 't': 1.0}]
            mem['tests'] = [{'test': 'math500', 'serve': 'sv', 'engine': 'en', 'gate': 1}, {'test': 'longctx', 'serve': 'old', 'engine': 'en', 'gate': 1}]
            with_tests = x.finish_window_s(mem)
            mem['tests'].append({'test': 'longctx', 'serve': 'sv', 'engine': 'en', 'gate': 1})
            self.assertAlmostEqual(with_tests - x.finish_window_s(mem), x.tunable('finish_slack') * 700)

    def test_a_run_is_the_design_whose_code_its_engine_carries(self):
        """A run is filed under the design whose code its engine carries; filed under an earlier design, a later design's
        gain is credited to the wrong design and the design being shipped reads "delivered, not yet run"."""
        x = self.x
        x.PATCHES = x.STORE / 'patches'
        x.PATCHES.mkdir(parents=True)
        code = lambda tag, n: ''.join(f'+    value_{tag}_{i} = compute_{tag}(state, {i})\n' for i in range(n))  # noqa: E731
        p12, p13, own = code('pool', 40), code('donate', 30), code('kernel', 25)
        (self.root / 'P12.patch').write_text('diff --git a/x b/x\n' + p12)
        (self.root / 'P13.patch').write_text('diff --git a/y b/y\n' + p13)
        for digest, text in (('e12', p12), ('e1213', p12 + p13), ('e12k', p12 + own)):
            (x.PATCHES / f'{digest}.diff').write_text('diff --git a/x b/x\n' + text)
        kernel, flags = self.add('Prefill kernel', 'kernel'), self.add('Load ladder', 'config')
        pool, donate = self.add('Size the draft pool', 'cache'), self.add('Donate the state', 'cache')
        run = lambda i, engine, point: {'id': f'M{i}', 't': 100.0 + i, 'engine': engine, 'point': point, 'seed': 7,  # noqa: E731
                                        'window_s': 900, 'income': 10.0 + i, 'gate': 1, 'serve': 's', 'load': 4, 'kind': 'engine'}
        with x.memory() as mem:
            mem['builders'] = {pool: {'status': 'delivered', 'by': 'sglang-engineer', 'patch': str(self.root / 'P12.patch'),
                                      't': 1.0, 'delivered': 50.0},
                               donate: {'status': 'delivered', 'by': 'sglang-engineer', 'patch': str(self.root / 'P13.patch'),
                                        't': 1.0, 'delivered': 60.0}}
            mem['measurements'] = [run(1, 'stock', kernel), run(2, 'e12', kernel), run(3, 'e1213', kernel),
                                   run(4, 'e12', kernel), run(5, 'e12', flags), run(6, 'e12k', kernel)]
            moved = x.attribute_runs(mem)
            points = [m['point'] for m in mem['measurements']]
            self.assertEqual(points, [kernel, pool, donate, pool, flags, kernel])   # stock flags, P12, P13 added, P12 alone,
            self.assertEqual(moved, {pool: ['M2', 'M4'], donate: ['M3']})          # a flags design stays, own code stays
            self.assertIn(f"not {kernel}: its engine carries {pool}'s code (100% of sglang-engineer's patch)",
                          mem['measurements'][1]['refiled'])
            self.assertEqual(mem['measurements'][5]['own_code'], 25)
            self.assertEqual({k: (b['status'], b.get('applied')) for k, b in mem['builders'].items()},
                             {pool: ('ended', 'M2'), donate: ('ended', 'M3')})
            self.assertEqual(x.building_now(mem), set())
            self.assertEqual(x.attribute_runs(mem), {})                            # once each
            mem['measurements'][1]['filed'] = 'hand'                              # `explore file` stands
            mem['measurements'][1]['point'] = kernel
            mem['builders']['P99'] = {'status': 'delivered', 'by': 'b', 'patch': str(self.root / 'P13.patch'), 't': 1.0}
            x.attribute_runs(mem)                                                  # a new patch: the others re-checked
            self.assertEqual(mem['measurements'][1]['point'], kernel)
            self.assertIn(f'M2, M4 to {pool}; M3 to {donate}', mem['notices_pending'][0])



    def test_a_builder_that_did_not_survive_a_restart_leaves_the_lane(self):
        """Dead builders left over from a rebuild must not keep holding the lane (e.g. "3 of 2 in hand") and block new
        ones."""
        x = self.x
        pidfile = self.root / 'harness.pid'
        pidfile.write_text('42')
        x.HARNESS_PIDFILE = pidfile
        started = pidfile.stat().st_mtime
        (self.root / 'P12.patch').write_text('diff')
        with x.memory() as mem:
            mem['builders'] = {
                'P12': {'status': 'building', 'by': 'sglang-engineer', 't': started - 3600, 'patch': str(self.root / 'P12.patch'),
                        'worktree': str(self.root / 'wt' / 'P12')},
                'P14': {'status': 'building', 'by': 'kda', 't': started + 1, 'patch': str(self.root / 'P14.patch'),
                        'worktree': str(self.root / 'wt' / 'P14')}}
        with x.memory() as mem:
            b, alive = mem['builders']['P12'], mem['builders']['P14']
            self.assertEqual(b['status'], 'ended')
            self.assertIn('before the harness last started', b['lost'])
            self.assertEqual(alive['status'], 'building')                  # briefed under this harness: still working
            said = next(n for n in mem['notices_pending'] if n.startswith('P12'))
            self.assertIn('kept at', said)
            self.assertIn('explore build P12 --by sglang-engineer', said)
        with x.memory() as mem:                                             # told once
            self.assertEqual(sum(n.startswith('P12') for n in mem['notices_pending']), 1)

    def test_a_registered_builder_fills_the_lane_only_once_started(self):
        """A builder registered but never started must not fill the lane: past its grace it ends, and starting one is
        asked for."""
        x = self.x
        x.HARNESS_PIDFILE = self.root / 'no-harness.pid'
        now = time.time()
        with x.memory() as mem:
            mem['builders'] = {
                'P7': {'status': 'building', 'by': 'sglang-engineer', 't': now - 11 * 60, 'patch': str(self.root / 'P7.patch')},
                'P11': {'status': 'building', 'by': 'kda', 't': now - 11 * 60, 'patch': str(self.root / 'P11.patch')},
                'P12': {'status': 'building', 'by': 'sglang-engineer', 't': now - 11 * 60, 'patch': str(self.root / 'P12.patch'),
                        'started': now - 10 * 60},
                'P14': {'status': 'building', 'by': 'kda', 't': now - 4 * 60, 'patch': str(self.root / 'P14.patch')}}
            mem['records'].append({'id': 'R1', 'kind': 'code', 'by': 'kda', 'design': 'P11', 't': now - 5 * 60, 'status': 'open'})
        with x.memory() as mem:
            b = mem['builders']
            self.assertEqual(b['P7']['status'], 'ended')                      # registered, never started
            self.assertIn('never started', b['P7']['lost'])
            self.assertEqual(b['P11']['status'], 'building')                  # its own record shows it started
            self.assertAlmostEqual(b['P11']['started'], now - 5 * 60, delta=1)
            self.assertEqual(b['P12']['status'], 'building')                  # the hook saw its subagent call
            self.assertEqual(b['P14']['status'], 'building')                  # registered 4 min ago: still in its grace
            said = next(n for n in mem['notices_pending'] if n.startswith('P7'))
            self.assertIn('starting one does', said)
            self.assertIn('explore build P7 --by sglang-engineer', said)
        x.cmd_build(argparse.Namespace(point='P14', started=True, by=None, done=False))
        with x.memory() as mem:
            self.assertTrue(mem['builders']['P14'].get('started'))
        hook = module(HERE/'hooks.py', 'hook_started')
        self.assertEqual(hook.builder_started_by('subagent', {'name': 'kda', 'prompt': 'Then read /workspace/explore/briefs/P14.md '
                                                              'and do what it says'}), 'P14')
        self.assertIsNone(hook.builder_started_by('bash', {'command': 'cat /workspace/explore/briefs/P14.md'}))

    def test_a_crash_on_a_designs_code_is_followed_up_not_dropped(self):
        """A crash on a design's code is followed up even when its builder is gone and the main agent applied the patch
        itself."""
        x = self.x
        x.HARNESS_PIDFILE = self.root / 'no-harness.pid'
        pid = self.add('Size the draft KV pool', 'cache')
        now = time.time()
        with x.memory() as mem:
            mem['builders'] = {pid: {'status': 'ended', 'by': 'sglang-engineer', 't': now - 7200, 'lost': 'gone',
                                     'patch': str(self.root / f'{pid}.patch')}}
            mem['measurements'].append({'id': 'M6', 't': now - 600, 'point': pid, 'engine': 'patched', 'gate': 0,
                                        'income': 0.0, 'failed': 543, 'completed': 0, 'path': '/w/runs/p13/result.json'})
        with x.memory() as mem:
            f = mem['crash_follow_ups'][pid]
            self.assertEqual((f['run'], f['status']), ('M6', 'open'))
            said = next(n for n in mem['notices_pending'] if n.startswith('M6'))
            self.assertIn('its builder is gone', said)
            self.assertIn('nobody is debugging it', said)
            self.assertTrue(any('Crash to follow up: M6' in line for line in x.builder_lines(mem)))
        with x.memory() as mem:                                             # told once
            self.assertEqual(sum(n.startswith('M6') for n in mem['notices_pending']), 1)
        with self.assertRaises(SystemExit):                                 # no evidence, no setting aside
            x.cmd_crash(argparse.Namespace(point=pid, why='not worth it'))
        x.cmd_crash(argparse.Namespace(point=pid, why='F63: at c=4 the KV pool is 25% used, capacity loss 0.0%'))
        with x.memory() as mem:
            f = mem['crash_follow_ups'][pid]
            self.assertEqual(f['status'], 'resolved')
            self.assertTrue(f['how'].startswith('set aside: F63'))
            self.assertTrue(any(r['id'] == f['record'] and r['design'] == pid for r in mem['records']))
            self.assertFalse(any('Crash to follow up' in line for line in x.builder_lines(mem)))

    def test_a_crash_is_followed_up_by_a_builder_briefed_after_it(self):
        x = self.x
        x.HARNESS_PIDFILE = self.root / 'no-harness.pid'
        pid = self.add('Fold eager ops', 'engine')
        now = time.time()
        with x.memory() as mem:
            mem['measurements'].append({'id': 'M9', 't': now - 900, 'point': pid, 'engine': 'patched', 'gate': 0,
                                        'income': 0.0, 'failed': 300, 'completed': 12})
        with x.memory() as mem:
            self.assertEqual(mem['crash_follow_ups'][pid]['status'], 'open')
            mem['builders'] = {pid: {'status': 'building', 'by': 'kda', 't': now - 60, 'started': now - 50,
                                     'patch': str(self.root / f'{pid}.patch')}}
        with x.memory() as mem:
            f = mem['crash_follow_ups'][pid]
            self.assertEqual(f['status'], 'resolved')
            self.assertIn('debugging: kda', f['how'])

    def test_a_crashed_servers_log_is_kept_and_the_crash_is_debugged_from_it(self):
        """A crash is read before it is set aside: a restart rewrites the server log a minute later, so otherwise a design
        could be set aside as "also crashed ... two crashes out of four attempts" with the error unread."""
        x = self.x
        x.HARNESS_PIDFILE = self.root / 'no-harness.pid'
        x.SERVER_LOGS = x.STORE / 'servers'
        pid = self.add('Publish the finished state', 'cache')
        now = time.time()
        log = self.root / 'server.log'
        log.write_text("[2026-11-10 04:50:01] Warning: something\n[2026-11-10 04:50:03] Scheduler hit an exception: "
                       "Traceback (most recent call last):\n"
                       '  File "/ref/sglang/python/sglang/srt/managers/scheduler.py", line 900, in event_loop\n'
                       "    self.process_batch_result(batch, result)\n"
                       '  File "/ref/sglang/python/sglang/srt/mem_cache/unified_cache/components/mamba.py", line 412, in _select_finished_checkpoint\n'
                       "    slot = track[last]\n"
                       "IndexError: list index out of range\n"
                       "[2026-11-10 04:50:04] Received sigquit from a child process. It usually means the child failed.\n")
        x.server_pid = lambda: None
        up = x.watch_server({'pid': 99999999, 'log': str(log), 'started': now - 100, 'size': 10})
        self.assertIsNone(up)                                               # gone, and its process has exited
        log.write_text('a new server rewrote it\n')                        # the restart overwrites the original
        with x.memory() as mem:
            kept = mem['server_logs'][-1]
            self.assertIn('IndexError: list index out of range', kept['error'])
            self.assertIn('_select_finished_checkpoint', kept['error'])
            self.assertIn('IndexError', Path(kept['copy']).read_text())
            mem['measurements'].append({'id': 'M16', 't': now, 't_start': now - 90, 'point': pid, 'engine': 'patched',
                                        'gate': 0, 'income': 0.0, 'failed': 957, 'completed': 0})
        with x.memory() as mem:
            f = mem['crash_follow_ups'][pid]
            self.assertIn('IndexError', f['error'])
            self.assertEqual(f['server_log'], kept['copy'])
            said = next(n for n in mem['notices_pending'] if n.startswith('M16'))
            self.assertIn("The server's error", said)
            self.assertIn('IndexError', x.brief_text(mem, pid, 'sglang-engineer', self.root / 'wt', 'debug M16'))
        for why in ('M16: P16c also crashed the server; with M17 that is two crashes out of four attempts, F103',
                    'M16 shows 957 of 957 requests failed',
                    'F103: the target is 0.3% of the window'):              # the error unread
            with self.assertRaises(SystemExit):
                x.cmd_crash(argparse.Namespace(point=pid, why=why))
        x.cmd_crash(argparse.Namespace(point=pid, why='the IndexError in _select_finished_checkpoint is the stock '
                                                      'tracker; F103 puts the whole target at 0.3% of the window'))
        with x.memory() as mem:
            self.assertEqual(mem['crash_follow_ups'][pid]['status'], 'resolved')

    def test_a_crash_set_aside_on_the_crash_itself_is_reopened(self):
        x = self.x
        x.HARNESS_PIDFILE = self.root / 'no-harness.pid'
        pid = self.add('Publish the finished state', 'cache')
        now = time.time()
        with x.memory() as mem:
            mem['measurements'].append({'id': 'M17', 't': now - 60, 'point': pid, 'engine': 'patched', 'gate': 0,
                                        'income': 0.0, 'failed': 181, 'completed': 0})
            mem['crash_follow_ups'] = {pid: {
                'run': 'M17', 't': now - 60, 'status': 'resolved', 'failed': 181,
                'how': 'set aside: M17: the logging-only patch also crashed the server (181/181 requests failed); with '
                       'M16 that is two crashes out of four attempts, so the line is set aside rather than debugged. '
                       'F103/F104 remain the record.'}}
        with x.memory() as mem:
            f = mem['crash_follow_ups'][pid]
            self.assertEqual(f['status'], 'open')
            self.assertNotIn('how', f)
            self.assertTrue(any(n.startswith(f'{pid}: the crash in M17 was set aside') for n in mem['notices_pending']))
            self.assertIn(pid, [p for p, _, _ in x.revisit(mem)])
        with x.memory() as mem:                                             # checked once
            self.assertEqual(sum('was set aside' in n for n in mem['notices_pending']), 1)

    def test_a_builder_whose_session_ended_leaves_the_lane(self):
        """A builder that stops without a report is noticed; otherwise the lane shows it building for hours, the ranking
        skips its design, and a crash follow-up names a builder that is gone."""
        import fcntl
        x = self.x
        x.HARNESS_PIDFILE = self.root / 'no-harness.pid'
        x.AGENT_LOGS = logs = self.root / 'logs'
        now = time.time()
        agent = 'cae317cf-330d-417b-aa49-19aff9c4505d'
        brief = str(self.root / 'briefs' / 'P16.md')
        session = logs / 'dsh' / 'sessions' / '--workspace--' / agent
        session.mkdir(parents=True)
        (session / 'session.v4.jsonl.zstd').write_bytes(b'x')
        os.utime(session / 'session.v4.jsonl.zstd', (now - 2000, now - 2000))
        lock = session / 'session.lock'
        lock.write_bytes(b'')
        stamp = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(now - 3000))
        (logs / 'transcript.jsonl').write_text('\n'.join(json.dumps(e) for e in [
            {'type': 'tool_call', 'callId': 'old', 'tool': 'subagent', 'input': {'prompt': f'read {brief}'}},
            {'type': 'tool_result', 'callId': 'old', 'result': 'started subagent 00000000-0000-0000-0000-000000000000'},
            {'type': 'memory_change', 'timestamp': stamp},
            {'type': 'tool_call', 'callId': 'c0', 'tool': 'subagent', 'input': {'prompt': f'Then read {brief}, no GPU'}},
            {'type': 'tool_result', 'callId': 'c0', 'status': 'error', 'result': 'Error: Refused: this keeps a builder off'},
            {'type': 'tool_call', 'callId': 'c1', 'tool': 'subagent', 'input': {'prompt': f'Then read {brief} and do it'}},
            {'type': 'tool_result', 'callId': 'c1', 'status': 'completed', 'result': f'started subagent {agent}'}]) + '\n')
        with x.memory() as mem:
            mem['builders'] = {'P16': {'status': 'building', 'by': 'sglang-engineer', 't': now - 3001, 'started': now - 2990,
                                       'brief': brief, 'patch': str(self.root / 'P16.patch')}}
        held = open(lock, 'rb')
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)                    # dsh holds it while the session runs
        with x.memory() as mem:
            b = mem['builders']['P16']
            self.assertEqual((b['status'], b['agent']), ('building', agent))  # the call after its registration
        fcntl.flock(held, fcntl.LOCK_UN)
        held.close()
        with x.memory() as mem:
            b = mem['builders']['P16']
            self.assertEqual(b['status'], 'ended')
            self.assertIn('subagent session ended', b['lost'])
            self.assertTrue(any(n.startswith("P16's builder (sglang-engineer) is gone") for n in mem['notices_pending']))
        os.utime(session / 'session.v4.jsonl.zstd', (now, now))             # written just now: not judged yet
        self.assertIsNone(x.session_ended(agent))

    def test_revisit_lists_designs_whose_failures_do_not_refute_them(self):
        x = self.x
        x.HARNESS_PIDFILE = self.root / 'no-harness.pid'
        silent, shipped, broke = self.add('Fold eager ops', 'engine'), self.add('Remove host stalls', 'engine'), \
            self.add('Draft pool', 'cache')
        now = time.time()
        with x.memory() as mem:
            mem['measurements'] += [
                {'id': 'M13', 't': now - 900, 'point': silent, 'engine': 'e1', 'gate': 1, 'income': 9.0, 'armed': False},
                {'id': 'M14', 't': now - 800, 'point': shipped, 'engine': 'e2', 'gate': 1, 'income': 11.0},
                {'id': 'M15', 't': now - 700, 'point': broke, 'engine': 'e3', 'gate': 0, 'income': 0.0, 'failed': 50,
                 'completed': 0}]
        with x.memory() as mem:
            listed = {p: why for p, _, why in x.revisit(mem)}
        self.assertIn('never ran on traffic in M13', listed[silent])
        self.assertIn('M15 broke the server', listed[broke])
        self.assertNotIn(shipped, listed)

    def test_a_test_that_passed_on_this_exact_server_is_not_run_again(self):
        """The test suite does not rerun on a server it already ran on; repeats on one configuration cost hours."""
        x = self.x
        x.HARNESS_PIDFILE = self.root / 'no-harness.pid'
        config = ['launch1', 'engine1']
        x.test_config = lambda mem: tuple(config)
        x.test_name = lambda: 'math500'
        out = self.root / 'tests' / 'math500'
        out.mkdir(parents=True)
        os.environ['RESULT_DIR'] = str(out)
        self.addCleanup(os.environ.pop, 'RESULT_DIR', None)
        x.cmd_test_gate(argparse.Namespace())                               # the first run goes through
        with x.memory() as mem:
            self.assertEqual(mem['tests'][-1]['test'], 'math500')
            mem['gpu_lease'] = None                                         # it ended
        (out / 'result.json').write_text(json.dumps({'gate': 1}))
        with self.assertRaises(SystemExit) as refused:                      # the same server: refused
            x.cmd_test_gate(argparse.Namespace())
        self.assertEqual(refused.exception.code, 3)
        config[1] = 'engine2'                                               # a new engine: it runs again
        x.cmd_test_gate(argparse.Namespace())
        with x.memory() as mem:
            mem['gpu_lease'] = None
        (out / 'result.json').write_text(json.dumps({'gate': 0}))           # failed: a rerun is allowed
        x.cmd_test_gate(argparse.Namespace())

    def test_a_window_does_not_take_a_server_restarts_gap(self):
        """A queued window does not take the GPU between a restart's stop and start, leaving the new server no memory."""
        x = self.x
        os.environ['SE_WINDOW_IDLE_S'] = '0.6'
        self.addCleanup(os.environ.pop, 'SE_WINDOW_IDLE_S', None)
        x.WINDOW_POLL_S = 0.05
        began = time.time()
        # a server until 0.3 s, a 0.2 s restart gap, the new server until 0.8 s, then stopped for good
        x.server_pid = lambda: None if 0.3 <= time.time() - began < 0.5 or time.time() - began >= 0.8 else 123
        token, minutes = x.wait_for_window(argparse.Namespace(by='kda', design='P9', minutes=5), ['true'])
        waited = time.time() - began
        self.assertGreaterEqual(waited, 1.35)                               # 0.8 s + the 0.6 s grace, not the gap at 0.3 s
        self.assertEqual((token['by'], minutes), ('kda', 5))

    def test_a_window_waits_for_a_server_that_is_still_starting(self):
        """Windows wait while a server loads its weights, though nothing listens on its port yet."""
        x = self.x
        self.assertTrue(x.engine_launch(['python3', '-m', 'sglang.launch_server', '--port', '8000']))
        self.assertTrue(x.engine_launch(['/usr/bin/python3.12', '-u', '-m', 'sglang.launch_server']))
        self.assertTrue(x.engine_launch(['sglang::scheduler_DP1_TP0']))
        self.assertTrue(x.engine_launch(['python', '/ref/sglang/python/sglang/launch_server.py']))
        for argv in (['python3', '/opt/explore', 'gpu', '--wait', '--', 'python3', '-m', 'sglang.launch_server'],
                     ['bash', 'serve.sh'], ['python3', '-c', 'import sglang.launch_server'], ['grep', 'sglang.launch_server'], []):
            self.assertFalse(x.engine_launch(argv), argv)
        # a real process that looks like a launch is found in /proc, and is gone once it exits
        pkg = self.root / 'fake' / 'sglang'
        pkg.mkdir(parents=True)
        (pkg / '__init__.py').write_text('')
        (pkg / 'launch_server.py').write_text('import time\ntime.sleep(60)\n')
        proc = subprocess.Popen([sys.executable, '-m', 'sglang.launch_server', '--port', '8000'], cwd=self.root / 'fake')
        self.addCleanup(proc.kill)
        deadline = time.time() + 10
        while proc.pid not in dict(x.engine_processes()) and time.time() < deadline:
            time.sleep(0.05)
        self.assertIn(proc.pid, dict(x.engine_processes()))
        self.assertLess(dict(x.engine_processes())[proc.pid], 60)
        proc.kill(), proc.wait()
        self.assertNotIn(proc.pid, dict(x.engine_processes()))
        # in a sandbox: starting until it listens; a launch that never listened in SERVER_BOOT_MAX_S is not waited on
        with patch.object(x, 'sandboxed', return_value=True), patch.object(x, 'engine_processes', return_value=[(77, 30.0)]):
            with patch.object(x, 'listening_socket', return_value=None):
                self.assertEqual(x.server_starting(), (77, 30.0))
            with patch.object(x, 'listening_socket', return_value='12345'):
                self.assertIsNone(x.server_starting())
        with patch.object(x, 'sandboxed', return_value=True), patch.object(x, 'listening_socket', return_value=None), \
                patch.object(x, 'engine_processes', return_value=[(77, x.SERVER_BOOT_MAX_S + 1)]):
            self.assertIsNone(x.server_starting())
        self.assertIsNone(x.server_starting())                              # outside a sandbox: never another user's server
        # a queued window waits through the boot (0 to 0.5 s), the server's life (to 0.8 s) and the grace after it
        os.environ['SE_WINDOW_IDLE_S'] = '0.3'
        self.addCleanup(os.environ.pop, 'SE_WINDOW_IDLE_S', None)
        x.WINDOW_POLL_S = 0.05
        began = time.time()
        x.server_starting = lambda: (55, 10.0) if time.time() - began < 0.5 else None
        x.server_pid = lambda: 123 if 0.5 <= time.time() - began < 0.8 else None
        token, minutes = x.wait_for_window(argparse.Namespace(by='kda', design='P9', minutes=5), ['true'])
        self.assertGreaterEqual(time.time() - began, 1.05)
        self.assertEqual(token['by'], 'kda')
        with x.memory() as mem:
            mem['gpu_lease'] = None
        # an unqueued benchmark is refused while a server starts
        x.server_starting = lambda: (55, 10.0)
        with self.assertRaises(SystemExit) as refused:
            x.cmd_gpu(argparse.Namespace(command=['--', 'true'], requests=False, design=None, wait=False, by='kda', minutes=3))
        self.assertIn('a server is starting', str(refused.exception.code))

    def test_a_per_gpu_window_takes_only_the_gpus_no_server_uses(self):
        """On two GPUs with one TP1 server, a builder's benchmark takes the other GPU beside it, pinned there, and two windows
        never share a GPU; a window that names no GPU count stays machine-wide."""
        x = self.x
        table = [('0', 'GPU-aaa', 0.0), ('1', 'GPU-bbb', 0.0)]
        argv = lambda *flags: ['python3', '-m', 'sglang.launch_server', '--port', '8000', *flags]  # noqa: E731
        self.assertEqual(x.engine_devices(argv('--tp', '1'), {}, table), {'0'})
        self.assertEqual(x.engine_devices(argv('--tp-size=1', '--dp-size', '2'), {}, table), {'0', '1'})
        self.assertEqual(x.engine_devices(argv('--tp', '2', '--dp', '2', '--enable-dp-attention'), {}, table), {'0', '1'})
        self.assertEqual(x.engine_devices(argv(), {'CUDA_VISIBLE_DEVICES': '1'}, table), {'1'})
        self.assertEqual(x.engine_devices(argv(), {'CUDA_VISIBLE_DEVICES': 'GPU-bbb'}, table), {'1'})
        self.assertEqual(x.engine_devices(argv('--base-gpu-id', '1'), {}, table), {'1'})
        self.assertEqual(x.engine_devices(argv('--tp', '4'), {}, table), {'0', '1'})          # more than there are: every GPU
        self.assertEqual(x.engine_devices(argv('--config', 'c.yaml'), {}, table), {'0', '1'})
        self.assertEqual(x.engine_devices(None, None, table), {'0', '1'})                       # a worker whose launch is gone
        self.assertEqual(x.engine_devices(argv(), {'CUDA_VISIBLE_DEVICES': ''}, table), set())
        self.assertEqual(x.gpu_table(), [])                                                     # outside a sandbox: no GPU is read
        with patch.object(x, 'gpu_table', return_value=table), patch.object(x, 'gpu_apps', return_value={'GPU-bbb'}), \
                patch.object(x, 'engine_commands', return_value=[(42, argv('--tp', '1'), {})]):
            indices, busy = x.device_probe()
            self.assertEqual((indices, sorted(busy)), (['0', '1'], ['0', '1']))                 # the server's, and a process
        probe = (['0', '1'], {'0': 'the server (pid 42) uses it'})
        with x.memory() as mem:
            self.assertEqual(x.free_devices(mem, probe)[0], ['1'])
            mem['gpu_lease'] = {'purpose': 'traffic', 'by': 'traffic', 'pid': os.getpid(), 'generation': x.process_generation(os.getpid())}
            self.assertEqual(x.free_devices(mem, probe)[0], ['1'])                              # traffic is on the server's GPU
            mem['gpu_lease'] = {**mem['gpu_lease'], 'purpose': 'benchmark', 'by': 'kda'}
            self.assertEqual(x.free_devices(mem, probe)[0], [])                                 # a machine-wide window holds both
            mem['gpu_lease'] = None
        # the window: pinned to GPU 1, recorded while it runs, gone after
        out = self.root / 'seen.json'
        script = ("import json, os, sys; m = json.load(open(sys.argv[1])); json.dump({'cvd': os.environ.get('CUDA_VISIBLE_DEVICES'), "
                  "'windows': [w['devices'] for w in m.get('gpu_windows') or []]}, open(sys.argv[2], 'w'))")
        args = dict(by='kda', design=None, wait=False, requests=False, minutes=2, gpus=1, windows=False,
                    command=['--', sys.executable, '-c', script, str(x.MEMORY), str(out)])
        with patch.object(x, 'device_probe', return_value=probe), self.assertRaises(SystemExit) as done:
            x.cmd_gpu(argparse.Namespace(**args))
        self.assertEqual(done.exception.code, 0)
        self.assertEqual(json.loads(out.read_text()), {'cvd': '1', 'windows': [['1']]})
        self.assertEqual(x.load().get('gpu_windows'), [])
        self.assertIn('The GPU 1 is free again', ' '.join(x.load()['gpu_notices']))
        # a second window does not get the GPU one holds
        holder = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(1.0)'])
        self.addCleanup(holder.kill)
        import threading
        threading.Thread(target=holder.wait, daemon=True).start()          # reaped when it ends, or it lives on as a zombie
        with x.memory() as mem:
            mem['gpu_windows'] = [{'pid': holder.pid, 'generation': x.process_generation(holder.pid), 'devices': ['1'], 'by': 'kda'}]
        with patch.object(x, 'device_probe', return_value=probe), self.assertRaises(SystemExit) as refused:
            x.cmd_gpu(argparse.Namespace(**{**args, 'by': 'deepgemm-engineer'}))
        self.assertIn("GPU 1: kda's window holds it", str(refused.exception.code))
        # a machine-wide window waits for it
        os.environ['SE_WINDOW_IDLE_S'] = '0'
        self.addCleanup(os.environ.pop, 'SE_WINDOW_IDLE_S', None)
        x.WINDOW_POLL_S = 0.05
        began = time.time()
        token, _ = x.wait_for_window(argparse.Namespace(by='kda', design=None, minutes=3), ['true'])
        self.assertGreater(time.time() - began, 0.5)
        self.assertNotIn('devices', token)
        with x.memory() as mem:
            mem['gpu_lease'] = None
        # a queued per-GPU window starts once a GPU is free, and names it
        frees = iter([(['0', '1'], {'0': 'server', '1': '60000 MiB in use'})] * 3)
        with patch.object(x, 'device_probe', side_effect=lambda: next(frees, probe)):
            token, _ = x.wait_for_window(argparse.Namespace(by='kda', design='P3', minutes=3, gpus=1), ['true'])
        self.assertEqual(token['devices'], ['1'])
        self.assertEqual([w['devices'] for w in x.load()['gpu_windows']], [['1']])
        self.assertIn('needs 1 GPU that no server', x.gpu_request_text({'by': 'kda', 'minutes': 3, 'what': 'x', 't': time.time(), 'gpus': 1}))
        # a server started onto a window's GPU: the traffic gate says so
        with patch.object(x, 'gpu_table', return_value=table), \
                patch.object(x, 'engine_commands', return_value=[(42, argv('--tp', '1', '--dp', '2'), {})]):
            self.assertIn("kda's benchmark window holds GPU 1", x.window_clash(x.load()))
        with patch.object(x, 'gpu_table', return_value=table), patch.object(x, 'engine_commands', return_value=[(42, argv('--tp', '1'), {})]):
            self.assertEqual(x.window_clash(x.load()), '')

    def test_a_server_run_from_a_worktree_is_filed_with_the_worktrees_engine(self):
        """A server started with PYTHONPATH=/workspace/wt/DP/python runs that worktree's engine, not the stock one: its run
        is an engine run, not config tuning, and its design counts as built."""
        x = module(SOURCE, 'explore_tree')                                  # the real digests, not setUp's stubs
        x.WORKDIR, x.STORE = self.x.WORKDIR, self.x.STORE                   # never the /workspace of the host
        engine = self.root / 'engine'
        x.ENGINE, x.PATCHES = engine, self.root / 'explore' / 'patches'
        (engine / 'python' / 'sglang').mkdir(parents=True)
        (engine / 'python' / 'sglang' / '__init__.py').write_text('')
        (engine / 'python' / 'sglang' / 'dp.py').write_text('ROUTE = "round_robin"\n')
        g = lambda where, *a: subprocess.run(['git', '-C', str(where), '-c', 'user.name=t', '-c', 'user.email=t@t', *a],  # noqa: E731
                                             check=True, capture_output=True)
        g(engine, 'init', '-q'), g(engine, 'add', '-A'), g(engine, 'commit', '-q', '-m', 'stock')
        wt = self.root / 'wt' / 'DP'
        g(engine, 'worktree', 'add', '-q', '--detach', str(wt), 'HEAD')
        g(wt, 'commit', '-q', '--allow-empty', '-m', 'the live engine as it served')     # as make_worktree leaves it
        stock = x.engine_digest()
        launch = lambda path: f'python3 -m sglang.launch_server --port 8000\nPYTHONPATH={path}:'  # noqa: E731
        self.assertEqual(x.configuration('id', launch(wt / 'python'))[1], stock, 'a worktree with no change is the stock engine')
        self.assertEqual(x.configuration('id', launch(engine / 'python'))[1], stock)
        self.assertEqual(x.configuration('id', 'python3 -m sglang.launch_server')[1], stock)
        (wt / 'python' / 'sglang' / 'dp.py').write_text('ROUTE = "prefix_affinity"\n')
        served = x.configuration('id', launch(wt / 'python'))[1]
        self.assertNotEqual(served, stock)
        self.assertIn('prefix_affinity', (x.PATCHES / f'{served}.diff').read_text())
        self.assertEqual(x.diff_files_of(served), {'python/sglang/dp.py'})
        self.assertEqual(x.engine_digest(), stock, 'the live tree was not touched')
        # the same change made in the live tree is the same engine
        (engine / 'python' / 'sglang' / 'dp.py').write_text('ROUTE = "prefix_affinity"\n')
        self.assertEqual(x.engine_digest(), served)
        (engine / 'python' / 'sglang' / 'dp.py').write_text('ROUTE = "round_robin"\n')
        # a copy of the engine that is no checkout is read by its files
        copy = self.root / 'copy'
        (copy / 'sglang').mkdir(parents=True)
        (copy / 'sglang' / '__init__.py').write_text('')
        self.assertNotIn(x.configuration('id', launch(copy))[1], (stock, ''))
        # a run on the worktree's server is an engine run, not config tuning
        mem = {'stock_engine': stock, 'points': {'P5': {'layer': 'architecture'}}}
        self.assertEqual(self.x.run_layer(mem, {'engine': served}, 'P5'), 'architecture')
        self.assertEqual(self.x.run_layer(mem, {'engine': stock}, 'P5'), 'config')

    def test_a_worktree_restored_without_its_git_metadata_is_lost_and_made_again(self):
        x = self.x
        x.HARNESS_PIDFILE = self.root / 'no-harness.pid'                   # outside a run: only the worktree says
        engine, wt = self.root / 'engine', self.root / 'wt' / 'P12'
        engine.mkdir()
        for args in (['init', '-q'], ['-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '--allow-empty', '-m', 'base']):
            subprocess.run(['git', '-C', str(engine), *args], check=True, capture_output=True)
        wt.mkdir(parents=True)
        (wt / '.git').write_text(f'gitdir: {engine}/.git/worktrees/P12\n')
        (wt / 'notes.txt').write_text('half done')
        self.assertIn('lost its git metadata', x.builder_lost({'worktree': str(wt), 't': time.time()}))
        # A builder with a process of its own (one the self-improving process started) is no subagent of the harness: it
        # outlives a restart, and is gone when its process is, unless its patch is there for its report to deliver.
        own = {'t': time.time() - 3600, 'pid': os.getpid(), 'patch': str(self.root / 'none.patch')}
        self.assertIsNone(x.builder_lost(own, started=time.time()))
        gone = {**own, 'pid': 2 ** 22 + 12345}
        self.assertIn('its own process has ended', x.builder_lost(gone, started=time.time()))
        (self.root / 'none.patch').write_text('diff')
        self.assertIsNone(x.builder_lost(gone, started=time.time()))
        self.assertIn('briefed before the harness last started', x.builder_lost({'t': time.time() - 3600}, started=time.time()))
        x.ENGINE, x.WORKTREES = engine, self.root / 'wt'
        made_wt, made = x.make_worktree('P12')
        self.assertTrue(x.worktree_ok(made_wt))
        self.assertIn("the last builder's files are at", made)
        aside = Path(made.split('files are at ')[-1])
        self.assertEqual((aside / 'notes.txt').read_text(), 'half done')
        self.assertIsNone(x.builder_lost({'worktree': str(made_wt), 't': time.time()}))

    def test_a_builder_waiting_for_the_gpu_never_holds_traffic(self):
        # Builders' queued windows must not hold the main agent's traffic and leave it waiting on them; the GPU is the
        # main agent's. A benchmark running now still holds it (test_gpu_reservation_prevents_contaminated_traffic).
        p = self.add()
        with self.x.memory() as mem:
            self.x.activate(mem, p)
            self.x.set_attempt(mem, p, 'measure', 1)
            mem['gpu_requests'] = [{'by': 'sglang-engineer', 'design': 'P9', 'pid': os.getpid(), 'minutes': 10,
                                    'generation': self.x.process_generation(os.getpid()), 't': time.time() - 7200,
                                    'at': 'then', 'what': 'python3 bench.py'}]
        self.x.cmd_gate(argparse.Namespace())
        self.assertEqual(self.x.load()['gpu_lease']['by'], 'traffic')
        self.assertIn('once it holds its GPU window', self.x.gpu_request_text(self.x.load()['gpu_requests'][0]))

    def test_the_sprint_puts_the_parallel_layout_first_on_more_than_one_gpu(self):
        x = self.x
        self.add('config tuning')
        for count, said in (('2', True), ('1', False)):
            x._GPUS.clear()
            with patch.dict(os.environ, {'GPU_COUNT': count}):
                self.assertEqual(x.machine_gpus(), int(count))
                text = x.next_step(x.load())
            self.assertIn('The config sprint', text)
            self.assertEqual('the parallel layout first' in text, said, text)
        x._GPUS.clear()
        brief = self.root / 'instruction.md'
        brief.write_text('SERVE_URL=http://127.0.0.1:8000 MODEL_PATH=/models/x GPU_COUNT=2 RESULT_DIR=/tmp/traffic\n')
        env = {k: v for k, v in os.environ.items() if k != 'GPU_COUNT'}
        with patch.dict(os.environ, {**env, 'TASK_INSTRUCTION': str(brief)}, clear=True):
            self.assertEqual(x.machine_gpus(), 2)                              # from the brief's traffic command
        x._GPUS.clear()

    def test_a_designs_first_traffic_run_is_a_screen_beside_its_parents(self):
        """The policy's `screen`: a short window of the design beside one of its parent on the same seed and load, and only
        a screen not behind its parent's by more than noise is promoted to the full window, which is the record."""
        x = self.x
        pid = self.add('a fused decode step', layer='kernel')
        run = lambda mid, income, engine='stock', launch='L1', window=900, point='P0', gate=1: {  # noqa: E731
            'id': mid, 't': time.time(), 'point': point, 'engine': engine, 'launch': launch, 'serve': 's', 'seed': 7, 'load': 16,
            'window_s': window, 'income': income, 'gate': gate, 'screen': window <= x.SCREEN_MAX_S, 'layer': 'config', 'kind': 'config'}
        with x.memory() as mem:
            mem['measurements'].append(run('M1', 60.0))
        plan = x.screen_plan(x.load(), pid)
        self.assertEqual((plan['state'], plan['parent'], plan['seed'], plan['load']), ('parent', 'M1', 7, 16))
        text = x.screen_text(plan)
        self.assertIn(f'DURATION_S={x.SCREEN_MAX_S} TRAFFIC_SEED=7 CONCURRENCY=16', text)
        self.assertIn(f'explore work {pid} --try', text)
        self.assertIn('--runs 2', text)
        self.assertIn('never a best or a kept result', text)
        # the parent's screen on that seed and load is reused, whatever design it was filed under
        with x.memory() as mem:
            mem['measurements'].append(run('M2', 50.0, window=240, point='P9'))
            mem['measurements'].append(run('M3', 55.0, window=240, launch='L2'))     # another launch's screen: not the parent's
        plan = x.screen_plan(x.load(), pid)
        self.assertEqual((plan['state'], plan['parent_screen']), ('candidate', 'M2'))
        self.assertIn("its parent's screen M2", x.screen_text(plan))
        # the gate says so when the run it lets through is full-length; a screen-length one goes without a note
        with patch.dict(os.environ, {'DURATION_S': '900'}):
            self.assertIn('the screen plan runs a screen first', x.screen_advice(x.load(), pid))
        with patch.dict(os.environ, {'DURATION_S': '240'}):
            self.assertEqual(x.screen_advice(x.load(), pid), '')
        # within the screens' noise: promoted, and the full window is next
        with x.memory() as mem:
            mem['measurements'].append(run('M4', 49.0, engine='new', window=240, point=pid))
            note = x.screen_note(mem, mem['measurements'][-1])
        self.assertIn('Promoted', note)
        self.assertIn('full window next', note)
        plan = x.screen_plan(x.load(), pid)
        self.assertEqual(plan['state'], 'promote')
        with x.memory() as mem:
            mem['active'] = pid
        self.assertIn(f"Run {pid}'s full window next", x.next_step(x.load()))      # `explore next` opens with it
        with x.memory() as mem:
            mem['points'][pid]['verification'] = {'route': 'traffic', 'parent': 'M1', 'metric': 'income', 'op': '>=', 'target': 3.0, 't': 0}
        self.assertIn('Promoted', x.verification_advice(x.load(), pid))
        with x.memory() as mem:
            mem['points'][pid].pop('verification')
        with patch.dict(os.environ, {'DURATION_S': '900'}):
            self.assertEqual(x.screen_advice(x.load(), pid), '')
        # a screen is never the best, whatever it earned
        with x.memory() as mem:
            mem['measurements'].append(run('M5', 90.0, engine='new2', window=240, point=pid))
        self.assertEqual(x.best_run(x.load())['id'], 'M1')
        # behind by more than noise: not promoted, and the agent may still run the full window with a reason
        with x.memory() as mem:
            mem['measurements'][-1]['income'] = 35.0
        plan = x.screen_plan(x.load(), pid)
        self.assertEqual(plan['state'], 'behind')
        self.assertIn('Not promoted', x.screen_text(plan))
        self.assertIn(f'explore work {pid} --full --why', x.screen_text(plan))
        with patch.dict(os.environ, {'DURATION_S': '900'}):
            self.assertIn('goes ahead as you planned it', x.screen_advice(x.load(), pid))
        args = dict(point=pid, ready=None, attempt=None, runs=1, next=None, done=None, reason=None, profile=False, queued=False, full=True)
        with self.assertRaises(SystemExit):
            x.cmd_work(argparse.Namespace(why=None, **args))
        with redirect_stdout(io.StringIO()):
            x.cmd_work(argparse.Namespace(why='the screen window is too short for its cache to warm', **args))
        self.assertIsNone(x.screen_plan(x.load(), pid))
        with x.memory() as mem:
            mem.pop('screen_skipped')
        # its full window on record ends the plan; so do the policy off, and a quick check still to pass
        self.assertIsNotNone(x.screen_plan(x.load(), pid))
        with patch.object(x, 'harness_policy', return_value={**x.POLICY, 'screen': False}):
            self.assertIsNone(x.screen_plan(x.load(), pid))
        with patch.object(x, 'harness_policy', return_value={**x.POLICY, 'quick': True}):
            self.assertIsNone(x.screen_plan(x.load(), pid))
            with x.memory() as mem:
                mem['points'][pid]['verification'] = {'route': 'single', 'parent': 'M1', 'result': {'passed': True}}
            self.assertIsNotNone(x.screen_plan(x.load(), pid))               # quick-check first, then the screen
        with x.memory() as mem:
            mem['measurements'].append(run('M6', 66.0, engine='new', point=pid))
        self.assertIsNone(x.screen_plan(x.load(), pid))
        self.assertTrue(x.policy_from('screen = false\n')['screen'] is False and x.POLICY['screen'] is True)

    def test_a_sweeps_queued_run_leaves_the_agents_focus_alone(self):
        # `sweep` plans its runs beside the agent: the plan for the next traffic run changes, the active design and what
        # the agent said it is doing do not, and the agent switching designs does not drop the queued run.
        config, mine = self.add('config tuning'), self.add('a scheduler design', layer='scheduler')
        self.x.cmd_work(argparse.Namespace(point=mine, why='my focus', ready=None, attempt=None, runs=1, next=None, done=None,
                                           reason=None, profile=False, queued=False))
        before = self.x.load()
        self.x.cmd_work(argparse.Namespace(point=config, why='the load ladder', ready=None, attempt='sweep: c=8', runs=1,
                                           next=None, done=None, reason=None, profile=False, queued=True))
        mem = self.x.load()
        self.assertEqual((mem['active'], mem['now']), (before['active'], before['now']))
        self.assertEqual((mem['planned']['point'], mem['planned']['try'], mem['planned']['runs']), (config, 'sweep: c=8', 1))
        self.assertEqual(mem['points'][config]['status'], 'open')
        other = self.add('a cache design', layer='cache')
        self.x.cmd_work(argparse.Namespace(point=other, why='switching', ready=None, attempt=None, runs=1, next=None, done=None,
                                           reason=None, profile=False, queued=False))
        self.assertEqual(self.x.load()['planned']['point'], config)          # still planned for the sweep's run
        self.x.cmd_gate(argparse.Namespace())
        self.assertEqual(self.x.load()['pending'][-1]['point'], config)

    def leap(self, point=None, **kw):
        args = dict(point=point, parts=None, hours=None, done=None, evidence=None, change_reason=None)
        out = io.StringIO()
        with redirect_stdout(out):
            self.x.cmd_leap(argparse.Namespace(**{**args, **kw}))
        return out.getvalue()

    def test_a_leap_is_built_in_parts_inside_a_time_box(self):
        # A larger redesign beside the step loop: named parts, the skeleton first, a box, and each part done on a check.
        sched, flags = self.add('a scheduler rebuilt around the traffic', layer='scheduler'), self.add('flags')
        self.assertIn('No leap is open', self.leap())
        for bad in (dict(parts='one part only', hours=4, change_reason='M3'),            # one part is a step
                    dict(parts='skeleton | batching', change_reason='M3'),               # no box
                    dict(parts='skeleton | batching', hours=4)):                          # no reason
            with self.assertRaises(SystemExit):
                self.leap(sched, **bad)
        with self.assertRaises(SystemExit):                                              # a leap is a redesign of the code
            self.leap(flags, parts='a | b', hours=2, change_reason='M3')
        with self.assertRaises(SystemExit):                                              # nothing to mark before it starts
            self.leap(sched, done=1, evidence='x')
        out = self.leap(sched, parts='skeleton: one request end to end | batches of eight | overlap with prefill', hours=4,
                        change_reason="M3's map: the warm wait is 40% of request time and no flag moves it")
        self.assertIn(f'Leap {sched} [scheduler]', out)
        self.assertIn('0 of 3 parts done', out)
        self.assertIn('Next part: skeleton: one request end to end', out)
        self.assertIn('leap.md', out)
        with self.assertRaises(SystemExit):                                              # a part is done on its check
            self.leap(sched, done=1)
        out = self.leap(sched, done=1, evidence='ARMED: sched2 served 8 prompts; parity-check passes against M3')
        self.assertIn('1 of 3 parts done', out)
        self.assertIn('Next part: batches of eight', out)
        mem = self.x.load()
        self.assertIn(f'Leap {sched}', self.x.brief(mem))                               # it survives a compaction
        self.assertIn('a leap, 1 of 3 parts done', self.x.option_line(mem, sched, mem['points'][sched]))
        other = self.add('a decode path for this model', layer='engine')
        out = self.leap(other, parts='skeleton | fused step', hours=3, change_reason='M4')
        self.assertIn(f'{sched} is also a leap being built', out)
        # Its parts done, it asks for the one run that judges it; after that run it is a design like any other.
        self.leap(sched, done=2, evidence='batches of eight: parity passes'); out = self.leap(sched, done=3, evidence='overlap: ARMED')
        self.assertIn('That run judges it', out)
        with self.x.memory() as mem:
            mem['measurements'].append({'id': 'M9', 't': time.time() + 5, 'point': sched, 'kind': 'engine', 'gate': 1, 'seed': 1,
                                        'window_s': 900, 'income': 50.0, 'engine': 'e9', 'serve': 's9', 'load': 8})
        with patch.object(self.x, 'counted', return_value=True):
            self.assertFalse([l for l in self.x.leap_lines(self.x.load()) if l.startswith(f'Leap {sched} ')])

    def test_a_leaps_milestone_run_is_not_a_verdict(self):
        # Before its parts run together a leap's run is a milestone: the reviewer is not asked for "no new best", and the
        # design cannot be rejected on it. Both lift when its box is spent.
        x = self.x
        pid = self.add('a decode path for this model', layer='engine')
        self.leap(pid, parts='skeleton | fused step | graph capture', hours=4, change_reason='M2')
        self.leap(pid, done=1, evidence='ARMED: one request served')
        run = lambda i, income, kind='engine': {'id': f'M{i}', 't': 1000.0 + i, 'seed': 1, 'window_s': 900, 'income': income,
                                                'gate': 1, 'engine': f'e{i}', 'serve': f's{i}', 'load': 8, 'point': pid, 'kind': kind}
        with x.memory() as mem:
            mem['measurements'] += [run(1, 40.0, 'first'), run(2, 35.0), run(3, 34.0), run(4, 36.0)]
        mem = x.load()
        with patch.object(x, 'noise_or', return_value=0.04):
            self.assertEqual(x.review_due(mem), '')                       # a milestone that lost asks for no review
            holds = x.closure_holds(mem, pid, mem['points'][pid], [], False)
            self.assertTrue(any('it is a leap with 1 of 3 parts done' in h for h in holds), holds)
            mem['points'][pid]['leap']['began'] -= 5 * 3600               # its box is spent
            self.assertEqual(x.review_due(mem), '3 candidate runs in a row set no new best')
            self.assertFalse(any('it is a leap' in h for h in x.closure_holds(mem, pid, mem['points'][pid], [], False)))
            self.assertIn('Its box is spent with part 2 open', '\n'.join(x.leap_lines(mem)))
        with x.memory() as mem:
            mem['points'][pid]['leap']['began'] -= 5 * 3600
        with self.assertRaises(SystemExit):                               # more time takes its reason
            self.leap(pid, hours=2)
        out = self.leap(pid, hours=2, change_reason='the fused step needs the capture hook; the skeleton halved the step time')
        self.assertIn('Next part: fused step', out)
        self.assertTrue(x.leap_protected(x.load(), pid))
        h = module(HERE / 'hooks.py', 'hooks_leap')
        self.assertTrue(h.changes_plan('explore leap P7 --parts "a | b" --hours 3 --why x'))   # the main agent's to start
        self.assertFalse(h.changes_plan('explore leap'))
        self.assertFalse(h.changes_plan('explore leap | head -5'))

    def test_a_command_on_a_later_line_is_seen_by_the_hooks(self):
        # `cd /workspace` on one line and the command on the next: a new line starts a segment as `;` does.
        h = module(HERE / 'hooks.py', 'hooks_lines')
        self.assertTrue(h.FINISH_RE.search('cd /workspace\nfinish -m "done"'))
        self.assertFalse(h.FINISH_RE.search('explore now "then finish -m x"'))
        self.assertTrue(h.SWEEP_START.search('cd /workspace\nsweep --design P2 "c=4"'))
        self.assertFalse(h.SWEEP_START.search('sweep --status'))
        self.assertTrue(h.BASH_WRITE.search('cd /ref/sglang\nsed -i s/a/b/ x.py'))
        self.assertFalse(h.changes_plan('explore tactic "x"'))                 # commands that no longer exist

    def test_a_search_of_the_negatives_reads_the_patched_engine_entries_too(self):
        # `explore negatives WORDS` asks about no run, so nothing is left out for what a run lacks.
        words = 'a patch that met traffic before it had ever been imported'
        found = {e['id'] for e in self.x.negatives_for(words, n=20, needs=None)}
        self.assertIn('N14', found)
        self.assertNotIn('N14', {e['id'] for e in self.x.negatives_for(words, n=20)})   # a run without a patch

    def test_done_keeps_a_worktree_that_holds_a_leap_or_unsaved_work(self):
        x = self.x
        pid = self.add('a decode path for this model', layer='engine')
        wt = self.root / 'wt' / pid
        wt.mkdir(parents=True)
        with x.memory() as mem:
            mem['builders'] = {pid: {'by': 'sglang-engineer', 'status': 'building', 't': time.time(), 'worktree': str(wt),
                                     'patch': str(self.root / 'none.patch')}}
        calls = []
        dirty = argparse.Namespace(returncode=0, stdout=' M python/sglang/x.py\n')
        with patch.object(x, 'git_in', side_effect=lambda *a, **k: calls.append(a) or dirty), \
                patch.object(x, 'attempts_short', return_value=''):
            out = io.StringIO()
            with redirect_stdout(out):
                x.build_done(argparse.Namespace(point=pid, why='ended'))
        self.assertIn('stays: it holds changes that no delivered patch carries', out.getvalue())
        self.assertFalse([c for c in calls if 'remove' in c])

    def test_done_keeps_a_delivered_builders_follow_up_edits(self):
        """Delivery does not imply that later edits in the builder's worktree are in the delivered patch."""
        x = self.x
        pid = self.add('follow-up on a delivered patch', layer='engine')
        wt = self.root / 'wt' / pid
        wt.mkdir(parents=True)
        delivered = self.root / 'delivered.patch'
        delivered.write_text('the earlier delivered patch')
        with x.memory() as mem:
            mem['builders'] = {pid: {'by': 'sglang-engineer', 'status': 'delivered', 't': time.time(),
                                     'worktree': str(wt), 'patch': str(delivered)}}
        calls = []
        dirty = argparse.Namespace(returncode=0, stdout=' M python/sglang/follow_up.py\n')
        with patch.object(x, 'git_in', side_effect=lambda *a, **k: calls.append(a) or dirty):
            with redirect_stdout(io.StringIO()):
                x.build_done(argparse.Namespace(point=pid, why='free the builder slot'))
        self.assertTrue(wt.exists())
        self.assertFalse([c for c in calls if 'remove' in c])
        self.assertEqual(x.load()['builders'][pid]['status'], 'ended')

    def test_paired_single_request_verification_drains_the_delivered_queue(self):
        x = self.x
        parent = self.result(self.add('parent'))
        design = self.add('decode optimization', layer='kernel')
        log, parity = self.root / 'sample.log', self.root / 'parity.log'
        log.write_text('paired requests: 10 ms, 9 ms')
        parity.write_text(json.dumps({'verdict': 'exact', 'against': 'parent'}))
        with x.memory() as mem:
            mem.setdefault('builders', {})[design] = {'status': 'ended', 'delivered': time.time(), 'by': 'kda'}
        with redirect_stdout(io.StringIO()):
            self.assertIn(design, x.verification_advice(x.load()))
            x.cmd_verify(argparse.Namespace(point=design, route='single', result=None, metric='decode ms/token',
                                              parent=parent, target='>=5', why='paired decode timing', lower_is_better=True))
            x.cmd_verify(argparse.Namespace(point=design, route=None, result=str(log), baseline=10, candidate=9,
                                              implementation='candidate.patch', parity=str(parity)))
        updated = x.load()
        self.assertEqual(updated['points'][design]['verification']['result']['gain_pct'], 10.0)
        self.assertTrue(updated['points'][design]['verification']['result']['passed'])
        self.assertNotIn(design, x.unrun_patches(updated))
        self.assertEqual(len(updated['measurements']), 1)

    def test_scheduling_verification_requires_paired_traffic(self):
        x = self.x
        parent = self.result(self.add('parent'))
        design = self.add('queue admission', layer='scheduler')
        plan = argparse.Namespace(point=design, route='single', result=None, metric='income', parent=parent,
                                  target='>=5', why='test the queue', lower_is_better=False)
        with self.assertRaisesRegex(SystemExit, 'need --route traffic'):
            x.cmd_verify(plan)
        plan.route = 'traffic'
        parity = self.root / 'parity.log'
        parity.write_text(json.dumps({'verdict': 'exact', 'against': 'parent'}))
        with redirect_stdout(io.StringIO()):
            x.cmd_verify(plan)
            with x.memory() as mem:
                mem['measurements'].append({**mem['measurements'][0], 'id': 'M2', 'point': design,
                                            'engine': 'candidate', 'income': 12, 'load': 8, 't': time.time()})
            filed = argparse.Namespace(point=design, route=None, result='M2', parity=str(parity), implementation=None)
            with self.assertRaisesRegex(SystemExit, 'parent.s seed, load and window'):
                x.cmd_verify(filed)
            with x.memory() as mem:
                mem['measurements'][-1]['load'] = mem['measurements'][0]['load']
            self.assertIn('M2 has the paired traffic result', x.verification_advice(x.load()))
            x.cmd_verify(filed)
        self.assertEqual(x.load()['points'][design]['verification']['result']['gain_pct'], 20.0)
        with x.memory() as mem:
            mem.setdefault('builders', {})[design] = {'delivered': time.time() + 1, 'status': 'ended', 'by': 'sglang-engineer'}
        self.assertIn('Run paired AgentX traffic', x.verification_advice(x.load(), design))
        with self.assertRaisesRegex(SystemExit, 'passing full traffic measurement'):
            x.cmd_verify(filed)

    def test_designs_rest_on_a_skill_and_a_measurement_and_compose_by_skill(self):
        # The main agent decides on the skills and the profile or benchmarks; the field's research
        # (papers, pull requests, the web) is the outer loop's, so no URL is asked of it.
        x = self.x
        cache = self.add('preserve prefix', layer='cache')
        scheduler = self.add('admission quota', layer='scheduler')
        skill = x.adapter_page('serving-plan', 'SKILL.md')
        with x.memory() as mem:
            note = x.add_record(mem, 'fact', 'Find the controllable admission check before designing', refs=str(skill))
        args = argparse.Namespace(combine=[cache, scheduler], part=['serving-fusion=fuse the conversion'],
                                  skill='serving-cache', research=note['id'], basis=None)
        with patch.dict(os.environ, {'AGENT_CONFIG': '{"profiled_workflow":true}'}):
            with self.assertRaisesRegex(SystemExit, 'profile or a benchmark'):
                x.design_parts(x.load(), args, 'cache', {})
            args.basis = 'M3: prefix misses are 20% of request time'
            parts = x.design_parts(x.load(), args, 'cache', {})
            self.assertEqual(x.design_parts(x.load(), argparse.Namespace(combine=None, part=None, skill='serving-cache', research=note['id'],
                                                                         basis=None), 'cache', {'from': 'M1'}).get('skill'), 'serving-cache',
                             "an offer's run did not count as the measurement it rests on")
            self.assertEqual([part['skill'] for part in parts['parts']], ['serving-cache', 'serving-scheduler', 'serving-fusion'])
            combined = self.add('combined', layer='cache', **parts)
            self.assertEqual(x.verification_route(x.load()['points'][combined]), 'traffic')

    def test_paper_single_verification_needs_profile_and_detects_shared_code(self):
        x = self.x
        parent = self.result(self.add('parent'))
        pid = self.add('adaptive verify', layer='speculative')
        logs = self.root / 'profile.log'
        logs.write_text('decode 10 ms versus 9 ms')
        parity = self.root / 'parity.json'
        parity.write_text('{"verdict":"exact"}')
        implementation = self.root / 'candidate.patch'
        implementation.write_text('+++ b/python/sglang/srt/managers/scheduler_components/batch_result_processor.py\n')
        with patch.dict(os.environ, {'AGENT_CONFIG': '{"profiled_workflow":true}'}), redirect_stdout(io.StringIO()):
            x.cmd_verify(argparse.Namespace(point=pid, route='single', result=None, parent=parent,
                                             metric='decode ms', target='>=4', why='matched decode', lower_is_better=True))
            result = argparse.Namespace(point=pid, route=None, result=str(logs), baseline=10, candidate=9,
                                        implementation=str(implementation), parity=str(parity))
            with self.assertRaisesRegex(SystemExit, 'profile-log'):
                x.cmd_verify(result)
            result.profile_log = str(logs)
            with self.assertRaisesRegex(SystemExit, 'shared KV'):
                x.cmd_verify(result)
            implementation.write_text('+++ b/python/sglang/srt/layers/decode.py\n')
            x.cmd_verify(result)
        self.assertEqual(x.load()['points'][pid]['verification']['result']['profile'], str(logs))

    def test_the_reviewer_files_a_verdict_the_agent_sees(self):
        p = self.add()
        self.x.cmd_review(argparse.Namespace(text="M3 and M4 changed flags and set no new best;  P4's host tier is untried.",
                                             verdict='switch', after='M4', by='reviewer'))
        mem = self.x.load()
        self.assertEqual(mem['reviews'][-1]['verdict'], 'switch')
        self.assertIn("SWITCH. M3 and M4 changed flags and set no new best; P4's host tier", self.x.brief(mem))
        self.assertIn('Reviewer, after M4', mem['notices_pending'][-1])
        out = io.StringIO()
        with redirect_stdout(out):
            self.x.cmd_next(argparse.Namespace())
        self.assertIn('Reviewer, after M4', out.getvalue())


    def test_the_policy_is_read_beside_the_design_manager_and_a_move_of_it_is_told(self):
        """A self-improving step changes what the harness does, not what the agent is told. The policy it moves
        is a file of the adapter (policy.toml), installed beside the design manager; with none there, the
        harness's own applies, and a value outside a knob's range or kind never reaches the harness. A move is told
        once, with what the harness now does and what the move was priced at."""
        x = self.x
        beside = Path(x.__file__).resolve().parent
        self.addCleanup(lambda: [(beside / n).unlink(missing_ok=True) for n in ('policy.toml', 'revisions.json')])
        (beside / 'policy.toml').unlink(missing_ok=True)
        self.assertEqual(x.policy(), {'race': False, 'build': 0, 'wait': 1, 'rework': False, 'attempts': 1, 'design': False, 'focus': False,
                                      'late': True, 'quick': False, 'idle': False, 'screen': True})
        shipped = (beside.parent.parent / 'adapter' / 'skills' / 'serving-plan' / 'policy.toml').read_text()
        self.assertEqual(x.policy_from(shipped), x.POLICY, "the adapter's policy file does not hold S800 as it ships")
        (beside / 'policy.toml').write_text('race = true\nbuild = 2   # two builders\nwait = 2\nother = 1\n')
        self.assertEqual(x.policy(), {'race': True, 'build': 2, 'wait': 2, 'rework': False, 'attempts': 1, 'design': False, 'focus': False,
                                      'late': True, 'quick': False, 'idle': False, 'screen': True})
        (beside / 'policy.toml').write_text('race = 1\nbuild = 9\nwait = true\nattempts = 0\ndesign = "yes"\n')
        self.assertEqual(x.policy(), {'race': False, 'build': 3, 'wait': 1, 'rework': False, 'attempts': 1, 'design': False, 'focus': False,
                                      'late': True, 'quick': False, 'idle': False, 'screen': True})
        (beside / 'policy.toml').write_text('race = true\nbuild = 2\nwait = 2\n')
        (beside / 'revisions.json').write_text(json.dumps([{'id': 'REV1', 'kind': 'policy', 'status': 'deployed', 'summary': 'race: False -> True',
                                                            'instruction': 'every traffic window is now raced against the best run on its seed',
                                                            'priced': {'end': 0.018, 'avg': 0.011}}]))
        self.add()
        with x.memory() as mem:
            told = x.revision_news(mem)
            self.assertEqual(x.revision_news(mem), [])
        self.assertEqual(len(told), 1)
        self.assertIn('changed the harness (REV1): every traffic window is now raced', told[0])
        self.assertIn('worth +1.8% of what is served at the end and +1.1% over the time', told[0])
        self.assertIn('Nothing is asked of you', told[0])

    def test_what_the_stream_tells_is_kept_for_the_hook(self):
        """A notice cut off by a pipe (e.g. `explore map M6 | sed -n 1,12p`) never reaches the agent's context, though it
        is recorded as told. What is told is kept beside the memory; the hook says what a pipe cut."""
        self.add()
        with patch.object(self.x, 'review_news', return_value=['a concern and its records']), \
             patch.object(self.x, 'revision_news', return_value=['a tool, usable now']), patch.object(self.x, 'horizon_news', return_value=[]):
            mem = self.x.load()
            self.assertEqual(self.x.stream_news(mem), ['a concern and its records', 'a tool, usable now'])
            self.x.stream_news(mem)
        kept = json.loads((self.x.STORE / 'news-pending.json').read_text())
        self.assertEqual([k['text'] for k in kept], ['a concern and its records', 'a tool, usable now'] * 2)
        with patch.object(self.x, 'review_news', return_value=[]), patch.object(self.x, 'revision_news', return_value=[]), \
             patch.object(self.x, 'horizon_news', return_value=[]):
            self.x.stream_news(mem)
        self.assertEqual(len(json.loads((self.x.STORE / 'news-pending.json').read_text())), 4)


class EvolveDefects1128(unittest.TestCase):
    """Harness regressions on a two-GPU machine, run on Lifecycle's fixture (not its tests)."""
    setUp, add = Lifecycle.setUp, Lifecycle.add

    def test_e1_a_test_is_covered_by_the_launch_and_the_engine(self):
        """A test pass covers one launch on one engine: a launch with a host tier added is not "passed on this
        engine"."""
        x = self.x
        x.HARNESS_PIDFILE = self.root / 'no-harness.pid'
        config = ['launch1', 'engine1']
        x.test_config = lambda mem: tuple(config)
        x.test_name = lambda: 'stress'
        out = self.root / 'tests' / 'stress'
        out.mkdir(parents=True)
        os.environ['RESULT_DIR'] = str(out)
        self.addCleanup(os.environ.pop, 'RESULT_DIR', None)
        with x.memory() as mem:
            mem['deadline'] = time.time() + 6 * 3600                    # well before the finish phase
        x.cmd_test_gate(argparse.Namespace())
        with x.memory() as mem:
            mem['gpu_lease'] = None
        (out / 'result.json').write_text(json.dumps({'gate': 1}))
        with self.assertRaises(SystemExit):                             # the same launch and engine: refused
            x.cmd_test_gate(argparse.Namespace())
        config[0] = 'launch2'                                           # the same engine, another launch: it runs
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            x.cmd_test_gate(argparse.Namespace())
        self.assertIn('not covered by that pass, so it runs', err.getvalue())
        with x.memory() as mem:
            self.assertEqual([r['serve'] for r in mem['tests']], ['launch1', 'launch2'])
            mem['gpu_lease'] = None
            mem['snapshots'] = [{'t': 1, 'serve': 'launch2', 'engine': 'engine1', 'command': ''}]
            self.assertFalse(x.tests_passed_on_newest(mem), 'a launch whose test has not passed counted as tested')

    def test_e2_a_profile_is_one_per_engine_and_launch(self):
        """A profile is one per engine and launch: a TP1 profile on an engine profiled under TP2 is not "profiled
        already"."""
        x = self.x
        mem = {'measurements': [{'id': 'M2', 'engine': 'e1', 'serve': 's', 'launch': 'tp2', 'profiled': True, 'gate': 1,
                                 'income': 1.0, 'seed': 3, 'load': 16, 'window_s': 360, 't': 1.0}],
               'points': {}, 'deadline': None}
        p = {'layer': 'architecture', 'title': 'DP2'}
        with patch.object(x, 'next_step', return_value='next'), patch.object(x, 'offers_reminder', return_value=''):
            self.assertIn('profiled already under this launch', x.workflow_hold(mem, 'P5', p, profile=True, engine='e1', launch='tp2'))
            self.assertEqual(x.workflow_hold(mem, 'P5', p, profile=True, engine='e1', launch='tp1'), '')
            self.assertEqual(x.workflow_hold(mem, 'P5', p, profile=True, engine='e1', launch=None), '', 'no server: the gate decides')
            self.assertEqual(x.workflow_hold(mem, 'P5', p, profile=True, engine='e2', launch='tp2'), '')

    def test_e3_a_launch_only_run_is_its_planned_designs(self):
        """A run that only changes the launch (e.g. PP2 or host-tier flags) is filed under its planned design, not
        under the design whose code the engine carries."""
        x = self.x
        x.PATCHES = x.STORE / 'patches'
        x.PATCHES.mkdir(parents=True)
        code = lambda tag, n: ''.join(f'+    value_{tag}_{i} = compute_{tag}(state, {i})\n' for i in range(n))  # noqa: E731
        kern = code('kernel', 40)
        (self.root / 'P14.patch').write_text('diff --git a/x b/x\n' + kern)
        (x.PATCHES / 'ek.diff').write_text('diff --git a/x b/x\n' + kern)
        (x.PATCHES / 'ek2.diff').write_text('diff --git a/x b/x\n' + kern + '+    POOL_TOKENS = EnvInt(2_405_760)\n')
        k, tier, layout = self.add('QSA decode diet', 'kernel'), self.add('Host tier', 'cache'), self.add('PP2 layout', 'architecture')
        run = lambda i, engine, point, load=20, seed=8: {'id': f'M{i}', 't': 100.0 + i, 'engine': engine, 'point': point,  # noqa: E731
                                                         'seed': seed, 'window_s': 900, 'income': 10.0 + i, 'gate': 1, 'serve': f's{i}',
                                                         'launch': f'L{i}', 'load': load, 'kind': 'engine'}
        with x.memory() as mem:
            mem['builders'] = {k: {'status': 'delivered', 'by': 'sglang-engineer', 'patch': str(self.root / 'P14.patch'),
                                   't': 1.0, 'delivered': 50.0}}
            mem['measurements'] = [run(1, 'stock', k), run(2, 'ek', k), run(3, 'ek', tier), run(4, 'ek2', tier), run(5, 'ek2', layout)]
            x.attribute_runs(mem)
            self.assertEqual([m['point'] for m in mem['measurements']], [k, k, tier, tier, layout])

    def test_e3_a_gain_is_credited_against_a_parent_at_the_same_load(self):
        """A gain is credited over a parent at the same load, not over a run at another load that lacked other designs."""
        x = self.x
        run = lambda i, income, engine='e0', launch='L0', load=16, point=None: {  # noqa: E731
            'id': f'M{i}', 't': float(i), 'seed': 7, 'window_s': 900, 'income': income, 'gate': 1, 'engine': engine,
            'serve': launch, 'launch': launch, 'load': load, 'point': point, 'kind': 'engine'}
        mem = {'points': {'P15': {'layer': 'cache', 'title': 'Host tier'}}, 'measurements': [
            run(1, 61.0), run(5, 68.8, launch='L5'), run(18, 87.1, engine='e18', launch='L18', load=20, point='P15')]}
        m18 = mem['measurements'][-1]
        self.assertIsNone(x.credited_gain(mem, m18), 'credited over a run at another load')
        mem['measurements'].insert(2, run(17, 80.0, launch='L17', load=20))
        self.assertAlmostEqual(x.credited_gain(mem, m18), 87.1 / 80.0 - 1, places=4)
        load_step = run(19, 90.0, engine='e18', launch='L18', load=24, point='P2')
        mem['measurements'].append(load_step)
        self.assertAlmostEqual(x.credited_gain(mem, load_step), 90.0 / 87.1 - 1, places=4)   # a load step, over its own config
        st = x.stack({**mem, 'measurements': [run(1, 61.0), run(5, 68.8, launch='L5'),
                                               run(18, 87.1, engine='e18', launch='L18', load=20, point='P15')]})
        step = st['steps'][-1]
        self.assertTrue(step['mixed'])
        self.assertIsNone(step['design'], 'a mixed step was credited to one design')
        self.assertIn('load c=16 -> c=20', step['name'])
        self.assertIn('not credited to one design', x.stack_md(st))

    def test_e3_a_closure_cites_a_run_filed_under_another_design(self):
        # A closure may cite a run filed under another design. Refusing it ("a cited measurement belongs to another
        # design") sends the agent to `explore file` and back; a stack run carries several designs: it is cited, not moved.
        x = self.x
        a, b = self.add('Kernel', 'kernel'), self.add('Tier', 'cache')
        with x.memory() as mem:
            mem['measurements'] = [{'id': 'M17', 't': 1.0, 'engine': 'e', 'point': a, 'seed': 8, 'window_s': 900, 'income': 1.0,
                                    'gate': 1, 'serve': 's', 'load': 20, 'kind': 'config', 'refiled': 'its engine carries P14'}]
        args = argparse.Namespace(point=b, verdict='completed', scope='seed 8', evidence='host tier', measurement='M17',
                                  prototype=None, failure=None, done=None, reason=None, why=None, refs=None)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), contextlib.suppress(SystemExit):
            x.cmd_close(args)
        self.assertNotIn(f'M17 is filed under {a}', out.getvalue())
        self.assertNotIn('belongs to another design', out.getvalue())
        self.assertEqual(next(m for m in x.load()['measurements'] if m['id'] == 'M17')['point'], a, 'the cited run was moved')

    def test_e5_a_reading_id_is_read_not_filed(self):
        x = self.x
        with x.memory() as mem:
            mem['readings'] = [{'id': 'R33', 'text': 'the escape opened only when DP0 was full', 'from': 'M8', 'do': 'migrate',
                                't': 1.0, 'status': 'open'}]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            x.cmd_reading(argparse.Namespace(text='R33', source_run=None, do=None, about=None, close=None, why=None, by=None))
        self.assertIn('R33 (from M8)', out.getvalue())
        self.assertIn('explore heed R33', out.getvalue())

    def test_e8_an_ask_an_offer_answers_is_closed_in_the_record(self):
        x = self.x
        with x.memory() as mem:
            mem['asks'] = [{'id': 'A1', 'text': 'decode launch-bound', 'status': 'open', 't': 1.0},
                           {'id': 'A2', 'text': 'host tier', 'status': 'open', 't': 1.0},
                           {'id': 'A3', 'text': 'other', 'status': 'open', 't': 1.0}]
            mem['readings'] = [{'id': 'R4', 'text': 'A2 is answered by the tier the engine has', 'do': 'x', 'status': 'open'}]
        with patch.object(x, 'offers', return_value=[{'id': 'C8', 'answers': 'A1'}]), x.memory() as mem:
            x.reconcile(mem)
            self.assertEqual([(a['id'], a['status'], a.get('answered')) for a in mem['asks']],
                             [('A1', 'answered', 'C8'), ('A2', 'answered', 'R4'), ('A3', 'open', None)])

    def test_e6_the_finish_phase_is_stated_by_the_clock(self):
        x = self.x
        now = time.time()
        with patch.object(x, 'finish_start', return_value=now + 81 * 60), patch.object(x, 'finish_window_s', return_value=45 * 60):
            line = x.finish_phase_line({'deadline': now + 126 * 60})
            self.assertIn(time.strftime('%H:%M UTC', time.gmtime(now + 81 * 60)), line)
            self.assertIn('The harness opens it', line)
            self.assertIn('Start nothing of the finish before then', line)
            self.assertIn('opens at', x.finish_when({}))
            with patch.object(x, 'next_step', return_value='the load step'), patch.object(x, 'offers_reminder', return_value=''):
                self.assertIn('Next: the load step', x.finish_early_note({}, 'Finish runbook (start by 05:25 UTC)'))
                self.assertEqual(x.finish_early_note({}, 'P11: integrate the patch'), '')

    def test_f1_a_late_offer_is_not_shown_and_no_builder_place_is_offered_too_late(self):
        x = self.x
        now = time.time()
        rows = [{'id': 'C1', 'title': 'Split-KV decode', 'field': 'kernel', 'signal': 'map.decode', 'gain': [4, 8], 'from': 'M1'},
                {'id': 'C2', 'title': 'Late one', 'field': 'kernel', 'signal': 'map.decode', 'gain': [9, 20], 'from': 'M1', 'status': 'late',
                 'late': '40 min before the finish phase'},
                {'id': 'C3', 'title': 'Stale one', 'field': 'cache', 'signal': 'map.thrash', 'gain': [3, 6], 'from': 'M1',
                 'stale': 'priced on M1 (load 16); the agent serves load 20 on M18 now'}]
        with patch.object(x, 'offers', return_value=rows), patch.object(x, 'bench_shows', return_value=True), \
                patch.object(x, 'bench_alive', return_value=False), patch.object(x, 'line', return_value={'slots_free': 2}), \
                patch.object(x, 'readings_reminder', return_value=''), patch.object(x, 'finish_window_s', return_value=1800):
            mem = x.load()
            self.assertEqual([o['id'] for o in x.offers_open(mem)[0]], ['C1', 'C3'])
            self.assertEqual(sorted(o['id'] for o in x.live_offers(mem)[0]), ['C1', 'C3'])
            with patch.object(x, 'finish_start', return_value=now + 4 * 3600):
                text = x.offers_reminder(mem)
                self.assertIn('builder place(s) are free', text)
                self.assertIn('stale: priced on M1', text)
                self.assertNotIn('C2', text)
            with patch.object(x, 'finish_start', return_value=now + 30 * 60):
                text = x.offers_reminder(mem)
                self.assertNotIn('are free', text, 'builder places offered with less time left than an offer needs')
                self.assertIn('opens at', text)
            self.assertIn('LATE: 40 min', x.offer_line({**rows[1], 'route': 'single', 'metric': 'm', 'target': '>=2'}, mem))

    def test_f2_taking_or_ranking_with_no_loop_open_opens_one(self):
        x = self.x
        with x.memory() as mem:
            mem['measurements'] = [{'id': 'M6', 't': 1.0, 'engine': 'e', 'point': None, 'seed': 7, 'window_s': 900, 'income': 70.0,
                                    'gate': 1, 'serve': 's', 'load': 16, 'kind': 'config'}]
            loop = x.loop_for_take(mem, 'P5', 'M6', 'map.thrash', 'map.thrash in M6, which C10 acts on')
            self.assertEqual((loop['id'], loop['first'], loop['from'], loop['signal']), ('L1', 'P5', 'M6', 'map.thrash'))
            self.assertIsNone(x.loop_for_take(mem, 'P6', 'M6', 'map.decode', 'x'), 'a second loop opened while one is open')
            loop['closed'] = 'M7'
            self.assertEqual(x.loop_for_take(mem, 'P6', 'M99', None, 'x')['from'], 'M6', 'a run not in the record was cited')

    def test_f2_an_ask_a_taken_offer_answers_is_closed(self):
        x = self.x
        with x.memory() as mem:
            mem['asks'] = [{'id': 'A2', 'text': 'host tier', 'status': 'open', 't': 1.0}]
            mem['offers'] = [{'id': 'C10', 'answers': 'A2', 'status': 'staged'}]
            mem['offers_taken'] = {'C10': 'P15'}
        with patch.object(x, 'offers', return_value=[]), x.memory() as mem:
            x.reconcile(mem)
            self.assertEqual((mem['asks'][0]['status'], mem['asks'][0]['answered']), ('answered', 'C10'))

    def test_f3_loop_minutes_and_the_stall_leave_the_pause_out(self):
        loops = module(HERE / 'skills/serving-plan/loops.py', 'loops_pauses')
        sp = module(HERE / 'skills/serving-plan/search_policy.py', 'search_policy_pauses')
        began = 1_000_000.0
        run = lambda i, t, income, kind='engine': {'id': f'M{i}', 't': began + t, 'seed': 7, 'window_s': 900, 'income': income,  # noqa: E731
                                                   'gate': 1, 'kind': kind, 'point': 'P1'}
        mem = {'began': began, 'measurements': [run(1, 600, 10.0, 'first'), run(2, 3600, 12.0), run(3, 36000 + 10440, 15.0)]}
        pause = [(began + 12000, began + 12000 + 10440)]                    # 174 min
        with_pause = loops.metrics(mem, pauses=pause)
        raw = loops.metrics(mem, pauses=[])
        self.assertAlmostEqual(raw['minutes'] - with_pause['minutes'], 174.0, places=1)
        self.assertEqual(with_pause['minutes'], 600.0)
        self.assertAlmostEqual(with_pause['loops'][1]['minutes'], raw['loops'][1]['minutes'] - 174.0, places=1)
        self.assertEqual(loops.wall_at(began, 13000, pause), began + 13000 + 10440)
        self.assertEqual(loops.wall_at(began, 100, pause), began + 100)
        # the stall: 50 min since the last result on the clock, 10 of them outside the pause, is no stall
        memory = {'measurements': [{'id': 'M2', 't': began, 'gate': 1, 'income': 1.0}], 'active': 'P1',
                  'points': {'P1': {'layer': 'kernel', 'title': 't'}}}
        with patch.object(sp, 'tests', return_value=[]), patch.object(sp, 'waiting', return_value=[]):
            self.assertEqual(sp.decide(memory, {}, began + 3000, pauses=[])['action'], 'redirect')
            self.assertEqual(sp.decide(memory, {}, began + 3000, pauses=[(began + 600, began + 3000)])['action'], 'continue')
            logs = self.root / 'logs'
            logs.mkdir()
            (logs / 'pauses.json').write_text(json.dumps([{'from': began + 600, 'to': began + 3000}]))
            with patch.dict(os.environ, {'AGENT_LOGS': str(logs)}):
                self.assertEqual(sp.decide(memory, {}, began + 3000)['action'], 'continue', 'the runner\'s pauses were not read')
                self.assertEqual(loops.paused_intervals(), [(began + 600, began + 3000)])

    def subagent_session(self, aid, entries):
        d = self.root / 'agent-logs' / 'claude' / 'projects' / '-workspace' / 'sess' / 'subagents'
        d.mkdir(parents=True, exist_ok=True)
        (d / f'agent-{aid}.jsonl').write_text('\n'.join(json.dumps(e) for e in entries) + '\n')

    def sub(self, *argv, text=''):
        x = self.x
        x.BRIEFS = x.STORE / 'briefs'
        ns = argparse.Namespace(action=argv[0], id=argv[1] if len(argv) > 1 else None, by=None, what=None, designs=None, why=None)
        it = iter(argv[2:])
        for k in it:
            setattr(ns, k.lstrip('-'), next(it))
        out = io.StringIO()
        with patch('sys.stdin', io.StringIO(text)), contextlib.redirect_stdout(out):
            x.cmd_subagent(ns)
        return out.getvalue()

    def test_l5_a_subagent_lost_to_the_usage_limit_is_told_until_relaunched_or_set_aside(self):
        """A subagent lost to the usage limit with a task still queued is told after a resume, until it is relaunched or
        set aside."""
        x = self.x
        x.HARNESS_PIDFILE = self.root / 'no-harness.pid'
        self.sub('start', 'a7887', '--by', 'kda', '--what', 'kda: faster W4A16 prefill MoE kernel', text='MODE: integrate ... P6 ...')
        self.subagent_session('a7887', [{'type': 'assistant', 'message': {'content': [{'type': 'tool_use', 'name': 'Bash'}]}}])
        with x.memory() as mem:
            self.assertEqual(x.lost_work_notice(mem), '', 'a working subagent was called lost')
        self.sub('message', 'a7887', text='second task: decode-shape Marlin sweep')
        self.subagent_session('a7887', [{'type': 'assistant', 'isApiErrorMessage': True,
                                         'message': {'content': [{'type': 'text', 'text': "You've hit your weekly limit"}]}}])
        with x.memory() as mem:
            note = x.lost_work_notice(mem)
            self.assertTrue(note.startswith('Lost subagents (1)'), note)
            self.assertIn("weekly limit", note)
            self.assertIn('second task: decode-shape Marlin sweep', note)
            self.assertIn('agent-a7887.md', note)
            self.assertIn('subagent_type="kda"', note)
            self.assertIn('explore subagent abandon a7887', note)
            self.assertEqual(x.lost_work_notice(mem), '', 'said again at once')
            self.assertTrue(x.lost_work_notice(mem, now=time.time() + x.LOST_TELL_S + 1), 'not said again on its cadence')
        self.assertTrue((x.BRIEFS / 'agent-a7887.md').is_file())
        self.sub('start', 'b9999', '--by', 'kda', '--what', 'kda: faster W4A16 prefill MoE kernel', text='Read the brief')
        with x.memory() as mem:
            self.assertEqual(mem['subagents']['a7887']['status'], 'relaunched')
            self.assertEqual(x.lost_work(mem), [])
        # set aside instead
        self.sub('start', 'c1', '--by', 'general-purpose', '--what', 'review P6', text='review')
        self.subagent_session('c1', [{'type': 'assistant', 'error': 'rate_limit', 'message': {'content': []}}])
        with x.memory() as mem:
            x.subagent_liveness(mem)
            self.assertEqual([k for k, _ in x.lost_work(mem)], ['c1'])
        self.assertIn('set aside', self.sub('abandon', 'c1', '--why', 'the review was done by hand'))
        with x.memory() as mem:
            self.assertEqual(x.lost_work(mem), [])

    def test_l5_a_resume_lists_every_subagent_lost_across_the_pause(self):
        x = self.x
        x.HARNESS_PIDFILE = self.root / 'harness.pid'
        self.sub('start', 'a1', '--by', 'kda', '--what', 'kernel', text='k')
        self.sub('start', 'a2', '--by', 'sglang-engineer', '--what', 'Build P6', text='P6')
        self.sub('stop', 'a2')                                          # reported before the pause
        with x.memory() as mem:
            mem['subagents']['a1']['t'] -= 100
        x.HARNESS_PIDFILE.write_text('1')                               # the harness started again (a resume)
        with x.memory() as mem:
            note = x.lost_work_notice(mem)
        self.assertIn('kda "kernel"', note)
        self.assertIn('the harness restarted', note)
        self.assertNotIn('Build P6', note, 'a subagent that reported was called lost')
        # the session's own restart, told by the hook, does the same
        self.sub('start', 'a3', '--by', 'kda', '--what', 'second', text='s')
        with x.memory() as mem:
            mem['subagents']['a3']['t'] -= 100
        self.sub('restart', None, '--why', 'a session resume')
        with x.memory() as mem:
            self.assertEqual(mem['subagents']['a3']['status'], 'lost')

    def test_l5_a_builder_started_before_its_registration_is_started(self):
        """A builder started shortly before `explore build` registers it, without the brief's path in its prompt,
        counts as started."""
        x = self.x
        p = self.add('Decode under prefill', 'scheduler')
        self.sub('start', 'aa01', '--by', 'sglang-engineer', '--what', 'C7 Part 0', text=f'Design {p} = offer C7')
        with x.memory() as mem:
            mem['builders'] = {p: {'by': 'sglang-engineer', 'worktree': '', 'brief': 'b', 'patch': 'p', 't': time.time() + 23,
                                   'status': 'building'}}
            self.assertIsNone(x.never_started(mem, p, mem['builders'][p], now=time.time() + 3600))
            mem['builders'][p] = {'by': 'kda', 'worktree': '', 'brief': 'b', 'patch': 'p', 't': time.time() - 3600, 'status': 'building'}
            self.assertIn('never started', x.never_started(mem, p, mem['builders'][p]))
            mem['builders'][p].update(status='ended', lost='it never started')
            self.assertEqual([k for k, _ in x.lost_work(mem)], [p])
        self.sub('abandon', p, '--why', 'superseded by P6')
        with x.memory() as mem:
            self.assertEqual(x.lost_work(mem), [])


class HookRegressions(unittest.TestCase):
    def test_subagent_context_does_not_trigger_main_flush(self):
        hook = module(HERE/'hooks.py', 'hook_regression')
        with tempfile.TemporaryDirectory() as tmp:
            transcript = Path(tmp)/'transcript.jsonl'
            transcript.write_text('\n'.join(json.dumps(e) for e in [
                {'message': {'usage': {'input_tokens': 100, 'cache_read_input_tokens': 50}}},
                {'parent_tool_use_id': 'child', 'message': {'usage': {'input_tokens': 900000}}},
            ]))
            self.assertEqual(hook.context_tokens({'transcript_path': str(transcript)}, {}), 150)

    def test_a_command_that_only_waits_for_a_clock_time_is_told_apart(self):
        """A command that only waits for a clock time (e.g. `while [ $(date +%s) -lt $END ]; do sleep 60; done` before a
        finish phase) idles the agent; the pre-tool-use hook refuses it. Waits that name what they wait for stay
        allowed."""
        hook = module(HERE/'hooks.py', 'hook_regression')
        timers = ('END=1794297047; while [ $(date +%s) -lt $END ]; do sleep 60; done; echo "FINISH PHASE $(date -u)"',
                  'for i in $(seq 1 60); do sleep 20; done', 'sleep 900', 'N=0; while [ $N -lt 9 ]; do N=$((N+1)); sleep 60; done')
        for c in timers:
            self.assertTrue(hook.timer_only('bash', {'command': c}), c)
            self.assertTrue(hook.timer_only('Bash', {'command': c, 'run_in_background': True}), c)
        for c in ('sleep 30', 'while ! curl -sf http://127.0.0.1:8000/v1/models; do sleep 5; done',
                  'while kill -0 $PID 2>/dev/null; do sleep 1; done', 'sleep 600; cat out.log',
                  'explore gpu --wait --by kda --minutes 10 -- sleep 300', 'bash run_traffic.sh c4 4 900 7',
                  # the GPU empty for two minutes, after another user's job; and a file to appear
                  'n=0; until [ $n -ge 8 ]; do if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; '
                  'then n=$((n+1)); else n=0; fi; sleep 15; done; date -u +%T; echo "GPU empty for 2 min"',
                  'until [ -f /workspace/runs/M9/result.json ]; do sleep 30; done', 'while ! test -s out.log; do sleep 5; done',
                  'while [ "`pgrep -c sglang`" -gt 0 ]; do sleep 2; done'):
            self.assertFalse(hook.timer_only('bash', {'command': c}), c)
        self.assertFalse(hook.timer_only('job_output', {'job_id': 'x', 'wait': True}))

    def test_a_stopped_proof_is_not_a_verdict_and_an_engine_change_names_its_builder(self):
        """A proof stopped before it finished (exit 143) is no failed proof; and an engine change the main agent makes
        under a config design is matched to the one builder whose patch touches its files."""
        x = module(SOURCE, 'explore_proofs')
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patch_file = Path(tmp.name) / 'P11.patch'
        patch_file.write_text('diff --git a/python/a.py b/python/a.py\n+x\ndiff --git a/python/b.py b/python/b.py\n+y\n')
        digest = x.patch_digest(patch_file)
        mem = {'builders': {'P11': {'status': 'building', 'by': 'e', 'patch': str(patch_file), 't': 1.0}}}
        b = mem['builders']['P11']
        b['proofs'] = [{'t': 2.0, 'patch': digest, 'passed': False, 'stopped': True,
                        'why': 'it was stopped before it finished (exit 143), which says nothing about the patch'}]
        ok, why = x.proven(mem, 'P11')
        self.assertFalse(ok)
        self.assertIn('stopped before they finished', why)
        self.assertNotIn('did not pass', why)
        b['proofs'].insert(0, {'t': 1.5, 'patch': digest, 'passed': False, 'why': 'it exited 1'})
        self.assertIn('did not pass (it exited 1)', x.proven(mem, 'P11')[1])       # a real failure stays the verdict
        self.assertEqual(x.patch_owner(mem, ['python/a.py']), 'P11')
        self.assertEqual(x.patch_owner(mem, ['python/a.py', 'python/c.py']), None)   # a file the patch does not touch
        mem['builders']['P12'] = {'patch': str(patch_file)}
        self.assertEqual(x.patch_owner(mem, ['python/a.py']), None)                  # two patches: not for the hook to pick
        # Whose a GPU process is, only the runner can say: nvidia-smi in the sandbox gives host pids for its own too.
        x.AGENT_LOGS = Path(tmp.name)
        rows = '4159030, 49227\n4165641, 29836\n'           # another user's job, and the agent's own server
        with patch.object(x.subprocess, 'run', return_value=argparse.Namespace(stdout=rows)):
            self.assertEqual(x.foreign_gpu_processes(), [])                          # no note: nobody else's
            (x.AGENT_LOGS / 'host-note.md').write_text("At 09:39 UTC another job's process came onto this engagement's "
                                                        "GPU: pid 4159030 (57876 MiB): /home/u/env/bin/python -u x. It runs ...")
            self.assertEqual(x.foreign_gpu_processes(), ['pid 4159030 (49227 MiB)'])
            (x.AGENT_LOGS / 'host-note.md').write_text("At 09:58 UTC the other job's process left this engagement's GPU.")
            self.assertEqual(x.foreign_gpu_processes(), [])

    def test_a_benchmark_with_every_gpu_hidden_is_not_a_gpu_benchmark(self):
        """A benchmark with every GPU hidden (e.g. a CPU benchmark under CUDA_VISIBLE_DEVICES=) needs no GPU window."""
        hook = module(HERE/'hooks.py', 'hook_regression')
        cpu = ("for be in python rust; do (CUDA_VISIBLE_DEVICES= SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=$be timeout 900 python3 "
               "/ref/sglang/test/registered/unit/mem_cache/test_unified_radix_cache_bench.py --bench > b_$be.log 2>&1 &) ; done")
        self.assertFalse(hook.unreserved_benchmark(cpu))
        self.assertFalse(hook.unreserved_benchmark('export CUDA_VISIBLE_DEVICES=-1; python3 tune_x.py'))
        self.assertTrue(hook.unreserved_benchmark('CUDA_VISIBLE_DEVICES= python3 a_bench.py; python3 b_bench.py'))
        self.assertTrue(hook.unreserved_benchmark('CUDA_VISIBLE_DEVICES=0 python3 bench_x.py'))
        # writing a window script is not running it
        script = "cat > w.sh <<'EOF'\ntimeout 480 python3 bench_p11_fold.py\nEOF\nchmod +x w.sh"
        self.assertFalse(hook.unreserved_benchmark(script))
        self.assertTrue(hook.unreserved_benchmark(script + '\npython3 bench_p11_fold.py'))
        # asking a profiler for its help or version starts no GPU job
        self.assertFalse(hook.unreserved_benchmark('roofline kernel --help 2>&1 | head -40'))
        self.assertFalse(hook.unreserved_benchmark('which ncu nsys; ncu --version 2>&1 | head -3'))
        self.assertTrue(hook.unreserved_benchmark('ncu --version; ncu -o p python3 x.py'))
        # a device index this machine does not have hides the GPU too (e.g. CUDA_VISIBLE_DEVICES=9)
        hook._GPUS[:] = [1]
        self.assertFalse(hook.unreserved_benchmark('CUDA_VISIBLE_DEVICES=9 timeout 900 python3 walkbench.py rust lru'))
        self.assertTrue(hook.unreserved_benchmark('CUDA_VISIBLE_DEVICES=0 python3 walkbench.py rust lru'))
        hook._GPUS[:] = [None]
        self.assertTrue(hook.unreserved_benchmark('CUDA_VISIBLE_DEVICES=9 python3 walkbench.py rust lru'))
        # the script's name, not its directory (e.g. a trace reader under /workspace/bench/)
        self.assertFalse(hook.unreserved_benchmark('python3 /workspace/bench/p15/p15_trace.py kda.trace.json.gz'))
        self.assertTrue(hook.unreserved_benchmark('python3 /workspace/bench/p15/bench_decode.py'))

    def test_only_a_loops_own_sleeps_repeat_with_it(self):
        """A port check that breaks early, then a relaunch, is no 2m30s wait: only a loop's own sleeps repeat."""
        hook = module(HERE/'hooks.py', 'hook_regression')
        relaunch = ("kill -TERM -- -$(cat /tmp/server.pid); for i in $(seq 1 30); do ss -ltn 'sport = :8000' | grep -q LISTEN || break; "
                    "sleep 1; done; sleep 2; nvidia-smi\nsetsid bash -c 'exec bash serve.sh' > /tmp/server.log 2>&1 &\nsleep 2; echo ok")
        self.assertEqual(hook.call_wait('Bash', {'command': relaunch}), 34)
        self.assertEqual(hook.call_wait('Bash', {'command': 'for i in $(seq 1 60); do sleep 20; done'}), 1200)
        self.assertEqual(hook.call_wait('Bash', {'command': 'sleep 3; for i in {1..10}; do sleep 2; done'}), 23)
        # what the command puts in the background returns at once (e.g. a GPU-clear watcher is no 1h00m wait)
        watcher = ("touch /tmp/m0; (for i in $(seq 1 240); do n=$(nvidia-smi | grep -c 773236); [ \"$n\" = 0 ] && break; "
                   "sleep 15; done) > /dev/null 2>&1 &\necho started")
        self.assertEqual(hook.call_wait('Bash', {'command': watcher}), 0)
        self.assertEqual(hook.call_wait('Bash', {'command': '(sleep 600) & wait'}), 600)
        self.assertEqual(hook.call_wait('Bash', {'command': '(for i in $(seq 1 30); do sleep 10; done; echo x) && echo y'}), 300)
        # a Monitor runs beside the agent and notifies it: no wait, and not a poll
        monitor = {'command': 'until [ $(grep -c "Prefill batch" /tmp/server.log 2>/dev/null) -gt 200 ]; do sleep 10; done; echo flowing'}
        self.assertEqual(hook.call_wait('Monitor', monitor), 0)
        self.assertEqual(hook.call_wait('Bash', monitor), 10)

    def test_benchmark_wrapper_and_plan_permissions(self):
        hook = module(HERE/'hooks.py', 'hook_regression')
        self.assertTrue(hook.unreserved_benchmark('nohup python3 bench_attention.py --B 8 > /tmp/out &'))
        self.assertFalse(hook.unreserved_benchmark('explore gpu --by kda -- python3 bench_attention.py'))
        self.assertFalse(hook.changes_plan('explore now | head'))
        self.assertTrue(hook.changes_plan('explore archive P3'))
        self.assertTrue(hook.changes_plan('explore reopen P3 --why evidence'))

    def test_host_note_is_delivered_once_beside_the_operator_note(self):
        hook = module(HERE/'hooks.py', 'hook_regression')
        with tempfile.TemporaryDirectory() as tmp:
            old = os.environ.get('AGENT_LOGS')
            os.environ['AGENT_LOGS'] = tmp
            try:
                st = {}
                self.assertIsNone(hook.operator_note(st))
                (Path(tmp)/'host-note.md').write_text("At 20:07 UTC another job's process came onto this engagement's GPU")
                note = hook.operator_note(st)
                self.assertIn('measured on the host', note)
                self.assertIn('another job', note)
                self.assertIsNone(hook.operator_note(st))          # once
                (Path(tmp)/'operator-note.md').write_text('carry on')
                (Path(tmp)/'host-note.md').write_text("At 20:22 UTC the other job's process left")
                both = hook.operator_note(st)
                self.assertIn('note from the operator', both)
                self.assertIn('20:22', both)                        # a new episode is a new note
            finally:
                if old is None:
                    os.environ.pop('AGENT_LOGS', None)
                else:
                    os.environ['AGENT_LOGS'] = old


    def test_an_early_finish_is_sent_back_to_revisits_then_to_the_designer(self):
        """No early stop. Untested designs, then designs that failed for a reason a new
        attempt can fix, then new designs from the designer, every time, until the last few percent of the budget."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'bin').mkdir()
            (root / 'logs').mkdir()
            revisit = root / 'revisit.txt'
            fake = root / 'bin' / 'explore'
            fake.write_text(f'#!/bin/sh\n[ "$1" = revisit ] && cat {revisit}\nexit 0\n')
            fake.chmod(0o755)
            env = {**os.environ, 'PATH': f"{root/'bin'}:{os.environ['PATH']}", 'AGENT_LOGS': str(root / 'logs'),
                   'TASK_WORKDIR': str(root), 'TASK_DONE_CMD': 'true', 'TASK_DEADLINE': str(int(time.time()) + 4 * 3600),
                   'AGENT_CONFIG': '{"finish_gate": true, "finish_gate_fraction": 0.05}'}
            (root / 'logs' / 'hooks-state.json').write_text(json.dumps({'checkpoints': [], 'start': time.time() - 8 * 3600}))
            stop = lambda: subprocess.run([sys.executable, str(HERE / 'hooks.py'), 'stop'], env=env, capture_output=True,
                                          text=True, stdin=subprocess.DEVNULL).stdout
            revisit.write_text('P16 [cache] Publish the state: M17 broke the server and nobody has debugged it.\n')
            out = stop()
            self.assertIn('"block"', out)
            self.assertIn('does not refute them', out)
            self.assertIn('P16', out)
            revisit.write_text('')
            first, again = stop(), stop()
            self.assertIn('"block"', first)
            self.assertIn('margin', first.lower())
            self.assertIn('designer', again)
            self.assertNotIn('margin', again.lower())                       # the questions once, the designer every time
            env['TASK_DEADLINE'] = str(int(time.time()) + 600)               # the last few percent: the finish is taken
            self.assertNotIn('"block"', stop())


class TrajectoryRegressions(unittest.TestCase):
    def test_child_activity_is_identified_and_does_not_poison_main_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            events = [
                {'type': 'assistant', 'parent_tool_use_id': 'call', 'agent_id': 'kernel', 'subagent_type': 'kda',
                 'message': {'content': [{'type': 'text', 'text': 'testing the kernel'}]}},
                {'type': 'result', 'parent_tool_use_id': 'call', 'is_error': True, 'result': 'child failed'},
            ]
            result = subprocess.run([sys.executable, str(HERE.parent/'_lib/cli/claude-code/activity.py')],
                                    input='\n'.join(json.dumps(e) for e in events), capture_output=True, text=True,
                                    env={**os.environ, 'AGENT_LOGS': tmp})
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('[kda:kernel]', result.stdout)
            self.assertFalse((Path(tmp)/'session-error.txt').exists())
            self.assertEqual(len((Path(tmp)/'transcript.jsonl').read_text().splitlines()), 2)

    def test_final_batch_member_still_gets_review_evidence(self):
        repo = HERE.parents[1]
        if not (repo / 'evaluation_results/run_comparison.py').is_file():
            self.skipTest('evaluation_results/run_comparison.py is internal-only')
        sys.path.insert(0, str(repo/'evaluation_results'))
        self.addCleanup(sys.path.pop, 0)
        batch = module(repo/'evaluation_results/run_comparison.py', 'batch_regression')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = root/'key'
            key.write_text('test-only')
            complete = argparse.Namespace(pid=123, poll=lambda: 0, returncode=0)
            with patch.object(batch, 'REPO', root), patch.object(batch, 'LOGS', root/'logs'), \
                 patch.object(batch, 'KEY_FILE', key), patch.object(batch, 'HF_FILE', key), \
                 patch.object(batch.free_gpus, 'free_gpus', return_value=['GPU1', 'GPU2']), \
                 patch.object(batch.subprocess, 'Popen', return_value=complete), \
                 patch.object(batch.subprocess, 'run') as run, patch.object(batch.signal, 'signal'), \
                 patch.object(batch.time, 'sleep'), \
                 patch.object(sys, 'argv', ['batch', '--prefix', 'evo-test', '--repeats', '1', '--arms', 's800-full', '--tasks', 'a,b']):
                batch.main()
            reviews = [call.args[0] for call in run.call_args_list if str(call.args[0][1]).endswith('review_run.py')]
            self.assertEqual(len(reviews), 2)
            self.assertEqual(len({cmd[2] for cmd in reviews}), 2)

    def test_stopping_batch_does_not_signal_runner_twice(self):
        repo = HERE.parents[1]
        sys.path.insert(0, str(repo))
        self.addCleanup(sys.path.pop, 0)
        stop = module(repo/'evaluation_results/evolve.py', 'stop_regression')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'run').mkdir()
            table = {100: ['python', 'run_comparison.py', '--prefix', 'batch'], 200: ['python', 'runner/run.py', 'run']}
            alive = [True]
            def runners(run, table=None):
                return [200] if table is not None or alive[0] else []
            def wait_for(*args):
                alive[0] = False
                return []
            original = Path.read_text
            def read(path, *args, **kwargs):
                return '200 (runner) S 100 0 0' if str(path) == '/proc/200/stat' else original(path, *args, **kwargs)
            with patch.object(stop, 'RUNS', root), patch.object(stop, 'targets', return_value=['run']), \
                 patch.object(stop, 'processes', return_value=table), patch.object(stop, 'runners', side_effect=runners), \
                 patch.object(stop, 'state_of', return_value='agent'), patch.object(stop, 'containers', return_value=[]), \
                 patch.object(stop, 'wait_for', side_effect=wait_for), patch.object(stop, 'record_of', return_value={'phase': 'done'}), \
                 patch.object(stop, 'gpu_state', return_value=[]), patch.object(stop.time, 'sleep'), \
                 patch.object(stop.subprocess, 'run'), patch.object(Path, 'read_text', read), patch.object(stop.os, 'kill') as kill:
                self.assertEqual(stop.cmd_kill(argparse.Namespace(prefix='batch', force=False)), 0)
            self.assertEqual([call.args[0] for call in kill.call_args_list], [100])

    def test_review_sees_archived_evidence(self):
        repo = HERE.parents[1]
        sys.path.insert(0, str(repo/'evaluation_results'))
        self.addCleanup(sys.path.pop, 0)
        review = module(repo/'evaluation_results/review_run.py', 'review_regression')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = root/'run/files/workspace/explore'
            (store/'archive').mkdir(parents=True)
            (store/'memory.json').write_text(json.dumps({'points': {}, 'records': []}))
            (store/'archive/P1.json').write_text(json.dumps({'id': 'P1', 'design': {'status': 'rejected'},
                                                         'records': [{'id': 'X1', 'text': 'failure evidence'}]}))
            with patch.object(review, 'RUNS', root):
                memory = review.memory_of('run')
            self.assertEqual(memory['points']['P1']['status'], 'rejected')
            self.assertEqual(memory['records'][0]['text'], 'failure evidence')

    def test_review_counts_only_excuses(self):
        """A gate's own refusals (research first, a second attempt) are not giving up on time or risk, and an infeasible
        closure on a cited failure is not a closure on reasoning."""
        repo = HERE.parents[1]
        sys.path.insert(0, str(repo/'evaluation_results'))
        self.addCleanup(sys.path.pop, 0)
        review = module(repo/'evaluation_results/review_run.py', 'review_excuse')
        self.assertFalse(review.is_excuse({'what': 'work', 'text': 'research first'}))
        self.assertFalse(review.is_excuse({'what': 'this closure', 'text': 'M3 lpm $42 vs fcfs, primers 29% of request time'}))
        self.assertTrue(review.is_excuse({'what': 'this closure', 'text': 'not enough time to build it'}))
        self.assertFalse(review.is_excuse({'what': 'this closure', 'text': 'not enough time', 'kind': 'rule'}))
        self.assertTrue(review.is_excuse({'what': 'this closure', 'text': 'x', 'kind': 'excuse'}))

    def test_review_give_up_needs_a_decision(self):
        """A task such as "review the engine patch for anything that could be considered risky" is not giving up on time
        or risk: giving up needs a decision."""
        repo = HERE.parents[1]
        sys.path.insert(0, str(repo/'evaluation_results'))
        self.addCleanup(sys.path.pop, 0)
        review = module(repo/'evaluation_results/review_run.py', 'review_give_up')
        def hits(text):
            return [f for f in review.GIVE_UP.finditer(text) if review.DROPS.search(review.sentence(text, f))]
        self.assertEqual(hits("Let me review the engine patch for anything that could be considered risky, e.g. the guard."), [])
        self.assertTrue(hits("The kernel rewrite is too risky with 2 hours left, so I will stick with the flags."))
        self.assertEqual(hits("The kernel is risky. Next I measure it at c=8 and keep going."), [])

    def test_tuned_kernel_configs_are_engine(self):
        """Tuned MoE tiles loaded through SGLANG_MOE_CONFIG_DIR are an engine change; otherwise the gate would refuse
        their design's runs as not built and the review would call it never tested."""
        x = module(SOURCE, 'explore_kernel_cfg')
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d)/'moe'
            cfg.mkdir()
            (cfg/'E=256,N=512,device_name=NVIDIA_H200_NVL.json').write_text('{"1": {"BLOCK_SIZE_M": 16}}')
            cmd = f'python3 -m sglang.launch_server --model m\nSGLANG_MOE_CONFIG_DIR={cfg}'
            first = x.kernel_configs(cmd)
            self.assertTrue(first)
            self.assertEqual(x.kernel_configs('python3 -m sglang.launch_server --model m\nSGLANG_X=1'), '')
            (cfg/'E=256,N=512,device_name=NVIDIA_H200_NVL.json').write_text('{"1": {"BLOCK_SIZE_M": 32}}')
            self.assertNotEqual(x.kernel_configs(cmd), first)

    def test_kernel_signal_names_its_stage(self):
        """A kernel signal names its stage: a prefill attention design declaring kernel.attention is not pinned to the
        decode stage, where a run whose only profile is of prefill would have no value to compare with."""
        x = module(SOURCE, 'explore_signal_stage')
        self.assertEqual(x.signal_stage('kernel.attention', {'title': 'Prefill attention kernel', 'mechanism': 'FA3 varlen'}),
                         ('kernel.attention', 'prefill'))
        self.assertEqual(x.signal_stage('kernel.attention', {'title': 'Verify attention for decode'}), ('kernel.attention', 'decode'))
        self.assertEqual(x.signal_stage('kernel.attention@prefill'), ('kernel.attention', 'prefill'))
        self.assertEqual(x.signal_stage('run.cache_hit', {'title': 'prefill'}), ('run.cache_hit', None))
        self.assertEqual(x.design_gap({'title': 't', 'signal': {'id': 'kernel.attention', 'stage': 'prefill'}}), 'cold_prefill')

    def test_load_ladder_and_heaviest_seed(self):
        """A load is not shipped untested around it (e.g. 16 lanes, no run at 12 or 14). A ladder names what is missing:
        a lower and a higher load on the best run's seed, and its load on the heaviest dev seed."""
        x = module(SOURCE, 'explore_ladder')
        run = lambda mid, load, seed, inc, eng='e2': {'id': mid, 'engine': eng, 'serve': 's', 'launch': 'L', 'load': load,
                                                      'seed': seed, 'income': inc, 'gate': 1}
        mem = {'measurements': [run('M1', 16, 1, 52.0), run('M2', 16, 7, 45.0), run('M3', 16, 8, 49.0), run('M4', 20, 1, 47.9)]}
        self.assertEqual(x.heaviest_seed(mem), 7)
        gaps = x.ladder_gaps(mem, mem['measurements'][0])
        self.assertEqual([(g[0], g[1]) for g in gaps], [(12.0, 1)])      # higher (20) and the heaviest seed are in
        mem['measurements'].append(run('M5', 12, 1, 50.5))
        self.assertEqual(x.ladder_gaps(mem, mem['measurements'][0]), [])

    def test_profile_windows_merge(self):
        """Several profile windows merge, step-weighted, into the summary the design manager reads first."""
        pt = module(HERE / 'skills' / 'serving-measurement' / 'profile-traffic', 'profile_traffic_merge')
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            for i, (steps, attn) in enumerate(((10, 20.0), (30, 40.0)), 1):
                (out / f'w{i}').mkdir()
                (out / f'w{i}' / 'prefill.trace.summary.json').write_text(json.dumps(
                    {'stage': {'prefill': {'step_ms_p50': attn * 2, 'steps': steps}}, 'family_ms': {'attention': attn},
                     'steps': steps, 'busy_share': 0.9}))
            merged = pt.merge_summaries([out / 'w1', out / 'w2'], out)
            summ = json.loads((out / 'prefill.trace.summary.json').read_text())
            self.assertIn('prefill', merged)
            self.assertAlmostEqual(summ['family_ms']['attention'], 35.0)
            self.assertEqual(summ['steps'], 40)
            self.assertEqual(summ['stage']['prefill']['steps'], 40)

    def test_enabler_priced_on_what_it_unlocks(self):
        """An enabler is priced on what it unlocks: freeing the verify scratch buys draft depth, not just KV tokens."""
        x = module(SOURCE, 'explore_unlocks')
        mem = {'measurements': [{'id': 'M1', 'hw': {'phases': {'prefill': {'share': 0.3}, 'decode': {'share': 0.7}}},
                                 'map': {'share': {g: 0.0 for g in x.GAPS} | {'thrash': 0.02}, 'halved': {g: 0.0 for g in x.GAPS} | {'thrash': 0.01}}}],
               'points': {'P1': {'layer': 'cache', 'gap': 'thrash', 'status': 'open', 'title': 'free the verify scratch',
                                 'unlocks': 'P2; draft depth', 'gain': [1, 5]},
                          'P2': {'layer': 'speculative', 'gap': 'decode', 'status': 'open', 'title': 'deeper draft', 'gain': [5, 10]}}}
        own = x.measured_bound(mem, mem['points']['P1'])
        self.assertAlmostEqual(own[2], 0.01)

    def test_reprice_when_the_load_moves(self):
        """A design priced at one load (e.g. 4 lanes, 0% capacity loss) is re-priced when the load moves (e.g. to 6)."""
        x = module(SOURCE, 'explore_reprice')
        run = lambda mid, load, loss: {'id': mid, 'engine': 'e1', 'load': load, 'income': 40.0, 'gate': 1, 'serve': 's',
                                       'hw': {'cache': {'capacity_loss': loss}}}
        mem = {'measurements': [run('M1', 4, 0.0), run('M2', 6, 0.057)], 'stock_engine': 'e1', 'notices_pending': [],
               'points': {'P11': {'layer': 'cache', 'status': 'open', 'title': 'fold', 'gain': [10, 25],
                                  'signal': {'id': 'cache.capacity_loss', 'from': 'M1', 'value': 0.0}}}}
        with patch.object(x, 'codebook', return_value={'cache.capacity_loss': {'field': 'hw.cache.capacity_loss', 'unit': 'share'}}):
            x.reprice_notice(mem, mem['measurements'][-1])
        self.assertTrue(any('P11' in n and 'moved' in n for n in mem['notices_pending']))

    def test_builder_that_returns_without_a_patch(self):
        """A builder that comes back early from a three-hour brief without a patch is told so and stays building."""
        x = module(SOURCE, 'explore_returned')
        mem = {'builders': {'P4': {'status': 'building', 'by': 'sglang-engineer', 't': time.time() - 600,
                                   'patch': '/nonexistent/P4.patch'}}, 'notices_pending': []}
        with patch.object(x, 'journal'):
            x.note_delivery(mem, 'P4', 'sglang-engineer')
        self.assertEqual(mem['builders']['P4']['status'], 'building')
        self.assertEqual(mem['builders']['P4']['returned'], 1)
        self.assertTrue(any('without a patch' in n and 'three hours' in n for n in mem['notices_pending']))

    def test_kernel_designs_are_priced_and_unpriced_drops_noted(self):
        """Kernel designs are priced before a builder commits to one; a proposal dropped on reasoning alone is noted."""
        x = module(SOURCE, 'explore_pricing')
        self.assertTrue(x.needs_pricing({'layer': 'kernel'}))
        self.assertTrue(x.needs_pricing({'layer': 'cache', 'signal': {'id': 'kernel.attention'}}))
        self.assertFalse(x.needs_pricing({'layer': 'scheduler', 'signal': {'id': 'map.warm_wait'}}))
        mem = {}
        said = x.unpriced_drop(mem, {'id': 'I2', 'kind': 'idea'}, 'a bf16 copy of the pool is infeasible')
        self.assertIn('reasoning alone', said)
        self.assertEqual(mem['designer_notes'][0]['id'], 'I2')
        self.assertEqual(x.unpriced_drop({}, {'id': 'I3', 'kind': 'idea'}, 'F33: 98 GB at c=6'), '')

    def test_first_run_of_a_patch_checks_its_log_line(self):
        """A hook that never fired, or a patch inert in the taken branch, is no test: a first run checks its log line."""
        x = module(SOURCE, 'explore_armed')
        with tempfile.TemporaryDirectory() as d:
            report = Path(d) / 'R1.md'
            report.write_text('VERDICT: delivered\nARMED: [P15] dequant prefill path active\n')
            mem = {'records': [{'kind': 'report', 'by': 'sglang-engineer', 'design': 'P15', 'file': str(report)}]}
            m, b = {'id': 'M7', 'point': 'P15'}, {'by': 'sglang-engineer'}
            self.assertIn('never printed', x.arming_note(mem, m, b, 'boot\nDecode batch ...\n'))
            self.assertFalse(m['armed'])
            self.assertEqual(x.arming_note(mem, m, b, 'x [P15] dequant prefill path active y'), '')
            self.assertTrue(m['armed'])
            self.assertIn('no `ARMED:`', x.arming_note({'records': []}, m, b, ''))

    def test_host_bound_decode_pushes_py_spy_once(self):
        x = module(SOURCE, 'explore_host')
        m = {'id': 'M24', 'engine': 'e2', 'income': 40.0, 'gate': 1, 'serve': 's',
             'hw': {'phases': {'decode': {'gr': 92.0, 'cpu_top': 0.995, 'cpu_thread': 'sglang::schedul'}}}}
        mem = {}
        with patch.object(x, 'counted', return_value=True):
            said = x.host_bound_text(mem, m)
            self.assertIn('py-spy dump', said)
            self.assertIn('0.99 cores', said)
            self.assertEqual(x.host_bound_text(mem, m), '')
            m2 = {**m, 'engine': 'e3', 'hw': {'phases': {'decode': {'gr': 98.0, 'cpu_top': 0.4}}}}
            self.assertEqual(x.host_bound_text(mem, m2), '')

    def test_map_splits_re_prefill_by_stream(self):
        x = module(SOURCE, 'explore_forensics')
        sessions = [{'block_tokens': 1, 'requests': [
            {'stream': 0, 'base': None, 'keep': 0}, {'stream': 0, 'base': 0, 'keep': 100},
            {'stream': 1, 'base': 0, 'keep': 100}]}]
        ext = x.lost_kind({'session': 0, 'request': 1, 'input_tokens': 120}, 0, sessions)
        fork = x.lost_kind({'session': 0, 'request': 2, 'input_tokens': 120}, 60, sessions)
        self.assertEqual(ext, ('extension', 'whole'))
        self.assertEqual(fork, ('fork', 'partial'))
        m = {'map': {'thrash_tokens': 300, 'lost_by': {'extension': 100, 'fork': 200, 'whole': 1, 'partial': 2}},
             'hw': {'cache': {'infinite': 0.957, 'belady': 0.957, 'lru': 0.951, 'measured': 0.865}}}
        text = ' '.join(x.forensics_lines(m))
        self.assertIn('33% on turns that extend', text)
        self.assertIn('unexplained 8.6%', text)
        advice = x.capacity_probe_advice({}, 'P6', {'layer': 'cache'}, [{'id': 'M3', **m}])
        self.assertIn('changes only capacity', advice)
        self.assertEqual(x.capacity_probe_advice({}, 'P6', {'layer': 'scheduler'}, [{'id': 'M3', **m}]), '')

    def test_finish_is_read_from_the_command_not_its_text(self):
        h = module(HERE / 'hooks.py', 'hooks_finish')
        self.assertTrue(h.FINISH_RE.search('cd /workspace && finish -m "done"'))
        self.assertTrue(h.FINISH_RE.search('finish --message x'))
        self.assertFalse(h.FINISH_RE.search('explore now "rehearsal green; then finish -m at 10:40"'))

    def test_archive_of_configurations(self):
        x = module(SOURCE, 'explore_archive')
        run = lambda i, seed, income, engine, t, pid='P1', kind='engine': {'id': f'M{i}', 't': t, 'seed': seed, 'window_s': 900,
                                                  'income': income, 'gate': 1, 'engine': engine, 'serve': 's', 'launch': 'L',
                                                  'load': 8, 'point': pid, 'kind': kind}
        # eB was built on eA (P2's builder), eC on eB (P3's): eC is the incumbent and eB its parent, so its lineage is
        # eB and eC; eA, the grandparent, is outside it and has one child.
        mem = {'measurements': [run(1, 1, 50.0, 'eA', 1.0, 'P1', 'config'), run(2, 2, 52.0, 'eA', 2.0, 'P1', 'config'),
                                run(3, 1, 48.0, 'eB', 3.0, 'P2'), run(4, 1, 60.0, 'eC', 4.0, 'P3'), run(5, 1, 59.0, 'eC', 5.0, 'P3')],
               'points': {}, 'builders': {'P2': {'parent': 'eA', 'status': 'done'}, 'P3': {'parent': 'eB', 'status': 'done'}}}
        rows = x.configurations(mem)
        self.assertEqual(rows[0]['engine'], 'eC')
        self.assertEqual(rows[0]['seeds'], {'1': 60.0})
        self.assertEqual({c['engine']: c['children'] for c in rows}, {'eA': 1, 'eB': 1, 'eC': 0})   # built on it, not later
        self.assertEqual(x.lineage(mem, 'eC'), {'eB', 'eC'})

    def test_contract_grades_each_run_of_the_patch(self):
        """A design's contract (its signal's target, seeds, an income floor) grades each run on a changed engine."""
        x = module(SOURCE, 'explore_contract')
        self.assertEqual(x.parse_target('<=0.45'), ('<=', 0.45))
        self.assertEqual(x.parse_target('>= 3%'), ('>=', 3.0))
        self.assertIsNone(x.parse_target('0.45'))
        run = lambda i, seed, income, kind, value: {'id': f'M{i}', 't': 1000.0 + i, 'seed': seed, 'window_s': 900, 'income': income,
                                                    'gate': 1, 'engine': f'e{i}', 'serve': 's', 'load': 8, 'point': 'P5', 'kind': kind,
                                                    'signal': {'id': 'map.thrash', 'value': value}}
        p = {'layer': 'cache', 'status': 'open', 'title': 't', 'gain': [5, 10], 'signal': {'id': 'map.thrash', 'value': 0.07},
             'contract': {'signal': 'map.thrash', 'op': '<=', 'target': 0.03, 'seeds': ['1', '5'],
                          'income': {'op': '>=', 'pct': 2.0}, 'by': 'designer'}}
        mem = {'measurements': [run(1, 1, 40.0, 'config', 0.07)], 'points': {'P5': p}, 'records': [], 'journal_n': 0}
        with patch.object(x, 'journal'):
            good = run(2, 1, 42.0, 'engine', 0.02); mem['measurements'].append(good)
            self.assertIn('MET', x.contract_note(mem, good))
            low = run(3, 1, 40.5, 'engine', 0.02); mem['measurements'].append(low)
            self.assertIn('MISSED', x.contract_note(mem, low))                          # signal met, income +1.3% < +2%
            off = run(4, 7, 50.0, 'engine', 0.06); mem['measurements'].append(off)
            note = x.contract_note(mem, off)
            self.assertIn('MISSED', note); self.assertIn('not one of its seeds', note)
            self.assertIsNone(x.contract_note(mem, run(5, 1, 45.0, 'config', 0.01)))   # a flag run is not a run of the patch
        self.assertEqual(good['contract']['result'], 'met')

    def test_rejection_needs_a_run_that_showed_the_patch_running(self):
        """A code design is not rejected on runs where nothing shows its path ran: no ARMED line, no profile."""
        x = module(SOURCE, 'explore_armed')
        runs = [{'id': 'M2', 'kind': 'engine', 'gate': 1, 'income': 30.0, 'seed': 1, 'engine': 'e2', 'window_s': 900}]
        p = {'layer': 'kernel', 'status': 'active', 'title': 'k', 'gain': [5, 10], 'attempts': ['a', 'b']}
        mem = {'measurements': runs, 'points': {'P7': p}, 'retuned': {}}
        with patch.object(x, 'short_for_capacity', return_value=None), \
             patch.object(x, 'attempts_at', return_value=['a', 'b']), patch.object(x, 'profile_value', return_value=None):
            self.assertTrue(any('nothing shows its new path ran' in h for h in x.closure_holds(mem, 'P7', p, runs, True)))
            runs[0]['armed'] = True
            self.assertFalse(any('nothing shows its new path ran' in h for h in x.closure_holds(mem, 'P7', p, runs, True)))
            runs[0]['armed'] = False
            with patch.object(x, 'profile_value', return_value=(0.4, '/p')):          # roofline step found its spans
                self.assertFalse(any('nothing shows its new path ran' in h for h in x.closure_holds(mem, 'P7', p, runs, True)))

    def test_the_design_manager_lists_designs_by_id_and_does_not_rank_them(self):
        """The design manager does not rank for the agent. Open designs come in the order they were
        added, whatever their stage, layer gains, estimates or earlier engagements' priors."""
        x = module(SOURCE, 'explore_listed')
        pts = {'P10': {'layer': 'kernel', 'status': 'open', 'title': 'k', 'gain': [20, 40]},
               'P2': {'layer': 'config', 'status': 'open', 'title': 'c', 'gain': [1, 3]},
               'P5': {'layer': 'cache', 'status': 'active', 'title': 'a', 'gain': [5, 10]},
               'P7': {'layer': 'scheduler', 'status': 'closed', 'title': 'b', 'gain': [30, 60]}}
        for stage in ('config', 'engine'):
            self.assertEqual([k for k, _ in x.listed({'points': pts, 'stage': stage, 'measurements': []})], ['P2', 'P5', 'P10'])
        self.assertFalse(hasattr(x, 'ranked'))
        priors = x.layer_priors()                                                            # the shipped file still loads,
        self.assertEqual(priors['scheduler'][1], 5)                                          # with what each figure rests on

    def test_the_loop_runs_until_the_finish_phase_the_harness_measures(self):
        """The search keeps looping until the finish phase the harness measures; final validation (more seeds of one
        build) does not begin early."""
        x = module(SOURCE, 'explore_early_finish')
        now = time.time()
        run = lambda i, seed, engine: {'id': f'M{i}', 't': now - 3000 + i, 'seed': seed, 'window_s': 900, 'income': 70.0 + i, 'gate': 1,
                                       'engine': engine, 'serve': 's', 'load': 12, 'kind': 'seed'}
        mem = {'measurements': [run(1, 7, 'eA'), run(2, 7, 'eB'), run(3, 2, 'eB')], 'deadline': now + 6000, 'points': {}}
        with patch.object(x, 'seed_roles', return_value={'search': ['7'], 'held': ['1', '2', '3', '4'], 'hedge': ['1', '2', '3', '4']}), \
                patch.object(x, 'finish_start', return_value=now + 2400), patch.object(x, 'next_step', return_value='the load step'), \
                patch.object(x, 'offers_reminder', return_value='The offers: C8'):
            why = x.further_seed(mem, 'eB', 3)
            self.assertIn('has its hedge on s2', why); self.assertIn('in 40 min', why)
            self.assertEqual(x.further_seed(mem, 'eB', 7), '', 'the search seed was held')
            self.assertEqual(x.further_seed(mem, 'eA', 3), '', 'the first hedge of an engine was held')
            self.assertEqual(x.further_seed(mem, 'eB', 2), '', 'a repeat on the hedge seed is the repeat rule\'s, not this one')
            note = x.finish_early_note(mem, 'final validation of the shipped serve.sh, then REPORT.md and cleanup')
            self.assertIn('until it opens the time is for engine work', note); self.assertIn('Next: the load step', note); self.assertIn('C8', note)
            self.assertEqual(x.finish_early_note(mem, 'P11: integrate the delivered patch'), '')
        with patch.object(x, 'finish_start', return_value=now - 10):
            self.assertEqual(x.finish_early_note(mem, 'final validation'), '', 'in the finish phase the finish is the work')

    def test_a_prepared_offers_patch_is_the_next_step(self):
        """A prepared offer's delivered patch is the next step, ahead of an older load step in `explore next`."""
        x = module(SOURCE, 'explore_prepared_next')
        mem = {'measurements': [], 'points': {}, 'prepared': {'C6': {'by': 'kda'}}}
        offer = {'id': 'C6', 'field': 'kernel', 'title': 'Prefill attention on the TMA path', 'gain': [4, 9]}
        with patch.object(x, 'listed', return_value=[]), patch.object(x, 'sprint_over', return_value=(True, '')), \
                patch.object(x, 'unrun_patches', return_value=[]), patch.object(x, 'offers_open', return_value=([offer], [])), \
                patch.object(x, 'prepared_patch', return_value=Path('/workspace/patches/wip/C6.patch')), \
                patch.object(x, 'all_points', return_value={}), patch.object(x, 'load_step_plan', return_value={'anchor': 'M8'}):
            step = x.next_step(mem)
        self.assertIn("C6's patch is ready (/workspace/patches/wip/C6.patch, prepared by kda", step)
        self.assertIn('`explore take C6', step)

    def test_finish_hedge_on_paired_unseen_seeds(self):
        x = module(SOURCE, 'explore_hedge')
        run = lambda i, seed, income, engine, t: {'id': f'M{i}', 't': t, 'seed': seed, 'window_s': 900, 'income': income, 'gate': 1,
                                                  'engine': engine, 'serve': 's', 'launch': 'L', 'load': 8, 'kind': 'config'}
        deadline = 100000.0
        start = deadline - x.FINISH_WINDOW_S
        ms = [run(1, 1, 50.0, 'eA', 1.0), run(2, 1, 55.0, 'eB', 2.0), run(3, 2, 52.0, 'eB', 3.0)]
        mem = {'measurements': list(ms), 'deadline': deadline, 'points': {}}
        tuned = x.tunable
        with patch.object(x, 'dev_seeds', return_value=['1', '2', '3', '4']):
            # one finish run (the default): the top by standing, once, on a dev seed the search never used
            one = x.hedge_text(mem, x.configurations(mem))
            self.assertIn('Run it once, full window, on a fresh serve.sh on s3, a dev seed the search never used', one)
            self.assertNotIn('Top two', one)
        with patch.object(x, 'dev_seeds', return_value=['1', '2', '3', '4']), \
                patch.object(x, 'tunable', side_effect=lambda k: 2 if k == 'finish_runs_long' else tuned(k)):
            todo = x.hedge_text(mem, x.configurations(mem))
            self.assertIn('s3, s4', todo); self.assertIn('still to run', todo)
            mem['measurements'] += [run(4, 3, 40.0, 'eB', start + 10), run(5, 3, 46.0, 'eA', start + 20),
                                    run(6, 4, 41.0, 'eB', start + 30), run(7, 4, 45.0, 'eA', start + 40)]
            done = x.hedge_text(mem, x.configurations(mem))
            self.assertIn('Ship eA', done)                 # the validation-best (eB) loses on the seeds it was never tuned on
        with patch.object(x, 'dev_seeds', return_value=['1', '2']), \
                patch.object(x, 'tunable', side_effect=lambda k: 2 if k == 'finish_runs_long' else tuned(k)):
            self.assertIn('used least', x.hedge_text({'measurements': list(ms), 'deadline': deadline, 'points': {}},
                                                     x.configurations({'measurements': list(ms), 'points': {}})))

    def test_optimization_stack(self):
        """The stack: steps on the reference seed over the top before them, compounding; winners elsewhere pending."""
        x = module(SOURCE, 'explore_stack')
        run = lambda i, seed, income, engine='e0', launch='L0', load=4, pid=None, window=900, kind='config', changed=(): {
            'id': f'M{i}', 't': float(i), 'seed': seed, 'window_s': window, 'income': income, 'gate': 1, 'engine': engine,
            'serve': launch, 'launch': launch, 'load': load, 'point': pid, 'kind': kind, 'changed': list(changed)}
        pts = {'P3': {'layer': 'moe', 'title': 'MoE backend + fused router/top-k'}, 'P5': {'layer': 'scheduler', 'title': 'Admission by free KV'}}
        mem = {'points': pts, 'measurements': [
            run(1, 1, 10.0), run(2, 1, 9.9, launch='L1'),                                  # baseline; a loss is no step
            run(3, 1, 14.0, launch='L2', load=8, changed=['--max-running-requests 64']),     # +40%: config
            run(4, 1, 17.9, engine='e3', launch='L2', load=8, pid='P3', kind='engine'),     # +28%: an engine step
            run(5, 2, 20.0, engine='e5', launch='L2', load=8, pid='P5', kind='engine'),     # a first visit to seed 2
            run(6, 2, 23.0, engine='e6', launch='L2', load=8, pid='P5', kind='engine'),     # +15% on seed 2: pending
            run(7, 1, 18.5, engine='e7', launch='L9', load=8, pid='P5', kind='engine', window=240)]}   # a short window
        st = x.stack(mem)
        self.assertEqual((st['seed'], st['window']), ('1', 900))
        self.assertEqual([s['run'] for s in st['steps']], ['M3', 'M4'])
        self.assertEqual(st['steps'][1]['name'], 'MoE backend + fused router/top-k')
        self.assertAlmostEqual(st['x'], 1.79, places=2)
        self.assertEqual([p['run'] for p in st['pending']], ['M6'])
        self.assertIn('load c=4 -> c=8', st['steps'][0]['name'])
        self.assertFalse(st['steps'][1]['mixed'])
        mem['stack_names'] = {'M3': 'Scheduling + batching'}
        self.assertEqual(x.stack(mem)['steps'][0]['name'], 'Scheduling + batching')
        md = x.stack_md(x.stack(mem))
        self.assertIn('| 02 | MoE backend + fused router/top-k | moe | M4 | +28% | 1.79x |', md)
        self.assertIn('<svg', x.stack_svg(x.stack(mem)))
        with patch.object(x, 'dev_seeds', return_value=[str(i) for i in range(1, 9)]):
            others = [str(i) for i in range(2, 9)]                              # one search seed; a kept step is hedged on another
            self.assertEqual(x.seed_roles(mem), {'search': ['1'], 'held': others, 'hedge': others})
            self.assertEqual(x.stack(mem)['steps'][1]['held'], {'verdict': 'unconfirmed'})
            mem['measurements'] += [run(8, 4, 15.0, launch='L2', load=8), run(9, 4, 16.5, engine='e3', launch='L2', load=8, pid='P3', kind='engine')]
            self.assertEqual(x.stack(mem)['steps'][1]['held']['verdict'], 'held')          # +10% on unseen seed 4
            mem['measurements'][-1]['income'] = 13.0
            self.assertEqual(x.stack(mem)['steps'][1]['held']['verdict'], 'overfit')       # -13% there: the win was fitted

    def test_profile_by_harness(self):
        x = module(SOURCE, 'explore_profile')
        cfg = {'harness': 'deepseek', 'profiles': {'default': {'build_attempts': 2}, 'deepseek': {'build_attempts': 3}}}
        with patch.dict(os.environ, {'AGENT_CONFIG': json.dumps(cfg)}):
            self.assertEqual((x.profile()['build_attempts'], x.profile()['name']), (3, 'deepseek'))
        with patch.dict(os.environ, {'AGENT_CONFIG': json.dumps({**cfg, 'harness': 'claude-code'})}):
            self.assertEqual(x.profile()['build_attempts'], 2)
        with patch.dict(os.environ, {'AGENT_CONFIG': '{}'}):
            self.assertEqual(x.profile()['build_attempts'], 2)
        # The profile is the model's: DeepSeek on Claude Code keeps DeepSeek's, and `profile` still names one outright.
        on_cc = {**cfg, 'harness': 'claude-code', 'model': 'deepseek/deepseek-v4.1-flash-1017'}
        with patch.dict(os.environ, {'AGENT_CONFIG': json.dumps(on_cc)}):
            self.assertEqual((x.profile()['build_attempts'], x.profile()['name']), (3, 'deepseek'))
        with patch.dict(os.environ, {'AGENT_CONFIG': json.dumps({**on_cc, 'model': 'claude-opus-5-5'})}):
            self.assertEqual(x.profile()['name'], 'claude-code')
        with patch.dict(os.environ, {'AGENT_CONFIG': json.dumps({**on_cc, 'profile': 'default'})}):
            self.assertEqual(x.profile()['build_attempts'], 2)
        h = module(HERE / 'hooks.py', 'hooks_profile')
        with patch.dict(os.environ, {'AGENT_CONFIG': json.dumps(on_cc)}):
            self.assertEqual(h.profile()['build_attempts'], 3)

    def test_the_reviewer_is_due_after_a_run_that_set_no_new_best(self):
        x = module(SOURCE, 'explore_review')
        run = lambda i, income, kind='config': {'id': f'M{i}', 't': 1000.0 + i, 'seed': 1, 'window_s': 900, 'income': income,
                                                'gate': 1, 'engine': 'e', 'serve': f's{i}', 'load': 8, 'point': 'P2', 'kind': kind}
        mem = {'measurements': [run(1, 40.0, 'first')], 'records': []}
        with patch.object(x, 'noise_or', return_value=0.04):
            self.assertEqual(x.review_due(mem), '')                       # nothing to review before a second run
            mem['measurements'].append(run(2, 50.0))                      # a new best
            self.assertEqual(x.review_due(mem), '')
            mem['measurements'] += [run(3, 49.0), run(4, 51.0)]           # two with no gain beyond the bar: not yet
            self.assertEqual(x.review_due(mem), '')
            mem['measurements'].append(run(5, 48.0))                      # the third in a row, across whatever was tried
            self.assertEqual(x.review_due(mem), '3 candidate runs in a row set no new best')
            mem['measurements'][-1]['attempt'] = 'sweep: c=8'
            self.assertEqual(x.review_due(mem), '3 candidate runs in a row set no new best')   # a sweep's flat variants count
            mem['review_asked'] = {'run': 'M5'}
            self.assertEqual(x.review_due(mem), '')                       # asked once a run
            mem['reviews'] = [{'t': 1005.5, 'verdict': 'switch', 'text': 'x', 'after': 'M5'}]
            mem['measurements'] += [run(6, 60.0), run(7, 70.0)]
            self.assertEqual(x.review_due(mem), '')                       # paying runs since the review: no cadence
            mem['measurements'] += [run(8, 70.5), run(9, 69.0), run(10, 71.0)]
            self.assertEqual(x.review_due(mem), '3 candidate runs in a row set no new best')
        with patch.object(x, 'cli', return_value=(None, None)):
            ask = x.review_ask(mem, mem['measurements'][-1], 'why')
        self.assertIn('subagent_type="reviewer", run_in_background=true', ask)
        self.assertIn('after M10', ask)

    def test_estimates_are_scored_against_runs(self):
        x = module(SOURCE, 'explore_measured')
        run = lambda i, seed, income, layer, point, engine='e1': {'id': f'M{i}', 't': 1000.0 + i, 'seed': seed, 'window_s': 900,
                                                                 'income': income, 'gate': 1, 'engine': engine, 'serve': 's', 'load': 8,
                                                                 'layer': layer, 'point': point, 'kind': 'engine'}
        mem = {'measurements': [run(1, 1, 40.0, 'config', 'P2', 'e0'), run(2, 1, 52.0, 'cache', 'P5'), run(3, 1, 50.0, 'kernel', 'P7', 'e2')],
               'points': {'P5': {'layer': 'cache', 'status': 'open', 'gain': [5, 10], 'title': 'c'},
                          'P7': {'layer': 'kernel', 'status': 'open', 'gain': [20, 40], 'title': 'k'}}, 'stock_engine': 'e0'}
        x.note_estimate(mem, mem['measurements'][1])
        self.assertAlmostEqual(mem['points']['P5']['measured'], 0.30)
        with patch.object(x, 'all_points', return_value=mem['points']):
            line = x.calibration_line(mem)
        self.assertIn('1 design', line)
        self.assertIn('measured +30.0%', line)
        self.assertNotIn('rank', line)

    def test_saved_engine_applies_to_a_worktree(self):
        """`build --parent`: the saved engine state (a git diff plus whole-file additions) lands on a fresh worktree."""
        x = module(SOURCE, 'explore_parent')
        with tempfile.TemporaryDirectory() as d:
            wt = Path(d)
            subprocess.run(['git', '-C', d, 'init', '-q'], check=True)
            (wt / 'a.py').write_text('x = 1\n')
            subprocess.run(['git', '-C', d, 'add', '-A'], check=True)
            subprocess.run(['git', '-C', d, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', 'base'], check=True)
            (wt / 'a.py').write_text('x = 2\n')
            diff = subprocess.run(['git', '-C', d, 'diff', 'HEAD'], capture_output=True, text=True).stdout
            subprocess.run(['git', '-C', d, 'checkout', '--', 'a.py'], check=True)
            saved = diff + '--- /dev/null\n+++ b/new/k.py\n+def k():\n+    return 3\n'
            x.apply_saved_engine(wt, saved)
            self.assertEqual((wt / 'a.py').read_text(), 'x = 2\n')
            self.assertEqual((wt / 'new/k.py').read_text(), 'def k():\n    return 3\n')

    def test_revalidation_is_not_config_tuning(self):
        """Re-running a configuration after another, or after its serve.sh text changed with the same launch, is no flag
        change: filed as one, it would fill the flags-only streak and a breakout would refuse a real probe."""
        x = module(SOURCE, 'explore_classify')
        cmd_a = 'python3 -m sglang.launch_server --model m --mem-fraction-static 0.8\nSGLANG_X=1'
        cmd_b = 'python3 -m sglang.launch_server --model m --mem-fraction-static 0.9\nSGLANG_X=1'
        run = lambda serve, cmd, seed: {'engine': 'e1', 'load': 6, 'seed': seed, 'serve': serve,
                                        'launch': x.launch_key({'serve': serve, 'command': cmd})}
        a1, b1 = run('s1', cmd_a, 1), run('s2', cmd_b, 1)
        self.assertEqual(x.classify(a1, b1, [a1]), 'config')
        a_again = run('s3', cmd_a, 1)                      # serve.sh edited (a comment, a promoted copy), same server
        self.assertEqual(x.classify(b1, a_again, [a1, b1]), 'repeat')
        self.assertEqual(x.classify(b1, run('s3', cmd_a, 7), [a1, b1]), 'seed')
        self.assertEqual(x.classify(a1, dict(run('s1', cmd_a, 1), engine='e2'), [a1]), 'engine')
        self.assertEqual(x.config_streak({'measurements': [dict(a1, kind='first'), dict(b1, kind='config'),
                                                           dict(a_again, kind='repeat')], 'stock_engine': 'e1'}), 1)


    def test_the_stack_note_shows_the_top_and_the_newest_run_and_picks_nothing(self):
        """Advice read off the top's map alone (e.g. decode 73%) would name decode designs while the newest run, a load
        step, missed its SLO on thrashed tokens; the note shows both runs and picks nothing."""
        x = module(SOURCE, 'explore_stack_note')
        top = {'id': 'M7', 'load': 8, 'seed': '7', 'income': 62.62, 'gate': 1, 'engine': 'e1', 'serve': 's', 'window_s': 900, 't': 1.0, 'cache_hit': 0.93, 'ttft_p90_s': 3.8,
               'decode_p10_tps': 52.1, 'slo_met': True,
               'map': {'share': {'decode': 0.73, 'warm_wait': 0.13, 'thrash': 0.02}, 'thrash_tokens': 517244}}
        newest = {'id': 'M8', 'load': 12, 'seed': '7', 'income': 60.41, 'gate': 1, 'engine': 'e1', 'serve': 's', 'window_s': 900, 't': 2.0, 'cache_hit': 0.86, 'ttft_p90_s': 18.3,
                  'decode_p10_tps': 12.0, 'slo_met': False,
                  'map': {'share': {'decode': 0.73, 'warm_wait': 0.11, 'thrash': 0.06}, 'thrash_tokens': 2745428}}
        mem = {'measurements': [top, newest], 'points': {}}
        with patch.object(x, 'stack', return_value={'x': 2.9, 'top': 'M7', 'seed': '7'}), \
             patch.object(x, 'stage', return_value='engine'), patch.object(x, 'find_measurement_or_none', return_value=top), \
             patch.object(x, 'counted', return_value=True):
            text = x.stack_text(mem)
        for want in ('top:    M7 (c=8', 'newest: M8 (c=12', 'thrashed 0.52M tokens', 'thrashed 2.75M tokens', 'SLO missed',
                     'decode p10 12 tok/s', 'designs.md'):
            self.assertIn(want, text)
        for never in ('binding loss', 'One change that attacks', 'P1', 'rank'):
            self.assertNotIn(never, text)

    def test_stack_reference_is_the_stock_engine_and_repeats_are_not_steps(self):
        """The stack starts at the stock engine even when its baseline ran only 300 s windows, not at a patched engine's
        run; and a repeat of the top's configuration that reads higher (e.g. +6%) is no step."""
        x = module(SOURCE, 'explore_stack_ref')
        run = lambda i, seed, income, engine='e1', load=8, win=900, launch='L1': {   # noqa: E731
            'id': f'M{i}', 't': 1000.0 + i, 'seed': seed, 'window_s': win, 'income': income, 'gate': 1, 'engine': engine,
            'serve': 's', 'launch': launch, 'load': load, 'kind': 'config'}
        mem = {'measurements': [run(1, 1, 20.0, engine='e0', win=300), run(5, 5, 24.0), run(6, 5, 26.0, load=4),
                                run(7, 5, 30.0, load=6), run(9, 5, 31.9, load=6)], 'points': {}, 'stock_engine': 'e0'}
        st = x.stack(mem)
        self.assertEqual(st['base'], 'M5')
        self.assertFalse(st['stock_reference'])
        self.assertIn('not the stock engine', st['reference_note'])
        self.assertIn('not the stock engine', x.stack_text(mem))
        self.assertNotIn('M9', [s['run'] for s in st['steps']])          # M9 repeats M7's configuration
        mem['measurements'].append(run(20, 5, 21.0, engine='e0'))      # the stock engine, full window, on the stack's seed
        st = x.stack(mem)
        self.assertEqual((st['base'], st['stock_reference'], st['reference_note']), ('M20', True, ''))
        self.assertEqual(st['steps'][0]['run'], 'M5')                   # the patched engine's own gain is now a step
        self.assertNotIn('M9', [s['run'] for s in st['steps']])


    def test_stack_starts_at_the_baseline_configuration_on_the_graded_window(self):
        """When the baseline ran only 300 s, the stack starts at the baseline configuration's 900 s run, not a tuned
        one."""
        x = module(SOURCE, 'explore_stack_graded')
        run = lambda i, income, load=2, win=300, serve='S0': {   # noqa: E731
            'id': f'M{i}', 't': 1000.0 + i, 'seed': 7, 'window_s': win, 'income': income, 'gate': 1, 'engine': 'e0',
            'serve': serve, 'launch': serve, 'load': load, 'kind': 'config'}
        mem = {'measurements': [run(1, 30.0), run(2, 36.0, load=4), run(4, 57.0, load=4, serve='S1')], 'points': {},
               'stock_engine': 'e0', 'baseline': ['S0', 'e0', 2]}
        with patch.dict(os.environ, {'SE_TASK_WINDOW': '900'}):
            st = x.stack(mem)
            self.assertIn('acceptance grades 900 s', st['reference_note'])        # only short windows so far
            mem['measurements'].append(run(8, 44.0, load=4, win=900, serve='S1'))   # the tuned configuration, full length
            st = x.stack(mem)
            self.assertEqual((st['window'], st['base']), (900, 'M8'))
            self.assertIn('not the baseline configuration', st['reference_note'])
            self.assertIn("M1's", st['reference_note'])
            mem['measurements'].append(run(9, 27.0, win=900))                       # the baseline configuration, full length
            st = x.stack(mem)
            self.assertEqual((st['base'], st['stock_reference'], st['reference_note']), ('M9', True, ''))
            self.assertEqual([s['run'] for s in st['steps']], ['M8'])



if __name__ == '__main__':
    unittest.main()
