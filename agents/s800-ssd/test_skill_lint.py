#!/usr/bin/env python3
"""skill_lint's utility score (Break It Down, Pass It On, arXiv 2608.20274) on vectors whose answer is known, its section
split, and the --utility report on a synthetic skill and task list. TF-IDF only: no GPU, model or network."""
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import skill_lint  # noqa: E402


def unit(i, n):
    return [1.0 if k == i else 0.0 for k in range(n)]


class Utility(unittest.TestCase):
    def test_skill_equal_to_one_task(self):
        # Orthogonal tasks: every pair has cosine 0, and a skill identical to one task is closer to it than any pair.
        tasks = [unit(i, 4) for i in range(4)]
        spec, abst, u = skill_lint.utility([unit(0, 4)], tasks)[0]
        self.assertEqual(spec, 1.0)
        # softmax(c / 0.1) over (1, 0, 0, 0): one weight of 1 and three of e^-10, so about one task's worth of relevance.
        z = [1.0] + [math.exp(-10)] * 3
        p = [x / sum(z) for x in z]
        self.assertAlmostEqual(abst, math.exp(-sum(q * math.log(q) for q in p)) / 4, places=9)
        self.assertLess(abst, 0.26)
        self.assertAlmostEqual(u, spec * abst)

    def test_even_relevance_is_abstract(self):
        tasks = [unit(i, 4) for i in range(4)]
        even = [0.5] * 4
        spec, abst, _ = skill_lint.utility([even], tasks)[0]
        self.assertAlmostEqual(abst, 1.0)                 # the same cosine with every task
        self.assertEqual(spec, 1.0)                       # 0.5 beats every pair's 0

    def test_specificity_is_a_probability_over_task_pairs(self):
        # Pairs of these three tasks: cos(t0,t1) = 0.8, cos(t0,t2) = cos(t1,t2) = 0. A skill whose nearest cosine is
        # 1/sqrt(3) = 0.577 beats two of the three pairs.
        t0, t1, t2 = [1.0, 0.0, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]
        skill = [x / math.sqrt(3) for x in (1.0, -1.0, 1.0)]
        spec, _, _ = skill_lint.utility([skill], [t0, t1, t2])[0]
        self.assertAlmostEqual(spec, 2 / 3)


class Sections(unittest.TestCase):
    def test_head_and_sections(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x" / "SKILL.md"
            p.parent.mkdir()
            p.write_text("---\nname: x\n---\n\n# Title here\n\ncost: about 1k tokens to read\n\n## One\nalpha\n\n## Two\nbeta\n")
            s = skill_lint.sections(p)
            self.assertEqual([(line, title) for line, title, _ in s], [(1, "# Title here"), (9, "One"), (12, "Two")])
            self.assertIn("alpha", s[1][2])
            self.assertNotIn("beta", s[1][2])


class Report(unittest.TestCase):
    def test_utility_report_worst_first(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "demo" / "SKILL.md"
            p.parent.mkdir()
            p.write_text("# Demo\n\nhead text\n\n## Prefix cache eviction\nprefix cache eviction policy for shared prefixes\n\n"
                         "## Unrelated\nquarterly report formatting with fonts\n")
            tasks = Path(d) / "tasks.txt"
            tasks.write_text("prefix cache eviction for shared prefixes\nspeculative decoding draft length\n"
                             "cache eviction under memory pressure\n")
            out = subprocess.run([sys.executable, str(HERE / "skill_lint.py"), "--utility", "--embedder", "tfidf",
                                  "--tasks", str(tasks), str(p)], capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            rows = [line for line in out.stdout.splitlines() if line.startswith("demo:")]
            self.assertEqual(len(rows), 3)
            values = [float(line.split()[-1]) for line in rows]
            self.assertEqual(values, sorted(values))      # worst first
            low = subprocess.run([sys.executable, str(HERE / "skill_lint.py"), "--min-utility", "1.01", "--embedder", "tfidf",
                                  "--tasks", str(tasks), str(p)], capture_output=True, text=True)
            self.assertEqual(low.returncode, 1)
            self.assertIn("3 of 3 sections below utility 1.01", low.stdout)


if __name__ == "__main__":
    unittest.main()
