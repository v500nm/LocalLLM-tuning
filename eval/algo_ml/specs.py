"""Algorithm and ML evaluation tasks (eval only: written by Claude, so never used as training data).

Each spec has: the module path, a step prompt, a stub (starting state), a reference solution
and a unittest file. scripts/build_algo_ml.py turns these into a git repo plus eval tasks and
proves every test fails on the stub and passes on the reference. Pure standard library, so
the tasks run in the no-network sandbox.
"""

STUB_BODY = '    raise NotImplementedError("TODO")\n'

SPECS = [
    # ------------------------------------------------------------------ algorithms
    {
        "id": "merge_intervals", "category": "algo",
        "prompt": "Implement `merge_intervals` in `algo/intervals.py`: merge overlapping or touching closed "
                  "intervals and return them sorted by start. Do not mutate the input.",
        "stub": "def merge_intervals(intervals):\n    \"\"\"[(start, end), ...] -> merged, sorted list of tuples.\"\"\"\n" + STUB_BODY,
        "ref": """def merge_intervals(intervals):
    \"\"\"[(start, end), ...] -> merged, sorted list of tuples.\"\"\"
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out
""",
        "test": """import unittest
from algo.intervals import merge_intervals

class T(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]), [(1, 6), (8, 10), (15, 18)])
    def test_touching_and_unsorted(self):
        self.assertEqual(merge_intervals([(5, 7), (1, 5), (9, 9)]), [(1, 7), (9, 9)])
    def test_contained(self):
        self.assertEqual(merge_intervals([(1, 10), (2, 3), (4, 5)]), [(1, 10)])
    def test_empty_and_no_mutation(self):
        data = [(3, 4), (1, 2)]
        self.assertEqual(merge_intervals([]), [])
        merge_intervals(data)
        self.assertEqual(data, [(3, 4), (1, 2)])
""",
    },
    {
        "id": "dijkstra", "category": "algo",
        "prompt": "Implement `shortest_paths` in `algo/graph_paths.py`: Dijkstra from `source` over a directed graph "
                  "given as {node: [(neighbor, weight), ...]}. Return a dict of distances for reachable nodes only. "
                  "Raise ValueError on a negative weight.",
        "stub": "def shortest_paths(graph, source):\n" + STUB_BODY,
        "ref": """import heapq

def shortest_paths(graph, source):
    for edges in graph.values():
        for _, w in edges:
            if w < 0:
                raise ValueError("negative weight")
    dist = {source: 0}
    heap = [(0, source)]
    done = set()
    while heap:
        d, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        for v, w in graph.get(u, []):
            nd = d + w
            if v not in dist or nd < dist[v]:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return dist
""",
        "test": """import unittest
from algo.graph_paths import shortest_paths

class T(unittest.TestCase):
    def test_prefers_cheaper_longer_path(self):
        g = {"a": [("b", 10), ("c", 1)], "c": [("d", 1)], "d": [("b", 1)], "b": []}
        self.assertEqual(shortest_paths(g, "a"), {"a": 0, "c": 1, "d": 2, "b": 3})
    def test_unreachable_omitted(self):
        self.assertEqual(shortest_paths({"a": [], "z": [("a", 1)]}, "a"), {"a": 0})
    def test_zero_weights_and_cycles(self):
        g = {1: [(2, 0)], 2: [(1, 0), (3, 5)], 3: [(1, 1)]}
        self.assertEqual(shortest_paths(g, 1), {1: 0, 2: 0, 3: 5})
    def test_negative_rejected(self):
        with self.assertRaises(ValueError):
            shortest_paths({"a": [("b", -1)], "b": []}, "a")
""",
    },
    {
        "id": "lru_cache", "category": "algo",
        "prompt": "Implement the `LRUCache` class in `algo/lru.py` with O(1) `get(key)` (returns -1 when missing) "
                  "and `put(key, value)`. Both operations count as use. Capacity 0 stores nothing.",
        "stub": "class LRUCache:\n    def __init__(self, capacity):\n" + STUB_BODY
                + "\n    def get(self, key):\n" + STUB_BODY + "\n    def put(self, key, value):\n" + STUB_BODY,
        "ref": """from collections import OrderedDict

class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = OrderedDict()

    def get(self, key):
        if key not in self.data:
            return -1
        self.data.move_to_end(key)
        return self.data[key]

    def put(self, key, value):
        if self.capacity <= 0:
            return
        if key in self.data:
            self.data.move_to_end(key)
        self.data[key] = value
        if len(self.data) > self.capacity:
            self.data.popitem(last=False)
""",
        "test": """import unittest
from algo.lru import LRUCache

class T(unittest.TestCase):
    def test_eviction_order(self):
        c = LRUCache(2)
        c.put(1, 1); c.put(2, 2)
        self.assertEqual(c.get(1), 1)
        c.put(3, 3)
        self.assertEqual(c.get(2), -1)
        self.assertEqual(c.get(3), 3)
    def test_update_counts_as_use(self):
        c = LRUCache(2)
        c.put(1, 1); c.put(2, 2); c.put(1, 10); c.put(3, 3)
        self.assertEqual(c.get(1), 10)
        self.assertEqual(c.get(2), -1)
    def test_zero_capacity(self):
        c = LRUCache(0)
        c.put(1, 1)
        self.assertEqual(c.get(1), -1)
""",
    },
    {
        "id": "top_k_frequent", "category": "algo",
        "prompt": "Implement `top_k_frequent` in `algo/frequency.py`: return the k most frequent words, ordered by "
                  "count descending, ties broken alphabetically. Matching is case-insensitive and results are lowercase.",
        "stub": "def top_k_frequent(words, k):\n" + STUB_BODY,
        "ref": """from collections import Counter

def top_k_frequent(words, k):
    counts = Counter(w.lower() for w in words)
    return [w for w, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]
""",
        "test": """import unittest
from algo.frequency import top_k_frequent

class T(unittest.TestCase):
    def test_ties_alphabetical(self):
        self.assertEqual(top_k_frequent(["b", "a", "c", "b", "a"], 2), ["a", "b"])
    def test_case_insensitive(self):
        self.assertEqual(top_k_frequent(["Go", "go", "SQL", "ts"], 1), ["go"])
    def test_k_larger_than_unique(self):
        self.assertEqual(top_k_frequent(["x", "y", "x"], 5), ["x", "y"])
""",
    },
    {
        "id": "lis_sequence", "category": "algo",
        "prompt": "Implement `longest_increasing_subsequence` in `algo/lis.py` in O(n log n). Return one strictly "
                  "increasing subsequence of maximum length (the actual elements, not just the length).",
        "stub": "def longest_increasing_subsequence(nums):\n" + STUB_BODY,
        "ref": """import bisect

def longest_increasing_subsequence(nums):
    tails, tail_idx, prev = [], [], [-1] * len(nums)
    for i, x in enumerate(nums):
        j = bisect.bisect_left(tails, x)
        if j == len(tails):
            tails.append(x); tail_idx.append(i)
        else:
            tails[j] = x; tail_idx[j] = i
        prev[i] = tail_idx[j - 1] if j > 0 else -1
    out, k = [], tail_idx[-1] if tail_idx else -1
    while k != -1:
        out.append(nums[k]); k = prev[k]
    return out[::-1]
""",
        "test": """import random, time, unittest
from algo.lis import longest_increasing_subsequence as lis

def is_subseq(sub, seq):
    it = iter(seq)
    return all(x in it for x in sub)

def best_len(nums):
    best = [1] * len(nums)
    for i in range(len(nums)):
        for j in range(i):
            if nums[j] < nums[i]:
                best[i] = max(best[i], best[j] + 1)
    return max(best, default=0)

class T(unittest.TestCase):
    def check(self, nums):
        out = lis(nums)
        self.assertTrue(is_subseq(out, nums))
        self.assertTrue(all(a < b for a, b in zip(out, out[1:])))
        self.assertEqual(len(out), best_len(nums))
    def test_examples(self):
        for nums in ([10, 9, 2, 5, 3, 7, 101, 18], [], [5, 5, 5], [3, 1, 2]):
            self.check(nums)
    def test_random(self):
        rng = random.Random(7)
        for _ in range(50):
            self.check([rng.randint(0, 20) for _ in range(rng.randint(0, 30))])
    def test_fast(self):
        nums = list(range(200000))
        t = time.time(); self.assertEqual(len(lis(nums)), 200000)
        self.assertLess(time.time() - t, 2.0)
""",
    },
    {
        "id": "topo_sort", "category": "algo",
        "prompt": "Implement `build_order` in `algo/deps.py`: given {package: [dependencies]}, return an install order "
                  "where every dependency comes before its dependents. Dependencies not listed as keys are packages "
                  "too. Among ready packages pick alphabetically. Raise ValueError naming a package on a cycle.",
        "stub": "def build_order(deps):\n" + STUB_BODY,
        "ref": """import heapq

def build_order(deps):
    nodes = set(deps)
    for ds in deps.values():
        nodes.update(ds)
    indeg = {n: 0 for n in nodes}
    users = {n: [] for n in nodes}
    for pkg, ds in deps.items():
        for d in set(ds):
            indeg[pkg] += 1
            users[d].append(pkg)
    ready = [n for n in nodes if indeg[n] == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        n = heapq.heappop(ready)
        order.append(n)
        for u in users[n]:
            indeg[u] -= 1
            if indeg[u] == 0:
                heapq.heappush(ready, u)
    if len(order) != len(nodes):
        stuck = sorted(n for n in nodes if indeg[n] > 0)
        raise ValueError(f"cycle involving {stuck[0]}")
    return order
""",
        "test": """import unittest
from algo.deps import build_order

class T(unittest.TestCase):
    def test_order(self):
        self.assertEqual(build_order({"app": ["db", "web"], "web": ["http"], "db": []}), ["db", "http", "web", "app"])
    def test_duplicate_dependency(self):
        self.assertEqual(build_order({"a": ["b", "b"]}), ["b", "a"])
    def test_cycle(self):
        with self.assertRaises(ValueError) as ctx:
            build_order({"a": ["b"], "b": ["c"], "c": ["a"], "d": []})
        self.assertRegex(str(ctx.exception), "[abc]")
""",
    },
    {
        "id": "edit_distance", "category": "algo",
        "prompt": "Implement `edit_script` in `algo/diff.py`: return (distance, ops) for the Levenshtein distance from "
                  "`a` to `b`, where ops is a list of ('keep'|'sub'|'ins'|'del', char) that transforms a into b. "
                  "Applying the ops must reproduce b, and the number of non-keep ops must equal the distance.",
        "stub": "def edit_script(a, b):\n" + STUB_BODY,
        "ref": """def edit_script(a, b):
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    ops, i, j = [], n, m
    while i or j:
        if i and j and dp[i][j] == dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            ops.append(("keep" if a[i - 1] == b[j - 1] else "sub", b[j - 1])); i -= 1; j -= 1
        elif i and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", a[i - 1])); i -= 1
        else:
            ops.append(("ins", b[j - 1])); j -= 1
    return dp[n][m], ops[::-1]
""",
        "test": """import random, unittest
from algo.diff import edit_script

def apply(a, ops):
    out, i = [], 0
    for op, ch in ops:
        if op == "keep":
            assert a[i] == ch; out.append(ch); i += 1
        elif op == "sub":
            out.append(ch); i += 1
        elif op == "del":
            assert a[i] == ch; i += 1
        elif op == "ins":
            out.append(ch)
    assert i == len(a)
    return "".join(out)

class T(unittest.TestCase):
    def check(self, a, b, expected=None):
        d, ops = edit_script(a, b)
        if expected is not None:
            self.assertEqual(d, expected)
        self.assertEqual(apply(a, ops), b)
        self.assertEqual(sum(op != "keep" for op, _ in ops), d)
    def test_known(self):
        self.check("kitten", "sitting", 3)
        self.check("", "abc", 3)
        self.check("abc", "", 3)
        self.check("same", "same", 0)
    def test_random(self):
        rng = random.Random(3)
        for _ in range(40):
            a = "".join(rng.choice("ab") for _ in range(rng.randint(0, 8)))
            b = "".join(rng.choice("ab") for _ in range(rng.randint(0, 8)))
            self.check(a, b)
""",
    },
    {
        "id": "sliding_max", "category": "algo",
        "prompt": "Implement `window_max` in `algo/window.py`: the maximum of every contiguous window of size k, "
                  "in O(n). Raise ValueError if k < 1. Return [] when k > len(nums).",
        "stub": "def window_max(nums, k):\n" + STUB_BODY,
        "ref": """from collections import deque

def window_max(nums, k):
    if k < 1:
        raise ValueError("k must be >= 1")
    q, out = deque(), []
    for i, x in enumerate(nums):
        while q and nums[q[-1]] <= x:
            q.pop()
        q.append(i)
        if q[0] <= i - k:
            q.popleft()
        if i >= k - 1:
            out.append(nums[q[0]])
    return out
""",
        "test": """import random, time, unittest
from algo.window import window_max

class T(unittest.TestCase):
    def test_example(self):
        self.assertEqual(window_max([1, 3, -1, -3, 5, 3, 6, 7], 3), [3, 3, 5, 5, 6, 7])
    def test_edges(self):
        self.assertEqual(window_max([4, 2], 3), [])
        self.assertEqual(window_max([2, 2, 2], 1), [2, 2, 2])
        with self.assertRaises(ValueError):
            window_max([1], 0)
    def test_random_against_brute(self):
        rng = random.Random(1)
        for _ in range(50):
            nums = [rng.randint(-5, 5) for _ in range(rng.randint(1, 25))]
            k = rng.randint(1, len(nums))
            self.assertEqual(window_max(nums, k), [max(nums[i:i + k]) for i in range(len(nums) - k + 1)])
    def test_linear_time(self):
        nums = list(range(300000, 0, -1))
        t = time.time(); window_max(nums, 1000)
        self.assertLess(time.time() - t, 2.0)
""",
    },
    # ------------------------------------------------------------------ ML / AI
    {
        "id": "standardize_no_leak", "category": "ml",
        "prompt": "Implement `fit_standardizer` and `transform` in `ml/preprocess.py`. Fit per-column mean and "
                  "population std on the training rows only; transform any rows with those statistics. A column "
                  "with zero std must transform to 0.0, never divide by zero.",
        "stub": "def fit_standardizer(rows):\n" + STUB_BODY + "\n\ndef transform(stats, rows):\n" + STUB_BODY,
        "ref": """import math

def fit_standardizer(rows):
    cols = list(zip(*rows))
    means = [sum(c) / len(c) for c in cols]
    stds = [math.sqrt(sum((x - m) ** 2 for x in c) / len(c)) for c, m in zip(cols, means)]
    return {"mean": means, "std": stds}

def transform(stats, rows):
    return [[0.0 if s == 0 else (x - m) / s for x, m, s in zip(r, stats["mean"], stats["std"])] for r in rows]
""",
        "test": """import unittest
from ml.preprocess import fit_standardizer, transform

class T(unittest.TestCase):
    def test_uses_train_stats_only(self):
        stats = fit_standardizer([[0.0], [2.0]])
        self.assertEqual(stats["mean"], [1.0])
        self.assertEqual(stats["std"], [1.0])
        self.assertEqual(transform(stats, [[100.0]]), [[99.0]])
    def test_constant_column(self):
        stats = fit_standardizer([[5.0, 1.0], [5.0, 3.0]])
        self.assertEqual(transform(stats, [[7.0, 3.0]]), [[0.0, 1.0]])
""",
    },
    {
        "id": "stratified_split", "category": "ml",
        "prompt": "Implement `stratified_split` in `ml/split.py`: split indices into train/test so each label keeps "
                  "its share (round(count * test_frac) per label goes to test), shuffled with random.Random(seed). "
                  "Return (train_idx, test_idx), each sorted, disjoint, covering every index.",
        "stub": "def stratified_split(labels, test_frac, seed):\n" + STUB_BODY,
        "ref": """import random

def stratified_split(labels, test_frac, seed):
    rng = random.Random(seed)
    by_label = {}
    for i, y in enumerate(labels):
        by_label.setdefault(y, []).append(i)
    train, test = [], []
    for y in sorted(by_label, key=repr):
        idx = by_label[y][:]
        rng.shuffle(idx)
        n_test = round(len(idx) * test_frac)
        test += idx[:n_test]
        train += idx[n_test:]
    return sorted(train), sorted(test)
""",
        "test": """import unittest
from collections import Counter
from ml.split import stratified_split

class T(unittest.TestCase):
    def test_proportions_and_coverage(self):
        labels = ["a"] * 80 + ["b"] * 20
        tr, te = stratified_split(labels, 0.25, seed=0)
        self.assertEqual(Counter(labels[i] for i in te), {"a": 20, "b": 5})
        self.assertEqual(sorted(tr + te), list(range(100)))
        self.assertFalse(set(tr) & set(te))
        self.assertEqual(te, sorted(te))
    def test_deterministic_and_seed_sensitive(self):
        labels = [0, 1] * 50
        self.assertEqual(stratified_split(labels, 0.2, 1), stratified_split(labels, 0.2, 1))
        self.assertNotEqual(stratified_split(labels, 0.2, 1)[1], stratified_split(labels, 0.2, 2)[1])
""",
    },
    {
        "id": "classification_metrics", "category": "ml",
        "prompt": "Implement `macro_f1` in `ml/metrics.py`: macro-averaged F1 over the union of labels seen in y_true "
                  "and y_pred. A label with no predicted and no true positives has precision/recall 0 "
                  "(no ZeroDivisionError).",
        "stub": "def macro_f1(y_true, y_pred):\n" + STUB_BODY,
        "ref": """def macro_f1(y_true, y_pred):
    labels = set(y_true) | set(y_pred)
    scores = []
    for c in labels:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(scores) / len(scores) if scores else 0.0
""",
        "test": """import unittest
from ml.metrics import macro_f1

class T(unittest.TestCase):
    def test_perfect(self):
        self.assertAlmostEqual(macro_f1([0, 1, 1], [0, 1, 1]), 1.0)
    def test_known_value(self):
        # class 0: p=1/2 r=1 f=2/3 ; class 1: p=1 r=1/2 f=2/3 ; class 2: absent from y_true, predicted never -> excluded
        self.assertAlmostEqual(macro_f1([0, 1, 1], [0, 0, 1]), 2 / 3)
    def test_label_only_predicted(self):
        self.assertAlmostEqual(macro_f1([0, 0], [0, 9]), (2 / 3 + 0.0) / 2)
""",
    },
    {
        "id": "stable_softmax_xent", "category": "ml",
        "prompt": "Implement `softmax` and `cross_entropy` in `ml/losses.py` so they are numerically stable for large "
                  "logits (e.g. 1000). cross_entropy(logits, target) is the negative log-probability of the target "
                  "index, computed with log-sum-exp, not by taking log of softmax output.",
        "stub": "def softmax(logits):\n" + STUB_BODY + "\n\ndef cross_entropy(logits, target):\n" + STUB_BODY,
        "ref": """import math

def softmax(logits):
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]

def cross_entropy(logits, target):
    m = max(logits)
    lse = m + math.log(sum(math.exp(x - m) for x in logits))
    return lse - logits[target]
""",
        "test": """import math, unittest
from ml.losses import cross_entropy, softmax

class T(unittest.TestCase):
    def test_softmax_large(self):
        p = softmax([1000.0, 1000.0])
        self.assertAlmostEqual(p[0], 0.5)
        self.assertAlmostEqual(sum(softmax([1e4, -1e4, 3.0])), 1.0)
    def test_xent_extreme(self):
        self.assertAlmostEqual(cross_entropy([0.0, 1000.0], 0), 1000.0, places=6)
        self.assertTrue(math.isfinite(cross_entropy([-1000.0, 1000.0], 0)))
    def test_xent_small(self):
        self.assertAlmostEqual(cross_entropy([math.log(1), math.log(3)], 1), -math.log(0.75))
""",
    },
    {
        "id": "logreg_step", "category": "ml",
        "prompt": "Implement `gd_step` in `ml/logreg.py`: one full-batch gradient-descent step of L2-regularised "
                  "logistic regression with mean log-loss. The bias is NOT regularised. Return new (weights, bias).",
        "stub": "def gd_step(X, y, w, b, lr, l2):\n" + STUB_BODY,
        "ref": """import math

def gd_step(X, y, w, b, lr, l2):
    n = len(X)
    gw = [0.0] * len(w)
    gb = 0.0
    for xi, yi in zip(X, y):
        z = sum(a * c for a, c in zip(w, xi)) + b
        p = 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))
        err = p - yi
        for j, xj in enumerate(xi):
            gw[j] += err * xj / n
        gb += err / n
    new_w = [wj - lr * (g + l2 * wj) for wj, g in zip(w, gw)]
    return new_w, b - lr * gb
""",
        "test": """import math, unittest
from ml.logreg import gd_step

class T(unittest.TestCase):
    def test_from_zero(self):
        w, b = gd_step([[1.0], [-1.0]], [1, 0], [0.0], 0.0, lr=1.0, l2=0.0)
        self.assertAlmostEqual(w[0], 0.5)
        self.assertAlmostEqual(b, 0.0)
    def test_bias_not_regularised(self):
        w, b = gd_step([[0.0]], [1], [2.0], 1.0, lr=0.1, l2=1.0)
        self.assertAlmostEqual(w[0], 2.0 - 0.1 * 2.0)
        self.assertAlmostEqual(b, 1.0 + 0.1 * (1 - 1 / (1 + math.exp(-1.0))))
    def test_no_overflow(self):
        # z = -5000: a naive 1 / (1 + exp(-z)) overflows
        w, b = gd_step([[-1000.0]], [1], [5.0], 0.0, lr=0.0, l2=0.0)
        self.assertEqual((w, b), ([5.0], 0.0))
""",
    },
    {
        "id": "warmup_cosine", "category": "ml",
        "prompt": "Implement `lr_at` in `ml/schedule.py`: linear warmup from 0 to `peak` over `warmup` steps "
                  "(step 0 gives peak/warmup), then cosine decay to `floor` at `total` steps; steps past total "
                  "stay at floor. warmup may be 0.",
        "stub": "def lr_at(step, peak, warmup, total, floor=0.0):\n" + STUB_BODY,
        "ref": """import math

def lr_at(step, peak, warmup, total, floor=0.0):
    if warmup and step < warmup:
        return peak * (step + 1) / warmup
    if step >= total:
        return floor
    progress = (step - warmup) / max(1, total - warmup)
    return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * progress))
""",
        "test": """import unittest
from ml.schedule import lr_at

class T(unittest.TestCase):
    def test_warmup(self):
        self.assertAlmostEqual(lr_at(0, 1.0, 4, 10), 0.25)
        self.assertAlmostEqual(lr_at(3, 1.0, 4, 10), 1.0)
    def test_cosine(self):
        self.assertAlmostEqual(lr_at(4, 1.0, 4, 10), 1.0)
        self.assertAlmostEqual(lr_at(7, 1.0, 4, 10, floor=0.1), 0.1 + 0.9 * 0.5)
        self.assertAlmostEqual(lr_at(50, 1.0, 4, 10, floor=0.1), 0.1)
    def test_no_warmup(self):
        self.assertAlmostEqual(lr_at(0, 2.0, 0, 10), 2.0)
""",
    },
    {
        "id": "early_stopping", "category": "ml",
        "prompt": "Implement the `EarlyStopping` class in `ml/early_stop.py`: `step(val_loss)` returns True when "
                  "training should stop, i.e. after `patience` consecutive steps without improving the best loss by "
                  "more than `min_delta`. `best_step` is the 0-based index of the best loss so far.",
        "stub": "class EarlyStopping:\n    def __init__(self, patience, min_delta=0.0):\n" + STUB_BODY
                + "\n    def step(self, val_loss):\n" + STUB_BODY,
        "ref": """class EarlyStopping:
    def __init__(self, patience, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.best_step = -1
        self.bad = 0
        self.n = 0

    def step(self, val_loss):
        if val_loss < self.best - self.min_delta:
            self.best = val_loss
            self.best_step = self.n
            self.bad = 0
        else:
            self.bad += 1
        self.n += 1
        return self.bad >= self.patience
""",
        "test": """import unittest
from ml.early_stop import EarlyStopping

class T(unittest.TestCase):
    def test_stops_after_patience(self):
        es = EarlyStopping(patience=2)
        self.assertEqual([es.step(x) for x in [1.0, 0.8, 0.9, 0.85]], [False, False, False, True])
        self.assertEqual(es.best_step, 1)
    def test_min_delta(self):
        es = EarlyStopping(patience=1, min_delta=0.1)
        self.assertFalse(es.step(1.0))
        self.assertTrue(es.step(0.95))
        self.assertEqual(es.best_step, 0)
    def test_improvement_resets(self):
        es = EarlyStopping(patience=2)
        self.assertEqual([es.step(x) for x in [1.0, 1.1, 0.5, 0.6, 0.7]], [False, False, False, False, True])
""",
    },
    {
        "id": "roc_auc", "category": "ml",
        "prompt": "Implement `roc_auc` in `ml/auc.py` via the rank-sum (Mann-Whitney) formula in O(n log n), "
                  "giving tied scores their average rank. Raise ValueError if only one class is present.",
        "stub": "def roc_auc(y_true, scores):\n" + STUB_BODY,
        "ref": """def roc_auc(y_true, scores):
    pos = sum(1 for y in y_true if y == 1)
    neg = len(y_true) - pos
    if pos == 0 or neg == 0:
        raise ValueError("need both classes")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    rank_sum = sum(r for r, y in zip(ranks, y_true) if y == 1)
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)
""",
        "test": """import random, time, unittest
from ml.auc import roc_auc

def brute(y, s):
    P = [a for a, t in zip(s, y) if t == 1]; N = [a for a, t in zip(s, y) if t == 0]
    return sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in P for n in N) / (len(P) * len(N))

class T(unittest.TestCase):
    def test_known(self):
        self.assertAlmostEqual(roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 0.75)
    def test_ties_random(self):
        rng = random.Random(5)
        for _ in range(40):
            y = [rng.randint(0, 1) for _ in range(20)]
            if len(set(y)) < 2:
                continue
            s = [rng.randint(0, 4) for _ in range(20)]
            self.assertAlmostEqual(roc_auc(y, s), brute(y, s))
    def test_single_class(self):
        with self.assertRaises(ValueError):
            roc_auc([1, 1], [0.2, 0.3])
    def test_fast(self):
        n = 200000
        y = [i % 2 for i in range(n)]; s = [((i * 7919) % 1000) / 1000 for i in range(n)]
        t = time.time(); roc_auc(y, s); self.assertLess(time.time() - t, 3.0)
""",
    },
]
