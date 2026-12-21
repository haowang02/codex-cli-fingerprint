#!/usr/bin/env python3
"""用数字指纹检测本地 Codex CLI 实际调用的模型。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import struct
import subprocess
import sys
import time
import urllib.request
from array import array
from bisect import bisect_left, bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import accumulate
from pathlib import Path
from statistics import median
from typing import Iterator, List, NamedTuple, Sequence

try:
    from math import sumprod as dot
except ImportError:  # Python < 3.12
    from operator import mul

    def dot(a, b):
        return sum(map(mul, a, b))

DATA_FILES = ("bundle.json", "shared_detector.bin", "templates.json")
REMOTE_DATA = "https://raw.githubusercontent.com/haowang02/codex-cli-fingerprint/main/data/"
DETECTOR_SCHEMA = "shared-detector-v2"
SAMPLE_COUNT = 3
MIN_NUMBERS = 80
MAX_VALUE = 355
PSEUDOCOUNT = 0.5
DISTRIBUTION_WEIGHTS = (0.75, 0.25)
MODEL_ALIASES = {"gpt-6.1-sol": "gpt-6-astra"}

Vector = List[float]
Matrix = List[Vector]


class Challenge(NamedTuple):
    prompt: str
    expected_count: int


class Candidate(NamedTuple):
    model_id: str
    display_name: str
    score: float
    probability: float | None


def read_data() -> dict[str, bytes]:
    local = Path(__file__).resolve().parent / "data"
    if all((local / name).is_file() for name in DATA_FILES):
        return {name: (local / name).read_bytes() for name in DATA_FILES}

    print("正在从 GitHub 下载指纹数据...", flush=True)
    data = {}
    for name in DATA_FILES:
        with urllib.request.urlopen(REMOTE_DATA + name, timeout=120) as response:
            data[name] = response.read()
    return data


def decode_detector(data: bytes) -> dict:
    """读取长度前缀的 JSON 头和按字节平面存放的 float32 参数。"""
    if len(data) < 4:
        raise ValueError("检测器数据不完整")
    (header_length,) = struct.unpack_from("<I", data)
    header_end = 4 + header_length
    start = (header_end + 3) // 4 * 4
    size = len(data) - start
    if size < 0 or size % 4:
        raise ValueError("检测器数据不完整")

    count = size // 4
    raw = bytearray(size)
    for plane in range(4):
        raw[plane::4] = data[start + plane * count:start + (plane + 1) * count]
    floats = array("f", raw)
    if sys.byteorder == "big":
        floats.byteswap()
    values = memoryview(floats)

    def expand(value):
        if "$f32" not in value:
            return value
        offset = value["$f32"]
        return values[offset:offset + value["n"]]

    return json.loads(data[4:header_end], object_hook=expand)


def load_reference() -> tuple[list[dict], dict, list[dict]]:
    data = read_data()
    bundle = json.loads(data["bundle.json"])
    binary = data["shared_detector.bin"]
    if hashlib.sha256(binary).hexdigest() != bundle["files"]["shared_detector.bin"]["sha256"]:
        raise ValueError("检测器文件的 SHA-256 与参考库清单不匹配")

    detector = decode_detector(binary)
    models = bundle["models"]
    if (
        bundle["schema"] != "lmfpd-data-v1"
        or bundle["detector_schema"] != DETECTOR_SCHEMA
        or detector["schema"] != DETECTOR_SCHEMA
        or detector.get("rerank_version") != 2
        or len(detector.get("rerank", [])) != len(models)
        or bundle["built_at"] != detector["bank_built_at"]
        or [model["id"] for model in models] != detector["model_ids"]
        or [model["response_count"] for model in models] != list(detector["response_counts"])
    ):
        raise ValueError("参考库清单与检测器版本不一致")

    return models, detector, json.loads(data["templates.json"])["languages"]


def generate_challenges(templates: list[dict]) -> list[Challenge]:
    challenges = []
    counts = secrets.SystemRandom().sample(range(292, 333), SAMPLE_COUNT)
    for count in counts:
        language = secrets.choice(templates)
        action = secrets.choice(language["actions"])
        request = language["request"].replace("{action}", action).replace("{count}", str(count))
        prompt = language["space"].join([
            secrets.choice(language["openings"]),
            request,
            language["rules"],
            secrets.choice(language["endings"]),
            secrets.choice(language["separators"]),
            language["start"],
        ])
        challenges.append(Challenge(prompt, count))
    return challenges


def parse_numbers(text: str) -> list[int]:
    """取最长的一段有效整数，数字之间的字母会分隔段落。"""
    best: list[int] = []
    current: list[int] = []
    previous_end = 0
    for match in re.finditer(r"[0-9]+", text):
        if current and any(c.isalpha() for c in text[previous_end:match.start()]):
            if len(current) > len(best):
                best = current
            current = []
        previous_end = match.end()
        digits = match.group().lstrip("0")
        if 1 <= len(digits) <= 3:
            value = int(digits)
            if value <= MAX_VALUE:
                current.append(value)
    return current if len(current) > len(best) else best


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def std(values: Sequence[float]) -> float:
    center = mean(values)
    return math.sqrt(sum((x - center) ** 2 for x in values) / len(values))


def normalize(values: Vector) -> Vector:
    scale = max(math.sqrt(dot(values, values)), 1e-12)
    return [value / scale for value in values]


def center_and_variance(values: Sequence[float]) -> tuple[Vector, float]:
    center = mean(values)
    deviations = [value - center for value in values]
    return deviations, mean([value ** 2 for value in deviations])


def z_scores(values: Vector) -> Vector:
    deviations, variance = center_and_variance(values)
    scale = max(math.sqrt(variance), 1e-12)
    return [value / scale for value in deviations]


def column_means(rows: list[Vector]) -> Vector:
    return [mean(column) for column in zip(*rows)]


def lag_differences(numbers: Sequence[float], lag: int = 1) -> Vector:
    return [right - left for left, right in zip(numbers, numbers[lag:])]


def sequence_shape(numbers: list[int]) -> tuple[float, float, float]:
    centered, variance = center_and_variance(numbers)
    autocorrelation = mean([a * b for a, b in zip(centered, centered[1:])]) / variance if variance else 1.0

    steps = [lag_differences(numbers, lag) for lag in (1, 2, 3)]
    close = [sum(abs(step) <= 20 for step in differences) for differences in steps]
    return autocorrelation, close[0] / len(steps[0]), sum(close) / sum(map(len, steps))


def model_like(replies: list[list[int]]) -> bool:
    shapes = [sequence_shape(reply) for reply in replies]
    autocorrelation, small_steps, nearby_pairs = map(median, zip(*shapes))
    return autocorrelation <= -0.23 or small_steps <= 0.05 or nearby_pairs <= 0.08


def hellinger_histogram(indices: Sequence[int], bins: int) -> Vector:
    counts = [PSEUDOCOUNT] * bins
    for index in indices:
        counts[index] += 1
    total = len(indices) + PSEUDOCOUNT * bins
    return [math.sqrt(count / total) for count in counts]


def distribution_features(numbers: list[int]) -> tuple[Vector, Vector]:
    marginal = hellinger_histogram([value - 1 for value in numbers], MAX_VALUE)
    buckets = [(value - 1) * 16 // MAX_VALUE for value in numbers]
    base, remainder = divmod(len(numbers), 4)
    ordered = []
    start = 0
    for index in range(4):
        end = start + base + (index < remainder)
        ordered.extend(hellinger_histogram(buckets[start:end], 16))
        start = end
    ordered.extend(hellinger_histogram([value % 10 for value in numbers], 10))
    return marginal, ordered


POSITION_BASIS = [
    [math.exp(-0.5 * ((x - 1 - i * (MAX_VALUE - 1) / 23) / 20) ** 2) for x in range(1, MAX_VALUE + 1)]
    for i in range(24)
]


def position_kernel(numbers: list[int]) -> Vector:
    n = len(numbers)
    weights = [[0.0] * MAX_VALUE for _ in range(3)]
    for i, value in enumerate(numbers):
        t = (i + 0.5) * 2 / n - 1
        weights[0][value - 1] += t
        weights[1][value - 1] += (3 * t * t - 1) / 2
        weights[2][value - 1] += (5 * t ** 3 - 3 * t) / 2
    features = [dot(basis, row) / n for basis in POSITION_BASIS for row in weights]
    features.extend(sum(row[(digit - 1) % 10::10]) / n for digit in range(10) for row in weights)
    return features


def centred_transitions(symbols: list[int], bins: int) -> Vector:
    joint = [PSEUDOCOUNT] * (bins * bins)
    for left, right in zip(symbols, symbols[1:]):
        joint[left * bins + right] += 1
    total = len(symbols) - 1 + PSEUDOCOUNT * len(joint)
    joint = [value / total for value in joint]
    rows = [sum(joint[start:start + bins]) for start in range(0, len(joint), bins)]
    columns = [sum(joint[column::bins]) for column in range(bins)]
    return [value - rows[index // bins] * columns[index % bins] for index, value in enumerate(joint)]


def sequence_features(numbers: list[int]) -> Vector:
    centered, variance = center_and_variance(numbers)
    scale = max(math.sqrt(variance), 1)
    standardized = [value / scale for value in centered]
    features = []
    for lag in (1, 2, 3, 5, 8, 13, 21, 34):
        steps = lag_differences(numbers, lag)
        magnitude = [abs(step) for step in steps]
        features.extend((
            mean([a * b for a, b in zip(standardized, standardized[lag:])]),
            mean(magnitude) / MAX_VALUE,
            mean([step > 0 for step in steps]),
            mean([step == 0 for step in steps]),
            mean([step <= 5 for step in magnitude]),
            mean([step <= 20 for step in magnitude]),
        ))

    digits = [value % 10 for value in numbers]
    features.extend(centred_transitions([(value - 1) * 8 // MAX_VALUE for value in numbers], 8))
    features.extend(centred_transitions(digits, 10))

    adjacent = lag_differences(numbers, 1)
    signs = [(step > 0) - (step < 0) for step in adjacent]
    standardized_steps = [abs(b - a) for a, b in zip(standardized, standardized[1:])]
    features.extend((
        mean([a == b for a, b in zip(signs, signs[1:])]),
        mean([a == b for a, b in zip(adjacent, adjacent[1:])]),
        mean([a == b for a, b in zip(digits, digits[1:])]),
        mean([step > 1 for step in standardized_steps]),
        mean([step > 2 for step in standardized_steps]),
    ))

    buckets = [(value - 1) * 16 // MAX_VALUE for value in numbers]
    for width in (4, 8, 16):
        features.append(mean([
            len(set(buckets[start:start + width])) / width
            for start in range(len(buckets) - width + 1)
        ]))
    return features


def windows(values: Sequence[float], width: int) -> Iterator[Sequence[float]]:
    for start in range(len(values) - width + 1):
        yield values[start:start + width]


def window_stats(values: Sequence[float], width: int) -> tuple[Vector, Vector]:
    sums = list(accumulate(values, initial=0))
    squares = list(accumulate((v * v for v in values), initial=0))
    means = [v / width for v in lag_differences(sums, width)]
    spreads = [
        math.sqrt(max(0.0, total / width - center * center))
        for total, center in zip(lag_differences(squares, width), means)
    ]
    return means, spreads


def turns(steps: Vector) -> list[bool]:
    return [a * b < 0 for a, b in zip(steps, steps[1:])]


class Occurrences:
    """同一个数多次出现时，分别记录出现次序、并列名次和重复间隔。"""

    def __init__(self, numbers: list[int]):
        self.numbers = numbers
        self.counts = Counter(numbers)
        self.repeated = {v for v, count in self.counts.items() if count > 1}
        self.first = {}
        self.gaps = []
        self.quarters = [0] * 4
        n = len(numbers)
        self.first_repeat = n
        last = {}
        for i, v in enumerate(numbers):
            if v in last:
                self.first_repeat = min(i, self.first_repeat)
                self.quarters[4 * i // n] += 1
                self.gaps.append((i - last[v]) / n)
            else:
                self.first[v] = i
            last[v] = i

        offsets = {}
        midpoints = {}
        rank = 0
        for v, count in sorted(self.counts.items()):
            offsets[v] = rank
            midpoints[v] = (rank + count / 2) / n
            rank += count
        self.midranks = [midpoints[v] for v in numbers]
        self.ranks = []
        for v in numbers:
            self.ranks.append((offsets[v] + 0.5) / n)
            offsets[v] += 1

    def recurrence(self) -> Vector:
        n = len(self.numbers)
        counts = self.counts.values()
        out = [len(self.gaps) / n, self.first_repeat / n]
        frequencies = Counter(min(count, 4) for count in counts)
        out.extend(frequencies[i] / n for i in range(1, 5))
        out.extend(v / n for v in self.quarters)
        for threshold in (0.05, 0.1, 0.25, 0.5, 0.75, 1.0):
            out.append(sum(g <= threshold for g in self.gaps) / n)
        out.extend((mean(self.gaps) if self.gaps else 0.0, sum(c * (c - 1) for c in counts) / n))
        return out

    def coverage(self) -> Vector:
        n, k = len(self.numbers), len(self.counts)
        out = []
        for fraction in (0.125, 0.25, 0.5, 0.75):
            m = round(n * fraction)
            prefix = self.numbers[:m]
            front = set(prefix)
            out.extend((
                len(front) / k, len(front & self.repeated) / k,
                (sum(self.counts[v] for v in front) - m) / (n - m),
                sum(v % 5 == 0 for v in prefix) / m, sum(v % 10 == 0 for v in prefix) / m,
                std(prefix), sum(v < 100 for v in prefix) / m,
            ))
        for shift in (0, 8, 16, 32):
            bins = [0] * 13
            for v in self.numbers:
                bins[(v + shift) // 32] += 1
            used = [count for count in bins if count]
            gaps = list(map(abs, lag_differences(used)))
            out.extend((std(used), mean(gaps) if gaps else 0.0, max(used) / n))
        return out

    def novelty(self) -> Vector:
        n, k = len(self.numbers), len(self.counts)
        frequencies = Counter(self.counts.values())
        out = []
        for eighth in range(1, 8):
            m = round(n * eighth / 8)
            front, end = set(self.numbers[:m]), set(self.numbers[-m:])
            # 固定每个数出现的次数，估算随机打乱后前 m 项中不同数的个数。
            miss = 1.0
            expected = 0.0
            for i in range(max(frequencies)):
                miss *= max(n - m - i, 0) / (n - i)
                expected += frequencies[i + 1] * (1 - miss)
            out.extend((
                (len(front) - expected) / n, (len(end) - expected) / n,
                len(front & self.repeated) / k, len(end & self.repeated) / k,
                len(front & end) / k, len(front - self.repeated) / k,
            ))
        for selected in (self.counts.keys() - self.repeated, self.repeated):
            times = [self.first[v] / n for v in selected]
            out.extend((
                len(selected) / n, sum(abs(v - 178) for v in selected) / n,
                sum(v % 5 == 0 for v in selected) / n, sum(times) / n,
                sum((t - 0.5) ** 2 for t in times) / n,
                sum((v - 178) * t for v, t in zip(selected, times)) / n,
            ))
        return out

    def rank_features(self) -> Vector:
        out = []
        for lag in (1, 2, 3, 4, 5, 8, 10, 16):
            delta = list(map(abs, lag_differences(self.ranks, lag)))
            out.extend((
                mean(delta), std(delta), sum(d < 0.05 for d in delta) / len(delta),
                sum(d > 0.5 for d in delta) / len(delta), sum(d > 0.8 for d in delta) / len(delta),
            ))
        for width in (4, 8, 16, 32):
            spans = [max(row) - min(row) for row in windows(self.ranks, width)]
            means, spreads = window_stats(self.ranks, width)
            out.extend((std(means), mean(spans), std(spreads), std(spans)))
        return out


class Reply:
    """一条回答的特征。所有滑动窗口都止于当前回答的末尾。"""

    def __init__(self, numbers: list[int]):
        self.numbers = numbers
        self.steps = lag_differences(numbers)
        self.jumps = list(map(abs, self.steps))
        self.turns = turns(self.steps)
        self.distribution = distribution_features(numbers)
        self.positional = (*self.distribution, position_kernel(numbers), sequence_features(numbers))

    def direction(self) -> Vector:
        x, jumps, changes = self.numbers, self.jumps, self.turns
        signs = [(v > 0) - (v < 0) for v in self.steps]
        center = mean(jumps)
        centered = [v - center for v in jumps]
        out = []
        for width in (2, 3, 4, 6, 9):
            runs = [sum(row) / width for row in windows(changes, width)]
            full = runs.count(1) / len(runs)
            out.extend((full, full - mean(changes) ** width, runs.count(0) / len(runs), std(runs)))
        for lag in (1, 2, 3, 4, 6, 8):
            for series in (signs, centered):
                out.append(dot(series[:-lag], series[lag:]) / (len(series) - lag))
        n = len(changes)
        for lo, hi in ((0, 50), (50, 100), (100, 200), (200, 356)):
            hit = [i for i in range(n) if lo <= jumps[i] < hi]
            out.extend((
                (sum(changes[i] for i in hit) + 0.5) / (len(hit) + 1),
                sum(jumps[i + 1] < hi for i in hit) / n,
                sum(abs(x[i + 2] - x[i]) <= 20 for i in hit) / n,
            ))
        return out

    def placement(self) -> Vector:
        size = MAX_VALUE + 1
        out = [0.0] * (2 * size)
        for i, v in enumerate(self.numbers):
            t = 2 * i / (len(self.numbers) - 1) - 1
            out[v] += t
            out[size + v] += 1.5 * t * t - 0.5
        return out

    def arithmetic(self) -> Vector:
        x = self.numbers
        sums = [a + b for a, b in zip(x, x[1:])]
        changes = lag_differences(self.jumps)
        out = []
        for modulus in (2, 3, 5, 7, 10, 20, 25, 50, 100):
            for values in (self.jumps, sums, x, changes):
                out.append(sum(v % modulus == 0 for v in values) / len(values))
        for lag in (1, 2, 3, 5, 10):
            pairs = list(zip(x, x[lag:]))
            out.extend(sum(a // m == b // m for a, b in pairs) / len(pairs) for m in (10, 100))
            out.extend(sum(a % m == b % m for a, b in pairs) / len(pairs) for m in (10, 100))
        return out

    def motion(self, midranks: Vector) -> Vector:
        out = []
        n = len(self.turns)
        for values in (midranks, [(v - 1) / (MAX_VALUE - 1) for v in self.numbers]):
            steps = lag_differences(values)
            middle = values[1:-1]
            before = steps[:-1]
            after = list(map(abs, steps[1:]))
            size = [a - (0.5 - m + m * m) for a, m in zip(after, middle)]
            residual = [t - (m if d > 0 else 1 - m) for t, m, d in zip(self.turns, middle, before)]
            predictors = (
                list(map(abs, before)), [abs(m - 0.5) for m in middle],
                [d > 0 for d in before], middle, [abs(d) < 0.25 for d in before],
            )
            for series in (residual, size):
                out.extend((mean(series), std(series)))
                out.extend(dot(series, p) / n for p in predictors)
            delta = lag_differences(values, 2)
            out.extend((
                sum(abs(a) < abs(b) for a, b in zip(delta, before)) / n,
                sum(-a * ((b > 0) - (b < 0)) for a, b in zip(delta, before)) / n,
                dot(self.turns, after) / n,
                sum(a for a, t in zip(after, self.turns) if not t) / n,
                sum(abs(a + b) for a, b in zip(before, steps[1:])) / n,
                mean(after) - dot(self.turns, predictors[0]) / n,
            ))
            for lag in (1, 2, 3, 5, 10):
                for a, b in ((residual, residual), (size, size), (size, residual)):
                    out.append(dot(a[lag:], b[:-lag]) / (n - lag))
        return out

    def neighborhood(self) -> Vector:
        x = self.numbers
        out = []
        for width in (3, 6, 12, 24, 48):
            means, spreads = window_stats(x, width)
            rows = []
            for i, v in enumerate(x[width:]):
                past = sorted(x[i:i + width])
                left, right = bisect_left(past, v), bisect_right(past, v)
                lo = v - (past[left - 1] if left else 0)
                hi = (past[right] if right < width else MAX_VALUE + 1) - v
                rank = left / width
                p = lo / (lo + hi)
                dev = abs(v - means[i]) / max(spreads[i], 1)
                rows.append((
                    rank, rank == 0, rank == 1, abs(rank - 0.5), abs(p - 0.5), p < 0.1, p > 0.9,
                    (lo + hi) * width / MAX_VALUE, min(lo, hi) * width / MAX_VALUE,
                    left != right, dev, dev > 1,
                ))
            ranks, *features = zip(*rows)
            out.append(std(ranks))
            out.extend(map(mean, features))
        return out

    def variation(self) -> Vector:
        out = []
        for width in (16, 48):
            rows = []
            for i in range(0, len(self.numbers) - width + 1, 4):
                values = self.numbers[i:i + width]
                jumps = self.jumps[i:i + width - 1]
                rows.append((
                    std(values), mean(jumps), sum(v <= 20 for v in jumps) / len(jumps),
                    mean(self.turns[i:i + width - 2]), sum(v % 5 == 0 for v in values) / width,
                    sum(v < 100 for v in values) / width, sum(v <= 22 or v >= 334 for v in values) / width,
                ))
            columns = list(zip(*rows))
            centers = list(map(mean, columns))
            centered = [[v - m for v in col] for col, m in zip(columns, centers)]
            n = len(rows)
            for i, col in enumerate(columns):
                out.extend((centers[i], std(col), col[-1] - col[0], mean(col[n // 2:]) - mean(col[:n // 2])))
                out.extend(dot(centered[i], other) / (n - 1) for other in centered[i + 1:])
        return out

    def summary(self) -> Vector:
        x, jumps, changes = self.numbers, self.jumps, self.turns
        scaled = [(v - 178) / 177 for v in x]
        distances = list(map(abs, scaled))
        n = len(x)
        return [
            mean(scaled), std(scaled), mean(distances),
            sum(v ** 3 for v in distances) / n, sum(v ** 6 for v in distances) / n,
            sum(v > 0.75 for v in distances) / n, sum(v > 0.9 for v in distances) / n,
            sum(v % 2 for v in x) / n, sum(v % 5 == 0 for v in x) / n, sum(v % 10 == 0 for v in x) / n,
            mean(changes), dot(changes[:-1], changes[1:]) / (n - 3),
            mean(jumps) / MAX_VALUE, sum(d <= 20 for d in jumps) / (n - 1),
            sum(d > 200 for d in jumps) / (n - 1), sum(d > 280 for d in jumps) / (n - 1),
        ]

    def transitions(self) -> tuple[Vector, Vector, Vector]:
        bins = [(v - 1) // 71 for v in self.numbers]
        pairs = []
        for lag in range(2, 6):
            counts = [0] * 25
            for a, b in zip(bins, bins[lag:]):
                counts[5 * a + b] += 1
            pairs.extend(c / (len(bins) - lag) for c in counts)
        triples = [0] * 125
        moves = [0] * 24
        for i, turn in enumerate(self.turns):
            triples[25 * bins[i] + 5 * bins[i + 1] + bins[i + 2]] += 1
            before = self.jumps[i] * 4 // MAX_VALUE
            after = self.jumps[i + 1] * 3 // MAX_VALUE
            moves[6 * before + 3 * turn + after] += 1
        n = len(self.turns)
        return pairs, [c / n for c in triples], [c / n for c in moves]


def segment_features(numbers: list[int]) -> Vector:
    n = len(numbers)
    steps = lag_differences(numbers)
    jumps = list(map(abs, steps))
    changes = turns(steps)
    return [
        mean(numbers), std(numbers),
        sum(v <= 22 for v in numbers) / n, sum(v >= 334 for v in numbers) / n,
        sum(v < 100 for v in numbers) / n, sum(v % 2 for v in numbers) / n,
        sum(v % 10 == 0 for v in numbers) / n, sum(v % 10 == 5 for v in numbers) / n,
        (n - len(set(numbers))) / n, mean(jumps), std(jumps),
        sum(v <= 20 for v in jumps) / (n - 1), sum(v >= 200 for v in jumps) / (n - 1),
        sum(v >= 280 for v in jumps) / (n - 1), mean(changes), dot(changes[:-1], changes[1:]) / (n - 3),
        sum(v % 10 == 0 for v in jumps) / (n - 1), sum(v % 2 == 0 for v in jumps) / (n - 1),
    ]


def describe(numbers: list[int]) -> Vector:
    n = len(numbers)
    ordered = sorted(numbers)
    out = segment_features(numbers)
    for q in (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975, 0.99):
        position = (n - 1) * q
        lower = ordered[int(position)]
        out.append(lower + (position % 1) * (ordered[math.ceil(position)] - lower))
    for k in (5, 10, 20, 40, 80):
        out.extend((bisect_right(ordered, k) / n, (n - bisect_right(ordered, MAX_VALUE - k)) / n))
    out.extend((std(numbers), sum(abs(v - 178) for v in numbers) / n, sum((v - 178) ** 4 for v in numbers) / n))

    for width in (2, 4, 8, 16, 32):
        near, minimum, maximum = [], [], []
        for row in windows(numbers, width + 1):
            past = sorted(row[:-1])
            v = row[-1]
            i = bisect_left(past, v)
            near.append(min(50, v - past[i - 1] if i else 50, past[i] - v if i < width else 50))
            past.insert(i, v)
            gaps = lag_differences(past)
            minimum.append(min(gaps))
            maximum.append(max(gaps))
        means, spreads = window_stats(numbers, width + 1)
        out.extend((mean(near), std(near)))
        out.extend(sum(v <= threshold for v in near) / len(near) for threshold in (2, 10, 20))
        out.extend((mean(minimum), mean(maximum), mean(spreads), std(means)))

    if n >= 163:
        cuts = [0, 32, 96, n - 64, n]
    else:
        cuts = [i * (n // 4) + min(i, n % 4) for i in range(5)]
    parts = [segment_features(numbers[a:b]) for a, b in zip(cuts, cuts[1:])]
    for left, right in ((0, 3), (1, 2)):
        out.extend(a - b for a, b in zip(parts[left], parts[right]))
    return out


def overlap(a: list[int], b: list[int]) -> Vector:
    out = []
    for limit in (16, 48, 96, 160, None):
        left, right = a[:limit], b[:limit]
        n = min(len(left), len(right))
        f, g = Counter(left), Counter(right)
        shared = f.keys() & g.keys()
        out.extend((
            sum(x == y for x, y in zip(left, right)) / n,
            sum(abs(x - y) <= 20 for x, y in zip(left, right)) / n,
            sum(f[v] * g[v] for v in shared) / (len(left) * len(right)),
            sum(min(f[v], g[v]) for v in shared) / n,
            len(shared) / len(f.keys() | g.keys()),
        ))
    return out


class Group(NamedTuple):
    linear: list[Matrix]
    radial: list[Matrix]


def group_features(replies: list[Reply]) -> Group:
    numbers = [r.numbers for r in replies]
    occurrences = [Occurrences(x) for x in numbers]
    variation = [std(col) for col in zip(*(describe(x) for x in numbers))]
    linear = [
        *zip(*(r.positional for r in replies)),
        [o.recurrence() for o in occurrences],
        [r.direction() for r in replies],
        [o.rank_features() for o in occurrences],
        [o.coverage() for o in occurrences],
        [r.placement() for r in replies],
        [r.arithmetic() for r in replies],
        [overlap(a, b) for a, b in zip(numbers, numbers[1:] + numbers[:1])],
        [variation],
        *zip(*(r.transitions() for r in replies)),
    ]
    radial = [
        [r.motion(o.midranks) for r, o in zip(replies, occurrences)],
        [r.neighborhood() for r in replies],
        [o.novelty() for o in occurrences],
        [r.variation() for r in replies],
        [r.summary() for r in replies],
    ]
    return Group(linear, radial)


def rescale(values: Vector, centers: Vector, scales: Vector) -> Vector:
    return [(value - center) / scale for value, center, scale in zip(values, centers, scales)]


def transform(blocks: Sequence[Vector], params: list[dict], weights: Sequence[float]) -> Vector:
    features = []
    for block, param, weight in zip(blocks, params, weights):
        scaled = normalize(rescale(block, param["mean"], param["scale"]))
        scale = math.sqrt(weight)
        features.extend(value * scale for value in scaled)
    return features


def reference_similarity(queries: list[Vector], references: list[list[Vector]]) -> Vector:
    query_norms = [dot(query, query) for query in queries]
    scores = []
    for model_references in references:
        norms = [dot(ref, ref) for ref in model_references]
        nearest_distances = []
        for query, query_norm in zip(queries, query_norms):
            distances = sorted(
                max(0.0, query_norm + norm - 2 * dot(query, ref))
                for norm, ref in zip(norms, model_references)
            )
            nearest_distances.append(mean(distances[:7]))
        scores.append(-median(nearest_distances))
    return scores


def subtract_projection(values: Vector, basis: list[Vector]) -> Vector:
    if not basis:
        return values
    coefficients = [dot(values, row) for row in basis]
    return [value - dot(coefficients, column) for value, column in zip(values, zip(*basis))]


def baseline(blocks: tuple[Vector, Vector], bank: dict) -> Vector:
    marginal_bank = bank["hellinger"]
    ordered_bank = bank["ordered_blocks"]
    marginal = rescale(blocks[0], marginal_bank["feature_mean"], marginal_bank["feature_scale"])
    marginal = normalize(subtract_projection(marginal, marginal_bank["nuisance_basis"]))
    marginal_scores = z_scores([dot(marginal, row) for row in marginal_bank["centroids"]])

    ordered = rescale(blocks[1], ordered_bank["feature_mean"], ordered_bank["feature_scale"])
    raw = normalize(ordered)
    projected = normalize(subtract_projection(ordered, ordered_bank["nuisance_basis"]))
    environments = zip(*ordered_bank["environment_centroids"])
    templates = z_scores([max(dot(raw, row) for row in rows) for rows in environments])
    nuisance = z_scores([dot(projected, row) for row in ordered_bank["centroids"]])
    ordered_scores = z_scores([(a + b) * 0.5 for a, b in zip(templates, nuisance)])
    return [(a + b) * 0.5 for a, b in zip(marginal_scores, ordered_scores)]


def initial_ranking(replies: list[Reply], ranker: dict) -> Vector:
    lda, queries, baselines, positional = [], [], [], []
    head = ranker["positional"]
    for reply in replies:
        blocks = reply.distribution
        head_features = distribution_features(reply.numbers[:128])
        head_query = transform(head_features, ranker["head_params"], DISTRIBUTION_WEIGHTS)
        lda.append(z_scores([
            dot(row, head_query) + bias for row, bias in zip(ranker["lda_weights"], ranker["lda_bias"])
        ]))
        queries.append(transform(blocks, ranker["full_params"], DISTRIBUTION_WEIGHTS))
        baselines.append(baseline(blocks, ranker["bank"]))

        features = transform(reply.positional, head["params"], (0.6, 0.15, 0.125, 0.125))
        positional.append(z_scores([
            dot(row, features) + bias for row, bias in zip(head["weights"], head["bias"])
        ]))

    discriminant = z_scores(column_means(lda))
    nearest = z_scores(reference_similarity(queries, ranker["references"]))
    baseline_scores = z_scores(column_means(baselines))
    frequency = z_scores([
        0.5 * a + 0.25 * b + 0.25 * c for a, b, c in zip(discriminant, nearest, baseline_scores)
    ])
    position = z_scores(column_means(positional))
    blend = ranker["blend"]
    return [blend["frequency"] * f + blend["positional"] * p for f, p in zip(frequency, position)]


def reference_groups(words: Sequence[float]) -> Iterator[Group]:
    """检测器依次存放组数和每组的三条回答，每条以长度开头。"""
    offset = 1
    for _ in range(int(words[0])):
        replies = []
        for _ in range(SAMPLE_COUNT):
            if offset >= len(words):
                raise ValueError("重排参考数据不完整")
            length = int(words[offset])
            end = offset + 1 + length
            if length < MIN_NUMBERS or end > len(words):
                raise ValueError("重排参考回答长度无效")
            numbers = list(map(int, words[offset + 1:end]))
            if min(numbers) < 1 or max(numbers) > MAX_VALUE:
                raise ValueError("重排参考回答超出取值范围")
            replies.append(Reply(numbers))
            offset = end
        yield group_features(replies)
    if offset != len(words):
        raise ValueError("重排参考组长度不匹配")


def pool_blocks(blocks: Sequence[Matrix], mass: Vector) -> Matrix:
    """最后一组是待测回答，标准化只使用前面的参考组。"""
    rows = [row for block in blocks[:-1] for row in block]
    weights = [m / len(block) for m, block in zip(mass, blocks[:-1]) for _ in block]
    centers, scales = [], []
    for col in zip(*rows):
        center = dot(col, weights)
        sd = math.sqrt(sum(w * (v - center) ** 2 for v, w in zip(col, weights)))
        centers.append(center)
        scales.append(sd if sd >= 1e-10 else 1.0)
    return [
        column_means([normalize(rescale(row, centers, scales)) for row in block])
        for block in blocks
    ]


def kernel(groups: list[Group], mass: Vector) -> Matrix:
    linear = [[] for _ in groups]
    radial = [[] for _ in groups]
    # 线性核的前五块为初排特征和重复统计，其余十块等权。
    weights = [0.6 * w for w in (0.48, 0.12, 0.1, 0.1, 0.2)] + [0.4 / 10] * 10
    for weight, blocks in zip(weights, zip(*(g.linear for g in groups))):
        scale = math.sqrt(weight)
        for dest, values in zip(linear, pool_blocks(blocks, mass)):
            dest.extend(v * scale for v in values)
    for blocks in zip(*(g.radial for g in groups)):
        for dest, values in zip(radial, pool_blocks(blocks, mass)):
            dest.extend(values)

    radial_blocks = len(groups[0].radial)
    norms = [dot(row, row) for row in radial]
    result = [[0.0] * len(groups) for _ in groups]
    for i in range(len(groups)):
        for j in range(i + 1):
            distance = max(0.0, norms[i] + norms[j] - 2 * dot(radial[i], radial[j])) / radial_blocks
            value = 0.75 * dot(linear[i], linear[j]) + 0.25 * math.exp(-distance)
            result[i][j] = result[j][i] = value
    return result


def solve_positive_definite(matrix: Matrix, rhs: Vector) -> Vector:
    """Cholesky 分解，原地解对称正定方程。"""
    for i, row in enumerate(matrix):
        for j in range(i):
            other = matrix[j]
            row[j] = (row[j] - dot(row[:j], other[:j])) / other[j]
        diagonal = row[i] - dot(row[:i], row[:i])
        if diagonal <= 0:
            return [0.0] * len(rhs)
        row[i] = math.sqrt(diagonal)
        rhs[i] = (rhs[i] - dot(row[:i], rhs[:i])) / row[i]
    for i in reversed(range(len(rhs))):
        rhs[i] = (rhs[i] - sum(matrix[j][i] * rhs[j] for j in range(i + 1, len(rhs)))) / matrix[i][i]
    return rhs


def rerank(scores: Vector, replies: list[Reply], references: list[Vector]) -> None:
    top = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:4]
    counts = [int(references[i][0]) for i in top]
    n = sum(counts)
    if min(counts) < 1 or n > 1024:
        raise ValueError("重排参考组数量无效")

    groups = [group for i in top for group in reference_groups(references[i])]
    groups.append(group_features(replies))
    sizes = [count for count in counts for _ in range(count)]
    mass = [1 / (len(top) * size) for size in sizes]
    gram = kernel(groups, mass)
    centers = [dot(row[:n], mass) for row in gram]
    grand = dot(centers[:n], mass)
    query = gram.pop()[:n]
    for i, row in enumerate(gram):
        row.pop()
        for j in range(n):
            row[j] += grand - centers[i] - centers[j]
        query[i] += grand - centers[i] - centers[n]

    # 每个候选的总权重相同。把组权重移到正则项，单次求解即可得到各候选的修正量。
    ridge = 0.1 * sum(row[i] / sizes[i] for i, row in enumerate(gram)) / n
    for i, row in enumerate(gram):
        row[i] += ridge * sizes[i]
    coefficients = solve_positive_definite(gram, query)
    start = 0
    for index, count in zip(top, counts):
        scores[index] += sum(coefficients[start:start + count])
        start += count


def calibrated_probabilities(scores: Vector, detector: dict) -> Vector | None:
    calibration = detector.get("calibration")
    if not isinstance(calibration, dict):
        return None
    binding = calibration.get("binding")
    tau = calibration.get("transition_tau")
    if (
        calibration.get("schema") != "shared-confidence-v2"
        or calibration.get("method") != "ranking-temperature"
        or not isinstance(binding, dict)
        or not isinstance(tau, (int, float))
        or isinstance(tau, bool)
        or not 0.001 <= tau <= 1000
        or binding.get("base_sha256") != detector["base_sha256"]
        or binding.get("reference_sha256") != detector["source_reference_sha256"]
        or binding.get("model_ids") != detector["model_ids"]
    ):
        return None

    maximum = max(scores)
    weights = [math.exp(tau * (score - maximum)) for score in scores]
    total = sum(weights)
    return [weight / total for weight in weights]


def score_replies(replies: list[list[int]], models: list[dict], detector: dict) -> list[Candidate]:
    features = [Reply(numbers) for numbers in replies]
    scores = initial_ranking(features, detector["ranker"])
    complete = len(replies) == SAMPLE_COUNT
    if complete:
        rerank(scores, features, detector["rerank"])
    if len(scores) != len(models) or not all(map(math.isfinite, scores)):
        raise ValueError("排名计算产生无效数值")
    probabilities = calibrated_probabilities(scores, detector) if complete else None
    candidates = [
        Candidate(model["id"], model["display_name"], score, probability)
        for model, score, probability in zip(models, scores, probabilities or [None] * len(scores))
    ]
    return sorted(candidates, key=lambda candidate: -candidate.score)


def resolve_codex_executable() -> str:
    # Windows 的 npm 安装依赖带扩展名的 shim。
    for name in ("codex.cmd", "codex.exe", "codex") if os.name == "nt" else ("codex",):
        executable = shutil.which(name)
        if executable:
            return executable
    raise RuntimeError("找不到 codex，请确认已安装并加入 PATH")


def run_codex(executable: str, prompt: str, model: str, effort: str) -> str:
    command = [
        executable, "exec", "--ephemeral", "--json", "--skip-git-repo-check", "-s", "read-only",
        "--disable", "memories", "-c", f"model_reasoning_effort={effort}", "-c", "notify=[]", "-m", model,
    ]
    process = subprocess.run(
        command, input=prompt, capture_output=True, text=True, encoding="utf-8", errors="replace",
        # 避免独立的 ai-memory 钩子记录测试会话。
        env={**os.environ, "AI_MEMORY_CAPTURE_OWNER": "automation"},
    )
    if process.returncode != 0:
        raise RuntimeError(process.stderr.strip() or process.stdout.strip() or "codex exec 执行失败")
    answer = ""
    for line in process.stdout.splitlines():
        if line.startswith("{"):
            event = json.loads(line)
            item = event.get("item") or {}
            if event.get("type") == "item.completed" and item.get("type") == "agent_message":
                answer = item.get("text", "")
    return answer


def minimum_numbers(expected: int) -> int:
    return max(MIN_NUMBERS, math.ceil(expected * 0.55))


class Sample(NamedTuple):
    numbers: list[int]
    seconds: float
    retries: int
    error: str | None


def sample_challenge(executable: str, challenge: Challenge, model: str, effort: str, retries: int) -> Sample:
    minimum = minimum_numbers(challenge.expected_count)
    started = time.monotonic()
    for attempt in range(retries + 1):
        if attempt:
            time.sleep(1)
        try:
            numbers = parse_numbers(run_codex(executable, challenge.prompt, model, effort))
        except (OSError, RuntimeError, ValueError) as exc:
            numbers = []
            error = " ".join(str(exc).split()) or "codex exec 执行失败"
        else:
            if len(numbers) >= minimum:
                return Sample(numbers, time.monotonic() - started, attempt, None)
            error = f"有效整数仅 {len(numbers)} 个，至少需要 {minimum} 个"
    return Sample(numbers, time.monotonic() - started, retries, error)


def collect_replies(
    executable: str, challenges: list[Challenge], model: str, effort: str, retries: int,
) -> list[list[int]]:
    row = "{:>1}  {:>4}  {:>4}  {:>7}  {}".format
    print(row("#", "Want", "Got", "Time(s)", "OK"))
    print(row("-", "----", "----", "-------", "--"), flush=True)
    replies, errors = {}, {}
    with ThreadPoolExecutor(len(challenges)) as pool:
        futures = {
            pool.submit(sample_challenge, executable, challenge, model, effort, retries): index
            for index, challenge in enumerate(challenges, 1)
        }
        for future in as_completed(futures):
            index = futures[future]
            want = challenges[index - 1].expected_count
            sample = future.result()
            if sample.error:
                errors[index] = sample.error
                status = "✗"
            else:
                replies[index] = sample.numbers[:want]
                status = "✓"
            if sample.retries:
                status += f"（重试 {sample.retries} 次）"
            print(row(index, want, len(sample.numbers), f"{sample.seconds:.1f}", status), flush=True)

    for index, message in sorted(errors.items()):
        print(f"#{index}: {message}")
    return [replies[index] for index in sorted(replies)]


def print_ranking(candidates: list[Candidate], model: str) -> None:
    shown = candidates[:5]
    width = max(len(candidate.display_name) for candidate in shown)
    print(f"#  {'Model':<{width}}  {'Score':>7}  {'Confidence':>10}")
    for place, candidate in enumerate(shown, 1):
        probability = candidate.probability
        confidence = f"{probability:.1%}" if probability is not None else "-"
        print(f"{place}  {candidate.display_name:<{width}}  {candidate.score:>7.3f}  {confidence:>10}")

    print()
    if MODEL_ALIASES.get(model, model) == candidates[0].model_id:
        print("\033[32m✓ 与测试模型一致\033[0m")
    else:
        print("\033[31m✗ 与测试模型不一致\033[0m")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--model", required=True, help="要测试的 Codex 模型名")
    parser.add_argument(
        "-r", "--reasoning-effort", default="low", help="推理强度，默认 low",
    )
    parser.add_argument("--retries", type=int, default=1, help="每题失败后的重试次数，默认 1，设为 0 关闭")
    args = parser.parse_args()
    if args.retries < 0:
        parser.error("--retries 必须为非负整数")

    try:
        executable = resolve_codex_executable()
        models, detector, templates = load_reference()
        challenges = generate_challenges(templates)
        replies = collect_replies(executable, challenges, args.model, args.reasoning_effort, args.retries)
        print()
        if not replies:
            print("测试失败：没有有效回答")
        elif not model_like(replies):
            print("测试失败：不像语言模型的回答，近邻数字的变化与参考库不符")
        else:
            print_ranking(score_replies(replies, models, detector), args.model)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"测试失败：{exc}\n")


if __name__ == "__main__":
    main()
