"""Trusted computation. No model output, scores or judge inputs in this interface."""

import ast
import operator as op
import os
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv,
    ast.Mod: op.mod,
}


def calculate(expression, division="floor"):
    if division not in ("floor", "trunc"):
        raise ValueError("invalid division mode")
    expression = expression.strip().translate(str.maketrans("×÷−", "*/-"))
    if len(expression) > 2048 or not re.fullmatch(r"[0-9.()+*/% \t-]+", expression):
        raise ValueError("expected a bounded numeric expression")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 256:
        raise ValueError("expression too complex")

    def visit(node):
        value = evaluate(node)
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > 4096:
            raise ValueError("result too large")
        return value

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(ast.get_source_segment(expression, node))
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            return visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            base, power = visit(node.left), visit(node.right)
            if power.denominator != 1 or abs(power) > 64:
                raise ValueError("unsupported exponent")
            return base ** int(power)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            a, b = visit(node.left), visit(node.right)
            if division == "trunc" and isinstance(node.op, (ast.FloorDiv, ast.Mod)):
                quotient = Fraction(int(a / b))
                return quotient if isinstance(node.op, ast.FloorDiv) else a - quotient * b
            return Fraction(OPS[type(node.op)](a, b))
        raise ValueError("unsupported expression")

    return str(visit(tree.body))


def measure(host, pid=None):
    if host not in ("local",) or (pid is not None and (type(pid) is not int or pid <= 0)):
        raise ValueError("invalid target")

    if host != "local":
        raise ValueError("local only")
    if sys.platform == "darwin":
        if pid:
            result = subprocess.check_output(["/bin/ps", "-M", "-o", "pid=", "-p", str(pid)], timeout=4, text=True)
            rows = [line for line in result.splitlines() if line.strip()]
            if not rows or any(line.strip() != str(pid) for line in rows):
                raise ValueError("thread listing")
            return dict(pid=pid, live_threads=len(rows), source="ps -M")
        active, cores = map(
            int,
            subprocess.check_output(
                ["/usr/sbin/sysctl", "-n", "hw.activecpu", "hw.physicalcpu"], timeout=4, text=True
            ).split(),
        )
        return dict(active=active, physical=cores, cpu_worker_hint=min(active, cores), source="sysctl")
    if pid:
        proc = Path("/proc", str(pid))

        def identity():
            return proc.joinpath("stat").read_text().rsplit(")", 1)[1].split()[19]

        start = identity()
        comm = (proc / "comm").read_text().strip()
        count = len(list((proc / "task").iterdir()))
        if count == 0 or start != identity():
            raise ValueError("process changed")
        return dict(
            pid=pid,
            comm=comm,
            start_ticks=start,
            live_threads=count,
            source="/proc/PID/task",
        )
    mask = os.sched_getaffinity(0)
    affinity = len(mask)
    cores = len(
        {Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip() for cpu in mask}
    )
    group = next(
        (line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines() if line.startswith("0::")),
        None,
    )
    if group is None:
        raise ValueError("cgroup v2 unavailable")
    root = Path("/sys/fs/cgroup")
    folder = (root / group.lstrip("/")).resolve()
    if not folder.is_relative_to(root) or not folder.is_dir():
        raise ValueError("cannot determine cgroup")
    limits = []
    while True:
        file = folder / "cpu.max"
        if file.exists():
            limit = parse_quota(file.read_text())
            if limit is not None:
                limits.append(limit)
        if folder == root:
            break
        folder = folder.parent
    return dict(
        scope="caller",
        affinity=affinity,
        physical_allowed=cores,
        quota_cpus=str(min(limits)) if limits else None,
        cpu_worker_hint=max(1, int(min([cores] + limits))),
        source="sched_getaffinity + topology + cgroup v2",
    )


def parse_quota(text):
    quota, period = text.split()
    if int(period) <= 0 or (quota != "max" and int(quota) <= 0):
        raise ValueError("invalid CPU quota")
    return None if quota == "max" else Fraction(int(quota), int(period))


def workers(host, jobs, slots=None):
    if type(jobs) is not int or jobs < 1 or (slots is not None and (type(slots) is not int or slots < 1)):
        raise ValueError("positive job and slot counts required")
    measured = measure(host)
    cap = measured["cpu_worker_hint"]
    return dict(
        measured=measured,
        jobs=jobs,
        caller_slot_limit=slots,
        value=min(cap, jobs, slots if slots is not None else jobs),
    )
