import io
import json
import unittest
from unittest.mock import patch

from pmca import v2 as unified


def run(data):
    return unified.read(io.BytesIO(json.dumps(data).encode()))["records"]


class Unified(unittest.TestCase):
    def test_partial_timeout(self):
        data = b'{"ID":"ok"}\n{"ID":"incomplete'
        with (
            patch.object(unified.Path, "exists", return_value=True),
            patch.object(unified.sp, "run", side_effect=unified.sp.TimeoutExpired("engine", 1, output=data)),
        ):
            self.assertEqual(unified.infer([]), {"ok": {"ID": "ok"}})

    def test_dates_and_addresses(self):
        for q in ("2026-12-12", "192.0.2.1", "1.2.3", "10.0.0.0/24"):
            self.assertEqual(unified.route(dict(q=q)), ("ask", q))

    def test_model_routing(self):
        tasks = [
            dict(kind="text", q="1.2.3"),
            dict(kind="ask", q="Explain addition"),
            dict(kind="code", language="C++20", q="説明して: vector<int>"),
            dict(kind="code", language="لغة تجريبية", q="Пример 🌍"),
            dict(kind="code", q="SELECT 42"),
        ]
        replies = {str(i): {"Value": t["q"], "Calls": [], "Judge": None} for i, t in enumerate(tasks)}
        with patch.object(unified, "infer", return_value=replies) as infer:
            rows = run(tasks)
        expected = [dict(t, id=str(i)) for i, t in enumerate(tasks)]
        expected[1]["kind"] = "general"
        expected[2].update(runtime="cpp", check="compile" if unified.policy.sandbox_enabled() else "syntax")
        infer.assert_called_once_with(expected)
        self.assertEqual([(r["kind"], r["value"]) for r in rows], [(t["kind"], t["q"]) for t in tasks])

    def test_invalid_language(self):
        tasks = [dict(kind="code", language=v, q="test") for v in (" ", "a\nb", "x" * 129, 1, None)]
        tasks.append(dict(kind="calc", language="Go", q="1"))
        with patch.object(unified, "infer") as infer:
            self.assertTrue(all(row["status"] == "unverified" for row in run(tasks)))
            infer.assert_not_called()

    def test_local(self):
        with patch.object(unified, "infer") as infer:
            rows = run(
                [
                    dict(q="what is -9/6?"),
                    dict(kind="workers", jobs=1),
                    dict(kind="calc", q="5//-2", division="trunc"),
                    dict(kind="count", q="π β"),
                    dict(q="how many CPU threads are available?"),
                ]
            )
            self.assertEqual(rows[0]["value"], "-3/2")
            self.assertEqual(rows[1]["value"]["value"], 1)
            self.assertEqual(rows[2]["value"], "-2")
            self.assertEqual(rows[3]["value"]["bytes"], 5)
            self.assertEqual(rows[4]["status"], "computed")
            infer.assert_not_called()

    def test_denied(self):
        with patch.object(unified, "infer") as infer:
            rows = run(
                [
                    dict(kind="python", q="print(5)"),
                    dict(kind="threads", host="remote.example.invalid"),
                    dict(kind="workers", jobs=True),
                    dict(kind="calc", q="1/0"),
                    dict(q="calculate 3**65"),
                ]
            )
            self.assertTrue(all(r["status"] == "unverified" for r in rows))
            infer.assert_not_called()

    def test_unavailable(self):
        with patch.object(unified, "infer", side_effect=TimeoutError):
            rows = run([dict(q="write a story"), dict(q="7*7")])
            self.assertEqual(rows[0]["status"], "unverified")
            self.assertEqual(rows[1]["value"], "49")

    def test_no_fallback(self):
        with patch.object(
            unified,
            "infer",
            return_value={"0": {"Error": "judge failed", "Value": "wrong"}},
        ):
            self.assertNotIn("value", run(dict(q="give advice"))[0])

    def test_limits(self):
        for data in ([], [dict(id="a", q="read")] * 2, [dict(q="test")] * 33):
            with self.assertRaises(ValueError):
                run(data)
