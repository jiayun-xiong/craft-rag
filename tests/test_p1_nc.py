"""Unit and integration tests for P1 multi-condition matching and multi-pass roughing/finishing."""
from pathlib import Path
from unittest import TestCase

from src.nc.turning import Setup, compile_job, conditions, contour, plan_detailed, postprocess, render_toolpath_svg, verify
from src.retrieval.store import DEFAULT_INDEX, current_snapshot, load

ROOT = Path(__file__).resolve().parents[1]


class P1MultiConditionNCTests(TestCase):
    def _mmc_hits(self):
        dest = current_snapshot(DEFAULT_INDEX)
        chunks = load(dest / "chunks.json")
        return [c for c in chunks.values() if c["source"] == "MMC-B196C.pdf" and c["kind"] == "table_row"]

    def test_multi_condition_matching_negative_and_positive_inserts(self):
        hits = self._mmc_hits()

        # 1. Negative insert, S45C, MC6025 FP, unstable finish turning
        s1 = Setup.model_validate_json((ROOT / "examples/多刀工单_MC6025.json").read_text(encoding="utf-8"))
        h1, lim1 = conditions(hits, s1)
        self.assertEqual((h1["table"], h1["row"]), ("p19-t1", 3))
        self.assertEqual(lim1, [(230.0, 375.0), (0.08, 0.25), (0.1, 1.0)])

        # 2. 7-degree positive insert, SS400 soft steel, <HB180, MC6015 FP, general finish turning
        s2 = Setup.model_validate_json((ROOT / "examples/软钢正角工单_SS400.json").read_text(encoding="utf-8"))
        h2, lim2 = conditions(hits, s2)
        self.assertEqual((h2["table"], h2["row"]), ("p19-t2", 2))
        self.assertEqual(lim2, [(250.0, 425.0), (0.04, 0.2), (0.2, 0.9)])

        # 3. Negative insert, SCM440, MC6015 LP, general light cutting
        s3 = s1.model_copy(update={"material": "SCM440", "tool": "MC6015 LP", "operation": "负角外圆一般轻切削"})
        h3, lim3 = conditions(hits, s3)
        self.assertEqual((h3["table"], h3["row"]), ("p19-t1", 4))
        self.assertEqual(lim3[2], (0.3, 2.0))

        # 4. Mismatched hardness for soft steel (<HB180) must be rejected
        with self.assertRaises(ValueError):
            conditions(hits, s2.model_copy(update={"hardness_hb": 260}))

    def test_multipass_roughing_and_finishing_replay_and_svg(self):
        job = Setup.model_validate_json((ROOT / "examples/多刀工单_MC6025.json").read_text(encoding="utf-8"))
        sections = contour(ROOT / "examples/深余量多刀阶梯轴.dxf")
        limits = [(230.0, 375.0), (0.08, 0.25), (0.1, 1.0)]

        # Single-pass mode must reject deep stock allowance (38 -> 34 => ap=2.0 > 1.0)
        with self.assertRaisesRegex(ValueError, "multi_pass"):
            plan_detailed(sections, job.model_copy(update={"multi_pass": False}), limits)

        # Multi-pass mode decomposes into layered roughing + 0.25 mm finishing
        detailed = plan_detailed(sections, job, limits)
        stages = [p["stage"] for p in detailed]
        self.assertGreaterEqual(stages.count("rough"), 4)
        self.assertEqual(stages.count("finish"), 3)
        passes = [(p["diameter_mm"], p["z_end_mm"]) for p in detailed]
        code = postprocess(passes, job, detailed)
        self.assertIn("(ROUGH PASS", code)
        self.assertIn("(FINISH PASS", code)
        self.assertEqual(verify(code, sections, job), [30.0, 32.0, 34.0])

        svg = render_toolpath_svg(sections, job, passes, detailed)
        self.assertIn("G01 粗车", svg)
        self.assertIn("G01 精车", svg)

    def test_compile_job_end_to_end_bm25_presets(self):
        for dxf_name, job_name, expected_table, expected_diams in [
            ("深余量多刀阶梯轴.dxf", "多刀工单_MC6025.json", ("p19-t1", 3), [30.0, 32.0, 34.0]),
            ("两阶外圆.dxf", "软钢正角工单_SS400.json", ("p19-t2", 2), [30.0, 31.0]),
        ]:
            job = Setup.model_validate_json((ROOT / "examples" / job_name).read_text(encoding="utf-8"))
            nc, report = compile_job(ROOT / "examples" / dxf_name, job, mode="bm25")
            self.assertEqual((report["table"], report["row"]), expected_table)
            self.assertEqual(report["replay_diameters_mm"], expected_diams)
            self.assertIn("G97 S", nc)
            self.assertIn("<svg", report["svg"])
