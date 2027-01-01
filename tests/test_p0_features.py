"""Unit and regression tests for P0 upgrades: incremental KB, low-score gate, SVG toolpath, and UI."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pymupdf

import ingest
from src.generation.pipeline import answer_markdown, ask
from src.nc.turning import Setup, contour, plan, postprocess, render_toolpath_svg, verify
from src.retrieval.chunks import page_chunks, parse_page_spec
from src.retrieval.store import library_summary

ROOT = Path(__file__).resolve().parents[1]


def _make_sample_pdf(path: Path, lines: list[str]):
    with pymupdf.open() as doc:
        for text in lines:
            page = doc.new_page(width=400, height=300)
            page.insert_text((30, 50), text)
        doc.save(path)


class P0FeatureTests(TestCase):
    def test_parse_page_spec(self):
        self.assertIsNone(parse_page_spec(""))
        self.assertEqual(parse_page_spec("19"), [19])
        self.assertEqual(parse_page_spec("1-3, 19，22~23"), [1, 2, 3, 19, 22, 23])
        for bad in ("0", "5-2", "abc", "1-"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_page_spec(bad)

    def test_chinese_table_caption_accepted(self):
        page = {
            "source": "demo.pdf",
            "page": 3,
            "blocks": [],
            "tables": [
                {
                    "id": "p3-t1",
                    "bbox": [0, 0, 100, 100],
                    "preceding_text": "表 2 典型车削参数表",
                    "raw_rows": [["材料", "速度"], ["45钢", "120 m/min"]],
                    "rows": [["材料", "速度"], ["45钢", "120 m/min"]],
                }
            ],
        }
        chunks = list(page_chunks(page))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["kind"], "table_row")
        self.assertIn("45钢", chunks[0]["text"])

    def test_incremental_add_reuses_vectors_and_remove_calls_no_api(self):
        calls = []

        def fake_vectors(_client, _cfg, texts):
            calls.append(len(texts))
            return [[0.01 * (i + 1)] * 1024 for i in range(len(texts))]

        with TemporaryDirectory() as tmp, patch.object(ingest, "vectors", side_effect=fake_vectors):
            tmp_path = Path(tmp)
            idx = tmp_path / "idx"
            pdf_a = tmp_path / "a.pdf"
            pdf_b = tmp_path / "b.pdf"
            _make_sample_pdf(pdf_a, ["CA6140 roughing lathe cutting speed 120 m/min"])
            _make_sample_pdf(pdf_b, ["XD-40A milling keyway fixture V block dividing head"])

            res1 = ingest.add_pdf(pdf_a, root=idx, dense=True)
            self.assertEqual(res1["added_chunks"], 1)
            self.assertEqual(calls, [1])

            res2 = ingest.add_pdf(pdf_b, root=idx, dense=True)
            self.assertEqual(res2["total_chunks"], 2)
            # Only the newly added PDF chunk should be embedded; pdf_a vector is reused.
            self.assertEqual(calls, [1, 1])

            summary = library_summary(idx)
            self.assertEqual(len(summary["documents"]), 2)
            self.assertTrue(summary["has_dense"])

            removed = ingest.remove_source("a.pdf", root=idx)
            self.assertEqual(removed["removed_chunks"], 1)
            self.assertEqual(removed["total_chunks"], 1)
            # Removing a document makes zero embedding API calls.
            self.assertEqual(calls, [1, 1])

    def test_low_rerank_score_short_circuits_without_calling_llm(self):
        fake_hits = {
            "rerank": [
                {"id": "1", "source": "MMC-B196C.pdf", "page": 19, "kind": "text", "text": "MC6015 FP", "rerank_score": 0.004}
            ]
        }
        with patch("src.generation.pipeline.search", return_value=fake_hits), patch(
            "src.generation.pipeline.chat", side_effect=AssertionError("LLM must not be called when gated")
        ):
            ans = ask("预测明天彩票号码", mode="rerank", min_rerank_score=0.05)
        self.assertEqual(ans["status"], "insufficient")
        self.assertEqual(ans["method"], "gated")
        self.assertTrue(ans["trace"]["gated_out"])
        md = answer_markdown(ans)
        self.assertIn("资料不足，无法确定", md)

    def test_demo_dxfs_and_svg_toolpath(self):
        job = Setup.model_validate_json((ROOT / "examples/教学工单.json").read_text(encoding="utf-8"))
        limits = [(230, 395), (0.08, 0.25), (0.1, 1.0)]
        for name, expected in [("两阶外圆.dxf", [30, 31]), ("三阶外圆.dxf", [29, 30, 31])]:
            sections = contour(ROOT / "examples" / name)
            passes = plan(sections, job, limits)
            code = postprocess(passes, job)
            self.assertEqual(verify(code, sections, job), expected)
            svg = render_toolpath_svg(sections, job, passes)
            self.assertIn("<svg", svg)
            self.assertIn("G01 精车", svg)
        with self.assertRaisesRegex(ValueError, "直线"):
            contour(ROOT / "examples/圆弧轮廓_拦截样例.dxf")

    def test_gradio_app_builds_cleanly(self):
        import app

        ui = app.create_app()
        self.assertIsNotNone(ui)
