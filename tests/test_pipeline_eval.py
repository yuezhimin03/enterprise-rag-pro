import os, unittest
from unittest.mock import patch
from enterprise_rag_pro.evaluation import evaluate, recall_at_k, reciprocal_rank
from enterprise_rag_pro.generation import (DeepSeekGenerator, build_prompt,
    citation_coverage, extract_citations)
from enterprise_rag_pro.index import IncrementalIndex
from enterprise_rag_pro.models import Document, UserContext
from enterprise_rag_pro.pipeline import PipelineConfig, RAGPipeline

def make_pipeline(**cfg):
    docs = [Document("leave", "考勤与请假制度",
                     "# 考勤与请假制度\n## 年假规则\n入职满一年享有五天带薪年假，年假上限十五天，年假需提前三天申请。"),
            Document("salary", "薪酬核算规范",
                     "# 薪酬核算规范\n## 发薪\n每月十日发放上月工资，薪酬核算双人复核。",
                     department="财务", visibility="restricted",
                     allowed_departments=("财务",), allowed_roles=("finance",))]
    idx = IncrementalIndex(); idx.build(docs)
    from enterprise_rag_pro.generation import ExtractiveGenerator
    return RAGPipeline(idx, generator=ExtractiveGenerator(),
                       config=PipelineConfig(**cfg) if cfg else None)

class TestPipeline(unittest.TestCase):
    def test_answer_has_citations_and_coverage(self):
        ans = make_pipeline().ask("年假有几天，上限多少？", UserContext(department="人事"))
        self.assertFalse(ans.refused)
        self.assertTrue(ans.citations)
        self.assertGreaterEqual(ans.citation_coverage, 0.5)
        self.assertIn("五天", ans.answer)
    def test_low_confidence_refusal(self):
        ans = make_pipeline().ask("世界杯足球决赛比分是多少？", UserContext())
        self.assertTrue(ans.refused)
        self.assertIn("无法回答", ans.answer)
    def test_empty_question_refused(self):
        self.assertTrue(make_pipeline().ask("  ").refused)
    def test_acl_blocks_answer_and_leak(self):
        ans = make_pipeline().ask("薪酬核算双人复核流程是什么？",
                                  UserContext(department="销售", roles=("sales",)))
        self.assertTrue(ans.refused)
        self.assertFalse(any(s["doc_id"] == "salary" for s in ans.sources))
        self.assertNotIn("双人复核", ans.answer)
    def test_threshold_configurable(self):
        strict = make_pipeline(min_confidence=0.99)
        self.assertTrue(strict.ask("年假有几天？", UserContext()).refused)
    def test_generator_failure_falls_back(self):
        pipe = make_pipeline()
        class Boom:
            name = "boom"
            def generate(self, q, s): raise RuntimeError("down")
        pipe.generator = Boom()
        ans = pipe.ask("年假有几天？", UserContext())
        self.assertFalse(ans.refused)
        self.assertIn("fallback", ans.generator)

class TestGenerationHelpers(unittest.TestCase):
    def test_citation_coverage_full_and_partial(self):
        self.assertEqual(citation_coverage("年假五天[a#0-x]。上限十五天[a#0-x]。"), 1.0)
        self.assertAlmostEqual(citation_coverage("年假五天[a#0-x]。上限十五天。"), 0.5)
    def test_citation_after_punctuation_attributed(self):
        self.assertEqual(citation_coverage("年假五天。[a#0-x]"), 1.0)
    def test_invalid_citation_not_counted(self):
        self.assertEqual(citation_coverage("年假五天[fake#9-z]。", {"a#0-x"}), 0.0)
        self.assertEqual(extract_citations("x[a#0-1] y[b#1-2]", {"a#0-1"}), ["a#0-1"])
    def test_prompt_contains_citation_constraint(self):
        pipe = make_pipeline()
        ranked = pipe.search("年假", UserContext())
        prompt = build_prompt("年假几天？", ranked)
        self.assertIn("只能依据", prompt); self.assertIn(ranked[0].chunk.chunk_id, prompt)
    def test_deepseek_requires_env_key(self):
        with patch.dict(os.environ, {}, clear=True):
            gen = DeepSeekGenerator()
            self.assertFalse(gen.available)
            self.assertEqual(gen.model, "deepseek-flash")
            with self.assertRaises(RuntimeError):
                gen.generate("q", [])
    def test_deepseek_reads_env_only(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-placeholder",
                                     "DEEPSEEK_MODEL": "custom-model"}, clear=True):
            gen = DeepSeekGenerator()
            self.assertTrue(gen.available); self.assertEqual(gen.model, "custom-model")
            self.assertEqual(gen.base_url, "https://api.deepseek.com")

class TestEvaluationMetrics(unittest.TestCase):
    def test_recall_at_k(self):
        self.assertEqual(recall_at_k(["a", "b", "c"], {"b"}, 1), 0.0)
        self.assertEqual(recall_at_k(["a", "b", "c"], {"b"}, 3), 1.0)
        self.assertEqual(recall_at_k(["a", "b"], {"a", "b"}, 1), 0.5)
    def test_reciprocal_rank(self):
        self.assertEqual(reciprocal_rank(["a", "b"], {"a"}), 1.0)
        self.assertEqual(reciprocal_rank(["a", "b"], {"b"}), 0.5)
        self.assertEqual(reciprocal_rank(["a"], {"z"}), 0.0)
    def test_evaluate_end_to_end(self):
        cases = [{"id": "1", "question": "年假有几天上限多少", "department": "人事",
                  "expected_doc_ids": ["leave"], "should_refuse": False},
                 {"id": "2", "question": "世界杯足球决赛比分", "department": "综合",
                  "expected_doc_ids": [], "should_refuse": True}]
        report = evaluate(make_pipeline(), cases)
        self.assertEqual(report["metrics"]["recall@1"], 1.0)
        self.assertEqual(report["metrics"]["refusal_accuracy"], 1.0)
        self.assertEqual(report["metrics"]["citation_hit"], 1.0)

class TestServer(unittest.TestCase):
    def test_http_ask_and_health(self):
        import json, threading, urllib.request
        from http.server import ThreadingHTTPServer
        from enterprise_rag_pro.server import make_handler
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(make_pipeline()))
        t = threading.Thread(target=server.serve_forever, daemon=True); t.start()
        try:
            port = server.server_address[1]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as r:
                self.assertEqual(json.load(r)["status"], "ok")
            req = urllib.request.Request(f"http://127.0.0.1:{port}/api/ask",
                data=json.dumps({"question": "年假有几天？", "department": "人事"}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=5) as r:
                body = json.load(r)
            self.assertFalse(body["refused"]); self.assertTrue(body["citations"])
        finally:
            server.shutdown()

if __name__ == "__main__":
    unittest.main()
