import unittest
from enterprise_rag_pro.bm25 import BM25Index
from enterprise_rag_pro.embeddings import CallableEmbedding, HashEmbedding, cosine
from enterprise_rag_pro.index import IncrementalIndex
from enterprise_rag_pro.models import Document, ScoredChunk, UserContext, Chunk
from enterprise_rag_pro.rerank import CallableReranker, CrossFeatureReranker
from enterprise_rag_pro.retrieval import HybridRetriever, reciprocal_rank_fusion
from enterprise_rag_pro.tokenize import tokenize

def doc(id_, content, **kw):
    return Document(doc_id=id_, title=kw.pop("title", id_), content=content, **kw)

class TestTokenizeBM25(unittest.TestCase):
    def test_cjk_bigrams(self):
        toks = tokenize("年假申请")
        self.assertIn("年假", toks); self.assertIn("申请", toks)
    def test_latin_tokens(self):
        self.assertIn("vpn", tokenize("申请 VPN 权限"))
    def test_bm25_ranks_relevant_first(self):
        bm = BM25Index().build([("1", "年假五天 年假申请"), ("2", "报销发票 报销时限"),
                                ("3", "年假上限十五天")])
        hits = bm.search("年假几天", ["1", "2", "3"])
        self.assertNotEqual(hits[0][0], "2")
        self.assertTrue(all(s > 0 for _, s in hits))
    def test_bm25_idf_rare_term_higher(self):
        bm = BM25Index().build([("1", "共同 稀有词"), ("2", "共同 其他"), ("3", "共同 其他")])
        self.assertGreater(bm.idf("稀有"), bm.idf("共同"))

class TestEmbeddings(unittest.TestCase):
    def test_hash_embedding_deterministic(self):
        e = HashEmbedding()
        self.assertEqual(e.embed("年假申请流程"), e.embed("年假申请流程"))
    def test_hash_embedding_similar_texts_closer(self):
        e = HashEmbedding()
        a = e.embed("年假申请需要提前三天")
        self.assertGreater(cosine(a, e.embed("年假申请提前三天提交")),
                           cosine(a, e.embed("股票市场指数上涨")))
    def test_hash_embedding_unit_norm(self):
        v = HashEmbedding().embed("测试文本内容")
        self.assertAlmostEqual(sum(x * x for x in v), 1.0, places=6)
    def test_callable_embedding_adapter(self):
        emb = CallableEmbedding(lambda texts: [[1.0, 0.0] for _ in texts], dim=2, name="fake-real")
        self.assertEqual(emb.embed("x"), [1.0, 0.0])
        with self.assertRaises(ValueError):
            CallableEmbedding(lambda texts: [[1.0] for _ in texts], dim=2).embed("x")

class TestFusionRerank(unittest.TestCase):
    def test_rrf_rewards_consensus(self):
        fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
        self.assertGreater(fused["a"], fused["c"])
        self.assertGreater(fused["b"], fused["d"])
        self.assertAlmostEqual(fused["a"], 1/61 + 1/62)
    def _scored(self, cid, text, title="制度", heading=("制度",), bm25=1.0, vec=0.1):
        chunk = Chunk(chunk_id=cid, doc_id=cid.split("#")[0], title=title,
                      heading_path=heading, text=text, ordinal=0)
        return ScoredChunk(chunk=chunk, score=0, bm25_score=bm25, vector_score=vec)
    def test_reranker_prefers_coverage_and_title(self):
        cands = [self._scored("x#0", "无关内容讲的是食堂菜单和停车位。"),
                 self._scored("y#0", "年假申请需提前三天，年假上限十五天。", title="年假制度")]
        ranked = CrossFeatureReranker().rerank("年假申请提前几天", cands, top_k=2)
        self.assertEqual(ranked[0].chunk.chunk_id, "y#0")
        self.assertIn("coverage", ranked[0].features)
    def test_callable_reranker_adapter(self):
        cands = [self._scored("x#0", "甲"), self._scored("y#0", "乙")]
        ranked = CallableReranker(lambda q, texts: [0.1, 0.9]).rerank("q", cands)
        self.assertEqual(ranked[0].chunk.chunk_id, "y#0")

class TestACLRetrieval(unittest.TestCase):
    def setUp(self):
        docs = [doc("public-doc", "# 公开\n年假五天，所有人可见。", title="年假制度"),
                doc("secret-doc", "# 薪酬\n薪酬核算双人复核，工资表抽查。", title="薪酬规范",
                    department="财务", visibility="restricted",
                    allowed_departments=("财务",), allowed_roles=("finance",))]
        self.idx = IncrementalIndex(); self.idx.build(docs)
        self.retriever = HybridRetriever(self.idx)
    def test_unauthorized_doc_not_in_candidates(self):
        sales = UserContext(department="销售", roles=("sales",))
        allowed = self.retriever.authorized_chunk_ids(sales)
        self.assertFalse(any(cid.startswith("secret-doc") for cid in allowed))
        hits = self.retriever.retrieve("薪酬核算双人复核", sales)
        self.assertFalse(any(h.chunk.doc_id == "secret-doc" for h in hits))
    def test_authorized_by_department(self):
        fin = UserContext(department="财务", roles=("employee",))
        hits = self.retriever.retrieve("薪酬核算双人复核", fin)
        self.assertEqual(hits[0].chunk.doc_id, "secret-doc")
    def test_authorized_by_role(self):
        fin_role = UserContext(department="综合", roles=("finance",))
        hits = self.retriever.retrieve("薪酬核算", fin_role)
        self.assertTrue(any(h.chunk.doc_id == "secret-doc" for h in hits))
    def test_hybrid_scores_present(self):
        hits = self.retriever.retrieve("年假五天", UserContext())
        self.assertGreater(hits[0].rrf_score, 0)
        self.assertGreater(hits[0].bm25_score, 0)

if __name__ == "__main__":
    unittest.main()
