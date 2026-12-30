import tempfile, unittest
from pathlib import Path
from enterprise_rag_pro.chunking import chunk_document, load_directory, parse_frontmatter
from enterprise_rag_pro.index import IncrementalIndex
from enterprise_rag_pro.models import Document

def doc(id_, content, **kw):
    return Document(doc_id=id_, title=kw.pop("title", id_), content=content, **kw)

class TestChunking(unittest.TestCase):
    def test_heading_path_tracked(self):
        d = doc("a", "# 总则\n介绍。\n## 年假\n年假五天。\n### 申请\n提前三天申请。")
        chunks = chunk_document(d)
        paths = [c.heading_path for c in chunks]
        self.assertIn(("总则", "年假"), paths)
        self.assertIn(("总则", "年假", "申请"), paths)
    def test_heading_boundary_splits(self):
        d = doc("a", "# 一\n甲内容。\n# 二\n乙内容。")
        chunks = chunk_document(d)
        self.assertEqual(len(chunks), 2)
        self.assertNotIn("乙", chunks[0].text)
    def test_overlap_window_split(self):
        text = "字" * 1000
        chunks = chunk_document(doc("a", text), max_chars=300, overlap_chars=100)
        self.assertGreater(len(chunks), 3)
        # overlap: tail of chunk0 appears at head of chunk1 region
        self.assertEqual(chunks[0].text[-100:], chunks[1].text[:100])
    def test_invalid_overlap_rejected(self):
        with self.assertRaises(ValueError):
            chunk_document(doc("a", "x"), max_chars=100, overlap_chars=100)
    def test_frontmatter_parsing(self):
        meta, body = parse_frontmatter("---\ntitle: 测试\nallowed_roles: [hr, manager]\n---\n# 正文\n内容")
        self.assertEqual(meta["title"], "测试")
        self.assertEqual(meta["allowed_roles"], ["hr", "manager"])
        self.assertIn("正文", body)
    def test_chunk_ids_stable_and_unique(self):
        d = doc("a", "# 一\n甲。\n# 二\n乙。")
        ids1 = [c.chunk_id for c in chunk_document(d)]
        ids2 = [c.chunk_id for c in chunk_document(d)]
        self.assertEqual(ids1, ids2); self.assertEqual(len(set(ids1)), len(ids1))
    def test_acl_metadata_propagates_to_chunks(self):
        d = doc("a", "# 一\n甲。", department="财务", allowed_departments=("财务",),
                allowed_roles=("finance",), visibility="restricted")
        c = chunk_document(d)[0]
        self.assertEqual(c.department, "财务"); self.assertEqual(c.allowed_roles, ("finance",))

class TestIncrementalIndex(unittest.TestCase):
    def setUp(self):
        self.docs = [doc("a", "# 甲\n苹果香蕉橙子。"), doc("b", "# 乙\n猫狗兔子。"),
                     doc("c", "# 丙\n汽车火车飞机。")]
    def test_first_build_adds_all(self):
        idx = IncrementalIndex(); stats = idx.build(self.docs)
        self.assertEqual(stats["added"], 3); self.assertEqual(stats["unchanged"], 0)
        self.assertGreater(stats["reembedded_chunks"], 0)
    def test_second_build_skips_unchanged(self):
        idx = IncrementalIndex(); idx.build(self.docs)
        stats = idx.build(self.docs)
        self.assertEqual(stats["unchanged"], 3)
        self.assertEqual(stats["rechunked_docs"], 0)
        self.assertEqual(stats["reembedded_chunks"], 0)
    def test_only_changed_doc_rebuilt(self):
        idx = IncrementalIndex(); idx.build(self.docs)
        changed = [self.docs[0], doc("b", "# 乙\n猫狗兔子老虎狮子。"), self.docs[2]]
        stats = idx.build(changed)
        self.assertEqual(stats["updated"], 1); self.assertEqual(stats["unchanged"], 2)
        self.assertEqual(stats["rechunked_docs"], 1)
        self.assertTrue(any("老虎" in c.text for c in idx.chunks.values()))
    def test_acl_change_triggers_rebuild(self):
        idx = IncrementalIndex(); idx.build(self.docs)
        changed = [doc("a", "# 甲\n苹果香蕉橙子。", visibility="restricted",
                       allowed_departments=("财务",)), self.docs[1], self.docs[2]]
        stats = idx.build(changed)
        self.assertEqual(stats["updated"], 1)
    def test_removed_doc_evicted(self):
        idx = IncrementalIndex(); idx.build(self.docs)
        stats = idx.build(self.docs[:2])
        self.assertEqual(stats["removed"], 1)
        self.assertFalse(any(c.doc_id == "c" for c in idx.chunks.values()))
    def test_save_load_roundtrip(self):
        idx = IncrementalIndex(); idx.build(self.docs)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "index.json"; idx.save(p)
            loaded = IncrementalIndex.load(p)
            self.assertEqual(set(loaded.chunks), set(idx.chunks))
            stats = loaded.build(self.docs)
            self.assertEqual(stats["unchanged"], 3)

if __name__ == "__main__":
    unittest.main()
