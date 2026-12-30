from __future__ import annotations
import argparse, json
from pathlib import Path
from .chunking import load_directory
from .evaluation import evaluate, load_cases
from .generation import ExtractiveGenerator
from .index import IncrementalIndex
from .models import UserContext
from .pipeline import RAGPipeline

ROOT = Path(__file__).resolve().parent.parent

def build_pipeline(docs_dir: str, offline: bool = False) -> tuple[RAGPipeline, dict]:
    index = IncrementalIndex()
    stats = index.build(load_directory(docs_dir))
    gen = ExtractiveGenerator() if offline else None
    return RAGPipeline(index, generator=gen), stats

def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="enterprise-rag-pro", description="企业知识库 RAG Pro（个人项目）")
    p.add_argument("--docs", default=str(ROOT / "sample_docs"), help="文档目录")
    p.add_argument("--offline", action="store_true", help="强制离线抽取式生成（不用 DeepSeek）")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="构建索引并打印增量统计")
    a = sub.add_parser("ask", help="问答"); a.add_argument("question")
    a.add_argument("--department", default="综合"); a.add_argument("--roles", default="employee")
    s = sub.add_parser("search", help="只检索不生成"); s.add_argument("question")
    s.add_argument("--department", default="综合"); s.add_argument("--roles", default="employee")
    e = sub.add_parser("eval", help="跑评测集")
    e.add_argument("--cases", default=str(ROOT / "eval" / "questions.jsonl"))
    e.add_argument("--out", default="")
    w = sub.add_parser("serve", help="启动 Web UI"); w.add_argument("--port", type=int, default=8000); w.add_argument("--host", default="127.0.0.1")
    args = p.parse_args(argv)
    pipeline, stats = build_pipeline(args.docs, offline=args.offline or args.cmd == "eval")
    if args.cmd == "ingest":
        print(json.dumps(stats, ensure_ascii=False, indent=2)); return 0
    if args.cmd in ("ask", "search"):
        user = UserContext(department=args.department,
                           roles=tuple(r.strip() for r in args.roles.split(",") if r.strip()))
        if args.cmd == "ask":
            print(json.dumps(pipeline.ask(args.question, user).to_dict(), ensure_ascii=False, indent=2))
        else:
            print(json.dumps([r.to_dict() for r in pipeline.search(args.question, user)],
                             ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "eval":
        report = evaluate(pipeline, load_cases(args.cases))
        print(json.dumps({k: v for k, v in report.items() if k != "details"},
                         ensure_ascii=False, indent=2))
        if args.out:
            Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"full report written to {args.out}")
        return 0
    if args.cmd == "serve":
        from .server import serve
        cases = ROOT / "eval" / "questions.jsonl"
        serve(pipeline, host=args.host, port=args.port,
              eval_runner=(lambda: evaluate(pipeline, load_cases(cases))) if cases.exists() else None)
        return 0
    return 2

if __name__ == "__main__":
    raise SystemExit(main())
