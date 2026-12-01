"""CLI: python -m medassist.cli {build-data,seed-db,ask,workflow,review,diagram}"""
from __future__ import annotations

import argparse
import json

from . import config


def _langsmith_link():
    from .observability import langsmith_enabled, last_run_url
    if langsmith_enabled():
        print("LangSmith:", last_run_url() or f"projeto '{config.LANGSMITH_PROJECT}'")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="medassist")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-data"); b.add_argument("--pubmedqa", type=int, default=0)
    sub.add_parser("seed-db")
    a = sub.add_parser("ask"); a.add_argument("question"); a.add_argument("--patient")
    w = sub.add_parser("workflow"); w.add_argument("patient"); w.add_argument("--question")
    r = sub.add_parser("review"); r.add_argument("suggestion_id", type=int); r.add_argument("--crm", required=True)
    r.add_argument("--reject", action="store_true")
    sub.add_parser("diagram")
    lg = sub.add_parser("logs", help="mostra o log de auditoria"); lg.add_argument("--trace"); lg.add_argument("--last", type=int, default=30)
    args = ap.parse_args(argv)

    from .db import HospitalDB
    if args.cmd == "build-data":
        from .data.build_dataset import build
        print(json.dumps(build(pubmedqa=args.pubmedqa), indent=2))
    elif args.cmd == "seed-db":
        HospitalDB().seed(); print("Banco sintético criado em", config.DB_PATH)
    elif args.cmd == "ask":
        from .assistant import MedicalAssistant
        out = MedicalAssistant().ask(args.question, args.patient)
        print(out["answer"]); print("\ntrace_id:", out["trace_id"]); _langsmith_link()
    elif args.cmd == "workflow":
        from .assistant import MedicalAssistant
        from .graph import run_workflow
        kw = {"question": args.question} if args.question else {}
        out = run_workflow(MedicalAssistant(), args.patient, **kw)
        print("Status:", out.get("status"))
        for al in out.get("alerts", []):
            print("ALERTA:", al)
        if "final" in out:
            print("\n" + out["final"]["answer"])
        print("\nsuggestion_id:", out.get("suggestion_id"), "| trace_id:", out["trace_id"]); _langsmith_link()
    elif args.cmd == "review":
        from . import audit
        res = HospitalDB().review_suggestion(args.suggestion_id, args.crm, aprovar=not args.reject)
        audit.audit("human_review", audit.new_trace_id(), suggestion_id=args.suggestion_id,
                    status=res["status"], validado_por=args.crm)
        print("Sugestão", args.suggestion_id, "->", res["status"])
    elif args.cmd == "logs":
        from . import audit
        from .observability import langsmith_enabled
        print(f"[LangSmith: {'LIGADO' if langsmith_enabled() else 'desligado'}] arquivo: {config.LOG_DIR / 'audit.jsonl'}")
        for e in audit.read_events(args.trace, args.last):
            extra = {k: v for k, v in e.items() if k not in ("ts", "trace_id", "event")}
            print(f"{e['ts'][11:19]}  {e['trace_id']}  {e['event']:<32}", json.dumps(extra, ensure_ascii=False)[:140])
    elif args.cmd == "diagram":
        from .graph import MERMAID
        print(MERMAID)


if __name__ == "__main__":
    main()
