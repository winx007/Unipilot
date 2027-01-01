"""CLI for the PAF-IAST university RAG system.

Usage (run from the 'university rag' directory):
    python -m rag.app "your question"                 # default role: student
    python -m rag.app --role faculty "your question"
    python -m rag.app --role admin "your question"
    python -m rag.app --login faculty                 # mint a dev OAuth2 token
    python -m rag.app --token <jwt> "your question"   # role comes from the token
    python -m rag.app --stats                         # observability summary
"""
import argparse
import json
import sys

from . import auth, config, observability, rag_graph


def main():
    ap = argparse.ArgumentParser(description="PAF-IAST university RAG (grounded, RBAC, cached)")
    ap.add_argument("query", nargs="?", help="the question to ask")
    ap.add_argument("--role", choices=["student", "faculty", "admin"],
                    help=f"act as this role (default: {config.DEFAULT_ROLE})")
    ap.add_argument("--token", help="OAuth2 access token; role is read from its claims")
    ap.add_argument("--login", choices=["student", "faculty", "admin"],
                    metavar="ROLE", help="issue a local dev OAuth2 token for this role")
    ap.add_argument("--stats", action="store_true", help="print observability summary and exit")
    args = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")

    if args.stats:
        print(json.dumps(observability.summarize(), indent=2))
        return
    if args.login:
        print(auth.issue_token("local-user", args.login))
        print(f"\n# use it:  python -m rag.app --token <paste> \"your question\"", file=sys.stderr)
        return
    if not args.query:
        ap.print_help()
        return

    try:
        out = rag_graph.run(args.query, role=args.role or config.DEFAULT_ROLE, token=args.token)
    except RuntimeError as e:
        # friendly errors (bad endpoint/key/model) — print the message, no traceback
        print(f"ERROR: {e}")
        sys.exit(1)
    except auth.AuthError as e:
        print(f"AUTH ERROR: {e}")
        sys.exit(1)

    observability.log_event({
        "query": args.query[:160],
        "role": out["role"],
        "cached": out.get("cached", False),
        "refused": out.get("reason") is not None or config.REFUSAL_MESSAGE in out.get("answer", ""),
        "reason": out.get("reason"),
        "n_chunks": len(out.get("chunks", [])),
        "usage": out.get("usage", {}),
        "timings": out.get("timings", {}),
    })

    print("=" * 64)
    print(f"[{out['role']}] {args.query}")
    print("-" * 64)
    print(out["answer"].strip())
    if out.get("reason"):
        print(f"\n(guardrail note: {out['reason']})")
    if out.get("cached"):
        print("(served from semantic cache — 0 LLM tokens spent)")
    chunks = out.get("chunks") or []
    if chunks:
        print("Retrieved context:")
        for c in chunks:
            print(f"  - {c['filename']} (p.{c['pages']})\n      {c['source_url']}")


if __name__ == "__main__":
    main()
