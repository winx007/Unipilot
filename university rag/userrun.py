"""Ask one question by hand.

Edit MESSAGE (and ROLE if needed), save, then run from this folder:

    python userrun.py
"""
import sys

from rag import config, rag_graph

MESSAGE = "how to apply for hostel?"
ROLE = "student"          # student | faculty (07 ads / 08 merit lists are never served)

sys.stdout.reconfigure(errors="replace")

try:
    out = rag_graph.run(MESSAGE, role=ROLE or config.DEFAULT_ROLE)
except RuntimeError as e:
    print(f"ERROR: {e}")
    sys.exit(1)

print("=" * 64)
print(f"[{out['role']}] {MESSAGE}")
print("-" * 64)
print(out["answer"].strip())
if out.get("cached"):
    print("\n(served from semantic cache — 0 LLM tokens spent)")

chunks = out.get("chunks") or []
if chunks:
    print("\nRetrieved context:")
    for c in chunks:
        print(f"  - {c['filename']} (p.{c['pages']})\n      {c['source_url']}")