"""Ask the regulations a question; get cited paragraphs or a refusal.

    pip install -e ".[hybrid]"
    python -m copilot.regsearch.cli "consumer liability for stolen debit card reported after two business days"
"""
import sys

from .answer import answer
from .index import RegIndex, load_chunks

DECLINE_BELOW = 0.027   # picked on evals/regs/dev_questions.jsonl, see evals/regs/RESULTS.md


def main():
    q = " ".join(sys.argv[1:]) or "consumer liability for stolen debit card reported after two business days"
    ix = RegIndex(load_chunks())
    a = answer(ix, q, decline_below=DECLINE_BELOW)
    print(f"Q: {q}\n")
    print(a.render(ix))
    blocked = [c for c in a.claims if not c.ok]
    if blocked:
        print(f"\n({len(blocked)} sentence(s) removed by the citation check: " + "; ".join(c.why for c in blocked) + ")")


if __name__ == "__main__":
    main()
