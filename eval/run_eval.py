"""Évaluation continue : pose les questions de référence et compare aux réponses attendues."""
import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

QUESTIONS = Path(__file__).parent / "questions.yaml"


def load_questions():
    return yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))


def normalize(text: str) -> str:
    """Normalise espaces (y compris insécables) et casse."""
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("\u00a0", " ").replace("\u202f", " ")
    return re.sub(r"\s+", " ", text).strip().lower()


def score(answer: str, expected) -> bool:
    """`expected` peut être une chaîne ou une liste de chaînes acceptées."""
    answer_n = normalize(answer)
    if isinstance(expected, list):
        return any(normalize(e) in answer_n for e in expected)
    return normalize(expected) in answer_n


def run_one(question: dict, retriever, llm) -> dict:
    from rag.conversation import rag_turn
    result = rag_turn(question["question"], [], retriever, llm,
                      top_k=6, mode="dense", filters=None,
                      router_llm=None, use_router=False, rerank=False)
    answer = result["answer"]
    ok = score(answer, question["attendu"])
    return {
        "id": question["id"],
        "question": question["question"],
        "attendu": question["attendu"],
        "answer": (answer or "")[:300],
        "ok": ok,
        "route": result.get("route"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    import ui
    settings = ui.load_settings()
    retriever, llm, _ = ui.assistant(settings)

    questions = load_questions()
    results = [run_one(q, retriever, llm) for q in questions]
    passed = sum(1 for r in results if r["ok"])
    total = len(results)

    if args.json:
        print(json.dumps({"passed": passed, "total": total, "results": results}, ensure_ascii=False, indent=2))
    else:
        print(f"Évaluation : {passed}/{total} questions passées\n")
        for r in results:
            status = "OK" if r["ok"] else "ÉCHEC"
            print(f"[{status}] {r['id']} — {r['question'][:60]}")
            if not r["ok"]:
                print(f"        attendu : {r['attendu']}")
                print(f"        obtenu  : {r['answer'][:120]}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
