"""Évaluation continue : pose les questions de référence et compare aux réponses attendues."""
import argparse
import json
import sys
from pathlib import Path

import yaml

# Ajouter la racine du dépôt au PYTHONPATH (pour importer rag.*)
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

QUESTIONS = Path(__file__).parent / "questions.yaml"


def load_questions():
    return yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))


def score(answer: str, expected: str) -> bool:
    return expected.lower() in (answer or "").lower()


def run_one(question: dict) -> dict:
    from rag.conversation import rag_turn
    answer = rag_turn(question["question"])
    ok = score(answer, question["attendu"])
    return {
        "id": question["id"],
        "question": question["question"],
        "attendu": question["attendu"],
        "answer": (answer or "")[:300],
        "ok": ok,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    questions = load_questions()
    results = [run_one(q) for q in questions]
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
