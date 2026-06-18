"""
Static diagnostics for the A-board baseline.

This script intentionally does not call any model API. It loads questions and
documents, runs the current keyword retrieval, and prints evidence coverage
signals that are useful before changing the answering agent.
"""
import argparse
import collections
import csv
import inspect
import json
import os
import re

import config
import docs
import retrieve


BASELINE_PATH = os.path.join(config.ROOT, "baseline", "answer_37_from_log.csv")


def _read_baseline(path):
    if not os.path.exists(path):
        return {}, None
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    summary = next((r for r in rows if r.get("qid") == "summary"), None)
    answers = {r["qid"]: r for r in rows if r.get("qid") != "summary"}
    return answers, summary


def _numbers(text):
    return sorted(set(re.findall(r"\d+(?:\.\d+)?%?|[一二三四五六七八九十百千万亿]+(?:个|年|月|日|元|万元|亿元|%|％)?", text)))


def _compact(text, limit=220):
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit] + ("..." if len(text) > limit else "")


def _question_query(q):
    return q["question"] + " " + " ".join(q["options"].values())


def _load_questions(domain=None):
    question_dir = config.QUESTION_DIR
    questions = []
    for name in sorted(os.listdir(question_dir)):
        if not name.endswith(".json"):
            continue
        path = os.path.join(question_dir, name)
        dom = name.replace("_questions.json", "")
        if domain and dom != domain:
            continue
        with open(path, encoding="utf-8") as f:
            questions.extend(json.load(f))
    return questions


def _load_docs_for_question(q):
    docs_text = {}
    missing = []
    for did in q.get("doc_ids", []):
        text = docs.load_doc(q["domain"], did)
        if text:
            docs_text[did] = text
        else:
            missing.append(did)
    return docs_text, missing


def _coverage_for_question(q, top_k, size, overlap, per_doc_k=None):
    docs_text, missing = _load_docs_for_question(q)
    kwargs = {"top_k": top_k, "size": size, "overlap": overlap}
    if per_doc_k is not None and "per_doc_k" in inspect.signature(retrieve.retrieve).parameters:
        kwargs["per_doc_k"] = per_doc_k
    evidences = retrieve.retrieve(_question_query(q), docs_text, **kwargs)
    evidence_doc_ids = [doc_id for doc_id, _ in evidences]
    evidence_text = "\n".join(txt for _, txt in evidences)
    nums = _numbers(_question_query(q))
    return {
        "docs_text": docs_text,
        "missing": missing,
        "evidences": evidences,
        "evidence_doc_ids": evidence_doc_ids,
        "covered_docs": set(evidence_doc_ids),
        "number_hits": [n for n in nums if n in evidence_text],
        "number_misses": [n for n in nums if n not in evidence_text],
        "evidence_chars": sum(len(txt) for _, txt in evidences),
    }


def _print_distribution(questions, baseline):
    by_domain = collections.Counter(q["domain"] for q in questions)
    by_format = collections.Counter(q["answer_format"] for q in questions)
    by_domain_format = collections.Counter((q["domain"], q["answer_format"]) for q in questions)
    print("== Question distribution ==")
    print("total:", len(questions))
    print("by_domain:", dict(sorted(by_domain.items())))
    print("by_answer_format:", dict(sorted(by_format.items())))
    print("by_domain_format:")
    for (domain, fmt), count in sorted(by_domain_format.items()):
        print(f"  {domain:20s} {fmt:5s} {count:2d}")

    if not baseline:
        return

    q_by_id = {q["qid"]: q for q in questions}
    blank = [qid for qid, row in baseline.items() if not row.get("answer")]
    length_dist = collections.Counter(len(row.get("answer", "")) for row in baseline.values())
    ans_by_format = collections.defaultdict(collections.Counter)
    tokens = []
    for qid, row in baseline.items():
        q = q_by_id.get(qid)
        if q:
            ans_by_format[q["answer_format"]][row.get("answer", "")] += 1
        if row.get("total_tokens", "").isdigit():
            tokens.append(int(row["total_tokens"]))

    print("\n== Baseline answer_37_from_log.csv ==")
    print("questions:", len(baseline))
    print("blank_answers:", blank)
    print("answer_length_dist:", dict(sorted(length_dist.items())))
    if tokens:
        print(f"tokens_per_question: min={min(tokens)} max={max(tokens)} avg={sum(tokens)/len(tokens):.1f}")
    print("answer_dist_by_format:")
    for fmt, counter in sorted(ans_by_format.items()):
        print(f"  {fmt}: {dict(counter.most_common())}")


def _print_retrieval_summary(questions, baseline, top_k, size, overlap, per_doc_k):
    print("\n== Retrieval coverage ==")
    zero_evidence = []
    missing_docs = []
    uncovered_any_doc = []
    evidence_doc_counts = collections.Counter()
    coverage_rows = []

    for q in questions:
        cov = _coverage_for_question(q, top_k=top_k, size=size, overlap=overlap, per_doc_k=per_doc_k)
        if not cov["evidences"]:
            zero_evidence.append(q["qid"])
        if cov["missing"]:
            missing_docs.append((q["qid"], cov["missing"]))
        if q.get("doc_ids") and not set(q["doc_ids"]).issubset(cov["covered_docs"]):
            uncovered_any_doc.append((q["qid"], sorted(set(q["doc_ids"]) - cov["covered_docs"])))
        evidence_doc_counts.update(cov["evidence_doc_ids"])
        coverage_rows.append((q, cov))

    per_doc_label = f" per_doc_k={per_doc_k}" if per_doc_k is not None else ""
    print(f"params: top_k={top_k} size={size} overlap={overlap}{per_doc_label}")
    print("zero_evidence:", zero_evidence)
    print("missing_source_docs:", missing_docs[:20], f"total={len(missing_docs)}")
    print("questions_with_some_doc_not_in_top_evidence:", len(uncovered_any_doc))
    print("top_evidence_doc_frequency:")
    for doc_id, count in evidence_doc_counts.most_common(15):
        print(f"  {doc_id}: {count}")

    print("\nlowest numeric hit ratios:")
    scored = []
    for q, cov in coverage_rows:
        total = len(cov["number_hits"]) + len(cov["number_misses"])
        if total:
            scored.append((len(cov["number_hits"]) / total, q["qid"], q["domain"], q["answer_format"], cov))
    for ratio, qid, domain, fmt, cov in sorted(scored)[:15]:
        print(
            f"  {qid:12s} {domain:20s} {fmt:5s} "
            f"ratio={ratio:.2f} hits={cov['number_hits'][:8]} misses={cov['number_misses'][:8]}"
        )

    if baseline:
        blanks = [qid for qid, row in baseline.items() if not row.get("answer")]
        print("\nbaseline blank answer coverage:")
        by_qid = {q["qid"]: q for q in questions}
        for qid in blanks:
            q = by_qid.get(qid)
            if not q:
                continue
            cov = _coverage_for_question(q, top_k=top_k, size=size, overlap=overlap, per_doc_k=per_doc_k)
            print(
                f"  {qid}: docs={q.get('doc_ids', [])} "
                f"covered={sorted(cov['covered_docs'])} "
                f"evidence_count={len(cov['evidences'])} evidence_chars={cov['evidence_chars']}"
            )


def _print_samples(questions, qids, top_k, size, overlap, per_doc_k, snippet_limit):
    if not qids:
        return
    by_qid = {q["qid"]: q for q in questions}
    print("\n== Evidence samples ==")
    for qid in qids:
        q = by_qid.get(qid)
        if not q:
            print(f"\n-- {qid}: not found in questions")
            continue
        cov = _coverage_for_question(q, top_k=top_k, size=size, overlap=overlap, per_doc_k=per_doc_k)
        print(f"\n-- {qid} {q['domain']} {q['answer_format']} {q.get('type', '')}")
        print("question:", q["question"])
        for key, value in sorted(q["options"].items()):
            print(f"{key}. {value}")
        print("doc_lengths:", {doc_id: len(text) for doc_id, text in cov["docs_text"].items()})
        print("evidence_docs:", cov["evidence_doc_ids"])
        print("number_hits:", cov["number_hits"])
        print("number_misses:", cov["number_misses"])
        for i, (doc_id, text) in enumerate(cov["evidences"], 1):
            print(f"  evidence {i} doc={doc_id}: {_compact(text, snippet_limit)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", default=None)
    retrieve_defaults = retrieve.retrieve.__defaults__ or (15, 1500, 200)
    split_defaults = retrieve.split_chunks.__defaults__ or (1500, 200)
    parser.add_argument("--top-k", type=int, default=retrieve_defaults[0])
    parser.add_argument("--size", type=int, default=split_defaults[0])
    parser.add_argument("--overlap", type=int, default=split_defaults[1])
    parser.add_argument("--per-doc-k", type=int, default=None)
    parser.add_argument("--sample-qid", action="append", default=[])
    parser.add_argument("--snippet-limit", type=int, default=220)
    args = parser.parse_args()

    questions = _load_questions(args.domain)
    baseline, summary = _read_baseline(BASELINE_PATH)

    print("== Code defaults ==")
    print("run.solve_one uses retrieve defaults")
    print("retrieve.retrieve signature:", inspect.signature(retrieve.retrieve))
    print("retrieve.split_chunks signature:", inspect.signature(retrieve.split_chunks))
    if summary:
        print("baseline summary:", json.dumps(summary, ensure_ascii=False))

    _print_distribution(questions, baseline)
    _print_retrieval_summary(questions, baseline, args.top_k, args.size, args.overlap, args.per_doc_k)

    sample_qids = list(args.sample_qid)
    if not sample_qids and baseline:
        sample_qids = [qid for qid, row in baseline.items() if not row.get("answer")]
    _print_samples(questions, sample_qids, args.top_k, args.size, args.overlap, args.per_doc_k, args.snippet_limit)


if __name__ == "__main__":
    main()
