"""
Compare a candidate answer CSV against a baseline CSV.

This does not judge correctness because labels are unavailable locally. It
reports answer-shape and token deltas that help decide whether to submit.
"""
import argparse
import collections
import csv
import glob
import json
import os


FIELDNAMES = ["qid", "answer", "prompt_tokens", "completion_tokens", "total_tokens"]


def _int_value(row, key):
    value = row.get(key, "")
    return int(value) if str(value).strip() else 0


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    summary = next((row for row in rows if row.get("qid") == "summary"), {})
    answers = {row["qid"]: row for row in rows if row.get("qid") != "summary"}
    return summary, answers


def load_question_meta(root):
    question_dir = os.path.join(root, "public_dataset_upload", "questions", "group_a")
    meta = {}
    for path in sorted(glob.glob(os.path.join(question_dir, "*.json"))):
        with open(path, encoding="utf-8") as f:
            for q in json.load(f):
                meta[q["qid"]] = {
                    "domain": q.get("domain", ""),
                    "answer_format": q.get("answer_format", ""),
                }
    return meta


def _answer_length_dist(rows):
    return dict(sorted(collections.Counter(len(row.get("answer", "")) for row in rows.values()).items()))


def _format_dist(rows, meta):
    dist = collections.defaultdict(collections.Counter)
    for qid, row in rows.items():
        fmt = meta.get(qid, {}).get("answer_format", "unknown")
        dist[fmt][row.get("answer", "")] += 1
    return {fmt: dict(counter.most_common()) for fmt, counter in sorted(dist.items())}


def _domain_token_stats(rows, meta):
    stats = collections.defaultdict(lambda: {"count": 0, "total_tokens": 0})
    for qid, row in rows.items():
        domain = meta.get(qid, {}).get("domain", "unknown")
        stats[domain]["count"] += 1
        stats[domain]["total_tokens"] += _int_value(row, "total_tokens")
    return dict(sorted(stats.items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    args = parser.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    meta = load_question_meta(root)
    base_summary, base_rows = read_csv(args.baseline)
    cand_summary, cand_rows = read_csv(args.candidate)

    base_blank = sum(1 for row in base_rows.values() if not row.get("answer"))
    cand_blank = sum(1 for row in cand_rows.values() if not row.get("answer"))
    base_tokens = _int_value(base_summary, "total_tokens")
    cand_tokens = _int_value(cand_summary, "total_tokens")

    print(f"baseline_questions={len(base_rows)} candidate_questions={len(cand_rows)}")
    print(f"baseline_blank={base_blank} candidate_blank={cand_blank}")
    print(f"baseline_total_tokens={base_tokens} candidate_total_tokens={cand_tokens} total_tokens_delta={cand_tokens - base_tokens}")
    print(f"baseline_answer_length_dist={_answer_length_dist(base_rows)}")
    print(f"candidate_answer_length_dist={_answer_length_dist(cand_rows)}")
    print(f"baseline_answer_dist_by_format={_format_dist(base_rows, meta)}")
    print(f"candidate_answer_dist_by_format={_format_dist(cand_rows, meta)}")
    print(f"candidate_domain_token_stats={_domain_token_stats(cand_rows, meta)}")


if __name__ == "__main__":
    main()
