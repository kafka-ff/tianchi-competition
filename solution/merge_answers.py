"""
Merge split answer CSV files and recompute the summary row.
"""
import argparse
import csv
import os


FIELDNAMES = ["qid", "answer", "prompt_tokens", "completion_tokens", "total_tokens"]


def _int_value(row, key):
    value = row.get(key, "")
    return int(value) if str(value).strip() else 0


def read_answer_rows(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("qid") == "summary":
                continue
            rows.append({key: row.get(key, "") for key in FIELDNAMES})
    return rows


def merge(paths):
    rows = []
    seen = set()
    for path in paths:
        for row in read_answer_rows(path):
            qid = row["qid"]
            if qid in seen:
                raise ValueError(f"重复 qid: {qid}")
            seen.add(qid)
            rows.append(row)
    return rows


def write_merged(path, rows):
    sum_p = sum(_int_value(row, "prompt_tokens") for row in rows)
    sum_c = sum(_int_value(row, "completion_tokens") for row in rows)
    sum_t = sum(_int_value(row, "total_tokens") for row in rows)
    out_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerow({
            "qid": "summary",
            "answer": "",
            "prompt_tokens": sum_p,
            "completion_tokens": sum_c,
            "total_tokens": sum_t,
        })
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, help="合并后的 CSV 输出路径")
    parser.add_argument("inputs", nargs="+", help="待合并的 answer CSV 分片")
    args = parser.parse_args()

    rows = merge(args.inputs)
    write_merged(args.output, rows)
    print(f"merged_rows={len(rows)} output={args.output}")


if __name__ == "__main__":
    main()
