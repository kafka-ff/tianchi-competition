"""
run.py —— 主程序：串起整个流程并生成 answer.csv
==================================
流程：读题 → 定位文档 → 检索证据 → 调 Qwen 答题 → 汇总写 csv

用法：
  export DASHSCOPE_API_KEY=sk-你的key
  python3 run.py --limit 2            # 先只跑 2 题，验证流程（省钱）
  python3 run.py --domain insurance   # 只跑某个领域
  python3 run.py                      # 跑全部 100 题
"""
import os
import csv
import json
import glob
import argparse

import config
import docs
import retrieve


def load_questions(domain=None):
    """读题。domain=None 读全部 5 个领域。"""
    files = sorted(glob.glob(os.path.join(config.QUESTION_DIR, "*.json")))
    questions = []
    for f in files:
        dom = os.path.basename(f).replace("_questions.json", "")
        if domain and dom != domain:
            continue
        questions.extend(json.load(open(f, encoding="utf-8")))
    return questions


def _query_for_question(q):
    return q["question"] + " " + " ".join(q["options"].values())


def prepare_question(q):
    """加载本题文档并检索 evidence；不调用模型 API。"""
    # 1) 按 doc_ids 加载本题相关文档（A 榜直接给了 doc_ids）
    docs_text = {}
    for did in q.get("doc_ids", []):
        txt = docs.load_doc(q["domain"], did)
        if txt:
            docs_text[did] = txt

    # 2) 用"题目+所有选项"作为查询，检索最相关的证据段落
    evidences = retrieve.retrieve(_query_for_question(q), docs_text, top_k=15)
    return docs_text, evidences


def solve_one(q, evidences=None, dry_run=False):
    """解一道题，返回 (answer, tokens)。dry_run 不调用模型。"""
    if evidences is None:
        _, evidences = prepare_question(q)
    # 3) 调 Qwen 答题
    if not evidences:
        return "", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if dry_run:
        return "", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    import agent
    return agent.answer_question(q, evidences)


def _timestamped_output_path():
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(config.OUTPUT_DIR, f"answer_{timestamp}.csv")


def _resolve_output_path(output):
    if not output:
        return _timestamped_output_path()
    if os.path.isabs(output):
        return output
    return os.path.join(config.OUTPUT_DIR, output)


def _write_answer_csv(out_path, rows, sum_p, sum_c, sum_t):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["qid", "answer", "prompt_tokens",
                           "completion_tokens", "total_tokens"])
        writer.writeheader()
        writer.writerow({"qid": "summary", "answer": "",
                         "prompt_tokens": sum_p, "completion_tokens": sum_c,
                         "total_tokens": sum_t})
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 题（调试用）")
    parser.add_argument("--start", type=int, default=0, help="从过滤后的第几题开始（0-based）")
    parser.add_argument("--domain", default=None, help="只跑某领域")
    parser.add_argument("--model", default=config.CHAT_MODEL, help="Qwen 模型名，如 qwen-plus/qwen-max")
    parser.add_argument("--output", default=None, help="输出 CSV 文件名或绝对路径；不填则使用时间戳")
    parser.add_argument("--dry-run", action="store_true", help="只加载题目、文档和 evidence，不调用 API")
    parser.add_argument("--confirm-api", action="store_true", help="确认允许调用 Qwen API")
    args = parser.parse_args()

    if args.start < 0:
        parser.error("--start 不能小于 0")
    if args.limit is not None and args.limit < 0:
        parser.error("--limit 不能小于 0")
    if not args.model.startswith("qwen"):
        parser.error("--model 必须是 Qwen 系列模型")
    if not args.dry_run and not args.confirm_api:
        parser.error("非 dry-run 会调用 Qwen API；必须显式添加 --confirm-api")

    config.CHAT_MODEL = args.model

    questions = load_questions(args.domain)
    questions = questions[args.start:]
    if args.limit is not None:
        questions = questions[: args.limit]

    prepared = []
    total_evidence_chars = 0
    missing_evidence = []
    for q in questions:
        _, evidences = prepare_question(q)
        ev_chars = sum(len(txt) for _, txt in evidences)
        total_evidence_chars += ev_chars
        if not evidences:
            missing_evidence.append(q["qid"])
        prepared.append((q, evidences, ev_chars))

    out_path = _resolve_output_path(args.output)
    print(f"dry_run={args.dry_run}")
    print("API调用：不会执行" if args.dry_run else "API调用：将执行 Qwen 调用")
    print(f"模型：{config.CHAT_MODEL}")
    print(f"题目范围：start={args.start} limit={args.limit}")
    print(f"输出路径：{out_path}")
    print(f"预计 evidence 字符数：{total_evidence_chars}")
    if missing_evidence:
        print(f"无 evidence 题目：{','.join(missing_evidence)}")
    print(f"共 {len(questions)} 题，开始{'静态检查' if args.dry_run else '作答'}...\n")

    rows = []
    sum_p = sum_c = sum_t = 0
    for i, (q, evidences, ev_chars) in enumerate(prepared, 1):
        ans, tok = solve_one(q, evidences=evidences, dry_run=args.dry_run)
        sum_p += tok["prompt_tokens"]
        sum_c += tok["completion_tokens"]
        sum_t += tok["total_tokens"]
        rows.append({
            "qid": q["qid"], "answer": ans,
            "prompt_tokens": tok["prompt_tokens"],
            "completion_tokens": tok["completion_tokens"],
            "total_tokens": tok["total_tokens"],
        })
        print(f"[{i}/{len(questions)}] {q['qid']:12s} {q['answer_format']:5s} "
              f"ev={len(evidences):2d} ev_chars={ev_chars:5d} "
              f"-> {ans:6s}  (tok {tok['total_tokens']})")

    if args.dry_run:
        print("\n完成 dry-run。总 token=0，未写 answer.csv")
        return

    # 写 answer.csv：第一行 summary 汇总，之后每题一行（带时间戳避免覆盖）
    _write_answer_csv(out_path, rows, sum_p, sum_c, sum_t)

    print(f"\n完成。总 token={sum_t}，已写入 {out_path}")
    # 估算 TokenScore（仅供参考，全量 100 题才有意义）
    budget = 5_000_000
    ts = max(0, min(1, (budget - sum_t) / budget))
    print(f"本次 TokenScore≈{ts:.3f}（满分1.0；跑全量100题时才有参考意义）")


if __name__ == "__main__":
    main()
