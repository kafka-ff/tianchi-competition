"""
run.py —— 主程序：串起整个流程并生成 answer.csv
==================================
流程：读题 → 题目解析 → 分项检索 → 调 Qwen 答题 → 答案校验 → 汇总写 csv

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
import agent
import question_parser
import reranker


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


def solve_one(q, use_per_option=True, use_reranker=True, debug=False):
    """
    解一道题，返回 (answer, tokens, debug_info)。

    use_per_option: 是否使用分项检索（默认True）
    use_reranker: 是否使用Reranker重排（默认True）
    debug: 是否收集详细调试信息
    """
    debug_info = {} if debug else None
    # 1) 按 doc_ids 加载本题相关文档（A 榜直接给了 doc_ids）
    docs_text = {}
    for did in q.get("doc_ids", []):
        txt = docs.load_doc(q["domain"], did)
        if txt:
            docs_text[did] = txt

    if not docs_text:
        return "", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, debug_info

    # 记录题目信息
    if debug:
        debug_info["question"] = q["question"]
        debug_info["options"] = q["options"]
        debug_info["answer_format"] = q["answer_format"]
        debug_info["domain"] = q["domain"]
        debug_info["doc_ids"] = q.get("doc_ids", [])

    if use_per_option:
        # 新版：题目解析 + 分项检索
        parsed = question_parser.parse_question(q)
        evidences, option_evidences = retrieve.retrieve_per_option(
            parsed, docs_text, top_k_per_option=5
        )

        if debug:
            debug_info["parsed_question"] = {
                "keywords": parsed["keywords"],
                "clause_refs": parsed["clause_refs"],
                "numbers": parsed["numbers"],
            }
            debug_info["tokenized_query"] = retrieve._tokenize(q["question"])
    else:
        # 旧版：简单拼接查询
        query = q["question"] + " " + " ".join(q["options"].values())
        evidences = retrieve.retrieve(query, docs_text, top_k=15)
        option_evidences = None

        if debug:
            debug_info["query"] = query
            debug_info["tokenized_query"] = retrieve._tokenize(query)

    # 记录检索结果
    if debug:
        debug_info["evidence_count"] = len(evidences)
        debug_info["evidences"] = [
            {
                "doc_id": doc_id,
                "chunk_preview": chunk[:500] + "..." if len(chunk) > 500 else chunk,
                "chunk_length": len(chunk),
            }
            for doc_id, chunk in evidences
        ]

    # 2) Reranker 重排
    if use_reranker and evidences:
        query_text = q["question"] + " " + " ".join(q["options"].values())
        evidences = reranker.rerank(query_text, evidences, top_n=10)

    # 3) 调 Qwen 答题
    if not evidences:
        return "", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, debug_info

    ans, tokens, agent_debug = agent.answer_question(q, evidences, domain=q.get("domain"), debug=debug)

    if debug and agent_debug:
        debug_info.update(agent_debug)

    return ans, tokens, debug_info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 题（调试用）")
    parser.add_argument("--start", type=int, default=1, help="从第 N 题开始跑（跳过前面的）")
    parser.add_argument("--domain", default=None, help="只跑某领域")
    parser.add_argument("--simple", action="store_true", help="使用简单检索模式（不分项）")
    parser.add_argument("--rerank", action="store_true", help="启用Reranker重排（实验性功能）")
    parser.add_argument("--debug", type=int, default=0, help="记录前 N 题的详细答题过程")
    args = parser.parse_args()

    questions = load_questions(args.domain)
    if args.limit:
        questions = questions[: args.limit]

    # 跳过前面的题目
    if args.start > 1:
        questions = questions[args.start - 1:]

    use_per_option = not args.simple
    use_reranker = args.rerank  # 默认关闭，需要 --rerank 才启用
    mode_parts = []
    mode_parts.append("分项检索" if use_per_option else "简单检索")
    if use_reranker:
        mode_parts.append("Reranker")
    mode = "+".join(mode_parts)
    total_questions = len(load_questions(args.domain))
    start_idx = args.start - 1
    print(f"共 {total_questions} 题，从第 {args.start} 题开始，使用【{mode}】模式，开始作答...\n")

    rows = []
    debug_logs = []
    sum_p = sum_c = sum_t = 0
    for i, q in enumerate(questions, 1):
        actual_idx = start_idx + i
        debug = (args.debug > 0 and i <= args.debug)
        ans, tok, debug_info = solve_one(q, use_per_option=use_per_option, use_reranker=use_reranker, debug=debug)
        sum_p += tok["prompt_tokens"]
        sum_c += tok["completion_tokens"]
        sum_t += tok["total_tokens"]
        rows.append({
            "qid": q["qid"], "answer": ans,
            "prompt_tokens": tok["prompt_tokens"],
            "completion_tokens": tok["completion_tokens"],
            "total_tokens": tok["total_tokens"],
        })

        if debug and debug_info:
            debug_logs.append({
                "qid": q["qid"],
                "answer": ans,
                "debug_info": debug_info,
            })

        print(f"[{actual_idx}/{total_questions}] {q['qid']:12s} {q['answer_format']:5s} "
              f"-> {ans:6s}  (tok {tok['total_tokens']})")

    # 保存 debug 日志
    if debug_logs:
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        debug_path = os.path.join(config.OUTPUT_DIR, f"debug_log_{timestamp}.json")
        with open(debug_path, "w", encoding="utf-8") as f:
            json.dump(debug_logs, f, ensure_ascii=False, indent=2)
        print(f"\n详细答题过程已保存到: {debug_path}")

    # 写 answer.csv：第一行 summary 汇总，之后每题一行（带时间戳避免覆盖）
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(config.OUTPUT_DIR, f"answer_{timestamp}.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["qid", "answer", "prompt_tokens",
                           "completion_tokens", "total_tokens"])
        writer.writeheader()
        writer.writerow({"qid": "summary", "answer": "",
                         "prompt_tokens": sum_p, "completion_tokens": sum_c,
                         "total_tokens": sum_t})
        writer.writerows(rows)

    print(f"\n完成。总 token={sum_t}，已写入 {out_path}")
    # 估算 TokenScore（仅供参考，全量 100 题才有意义）
    budget = 5_000_000
    ts = max(0, min(1, (budget - sum_t) / budget))
    print(f"本次 TokenScore≈{ts:.3f}（满分1.0；跑全量100题时才有参考意义）")


if __name__ == "__main__":
    main()
