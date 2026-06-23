"""
reranker.py —— 用 Qwen 对检索结果重新打分排序
==================================
思路：
  1. 先关键词检索得到候选 chunks（Top 15-20）
  2. 用 Qwen 对每个 chunk 打分（与题目的相关度 0-10）
  3. 按新分数重新排序
  4. 取 Top N 给答题模型

注意：这会增加 Token 消耗，但能提高证据质量。
"""
import re
from openai import OpenAI
import config


_client = None


def _get_client():
    global _client
    if _client is None:
        import httpx
        http_client = httpx.Client(trust_env=False)
        _client = OpenAI(api_key=config.API_KEY, base_url=config.BASE_URL,
                         http_client=http_client)
    return _client


def rerank(query, evidences, top_n=10):
    """
    用 Qwen 对证据重新打分排序。

    输入:
      query: 查询文本（题目+选项）
      evidences: list[(doc_id, chunk_text)]，关键词检索的结果
      top_n: 重排后取前 N 条

    返回:
      reranked: list[(doc_id, chunk_text)]，按相关度重新排序
    """
    if not evidences or len(evidences) <= 3:
        # 太少就不重排了
        return evidences

    client = _get_client()

    # 构建评分 prompt
    ev_list = []
    for i, (doc_id, chunk) in enumerate(evidences):
        # 截取前500字，避免太长
        chunk_preview = chunk[:500] + ("..." if len(chunk) > 500 else "")
        ev_list.append(f"[证据{i+1}] 文档{doc_id}:\n{chunk_preview}")

    ev_text = "\n\n".join(ev_list)

    system = "你是金融文档检索专家。请对每条证据与题目的相关度打分（0-10分）。"
    user = f"""请评估每条证据与题目的相关程度，打分0-10（10最相关）。

<题目>
{query[:500]}
</题目>

<证据列表>
{ev_text}
</证据列表>

请只输出每条证据的分数，格式：
1: 分数
2: 分数
...

不要输出其他内容。"""

    try:
        resp = client.chat.completions.create(
            model="qwen-turbo",  # 用便宜快速的模型打分
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0,
        )
        content = resp.choices[0].message.content

        # 解析分数
        scores = {}
        for line in content.strip().split("\n"):
            m = re.match(r"(\d+)\s*[:：]\s*(\d+)", line)
            if m:
                idx = int(m.group(1)) - 1  # 转成0-indexed
                score = int(m.group(2))
                scores[idx] = score

        # 按分数排序
        scored = []
        for i, (doc_id, chunk) in enumerate(evidences):
            score = scores.get(i, 5)  # 默认5分
            scored.append((score, i, doc_id, chunk))

        scored.sort(key=lambda x: x[0], reverse=True)

        # 取 top_n
        reranked = [(doc_id, chunk) for _, _, doc_id, chunk in scored[:top_n]]
        return reranked

    except Exception as e:
        print(f"[Reranker 错误] {e}，返回原结果")
        return evidences[:top_n]


# 测试
if __name__ == "__main__":
    test_evs = [
        ("doc1", "这是一段关于保单贷款的条款..."),
        ("doc2", "这是一段关于现金价值的说明..."),
        ("doc3", "这是一段无关的内容..."),
    ]
    result = rerank("保单贷款比例是多少", test_evs)
    print(f"重排结果: {[(doc_id, chunk[:30]) for doc_id, chunk in result]}")
