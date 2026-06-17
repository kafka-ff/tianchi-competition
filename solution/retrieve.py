"""
retrieve.py —— 切块 + 关键词检索
==================================
长文档不能整篇塞给模型（token 爆 + 花钱）。做法：
  1) 把文档切成带重叠的小块（chunk）
  2) 对一道题，用关键词打分挑出最相关的若干块

这里用纯关键词检索（BM25 风格的简化版），不调用任何模型：
  - 零 token 成本
  - 赛题允许"传统检索"，只禁止"非 Qwen 模型生成的向量召回"
跑通流程后，可升级为 Qwen embedding 向量检索以提升召回质量。
"""
import re
import math
import functools


def split_chunks(text, size=1500, overlap=200):
    """
    把长文本按字符数切块。size=每块大致字符数，overlap=相邻块重叠字符数。
    重叠是为了防止关键信息正好被切在两块边界而丢失。
    """
    text = re.sub(r"\n{3,}", "\n\n", text)  # 压掉过多空行
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        # 尽量在段落边界切（优先找换行符）
        if end < n:
            boundary = text.rfind("\n", max(start, end - 200), end)
            if boundary > start + size // 2:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = end - overlap  # 回退 overlap 形成重叠
    return chunks


def _is_junk(chunk):
    """
    判断一个 chunk 是不是垃圾（目录页码、纯表格线等）。
    PDF 解析出来的目录经常满屏 "......" 加点号+页码，没实质内容。
    """
    # 统计"点号"（. 。·）占比
    dot_count = sum(1 for c in chunk if c in ".。·…")
    if len(chunk) > 0 and dot_count / len(chunk) > 0.10:
        return True
    # 统计连续点号段（"......" 这种）
    long_dot_runs = len(re.findall(r"[.。·…]{5,}", chunk))
    if long_dot_runs >= 2:
        return True
    # 纯数字+点号（页码目录）
    stripped = re.sub(r"[0-9.\s。·…\-—]+", "", chunk)
    if len(stripped) < len(chunk) * 0.25:
        return True
    # 目录特征：大量 "X.X 标题..." 这种行
    toc_lines = len(re.findall(r"^\s*\d+(?:\.\d+)*\s+\S.*[.。]{3,}", chunk, re.MULTILINE))
    if toc_lines >= 3:
        return True
    # 内容太短（碎片）
    if len(chunk) < 100:
        return True
    return False


# 中文按字+英文/数字按词，做一个朴素分词，用于关键词匹配
_TOKEN_RE = re.compile(r"[一-鿿]|[a-zA-Z]+|\d+(?:\.\d+)?%?")


def _tokenize(s):
    return _TOKEN_RE.findall(s.lower())


def _score(query_tokens, chunk_tokens, idf):
    """对单个 chunk 打分：命中查询词越多、越稀有，分越高（TF-IDF 思路）。"""
    if not chunk_tokens:
        return 0.0
    cset = {}
    for t in chunk_tokens:
        cset[t] = cset.get(t, 0) + 1
    score = 0.0
    for qt in set(query_tokens):
        if qt in cset:
            tf = cset[qt] / len(chunk_tokens)
            score += tf * idf.get(qt, 1.0)
    return score


def retrieve(query, docs_text, top_k=15, size=1500, overlap=200):
    """
    主函数。
      query      : 题目+选项拼成的查询串
      docs_text  : dict {doc_id: 全文}，本题相关的几份文档
      top_k      : 返回最相关的多少块
    返回：list[(doc_id, chunk_text)]，已按相关度降序。
    """
    # 1) 所有文档切块，过滤掉垃圾块，记下每块来自哪个 doc
    all_chunks = []  # (doc_id, chunk_str, chunk_tokens)
    for doc_id, text in docs_text.items():
        for ch in split_chunks(text, size, overlap):
            if _is_junk(ch):
                continue
            all_chunks.append((doc_id, ch, _tokenize(ch)))

    if not all_chunks:
        return []

    # 2) 计算每个词的 IDF（在越少块里出现的词越有区分度）
    df = {}
    for _, _, toks in all_chunks:
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
    N = len(all_chunks)
    idf = {t: math.log((N + 1) / (c + 0.5)) for t, c in df.items()}

    # 3) 对每块打分，取 top_k
    q_tokens = _tokenize(query)
    scored = [
        (_score(q_tokens, toks, idf), doc_id, ch)
        for doc_id, ch, toks in all_chunks
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [(doc_id, ch) for _, doc_id, ch in scored[:top_k]]
