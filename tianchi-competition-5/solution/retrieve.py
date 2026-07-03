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


def _clean_chunk(text):
    """清理 chunk 中的无意义内容，减少 token 消耗。"""
    # 1. 移除特殊 Unicode 字符（PDF 符号等）
    text = re.sub(r'[-﻿]', '', text)

    # 2. 清理表格：移除空的表格行（全是 |  | 的行）
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        # 跳过空表格行（只有 | 和空格）
        if re.match(r'^[\s|]+$', line):
            continue
        # 清理行内连续空单元格：|  |  | → |
        line = re.sub(r'\|\s+(?=\|)', '|', line)
        # 清理行尾多余的空单元格
        line = re.sub(r'(\|\s*){2,}$', '|', line)
        cleaned_lines.append(line)
    text = '\n'.join(cleaned_lines)

    # 3. 移除过长的纯符号行（如 "---" 或 "***"）
    text = re.sub(r'^[-=_*]{5,}\s*$', '', text, flags=re.MULTILINE)

    # 4. 压缩连续空行
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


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


def _extract_clause_numbers(query):
    """
    从查询中提取条款编号，用于检索加分。
    支持格式：第47条、第四十七条、第12条、9.5、3.1.2 等
    """
    patterns = [
        r"第[零一二三四五六七八九十百千万\d]+条",  # 第X条
        r"第[零一二三四五六七八九十百千万\d]+章",  # 第X章
        r"第[零一二三四五六七八九十百千万\d]+节",  # 第X节
        r"\d+\.\d+(?:\.\d+)?",  # 9.5, 3.1.2
    ]
    clause_nums = []
    for pat in patterns:
        matches = re.findall(pat, query)
        clause_nums.extend(matches)
    return list(set(clause_nums))


def _has_clause_match(query_clauses, chunk_text):
    """检查 chunk 是否包含查询中的条款编号。"""
    if not query_clauses:
        return 0
    matches = 0
    for clause in query_clauses:
        if clause in chunk_text:
            matches += 1
    return matches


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
    # 提取条款编号，用于加分
    query_clauses = _extract_clause_numbers(query)

    # 1) 所有文档切块，过滤掉垃圾块，记下每块来自哪个 doc
    all_chunks = []  # (doc_id, chunk_str, chunk_tokens)
    for doc_id, text in docs_text.items():
        for ch in split_chunks(text, size, overlap):
            if _is_junk(ch):
                continue
            ch = _clean_chunk(ch)  # 清理无意义内容
            if ch:  # 清理后可能变空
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

    # 3) 对每块打分，取 top_k（含条款编号加分）
    q_tokens = _tokenize(query)
    scored = []
    for doc_id, ch, toks in all_chunks:
        base_score = _score(q_tokens, toks, idf)
        # 条款编号匹配加分（每匹配一个+2分）
        clause_bonus = _has_clause_match(query_clauses, ch) * 2.0
        scored.append((base_score + clause_bonus, doc_id, ch))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [(doc_id, ch) for _, doc_id, ch in scored[:top_k]]


def retrieve_per_option(parsed_question, docs_text, top_k_per_option=5, size=1500, overlap=200):
    """
    分项检索：对题目主体和每个选项分别检索证据，然后合并去重。

    输入:
      parsed_question: parse_question() 的输出
      docs_text: dict {doc_id: 全文}
      top_k_per_option: 每个选项检索多少条

    返回:
      evidences: list[(doc_id, chunk_text)], 已去重
      option_evidences: dict {option_key: list[(doc_id, chunk_text)]}
    """
    # 预切块（只做一次）
    all_chunks = []
    for doc_id, text in docs_text.items():
        for ch in split_chunks(text, size, overlap):
            if _is_junk(ch):
                continue
            all_chunks.append((doc_id, ch, _tokenize(ch)))

    if not all_chunks:
        return [], {}

    # 计算 IDF
    df = {}
    for _, _, toks in all_chunks:
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
    N = len(all_chunks)
    idf = {t: math.log((N + 1) / (c + 0.5)) for t, c in df.items()}

    def _retrieve_for_query(query_text, query_clauses, top_k):
        """对单个查询检索 top_k 条证据。"""
        q_tokens = _tokenize(query_text)
        scored = []
        for doc_id, ch, toks in all_chunks:
            base_score = _score(q_tokens, toks, idf)
            clause_bonus = _has_clause_match(query_clauses, ch) * 2.0
            scored.append((base_score + clause_bonus, doc_id, ch))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(doc_id, ch) for _, doc_id, ch in scored[:top_k]]

    # 1) 检索题目主体的证据
    main_query = parsed_question["main_question"]
    main_clauses = parsed_question["clause_refs"]
    main_evidences = _retrieve_for_query(main_query, main_clauses, top_k_per_option)

    # 2) 对每个选项分别检索
    option_evidences = {}
    all_evidence_set = set()  # 用于去重
    merged_evidences = []

    # 先加入主体证据
    for doc_id, ch in main_evidences:
        key = (doc_id, ch[:100])  # 用前100字符作为去重key
        if key not in all_evidence_set:
            all_evidence_set.add(key)
            merged_evidences.append((doc_id, ch))

    # 对每个选项检索
    for opt_key, opt_info in parsed_question["option_queries"].items():
        # 构建该选项的查询：题目关键词 + 题目数字/条款 + 选项内容
        # 保留题目中的数字和条款引用，避免丢失关键条件
        query_parts = parsed_question["keywords"].copy()
        query_parts.extend(parsed_question["clause_refs"])
        query_parts.extend(parsed_question["numbers"])
        query_parts.append(opt_info["text"])
        # 也加入选项自身的条款和数字
        query_parts.extend(opt_info.get("clause_refs", []))
        query_parts.extend(opt_info.get("numbers", []))
        opt_query = " ".join(query_parts)
        opt_clauses = opt_info["clause_refs"]
        opt_evs = _retrieve_for_query(opt_query, opt_clauses, top_k_per_option)
        option_evidences[opt_key] = opt_evs

        # 合并（去重）
        for doc_id, ch in opt_evs:
            key = (doc_id, ch[:100])
            if key not in all_evidence_set:
                all_evidence_set.add(key)
                merged_evidences.append((doc_id, ch))

    # 注入文档首页元数据（封面信息：发行人、发行金额、评级等）
    # 首页信息对答题至关重要，但 TF-IDF 打分不稳定，这里强制注入
    _METADATA_SIGNALS = [
        '发行人', '发行金额', '发行规模', '信用评级', '主体评级', '债项评级',
        '受托管理人', '主承销商', '簿记管理人', '募集说明书',
        '年度报告', '年度报告全文', '公司', '股份有限',
    ]
    for doc_id, text in docs_text.items():
        # 取首页前800字符
        first_page = text[:800].strip()
        if len(first_page) < 100:
            continue
        # 检查是否包含元数据信号（至少命中2个）
        hits = sum(1 for s in _METADATA_SIGNALS if s in first_page)
        if hits >= 2:
            key = (doc_id, first_page[:100])
            if key not in all_evidence_set:
                all_evidence_set.add(key)
                # 插入到证据列表头部（最前面）
                merged_evidences.insert(0, (doc_id, first_page))

    return merged_evidences, option_evidences
