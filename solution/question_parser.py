"""
question_parser.py —— 题目解析
==================================
从题目中提取结构化信息，用于指导检索和推理。

提取内容：
- 题型（mcq/multi/tf）
- 关键词（金融术语、产品名称等）
- 实体（公司名、产品名）
- 条款编号（第X条、X.X等）
- 时间（年份、日期）
- 金额/比例（X元、X%、X倍等）
"""
import re


def parse_question(question_dict):
    """
    解析题目，返回结构化信息。

    输入: question_dict = {
        "qid": "xxx",
        "question": "题目文本",
        "options": {"A": "...", "B": "...", ...},
        "answer_format": "mcq/multi/tf",
        "doc_ids": [...]
    }

    输出: {
        "qid": "xxx",
        "answer_format": "mcq/multi/tf",
        "main_question": "核心问题",
        "keywords": ["关键词1", "关键词2", ...],
        "entities": ["实体1", "实体2", ...],
        "clause_refs": ["第X条", "X.X", ...],
        "numbers": ["金额", "比例", "时间", ...],
        "option_queries": {
            "A": {"text": "选项A文本", "keywords": [...], "numbers": [...]},
            "B": {...},
            ...
        }
    }
    """
    qtext = question_dict["question"]
    options = question_dict["options"]
    fmt = question_dict["answer_format"]

    result = {
        "qid": question_dict.get("qid", ""),
        "answer_format": fmt,
        "main_question": qtext,
        "keywords": _extract_keywords(qtext),
        "entities": _extract_entities(qtext),
        "clause_refs": _extract_clause_refs(qtext),
        "numbers": _extract_numbers(qtext),
        "option_queries": {},
    }

    # 解析每个选项
    for opt_key, opt_text in options.items():
        result["option_queries"][opt_key] = {
            "text": opt_text,
            "keywords": _extract_keywords(opt_text),
            "clause_refs": _extract_clause_refs(opt_text),
            "numbers": _extract_numbers(opt_text),
        }

    return result


def _extract_keywords(text):
    """提取关键词（金融术语、产品名称等）。"""
    # 这里用简单规则，后续可以用更智能的方法
    keywords = []

    # 保险产品关键词
    insurance_terms = [
        "保单", "保费", "保险金", "保险责任", "责任免除", "免责",
        "现金价值", "保单贷款", "宽限期", "犹豫期", "受益人",
        "投保人", "被保险人", "保险人", "理赔", "给付",
    ]

    # 金融通用术语
    finance_terms = [
        "净利润", "营业收入", "资产", "负债", "净资产", "股东",
        "股东大会", "董事会", "监事会", "独立董事", "募集资金",
        "担保", "抵押", "质押", "利率", "汇率",
    ]

    all_terms = insurance_terms + finance_terms
    for term in all_terms:
        if term in text:
            keywords.append(term)

    return list(set(keywords))


def _extract_entities(text):
    """提取实体（公司名、产品名等）。"""
    entities = []

    # 保险公司产品模式
    product_patterns = [
        r"([一-鿿]{2,10}(?:保险|计划|产品|条款))",
        r"(平安[一-鿿]+)",
        r"(国寿[一-鿿]+)",
        r"(太平洋[一-鿿]+)",
        r"(人保[一-鿿]+)",
        r"(泰康[一-鿿]+)",
        r"(新华[一-鿿]+)",
    ]

    for pat in product_patterns:
        matches = re.findall(pat, text)
        entities.extend(matches)

    # 上市公司名称
    company_patterns = [
        r"([一-鿿]{2,8}(?:股份|公司|集团))",
    ]
    for pat in company_patterns:
        matches = re.findall(pat, text)
        entities.extend(matches)

    return list(set(entities))


def _extract_clause_refs(text):
    """提取条款编号引用。"""
    patterns = [
        r"第[零一二三四五六七八九十百千万\d]+条",  # 第X条
        r"第[零一二三四五六七八九十百千万\d]+章",  # 第X章
        r"第[零一二三四五六七八九十百千万\d]+节",  # 第X节
        r"\d+\.\d+(?:\.\d+)?",  # 9.5, 3.1.2
    ]
    refs = []
    for pat in patterns:
        matches = re.findall(pat, text)
        refs.extend(matches)
    return list(set(refs))


def _extract_numbers(text):
    """提取数字（金额、比例、时间等）。"""
    numbers = []

    # 金额
    amount_patterns = [
        r"[\d,.]+\s*[亿万千百]元",
        r"[\d,.]+\s*元",
    ]
    for pat in amount_patterns:
        matches = re.findall(pat, text)
        numbers.extend(matches)

    # 比例
    percent_patterns = [
        r"[\d.]+\s*%",
        r"百分之[零一二三四五六七八九十百千万\d]+",
    ]
    for pat in percent_patterns:
        matches = re.findall(pat, text)
        numbers.extend(matches)

    # 时间/年份
    time_patterns = [
        r"\d{4}年",
        r"\d{4}年\d{1,2}月",
        r"\d{4}年\d{1,2}月\d{1,2}日",
    ]
    for pat in time_patterns:
        matches = re.findall(pat, text)
        numbers.extend(matches)

    return list(set(numbers))


# 测试
if __name__ == "__main__":
    test_q = {
        "qid": "test_001",
        "question": "根据第47条，比亚迪2024年净利润增长率是多少？",
        "options": {
            "A": "15%",
            "B": "20%",
            "C": "25%",
            "D": "30%",
        },
        "answer_format": "mcq",
    }

    result = parse_question(test_q)
    print("题目解析结果：")
    for k, v in result.items():
        if k != "option_queries":
            print(f"  {k}: {v}")
    print("  选项解析：")
    for opt_key, opt_info in result["option_queries"].items():
        print(f"    {opt_key}: {opt_info}")
