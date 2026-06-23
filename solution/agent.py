"""
agent.py —— 调用 Qwen 答一道题
==================================
职责：拿到一道题 + 检索到的证据段落，让 Qwen 选出答案，并统计 token。
赛题要求：答题阶段必须用 Qwen 系列模型。这里用百炼的 OpenAI 兼容接口。
"""
import re
from openai import OpenAI
import config

# 全局客户端（懒加载，第一次用时才创建）
_client = None


def _get_client():
    global _client
    if _client is None:
        if not config.API_KEY:
            raise RuntimeError(
                "未设置 API Key。请先执行：export DASHSCOPE_API_KEY=sk-你的key"
            )
        # 显式传一个不走代理的 httpx 客户端。
        # 原因：环境里设了 ALL_PROXY=socks://... 这类代理变量，
        # httpx 默认会去用它，但 socks 协议它不认会直接报错；
        # 而百炼是国内服务本就不需要代理，所以这里关掉代理。
        import httpx
        http_client = httpx.Client(trust_env=False)
        _client = OpenAI(api_key=config.API_KEY, base_url=config.BASE_URL,
                         http_client=http_client)
    return _client


# 不同题型给模型的作答指令
_FORMAT_HINT = {
    "mcq": "这是单选题，只有一个正确选项。",
    "multi": "这是多选题，【必须有多个正确选项，至少2个】。请选出所有正确的。答案按字母序连写（如AC）。",
    "tf": "这是判断题，从给定选项中选出唯一正确的那个字母。",
}

# 领域专属提示（针对各领域特点设计）
_DOMAIN_HINT = {
    "regulatory": (
        "【监管法规领域答题要点】\n"
        "- 严格对照题目引用的具体法规名称和条款编号（如'第47条'、'第四十四条'）\n"
        "- 核对选项中的时限要求（如'30个工作日'、'6个月内'）\n"
        "- 核对比例/金额要求（如'超过70%'、'净资产10%'）\n"
        "- 注意法规的施行日期和适用范围\n"
        "- 选项引用的法条如果与证据不符，该选项错误\n"
    ),
    "insurance": (
        "【保险条款领域答题要点】\n"
        "- 准确匹配产品名称（如'平安智盈金生'、'平安安佑福重疾险'）\n"
        "- 关注免责条款的具体情形（酒后驾驶、艾滋病、故意自伤等）\n"
        "- 关注比例/金额限制（贷款比例、赔付上限等）\n"
        "- 比较不同产品的条款差异时，必须逐产品核实\n"
        "- 表格中的条件判断要仔细核对\n"
    ),
    "financial_reports": (
        "【财报领域答题要点】\n"
        "- 精确提取表格中的财务数据（营业收入、净利润、现金流等）\n"
        "- 注意数据对应的年份（2024年vs2025年）\n"
        "- 计算同比变化时要用正确公式：(本期-上期)/上期\n"
        "- 注意数据口径：合并报表vs母公司、归属于上市公司vs全部\n"
        "- 百分比变化要核对原始数据\n"
    ),
    "financial_contracts": (
        "【金融合同领域答题要点】\n"
        "- 准确识别合同主体名称（发行人、受托管理人等）\n"
        "- 核对发行金额、利率、期限等关键条款\n"
        "- 核对信用评级（主体评级、债项评级）\n"
        "- 多文档比较时，明确区分每份文档的信息\n"
        "- 中介机构名称要完全匹配\n"
    ),
    "research": (
        "【研报领域答题要点】\n"
        "- 准确提取研报中的数据和预测\n"
        "- 注意数据的来源和时间范围（如'2005年至2018年复合增速'）\n"
        "- 区分历史数据和未来预测\n"
        "- 百分比、增速、市场规模等数据要精确核对\n"
        "- 公司名称和业务描述要准确匹配\n"
    ),
}


def _build_prompt(question, evidences, domain=None):
    """把题目、选项、检索到的证据拼成给模型的内容。"""
    qtext = question["question"]
    options = question["options"]
    fmt = question["answer_format"]

    opt_lines = "\n".join(f"{k}. {v}" for k, v in sorted(options.items()))
    ev_lines = "\n\n".join(
        f"【证据{i+1}｜文档{doc_id}】\n{txt}"
        for i, (doc_id, txt) in enumerate(evidences)
    )

    # 题型提示
    if fmt == "multi":
        fmt_system = (
            "【极其重要】这是多选题，正确答案一定至少2个。"
            "只选1个答案肯定是错的。"
        )
    elif fmt == "mcq":
        fmt_system = "这是单选题，有且只有一个正确选项。"
    else:  # tf
        fmt_system = "这是判断题，从选项中选出唯一正确的那个。"

    # 领域提示
    domain_hint = _DOMAIN_HINT.get(domain, "") if domain else ""

    system = (
        "你是严谨的金融文档分析专家。严格依据证据作答，不得猜测。"
        f"{fmt_system}\n{domain_hint}"
    )

    # 多选题额外强调
    multi_hint = "2. 【多选】答案必须有多个字母（如AC、ABD），只写1个字母是错的！\n" if fmt == "multi" else ""

    user = f"""请根据证据回答问题。{_FORMAT_HINT.get(fmt, '')}

<证据>
{ev_lines}
</证据>

<问题>
{qtext}
</问题>

<选项>
{opt_lines}
</选项>

要求：
1. 对每个选项逐一分析，明确判断对/错并引用证据
{multi_hint}3. 最后一行必须以"答案："开头，后跟选项字母（如A或AC），不要加句号或其他文字
"""
    return system, user


def _extract_answer(text, answer_format):
    """从模型回复里抽出答案字母，并按题型规范化。"""
    # 多种格式兼容，优先级从高到低
    patterns = [
        r"答案[：:]\s*([A-Da-d]+)",           # 答案：A 或 答案:AB
        r"答案[是为]\s*([A-Da-d]+)",           # 答案为A 或 答案是A
        r"正确(?:选项|答案)?[：:]*\s*([A-Da-d]+)",  # 正确选项：A
        r"选\s*([A-Da-d]+)",                   # 选A / 选AB
        r"因此[，,]?\s*([A-Da-d]+)",            # 因此，A
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            raw = m.group(1)
            letters = sorted(set(raw.upper()))
            if letters:
                break
    else:
        # 兜底：从最后100个字符中提取所有字母
        raw = "".join(re.findall(r"[A-Da-d]", text[-100:]))
        letters = sorted(set(raw.upper()))

    if not letters:
        return ""
    if answer_format in ("mcq", "tf"):
        return letters[0]          # 单选/判断只取一个
    return "".join(letters)        # 多选去重排序连写


def answer_question(question, evidences, domain=None):
    """
    主函数。返回 (answer_str, token_dict)。
    token_dict = {prompt_tokens, completion_tokens, total_tokens}
    """
    system, user = _build_prompt(question, evidences, domain=domain)
    client = _get_client()
    resp = client.chat.completions.create(
        model=config.CHAT_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0,  # 答题要稳定，关掉随机性
    )
    content = resp.choices[0].message.content
    usage = resp.usage
    ans = _extract_answer(content, question["answer_format"])
    tokens = {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
    }
    return ans, tokens
