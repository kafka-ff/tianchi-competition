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


def _build_prompt(question, evidences):
    """把题目、选项、检索到的证据拼成给模型的内容。"""
    qtext = question["question"]
    options = question["options"]
    fmt = question["answer_format"]

    opt_lines = "\n".join(f"{k}. {v}" for k, v in sorted(options.items()))
    ev_lines = "\n\n".join(
        f"【证据{i+1}｜文档{doc_id}】\n{txt}"
        for i, (doc_id, txt) in enumerate(evidences)
    )

    # 根据题型设定不同的系统提示
    if fmt == "multi":
        system = (
            "你是严谨的金融文档分析专家。严格依据证据作答，不得猜测。"
            "【极其重要】这是多选题，正确答案一定至少2个。"
            "只选1个答案肯定是错的。"
        )
    elif fmt == "mcq":
        system = (
            "你是严谨的金融文档分析专家。严格依据证据作答，不得猜测。"
            "这是单选题，有且只有一个正确选项。"
        )
    else:  # tf
        system = (
            "你是严谨的金融文档分析专家。严格依据证据作答，不得猜测。"
            "这是判断题，从选项中选出唯一正确的那个。"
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


def answer_question(question, evidences):
    """
    主函数。返回 (answer_str, token_dict)。
    token_dict = {prompt_tokens, completion_tokens, total_tokens}
    """
    system, user = _build_prompt(question, evidences)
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
