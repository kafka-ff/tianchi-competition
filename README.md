# 金融长文本Agent高效问答

天池 AFAC2026 挑战赛 - 赛题四：金融长文本Agent的动态记忆压缩与高效问答

## 任务简介

针对5类金融长文档（保险条款、监管文件、金融合同、财报、研报），构建Agent进行选择题问答。

- **A榜**：100题，提供 doc_ids 指明相关文档
- **B榜**：100题，需自行检索相关文档

## 目录结构

```
tianchi-competition/
├── public_dataset_upload/     # 数据集（不纳入版本控制）
│   ├── raw/                   # 原始文档（PDF/HTML/TXT）
│   └── questions/             # 题目文件
├── solution/                  # 解题代码
│   ├── config.py              # 全局配置（API Key、模型、路径）
│   ├── docs.py                # 文档加载与解析
│   ├── retrieve.py            # 关键词检索（TF-IDF）
│   ├── agent.py               # 调用Qwen答题
│   ├── run.py                 # 主程序入口
│   └── output/                # 输出结果
└── README.md
```

## 快速开始

### 1. 配置 API Key

```bash
export DASHSCOPE_API_KEY=sk-你的百炼API密钥
```

### 2. 安装依赖

```bash
pip install openai PyMuPDF beautifulsoup4
```

### 3. 运行

```bash
cd solution

# 先跑几题验证（省钱）
python3 run.py --limit 5

# 跑单个领域
python3 run.py --domain insurance

# 跑全部100题
python3 run.py
```

## 配置说明

编辑 `solution/config.py`：

```python
# 答题模型选择
CHAT_MODEL = "qwen-max"      # 最强，推荐冲准确率
# CHAT_MODEL = "qwen-plus"   # 性价比
# CHAT_MODEL = "qwen-turbo"  # 最快最便宜
```

## 核心流程

```
题目 → 加载文档 → 切块+检索 → 构造Prompt → Qwen答题 → 提取答案
```

1. **文档加载**（docs.py）：解析PDF/HTML/TXT，提取纯文本
2. **切块检索**（retrieve.py）：将文档切成1500字符的块，用TF-IDF检索Top-15相关块
3. **答题**（agent.py）：将证据+题目+选项发给Qwen，提取答案字母
4. **输出**（run.py）：生成 answer.csv 提交

## 评分规则

- **准确率**：Correct / Total（无部分分）
- **Token效率**：TokenScore = max(0, min(1, (5M - Total) / 5M))
- **最终得分**：100 × Accuracy × (0.7 + 0.3 × TokenScore)

准确率权重70%，Token效率30%。先冲准确率，再优化Token。

## 约束

- 推理/检索/rerank/答案生成必须用 **Qwen 系列模型**
- 只能通过 **阿里云百炼** 或 **魔搭** 调用
- 禁用任何 embedding 向量检索
- Token 预算：5,000,000

## 输出格式

`answer.csv`：

| qid | answer | prompt_tokens | completion_tokens | total_tokens |
|-----|--------|---------------|-------------------|--------------|
| summary | | 123456 | 7890 | 131346 |
| ins_a_001 | A | 3200 | 150 | 3350 |
| ins_a_002 | AC | 3100 | 180 | 3280 |

- 多选答案按字母序连写（如 `AC`）
- 第一行 `summary` 汇总总 Token

## 当前状态

- ✅ 端到端流程跑通
- 首跑成绩：36.98分，消耗454K token，空答案5个

## 已知问题与优化方向

### 1. 空答案问题（5题）
- **现象**：`ins_a_007`、`ins_a_012`、`ins_a_015`、`ins_a_016` 等题返回空答案
- **原因**：答案提取正则 `答案[：:]\s*([A-Da-d]+)` 太严格，模型输出格式不匹配时提取失败
- **优化**：增强正则，兼容"答案为"/"选A"/"正确选项"等多种格式

### 2. 检索召回垃圾内容
- **现象**：检索结果全是 PDF 目录页码（满屏 `......`），没有实质条款内容
- **原因**：chunk_size=600 太小，且无垃圾过滤
- **优化**：
  - 增大 chunk_size（600→1500）
  - 添加 `_is_junk()` 过滤目录/页码 chunk
  - 在段落边界切分，保持语义完整

### 3. 多选题只选一个选项 ⚠️
- **现象**：多选题（multi）模型只返回单个字母（如 A），而不是多个（如 AC）
- **原因**：Prompt 对多选题的强调不够，模型没有"选出所有正确选项"的意识
- **优化**：
  - System message 区分题型，多选题明确说"可能有多个正确，宁可多选也不要漏选"
  - User prompt 加额外提醒："多选题注意：仔细检查每个选项，可能有多个正确，不要遗漏！"

### 4. Token 预算极度浪费
- **现象**：只用了 454K / 5M = 9%
- **原因**：chunk_size 和 top_k 都偏保守
- **优化**：增大检索范围，使用更强模型（qwen-max）提升准确率

### 5. 检索召回不足
- **现象**：top_k=8 太少，相关证据可能没被召回
- **优化**：增大 top_k（8→15），召回更多候选

## 下一步计划

1. **优先修复空答案**：增强答案提取正则
2. **修复多选问题**：优化 Prompt 强调多选
3. **提升检索质量**：垃圾过滤 + 增大 chunk_size/top_k
4. **升级模型**：qwen-plus → qwen-max

## 相关链接

- [赛题详情](https://tianchi.aliyun.com/competition/entrance/532278/introduction)
- [百炼平台](https://dashscope.aliyun.com/)
