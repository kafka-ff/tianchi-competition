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

## 相关链接

- [赛题详情](https://tianchi.aliyun.com/competition/entrance/532278/introduction)
- [百炼平台](https://dashscope.aliyun.com/)
