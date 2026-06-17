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
# CHAT_MODEL = "qwen-max"      # 最强，推荐冲准确率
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
- ✅ 答案提取正则增强（兼容多种格式）
- ✅ 垃圾 chunk 过滤（目录页码）
- ✅ chunk_size/top_k 增大（600→1500 / 8→15）
- ✅ 模型升级 qwen-plus → qwen-max
- ✅ 多选题 Prompt 强化（明确"至少2个正确"）
- ✅ 输出文件带时间戳（避免覆盖）
- 首跑成绩（baseline）：36.98分，qwen-plus，消耗454K token，空答案5个
- **V2成绩：57.78分**（+20.8分，qwen-plus，检索增强+多选题强化+答案提取改进）

## 已完成的优化

### 1. 答案提取正则增强 ✅
- **原问题**：只匹配 `答案[：:]\s*([A-Da-d]+)`，格式不符就空答案
- **修复**：兼容5种格式：`答案：`/`答案为`/`答案是`/`正确选项：`/`选A`/`因此，A`
- **兜底**：从最后100字符提取所有字母

### 2. 检索垃圾过滤 ✅
- **原问题**：PDF 目录页码（满屏`......`）被召回，污染证据
- **修复**：新增 `_is_junk()` 函数，过滤：
  - 点号占比 > 10% 的 chunk
  - 连续点号段 ≥ 2 个
  - 纯数字+点号（页码）
  - 目录格式行 ≥ 3 行
  - 长度 < 100 的碎片

### 3. 切块优化 ✅
- **chunk_size**：600 → 1500（保留完整段落）
- **overlap**：100 → 200
- **段落边界切分**：优先在换行符处切，保持语义完整

### 4. 多选题 Prompt 强化 ✅
- **原问题**：多选题只选1个选项
- **修复**：
  - System message：`【极其重要】多选题正确答案一定有多个（至少2个）...只选1个答案肯定是错的`
  - _FORMAT_HINT：`【必须有多个正确选项，至少2个】`
  - User prompt 额外提醒：`【多选】答案必须有多个字母（如AC、ABD），只写1个字母是错的！`

### 5. 检索召回增强 ✅
- **top_k**：8 → 15，召回更多候选证据

### 6. 模型升级 ✅
- **qwen-plus → qwen-max**：更强推理能力

### 7. 输出文件时间戳 ✅
- 文件名：`answer_YYYYMMDD_HHMMSS.csv`（避免覆盖）

## 待解决问题

### 1. 多选题准确率
- 已强化 Prompt，待验证效果
- 若仍有问题，考虑：证据不足导致模型无法判断多个选项

### 2. Token 预算利用
- 当前 454K / 5M = 9%，可进一步扩大检索范围
- 或尝试多轮检索/Reranker

## 相关链接

- [赛题详情](https://tianchi.aliyun.com/competition/entrance/532278/introduction)
- [百炼平台](https://dashscope.aliyun.com/)
