"""
config.py —— 全局配置
==================================
集中放路径、API 设置、模型名。改这里就够了，别处不用动。
"""
import os

# ---------- 路径 ----------
# 项目根目录（这个文件所在目录的上一级）
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "public_dataset_upload")
RAW_DIR = os.path.join(DATA_DIR, "raw")                       # 原始文档
QUESTION_DIR = os.path.join(DATA_DIR, "questions", "group_a")  # A 榜题目
OUTPUT_DIR = os.path.join(ROOT, "solution", "output")          # 我们的产出
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------- 百炼 API（兼容 OpenAI 接口） ----------
# 把你的 key 设到环境变量里再跑：  export DASHSCOPE_API_KEY=sk-xxxx
# 这样 key 不会写死在代码里，安全。
API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"  # 百炼的 OpenAI 兼容端点

# 答题用的模型（赛题要求 Qwen 系列；基准是 qwen-plus）
# 可选：qwen-plus（性价比）、qwen-max（最强）、qwen-turbo（最快最便宜）
CHAT_MODEL = "qwen-plus"

# ---------- 五个领域 ----------
DOMAINS = ["insurance", "regulatory", "financial_contracts",
           "financial_reports", "research"]
