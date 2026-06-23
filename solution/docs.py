"""
docs.py —— 文档定位与解析
==================================
职责：给一个 doc_id，找到对应的原始文件，读出纯文本。
这一步属于"预处理"，赛题允许用任何工具（这里用 PyMuPDF 解析 PDF）。

doc_id → 文件 的映射规则（经实测得出）：
  insurance           : raw/insurance/{id}.pdf            例 "1"  -> 1.pdf
  financial_contracts : raw/financial_contracts/{id}.pdf  例 "text01"
  financial_reports   : raw/financial_reports/{id}.pdf|.PDF
  research            : raw/research/{id}.pdf              例 "pack2_text01"
  regulatory:
     strict_v3_*  -> raw/regulatory/txt/{id}.txt   （已是纯文本）
     csrc_xxxx_att* -> raw/regulatory/attachments/{id}.pdf
     csrc_xxxx     -> raw/regulatory/html/{id}.html
"""
import os
import glob
import functools
import fitz  # PyMuPDF
from bs4 import BeautifulSoup
import config


def _find_file(domain, doc_id):
    """根据领域和 doc_id 拼出真实文件路径。找不到返回 None。"""
    if domain == "regulatory":
        # 监管领域三种来源，按 doc_id 形态判断
        if doc_id.startswith("strict"):
            p = os.path.join(config.RAW_DIR, "regulatory", "txt", doc_id + ".txt")
            return p if os.path.exists(p) else None
        if "_att" in doc_id:
            p = os.path.join(config.RAW_DIR, "regulatory", "attachments", doc_id + ".pdf")
            return p if os.path.exists(p) else None
        p = os.path.join(config.RAW_DIR, "regulatory", "html", doc_id + ".html")
        return p if os.path.exists(p) else None

    # 其余四个领域：在该领域目录下找 {id}.pdf / .PDF（大小写都试）
    base = os.path.join(config.RAW_DIR, domain, doc_id)
    for ext in (".pdf", ".PDF", ".txt"):
        if os.path.exists(base + ext):
            return base + ext
    # 兜底：模糊匹配
    hits = glob.glob(base + ".*")
    return hits[0] if hits else None


def _table_to_text(table):
    """将表格转为文本表示，保留行列结构。"""
    rows = table.extract()
    if not rows:
        return ""
    lines = []
    for row in rows:
        # 清理单元格内容，用 | 分隔
        cells = [str(cell).strip().replace("\n", " ") if cell else "" for cell in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _read_pdf(path):
    """
    用 PyMuPDF 读 PDF 全文。
    改进：检测并保留表格结构，表格转为 markdown 格式。
    """
    text_parts = []
    with fitz.open(path) as doc:
        for page in doc:
            # 尝试检测表格
            try:
                tables = page.find_tables()
                if tables and tables.tables:
                    # 有表格：获取表格区域，分别处理表格和非表格部分
                    table_rects = [table.bbox for table in tables.tables]

                    # 获取页面全文
                    full_text = page.get_text()

                    # 处理每个表格
                    for table in tables.tables:
                        table_text = _table_to_text(table)
                        if table_text:
                            text_parts.append(f"\n[表格]\n{table_text}\n[/表格]\n")

                    # 获取非表格区域的文本（简化处理：直接用全文，表格部分会有重复但不影响理解）
                    # 更精确的做法需要坐标计算，这里先用简单方式
                    text_parts.append(full_text)
                else:
                    # 无表格：直接获取文本
                    text_parts.append(page.get_text())
            except Exception:
                # 表格检测失败时降级为普通文本
                text_parts.append(page.get_text())
    return "\n".join(text_parts)


def _read_html(path):
    """读 HTML，去掉标签只留正文文字。"""
    with open(path, encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f.read(), "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text("\n", strip=True)


def _read_txt(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        return f.read()


@functools.lru_cache(maxsize=256)
def load_doc(domain, doc_id):
    """
    对外主函数：给领域+doc_id，返回该文档的纯文本字符串。
    用 lru_cache 缓存，同一文档只解析一次（多道题共用一份文档时省时间）。
    找不到文件时返回空串，并打印警告。
    """
    path = _find_file(domain, doc_id)
    if path is None:
        print(f"[警告] 找不到文档: domain={domain} doc_id={doc_id}")
        return ""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return _read_pdf(path)
    if ext in (".html", ".htm"):
        return _read_html(path)
    return _read_txt(path)


# 直接运行本文件可做自检：python3 docs.py
if __name__ == "__main__":
    samples = [
        ("financial_reports", "annual_byd_2024_report"),
        ("insurance", "1"),
        ("regulatory", "strict_v3_008_中国人民银行令〔2025〕第12号（金融机构客户受益所有人识别管理办法）"),
        ("financial_contracts", "text01"),
        ("research", "pack2_text01"),
    ]
    for dom, did in samples:
        txt = load_doc(dom, did)
        print(f"{dom:20s} {did[:30]:30s} 字符数={len(txt):>8}  开头: {txt[:40].strip()!r}")
