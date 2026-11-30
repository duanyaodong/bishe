# -*- coding: utf-8 -*-
"""把下载到的 PDF 抽成 txt，并按关键词打印上下文"""
import io
import os
import re
import sys

from pypdf import PdfReader

DIR = r"D:\vscodeProject\crm\fea_test\papers"
KEYWORDS = ["Myring", "boat", "boat-tail", "boattail", "fineness", "half-angle",
            "half angle", "nose", "tail", "fullness", "丰满", "去流", "型线", "回转体"]


def extract(path):
    r = PdfReader(path)
    out = []
    for i, page in enumerate(r.pages):
        try:
            out.append("\n=== PAGE %d ===\n" % (i + 1))
            out.append(page.extract_text() or "")
        except Exception as exc:
            out.append("\n[PAGE %d 抽取失败 %s]\n" % (i + 1, exc))
    return "".join(out)


for name in ("nosecone_regimes", "boattail_sub_super", "hhu_cn_myring"):
    src = os.path.join(DIR, name + ".pdf")
    if not os.path.exists(src):
        print("缺失:", src)
        continue
    txt_path = os.path.join(DIR, name + ".txt")
    if not os.path.exists(txt_path):
        text = extract(src)
        io.open(txt_path, "w", encoding="utf-8").write(text)
    else:
        text = io.open(txt_path, encoding="utf-8").read()
    print("=" * 70)
    print(name, "字符数:", len(text), " 文件:", txt_path)
    hits = 0
    for kw in ("Myring", "boat-tail", "boattail", "fineness ratio", "half angle"):
        for m in re.finditer(re.escape(kw), text, re.IGNORECASE):
            s = max(0, m.start() - 160)
            e = min(len(text), m.end() + 200)
            snippet = " ".join(text[s:e].split())
            print(f"[{kw}] ...{snippet}...")
            hits += 1
            if hits > 6:
                break
        if hits > 6:
            break
