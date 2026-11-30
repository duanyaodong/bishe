# -*- coding: utf-8 -*-
"""定向检索：尾锥角定义与最优值、Myring 参数含义与取值"""
import io
import re

DIR = r"D:\vscodeProject\crm\fea_test\papers"


def grep(fname, patterns, width=320, limit=4):
    text = io.open(f"{DIR}\\{fname}.txt", encoding="utf-8", errors="replace").read()
    flat = " ".join(text.split())
    print("=" * 72)
    print(fname)
    for pat in patterns:
        n = 0
        for m in re.finditer(pat, flat, re.IGNORECASE):
            s, e = max(0, m.start() - width), min(len(flat), m.end() + width)
            print(f"\n<{pat}>\n...{flat[s:e]}...")
            n += 1
            if n >= limit:
                break
        if n == 0:
            print(f"\n<{pat}> 未命中")


grep("boattail_sub_super",
     [r"optimal angles?", r"boat-tail angle (?:is|was|of) defined", r"14\s*°", r"cone angle"])

grep("hhu_cn_myring",
     [r"丰满系数", r"去流角", r"Myring线型", r"椭圆指数"], width=260, limit=3)

grep("nosecone_regimes",
     [r"conical.*ogive.*subsonic", r"Mach\s*0?\.\d", r"L/D", r"length-to-diameter"], width=260, limit=2)
