# -*- coding: utf-8 -*-
"""确认 β 是半角还是全角：找 base diameter 与 β 的几何关系"""
import io
import re

DIR = r"D:\vscodeProject\crm\fea_test\papers"
text = io.open(f"{DIR}\\boattail_sub_super.txt", encoding="utf-8", errors="replace").read()
flat = " ".join(text.split())

for pat in [r"base diameter", r"β\s*(?:=|is|are|from|values)", r"table 1", r"0\.7", r"diameter D",
            r"models? (?:were|are) (?:tested|used|designed)"]:
    n = 0
    for m in re.finditer(pat, flat, re.IGNORECASE):
        s, e = max(0, m.start() - 260), min(len(flat), m.end() + 300)
        print(f"\n<{pat}>\n...{flat[s:e]}...")
        n += 1
        if n >= 2:
            break
    if n == 0:
        print(f"\n<{pat}> 未命中")
