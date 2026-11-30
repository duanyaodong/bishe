# -*- coding: utf-8 -*-
"""确认 boat-tail angle 的定义（半角还是全角），并找书中去流角取值"""
import io
import re

DIR = r"D:\vscodeProject\crm\fea_test\papers"


def grep(fname, patterns, width=300, limit=3):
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
     [r"Figure 1", r"geometry of (?:the )?model", r"angle\s*(?:α|θ|φ)", r"diameter of the boat-tail",
      r"divergence", r"half"])

grep("hhu_cn_myring",
     [r"去流角\s*\d", r"去流角.{0,30}\d+\s*[°度]", r"(?:20|25|30)\s*[°度].{0,40}去流", r"阻力.{0,20}去流角"],
     width=200, limit=3)
