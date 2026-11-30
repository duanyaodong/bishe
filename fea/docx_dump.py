# -*- coding: utf-8 -*-
"""把 docx 全文（段落 + 表格，按文档顺序）导出为纯文本，便于检索工况设置。"""
import sys
from pathlib import Path

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph


def iter_block_items(parent):
    from docx.oxml.ns import qn

    body = parent.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, parent)
        elif child.tag == qn("w:tbl"):
            yield Table(child, parent)


def main(src: str, dst: str) -> None:
    doc = Document(src)
    out = []
    for block in iter_block_items(doc):
        if isinstance(block, Paragraph):
            t = block.text.strip()
            if not t:
                continue
            style = block.style.name if block.style is not None else ""
            if style.startswith("Heading") or "标题" in style:
                out.append(f"\n### [{style}] {t}")
            else:
                out.append(t)
        else:
            out.append("\n[TABLE]")
            for row in block.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                out.append(" | ".join(cells))
            out.append("[/TABLE]\n")
    Path(dst).write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {dst}, {len(out)} blocks")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
