# Python Script, API Version = V252
# 探查 SpaceClaim API 的导入/导出签名，并尝试 STEP -> Parasolid
import traceback
import os
import System

SRC = r"D:\vscodeProject\crm\myring_shell.step"
DST = r"D:\vscodeProject\crm\fea_test\myring_shell.x_t"
LOG = r"D:\vscodeProject\crm\fea_test\scdm_probe.log"

lines = []
try:
    from SpaceClaim.Api.V252 import *

    opts = sorted([n for n in dir() if "Options" in n])
    lines.append("Options 类: " + ", ".join(opts))
    lines.append("Document 静态方法: " + ", ".join(sorted([m for m in dir(Document) if not m.startswith("_")])[:40]))

    doc = None
    tried = []
    for maker in ("ImportOptions", "DocumentOpenOptions"):
        if maker in globals():
            try:
                o = globals()[maker].Create()
                tried.append("made " + maker)
                doc = Document.Open(SRC, o)
                tried.append("opened via " + maker)
                break
            except Exception as e:
                tried.append("%s 失败: %s" % (maker, e))
    lines.append("尝试: " + " | ".join(tried))

    if doc is not None:
        doc.SaveAs(DST)
        lines.append("saved exists=%s size=%s" % (
            os.path.exists(DST), os.path.getsize(DST) if os.path.exists(DST) else -1))
except Exception:
    lines.append(traceback.format_exc())

f = open(LOG, "w")
f.write("\n".join(lines))
f.close()
System.Environment.Exit(0)
