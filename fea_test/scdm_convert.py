# Python Script, API Version = V252
# 在 SpaceClaim 无界面模式下：STEP -> Parasolid (.x_t)
import traceback
import os

SRC = r"D:\vscodeProject\crm\myring_shell.step"
DST = r"D:\vscodeProject\crm\fea_test\myring_shell.x_t"
LOG = r"D:\vscodeProject\crm\fea_test\scdm_convert.log"

lines = []
try:
    from SpaceClaim.Api.V252 import *
    lines.append("api ok")
    doc = Document.Open(SRC)
    lines.append("opened: %s" % doc)
    doc.SaveAs(DST)
    lines.append("saved, exists=%s size=%s" % (os.path.exists(DST),
                 os.path.getsize(DST) if os.path.exists(DST) else -1))
except Exception:
    lines.append(traceback.format_exc())

f = open(LOG, "w")
f.write("\n".join(lines))
f.close()
