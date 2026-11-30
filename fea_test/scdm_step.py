# Python Script, API Version = V252
# STEP -> Parasolid(.x_t)，全程日志 + 强制退出
import traceback
import os

SRC = r"D:\vscodeProject\crm\myring_shell.step"
DST = r"D:\vscodeProject\crm\fea_test\myring_shell.x_t"
LOG = r"D:\vscodeProject\crm\fea_test\scdm_step.log"


def w(msg):
    try:
        s = msg.encode("ascii", "replace")
    except Exception:
        s = repr(msg).encode("ascii", "replace")
    f = open(LOG, "ab")
    f.write(s + "\n")
    f.close()


try:
    import System

    from SpaceClaim.Api.V252 import *

    w("api ok")
    w("has ImportOptions: %s" % ("ImportOptions" in globals()))

    doc = None
    if "ImportOptions" in globals():
        o = ImportOptions.Create()
        w("ImportOptions 创建成功")
        doc = Document.Open(SRC, o)
    else:
        doc = Document.Open(SRC, None)
    w("opened: %s  parts=%s" % (doc, len(list(doc.Parts)) if doc else -1))

    doc.SaveAs(DST)
    w("save ok exist=%s size=%s" % (
        os.path.exists(DST), os.path.getsize(DST) if os.path.exists(DST) else -1))
    w("DONE")
except Exception:
    w(traceback.format_exc())
    w("FAIL")

try:
    System.Environment.Exit(0)
except Exception:
    w("exit 失败")
