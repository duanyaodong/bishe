# Python Script, API Version = V252
# 诊断：分别试 box.step（简单）与 myring_shell.step（OCC 样条曲面）
import traceback
import os

LOG = r"D:\vscodeProject\crm\fea_test\scdm_diag.log"
TESTS = [
    (r"D:\vscodeProject\crm\box.step", r"D:\vscodeProject\crm\fea_test\box.x_t"),
    (r"D:\vscodeProject\crm\myring_shell.step", r"D:\vscodeProject\crm\fea_test\myring_shell.x_t"),
]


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

    for src, dst in TESTS:
        w("--- " + os.path.basename(src))
        if not os.path.exists(src):
            w("  文件不存在")
            continue
        try:
            opts = ImportOptions.Create()
            doc = Document.Open(src, opts)
            w("  Open ok, parts=%d" % len(list(doc.Parts)))
            part = doc.MainPart
            w("  mainpart bodies=%d" % len(list(part.GetBodies())))
            eo = ExportOptions.Create()
            part.Export(PartExportFormat.ParasolidText, dst, False, eo)
            w("  导出 ok, size=%d" % (os.path.getsize(dst) if os.path.exists(dst) else -1))
            doc.Close()
        except Exception:
            w("  失败: " + traceback.format_exc().replace("\n", " | ")[:400])
    w("DONE")
except Exception:
    w("FATAL: " + traceback.format_exc().replace("\n", " | ")[:400])

try:
    System.Environment.Exit(0)
except Exception:
    pass
