# Python Script, API Version = V252
# 用真实整机模型验证 STEP -> Parasolid
import traceback
import os

LOG = r"D:\vscodeProject\crm\fea_test\scdm_m1.log"
SRC = r"D:\vscodeProject\crm\fea_test\m1\aircraft.step"
DST = r"D:\vscodeProject\crm\fea_test\m1\aircraft.x_t"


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

    w("start")
    opts = ImportOptions.Create()
    doc = Document.Open(SRC, opts)
    part = doc.MainPart
    bodies = list(part.GetBodies())
    w("Open ok, bodies=%d" % len(bodies))
    eo = ExportOptions.Create()
    part.Export(PartExportFormat.ParasolidText, DST, False, eo)
    w("export ok size=%d" % (os.path.getsize(DST) if os.path.exists(DST) else -1))
    w("DONE")
except Exception:
    w("FAIL: " + str(traceback.format_exc()).replace("\n", " | ")[:600])

try:
    System.Environment.Exit(0)
except Exception:
    pass
