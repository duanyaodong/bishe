# -*- coding: utf-8 -*-
# SCDM 脚本（IronPython 2.7，API V252）：批量 STEP -> Parasolid(.x_t)
# 曲面体（sheet body）优先 part.Export，失败回退 Document.SaveAs。
import traceback
import os
import json

LIST = os.environ.get("SCDM_LIST", r"D:\vscodeProject\crm\out\shell\convert_list.json")
LOG = os.environ.get("SCDM_LOG", r"D:\vscodeProject\crm\out\shell\scdm_batch.log")


def w(msg):
    try:
        f = open(LOG, "ab")
        f.write(repr(msg).encode("ascii", "backslashreplace") + b"\n")
        f.close()
    except Exception:
        pass


try:
    import System
    from SpaceClaim.Api.V252 import *

    f = open(LIST)
    items = json.load(f)
    f.close()
    if isinstance(items, dict):
        items = [items]
    w("start, %d items" % len(items))

    for it in items:
        src, dst = it["src"], it["dst"]
        try:
            opts = ImportOptions.Create()
            doc = Document.Open(src, opts)
            part = doc.MainPart
            nb = len(list(part.GetBodies()))
            ok = False
            try:
                eo = ExportOptions.Create()
                part.Export(PartExportFormat.ParasolidText, dst, False, eo)
                ok = os.path.exists(dst) and os.path.getsize(dst) > 0
                w("export-part %s bodies=%d ok=%s" % (os.path.basename(src), nb, ok))
            except Exception:
                w("export-part FAILED %s : %s" % (os.path.basename(src),
                  str(traceback.format_exc()).replace("\n", " | ")[:300]))
            if not ok:
                try:
                    doc.SaveAs(dst)
                    ok = os.path.exists(dst) and os.path.getsize(dst) > 0
                    w("saveas %s ok=%s" % (os.path.basename(src), ok))
                except Exception:
                    w("saveas FAILED %s : %s" % (os.path.basename(src),
                      str(traceback.format_exc()).replace("\n", " | ")[:300]))
            w("RESULT %s -> %s size=%d" % (os.path.basename(src), os.path.basename(dst),
              os.path.getsize(dst) if os.path.exists(dst) else -1))
        except Exception:
            w("FAIL %s : %s" % (os.path.basename(src), str(traceback.format_exc()).replace("\n", " | ")[:400]))
    w("DONE")
except Exception:
    w("FATAL " + str(traceback.format_exc()).replace("\n", " | ")[:600])

try:
    System.Environment.Exit(0)
except Exception:
    pass
