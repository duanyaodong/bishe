"""把 CadQuery STEP 导出成 IGES（直接用 OCP 写，cadquery 内置不支持 IGES）"""
import os
import cadquery as cq
from OCP.IGESControl import IGESControl_Writer
from OCP.Interface import Interface_Static

SRC = r"D:\vscodeProject\crm\myring_shell.step"
DST = r"D:\vscodeProject\crm\fea_test\myring_shell.igs"

w = cq.importers.importStep(SRC)
shapes = w.vals()
print("STEP 中实体数:", len(shapes))
sol = [s for s in shapes if s.ShapeType() == "Solid"][0]
print(f"  volume = {sol.Volume():.1f} mm^3")

Interface_Static.SetCVal_s("write.iges.unit", "MM")
Interface_Static.SetCVal_s("write.iges.header.author", "cadquery")
writer = IGESControl_Writer("MM", 1)   # 1 = BRep 模式
writer.AddShape(sol.wrapped)
writer.ComputeModel()
writer.Write(DST)
print("IGES 已导出:", DST, os.path.getsize(DST), "bytes")
