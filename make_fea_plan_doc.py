# -*- coding: utf-8 -*-
"""生成《批量参数化静力学有限元仿真——技术方案与问题清单》docx"""
import os
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

OUT = r"D:\vscodeProject\crm\批量静力学有限元仿真-技术方案与问题清单.docx"
_num_counter = [0]

CN = "宋体"
CN_H = "黑体"
EN = "Times New Roman"
MONO = "Consolas"


def _rfonts(run, ascii_font, ea_font):
    run.font.name = ascii_font
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), ascii_font)
    rFonts.set(qn("w:hAnsi"), ascii_font)
    rFonts.set(qn("w:eastAsia"), ea_font)


def shade(par, fill="F2F2F2"):
    pPr = par._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    pPr.append(shd)


def setup(doc):
    for sec in doc.sections:
        sec.left_margin = Cm(2.0)
        sec.right_margin = Cm(2.0)
        sec.top_margin = Cm(2.2)
        sec.bottom_margin = Cm(2.2)
    st = doc.styles["Normal"]
    st.font.name = EN
    st.font.size = Pt(10.5)
    _rfonts_style(st, EN, CN)
    st.paragraph_format.space_after = Pt(4)
    st.paragraph_format.line_spacing = 1.25
    for name, size, before, after in (("Heading 1", 16, 14, 6),
                                      ("Heading 2", 13, 10, 4),
                                      ("Heading 3", 11.5, 8, 3)):
        s = doc.styles[name]
        s.font.name = EN
        s.font.size = Pt(size)
        s.font.bold = True
        s.font.color.rgb = RGBColor(0, 0, 0)
        _rfonts_style(s, EN, CN_H)
        s.paragraph_format.space_before = Pt(before)
        s.paragraph_format.space_after = Pt(after)


def _rfonts_style(style, ascii_font, ea_font):
    rPr = style.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), ascii_font)
    rFonts.set(qn("w:hAnsi"), ascii_font)
    rFonts.set(qn("w:eastAsia"), ea_font)


def h1(doc, text):
    _num_counter[0] = 0
    doc.add_heading(text, level=1)


def h2(doc, text):
    _num_counter[0] = 0
    doc.add_heading(text, level=2)


def h3(doc, text):
    _num_counter[0] = 0
    doc.add_heading(text, level=3)


def p(doc, text, bold=False, italic=False):
    par = doc.add_paragraph()
    run = par.add_run(text)
    run.bold = bold
    run.italic = italic
    _rfonts(run, EN, CN)
    return par


def rich(doc, segments, style=None):
    """segments: [(text, bold)]"""
    par = doc.add_paragraph(style=style) if style else doc.add_paragraph()
    for text, bold in segments:
        run = par.add_run(text)
        run.bold = bold
        _rfonts(run, EN, CN)
    return par


def bullet(doc, text, bold_prefix=None):
    if bold_prefix:
        par = doc.add_paragraph()
        par.paragraph_format.left_indent = Cm(0.9)
        par.paragraph_format.first_line_indent = Cm(-0.9)
        par.paragraph_format.space_after = Pt(2)
        r1 = par.add_run(bold_prefix)
        r1.bold = True
        _rfonts(r1, EN, CN)
    else:
        par = doc.add_paragraph(style="List Bullet")
        par.paragraph_format.space_after = Pt(2)
    run = par.add_run(text)
    _rfonts(run, EN, CN)
    return par


def num(doc, text):
    _num_counter[0] += 1
    par = doc.add_paragraph()
    par.paragraph_format.left_indent = Cm(0.9)
    par.paragraph_format.first_line_indent = Cm(-0.9)
    par.paragraph_format.space_after = Pt(2)
    r1 = par.add_run("%d. " % _num_counter[0])
    r1.bold = True
    _rfonts(r1, EN, CN)
    run = par.add_run(text)
    _rfonts(run, EN, CN)
    return par


def code(doc, text):
    par = doc.add_paragraph()
    par.paragraph_format.left_indent = Cm(0.5)
    par.paragraph_format.space_before = Pt(2)
    par.paragraph_format.space_after = Pt(6)
    par.paragraph_format.line_spacing = 1.0
    par.paragraph_format.keep_together = True
    shade(par)
    run = par.add_run(text)
    run.font.size = Pt(8.5)
    _rfonts(run, MONO, MONO)
    return par


def table(doc, header, rows, widths=None, font_size=9):
    avail = 16.6
    if widths:
        s = float(sum(widths))
        if s > avail:
            widths = [w * avail / s for w in widths]
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tblPr = t._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    if widths:
        for i, w in enumerate(widths):
            t.columns[i].width = Cm(w)
    hdr = t.rows[0].cells
    # 表头跨页重复
    trPr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    trPr.append(th)
    for i, h in enumerate(header):
        hdr[i].text = ""
        par = hdr[i].paragraphs[0]
        run = par.add_run(h)
        run.bold = True
        run.font.size = Pt(font_size)
        _rfonts(run, EN, CN)
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), "E7E6E6")
        hdr[i]._tc.get_or_add_tcPr().append(shd)
        par.paragraph_format.space_after = Pt(1)
        if widths:
            hdr[i].width = Cm(widths[i])
    for row in rows:
        tr = t.add_row()
        trPr = tr._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit")
        trPr.append(cs)
        cells = tr.cells
        for i, val in enumerate(row):
            cells[i].text = ""
            par = cells[i].paragraphs[0]
            run = par.add_run(str(val))
            run.font.size = Pt(font_size)
            _rfonts(run, EN, CN)
            par.paragraph_format.space_after = Pt(1)
            par.paragraph_format.line_spacing = 1.1
            if widths:
                cells[i].width = Cm(widths[i])
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def note(doc, text):
    par = doc.add_paragraph()
    run = par.add_run(text)
    run.font.size = Pt(9.5)
    run.italic = True
    _rfonts(run, EN, CN)
    return par


# =====================================================================
doc = Document()
setup(doc)

title = doc.add_heading("火箭穿越机批量参数化静力学有限元仿真", level=0)
_mk = doc.paragraphs[-1]
for r in _mk.runs:
    _rfonts(r, EN, CN_H)
sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = sub.add_run("——技术方案、编程实现与问题清单（论文素材稿）")
r.font.size = Pt(12)
_rfonts(r, EN, CN)
sub2 = doc.add_paragraph()
sub2.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = sub2.add_run("配合文档《火箭穿越机-有限元仿真》使用｜基于 ANSYS 2025 R2 + PyMAPDL 0.74.1 实测环境")
r.font.size = Pt(9)
r.italic = True
_rfonts(r, EN, CN)

p(doc, "说明：本文不是对原文的替代，而是对原文思路的补充、纠错和落地细化。前四节是“必须先想清楚、否则后面全白算”的部分；"
       "第五节起是编程实现和批量化工程细节；最后一节是风险清单与实施顺序。可以直接拆成论文的“有限元模型建立”与“仿真方案设计”两节。")

# ============================================================
h1(doc, "1  原文思路回顾")

p(doc, "先把原文的设定复述成可执行的形式，便于逐条对照：")

table(doc,
      ["项目", "原文设定"],
      [["工具", "ANSYS + PyMAPDL（Python 接口），批量参数化有限元分析"],
       ["工况", "悬停拉力平衡工况；四个电机安装面固定约束；桨拉力作用于电机座；校核机臂、机身与机架连接处的最大应力与变形"],
       ["拉力", "基准质量 0.8 kg → G = mg；悬停拉力储备系数 k = 1.5 → 四轴总拉力 = k·G；平均分配到四个电机，每个安装面沿 Z 轴正向施加"],
       ["重力", "PyMAPDL 用 acel 体积力（惯性载荷），按单元密度自动施加到所有单元"],
       ["一致性要求", "单位一致、材料一致、仿真类型与网格参数一致；全局统一单元尺寸、不自适应网格；不做完整网格无关性验证，只用于构型间相对比较"],
       ["坐标系", "X 轴沿机身轴线，悬停升力沿 +X 方向"],
       ["输出", "最大 von Mises 等效应力、最大总变形、整机质量（有限元模型提取）；内腔容积由 CadQuery 阶段给出"]],
      widths=[3.0, 12.5])

p(doc, "整体思路是对的：工况明确、载荷有自平衡逻辑、强调一致性以保证可比性、输出项与优化目标对应。"
       "但有三个地方会在实际计算中直接得到“看起来算完了、其实没有意义”的结果，必须先改。", bold=True)

# ============================================================
h1(doc, "2  三处必须先纠正的地方")

h2(doc, "2.1  约束与载荷作用在同一位置，机臂不会产生弯矩（致命）")

p(doc, "原文：“四个电机安装面固定约束”，同时“每个电机安装面沿轴向施加拉力”。")
p(doc, "在有限元里，施加在约束节点上的外力会直接进入支座反力，不产生任何变形和应力。也就是说，"
       "按原文设定，四个电机座被固定住以后再在电机座上加拉力的结果是：拉力全被约束吃掉，"
       "整机只承受 acel 自重，应力量级在 0.01 MPa 附近，而所谓“机架承受拉力带来的弯曲弯矩”根本没有发生。"
       "这不是参数取值问题，是物理模型不自洽。")

p(doc, "正确的载荷路径应该是：桨拉力 → 电机座 → 机臂（悬臂弯曲）→ 中心盘 → 机身筒壁。"
       "要让这条路径现形，必须让“加载端”和“约束端”分开。工程上有三种自洽写法，建议按 B 为主、A 为校核：")

table(doc,
      ["方案", "约束加在哪", "载荷加在哪", "物理含义", "评价"],
      [["A 悬停平衡（惯性释放）", "不加外部支座，或仅用弱约束消除刚体位移", "四电机座加向上拉力 + acel 自重", "自由飞行体的真实受力状态", "最接近真实，但需要 Inertia Relief（IRLF）配合，"
                                                                                                  "收敛与后处理都更麻烦；作为校核工况"],
       ["B 机架静力试验式", "机身（中心盘与筒壁搭接区，或机身中部截面）", "四电机座加向上拉力 + acel 自重", "把整机“固定住四臂加载”，等效力臂悬臂弯曲", "推荐作主工况：传力路径清晰、可重复、约束少、批量稳定"],
       ["C 过载机动", "同 B", "四电机座加 (g+a) 等效拉力", "机动过载下更严苛的受载", "作为第二工况，能让应力有区分度（见 2.2）"]],
      widths=[3.2, 3.6, 3.4, 3.6, 4.0], font_size=8.5)

note(doc, "注意：方案 A 我没有在你的机器上实测过 Inertia Relief 的收敛性，写进论文前应先跑通一例。"
          "方案 B 的约束位置会引入人为边界，但作为“构型之间相对比较”是可接受的，只要全文统一即可。")

h2(doc, "2.2  载荷量级太小，应力几乎不随几何变化（影响代理模型有效性）")

p(doc, "按原文载荷做一次量级估算（基准质量 0.8 kg、k = 1.5、四电机均分）：")
code(doc, "单机拉力       F_m = 0.8×9.81×1.5/4 ≈ 2.94 N\n"
          "机臂根部弯矩   M  ≈ F_m × 悬臂长度（轮距 230 时约 65 mm）≈ 191 N·mm\n"
          "机臂截面       21 mm(宽) × 25 mm(厚) → I = 21×25³/12 = 27 343 mm⁴，c = 12.5 mm\n"
          "根部弯曲应力   σ ≈ M·c/I ≈ 0.09 MPa")
p(doc, "PLA 的拉伸强度在 40~60 MPa 量级，安全系数有几百倍。也就是说：这个工况下应力水平极低，"
       "几何参数在合理区间内变化时，最大应力可能只在小数点后第二、三位上变化。后果是：")
bullet(doc, "代理模型面对的输出几乎是常数加噪声，学不出有效趋势；", bold_prefix="① ")
bullet(doc, "多目标优化里“最小应力”这个目标退化为随机项，优化器会去优化别的东西；", bold_prefix="② ")
bullet(doc, "如果最大应力恰好落在约束边界的应力奇异点上（见 2.3），输出还会被网格噪声主导。", bold_prefix="③ ")

p(doc, "建议的处理顺序：")
num(doc, "先做一次“输出灵敏度扫描”：固定其余参数，让 L、d、轴距、壁厚各取 3 档，共 9~12 例，"
         "看最大应力、最大变形的变化倍率。如果变化小于 20%，说明这个工况不适合作强度目标。")
num(doc, "若确实区分度不够，引入方案 C（如 3g 垂直机动，等效拉力系数提高到 4）或非对称载荷（滚转/偏航机动、单侧桨失效），"
         "把应力量级提到 5~20 MPa 这个“既不屈服、又有区分度”的区间。")
num(doc, "论文里把这一点写清楚，反而是加分项：说明你不是随手取工况，而是先验证了工况对设计变量的分辨能力。")

h2(doc, "2.3  坐标方向自相矛盾：Z 轴正向 vs +X")

p(doc, "同一份文档里，前文写“每个电机安装面沿 Z 轴正向施加拉力”，后文写“悬停升力方向沿 +X 方向”。"
       "这两句必须统一。以 CadQuery 端的定义为准（X 轴为机身轴线，升力 +X），全文（含图、公式、代码注释）统一用 +X。")
p(doc, "顺带把“方向一致性”做成可检查的约定，别靠记忆：")
table(doc,
      ["量", "方向", "单位（mm 制）", "备注"],
      [["升力（四电机）", "+X", "N", "每个电机座均分，合计 = k·G"],
       ["重力（acel）", "−X", "mm/s²，幅值 9810", "acel 是加速度，方向与重力加速度相反时才是“向下”的力"],
       ["机身轴线", "X", "—", "与 CadQuery 一致，导入后不需旋转"],
       ["对称面", "XY / XZ", "—", "机架 45° 对称，可用于检查网格与结果对称性"]],
      widths=[3.4, 2.2, 4.0, 6.4])

# ============================================================
h1(doc, "3  单位制、材料与质量口径（最容易出错的地方）")

h2(doc, "3.1  固定一套单位制，全文不许换")

p(doc, "CadQuery 输出 mm。推荐全程使用 mm-N-MPa-t-s 制（ANSYS 里最常用的一套），"
       "它的好处是应力直接以 MPa 读出、位移直接以 mm 读出，与论文表述一致。")
table(doc,
      ["物理量", "单位", "典型取值（PLA）", "易错点"],
      [["长度", "mm", "—", "CadQuery 默认即是 mm，导入后不要再乘 1000"],
       ["力", "N", "—", "—"],
       ["应力/模量", "MPa (N/mm²)", "E = 3500 MPa，ν = 0.35", "别写成 3.5e9（那是 Pa）"],
       ["密度", "t/mm³", "1.24×10⁻⁹", "1.24 g/cm³ = 1.24×10⁻³ g/mm³ = 1.24×10⁻⁹ t/mm³；写成 1.24e-3 会放大 1000 倍"],
       ["质量（输出）", "g", "—", "t → g 要 ×10⁶"],
       ["加速度（acel）", "mm/s²", "9810", "写成 9.81 会让重力小 1000 倍，结果看起来“应力很小”却查不出原因"]],
      widths=[2.6, 3.2, 4.4, 5.8])

h2(doc, "3.2  材料参数必须写清楚来源与简化")

p(doc, "论文里不能只写“材料取 PLA”。至少要交代：")
bullet(doc, "本构：线弹性各向同性（这是简化，FDM 打印件实际是层间各向异性、层间强度显著低于面内）；")
bullet(doc, "参数：E、ν、ρ 的具体数值及文献来源（不同文献 PLA 的 E 在 2.0~3.5 GPa 之间波动，取值要给出依据）；")
bullet(doc, "假设的适用范围：应力远低于屈服（你的工况确实如此），因此线弹性假设成立；"
            "但这也意味着结论只能用于“相对比较”，不能当作真实强度校核的绝对值。")

h2(doc, "3.3  三个“质量”不是一回事（原文 0.8 kg 的口径问题）")

p(doc, "原文用“预估整机基准质量 0.8 kg”算载荷，但现有模型（L=500、d=100、PLA 实体密度 1.24）的几何质量是 997.7 g，两者对不上。"
       "而且 FDM 打印件按 15~25% 填充率算，实际质量又只有实体质量的几分之一。所以要先把口径分开：")
table(doc,
      ["口径", "含义", "怎么得到", "用途"],
      [["几何质量", "实体体积 × 实体密度", "CadQuery/FEA 体积×密度", "建模自检（CAD 与 FEA 必须一致，误差 < 1%）"],
       ["打印质量", "考虑填充率、壁厚、支撑的实际质量", "切片软件估算，或用等效密度标定", "真实自重"],
       ["起飞质量", "打印质量 + 电机 + 电池 + 电子件 + 配重", "质量清单逐项相加", "算拉力载荷的输入"]],
      widths=[2.6, 5.4, 5.0, 4.0])

p(doc, "建议的做法：把“起飞质量 0.8 kg”拆成一张质量清单表（部件 / 质量 / 位置），"
       "其中结构件质量由打印口径给出，差额用你本来就设计的内部配重块补齐到 0.8 kg。"
       "这样载荷、FEA 模型质量、论文里的质量口径三者才自洽，也顺便把“配重块”这个设计参数变成可优化的变量。")

h2(doc, "3.4  acel 只管结构自重，管不了电池和电机的质量")

p(doc, "acel 是体积力，只作用于有材料密度定义的单元。电池（约 200~300 g）、电机（4×30 g）、飞控、相机、图传这些没有几何，"
       "acel 是算不到的。它们必须用点质量单元 MASS21 挂在对应位置（电机质量挂在电机座，电池挂在机身重心附近，可带转动惯量）。")
p(doc, "两点提醒：")
bullet(doc, "MASS21 本身也响应 acel（这是对的，配重也受重力），不会重复计算；但如果为了“凑到 0.8 kg”而去调 acel 幅值，"
            "就会与点质量重复。正确做法是：acel 永远用真实重力 9810 mm/s²，质量全部由密度和点质量如实给出。", bold_prefix="① ")
bullet(doc, "拉力 = k × 总重，而总重要先由质量清单算出，所以流程上是“先质量、后载荷”两阶段；"
            "在批量脚本里让每个样本独立计算自己的总重（或显式选择固定基准载荷，见 4.3）。", bold_prefix="② ")

# ============================================================
h1(doc, "4  工况定义与可比性控制")

h2(doc, "4.1  建议的工况定义（可直接写进论文）")

p(doc, "主工况（悬停静力，方案 B）：")
num(doc, "约束：机架中心盘与机身筒壁的搭接区（真实传力面）全约束；如应力奇异明显，改用远端位移约束或在该区外扩一圈。")
num(doc, "载荷 1：四个电机安装面各施加 F_m = k·m_total·g / 4，方向 +X，均布于安装面（或通过刚性区 RBE3 分布）。")
num(doc, "载荷 2：acel = (0, 0, 0) 的 −X 分量 9810 mm/s² 作为自重（配合材料密度与 MASS21）。")
num(doc, "求解：静力线性，ANTYPE,0；小变形（NLGEOM,OFF）；稀疏直接求解器（默认）。")
num(doc, "输出：最大 von Mises（排除约束奇异区，见 5.3）、最大总变形、四个电机座沿 X 的位移。")

p(doc, "校核工况（可选，用于验证与加分）：")
bullet(doc, "方案 A 惯性释放：验证“自由体”悬停的应力是否与方案 B 同量级、分布是否一致；")
bullet(doc, "方案 C 过载：拉力系数提到 4（约 3g 机动），检查是否进入非线性/屈服风险区。")

h2(doc, "4.2  网格与求解参数要写成“固定配置表”")

p(doc, "原文提出“统一全局单元尺寸、不自适应、不做完整网格无关性验证”，方向正确，但需要补两件事才在答辩时站得住：")
bullet(doc, "补一次网格收敛性抽查：挑 1 个代表性构型，用 3~4 档网格（如单元尺寸 8/5/3/2 mm）算最大变形与最大应力，"
            "给出两条曲线。只要变形变化 < 3%、应力变化 < 5%，就可以合理声称“已收敛”，之后固定该参数用于全部样本。"
            "这一步成本只有 3~4 个算例，却能挡掉答辩时最常被问的那一刀。", bold_prefix="① ")
bullet(doc, "明确说明输出只用于排序：所有样本用同一套网格参数与提取规则，因此构型之间的相对差异可信；"
            "绝对值不作强度判据。这句话本身就是一个合格的论证。", bold_prefix="② ")

h2(doc, "4.3  载荷是否随质量缩放？——这是可比性的核心决策")

p(doc, "每个构型的质量不同。如果每例都用自己的质量算拉力，那么“重”的构型载荷也大，几何效应被载荷效应掩盖，"
       "不同构型之间就不是“同条件比较”了。两种口径各有道理，建议双跑或明确二选一：")
table(doc,
      ["口径", "载荷", "优点", "缺点", "适用"],
      [["等载荷", "全部样本用同一个基准载荷（如 0.8 kg × 1.5）", "构型差异完全来自几何，可比性最好", "轻的构型偏保守，偏离真实使用状态", "代理模型训练（推荐主口径）"],
       ["等过载", "按各自质量算载荷（k 相同）", "更贴近真实悬停", "质量差异混入载荷，几何效应被削弱", "校核与讨论"],
       ["双口径", "两套结果都存", "既能比较几何，又能看真实工况", "算力翻倍", "样本量小时可行"]],
      widths=[2.2, 4.4, 3.6, 4.4, 4.0], font_size=8.5)

note(doc, "若选“等载荷”，论文里必须明确写：载荷为固定基准值，非各构型真实悬停载荷，目的是隔离几何影响。"
          "这句话能直接挡掉“为什么重的构型载荷也更大”的质疑。")

# ============================================================
h1(doc, "5  几何与网格：实体四面体这条路走不通（已实测）")

h2(doc, "5.1  实测结论")

p(doc, "我在你的机器上，用真实构型（L=500、d=100、轴距 230）跑过完整链路，结论是明确的："
       "整机薄壁实体装配体用四面体网格，不可行。")
table(doc,
      ["网格策略", "结果"],
      [["SMRTSIZE 6 / ESIZE 10 / SHPP,OFF / 关闭中节点", "全部报错：More than 2 surface elements share a common element edge（volume 1, line 117）"],
       ["SMRTSIZE 2（很细）", "能过，但 3 706 865 节点 / 2 655 385 单元，单例 98 s"],
       ["Parasolid 导入", "正常，1 个实体，1.2~1.6 s（SpaceClaim 转换 23.5 s/件，含启动）"],
       ["IGES 导入", "MAPDL 报 Error in surface tessellation 并导致进程崩溃，此路不通"]],
      widths=[6.0, 10.5], font_size=8.5)

p(doc, "原因有两条，缺一不可：壁厚 1.5~3 mm 而机身长 500 mm，长厚比达到 300:1，"
       "四面体要表达出壁厚，单元尺寸必须压到 0.75 mm 以下（壁厚方向至少 2 层），单元数直接上千万；"
       "再叠加“挖壁顶替”装配在机身与机架交界处留下的 0.15 mm 搭接台阶，网格器在那一圈拓扑上直接失败。")
p(doc, "按 80 个样本估算，即使能算，每例 265 万单元 × 80 例也远超你这台机器（i7-13700H、15.6 GB）的内存与磁盘承受能力。"
       "所以这不是“调调参数就能过”的问题，必须换模型形式。", bold=True)

h2(doc, "5.2  推荐路线：壳单元中面模型（SHELL181）")

p(doc, "薄壁飞行器结构用壳单元是行业标准做法，理由正好对上你的工况：壁厚远小于其它两个方向尺寸、以弯曲/膜应力为主。"
       "好处是单元数可以压到 2~5 万，单例秒级到十几秒，80 例批量完全可行。")
p(doc, "需要新增/改动的部分：")
table(doc,
      ["环节", "做法", "工作量"],
      [["机身壳", "Myring 母线向法向偏置 t/2 得到中面，回转成曲面（CadQuery 可直接构造）", "小，几何逻辑已有"],
       ["机架板", "板厚中间面（臂、中心盘、电机座、减重孔都在中面上开孔）", "小"],
       ["拼接", "机身中面与机架中面不相交，无法共用节点 → 用 bonded 接触（CONTA174/TARGE170, KEYOPT(12)=5）或约束方程 CEINTF 连接", "中，且必须实测验证"],
       ["厚度", "SHELL181 + SECDATA 分区赋厚（机身 t、机架臂厚）", "小"]],
      widths=[2.4, 10.6, 3.5], font_size=8.5)

p(doc, "拼接是整条路线唯一的技术风险点，必须先单例验证，验证方法是：拿同一个构型，"
       "用“能跑通的细网格实体模型（2.65 M 单元那版，只跑 1 例）”与“壳中面模型”比最大变形和变形分布，"
       "两者差在 10% 以内就可以继续；差得离谱说明连接方式错了。这个对比本身也是论文里很有说服力的一节（模型验证）。")

h2(doc, "5.3  约束处的应力奇异：最大应力会落在没有物理意义的地方")

p(doc, "只要用“面约束 + 尖角/搭接”，约束边缘的应力在数学上是奇异的：网格越细、值越大、不收敛。"
       "而你的输出项恰好是“最大 von Mises”，于是网格噪声会直接进数据集。对策（任选，建议组合）：")
bullet(doc, "提取时排除约束面附近 2 层单元的节点，或按“距约束面 > 3×壁厚”划定提取区；")
bullet(doc, "把输出改成对网格不敏感的量：机臂根部截面的最大弯曲应力（路径/截面平均）、或 99% 分位应力；")
bullet(doc, "搭接台阶处倒圆/加过渡，减少几何奇异源；")
bullet(doc, "约束改用远端位移（RBE3/远端点）把约束效应分散开。")
note(doc, "论文里必须有一句：“最大应力取自 XX 区域，已排除约束边界应力奇异区。” 没有这句话，审阅人一定会问。")

# ============================================================
h1(doc, "6  编程实现：如何把建模与有限元串成流水线")

h2(doc, "6.1  分层结构")

p(doc, "批量仿真最容易烂掉的地方不是算法，是“脚本越写越长、失败了不知道为什么、重跑一遍要一整天”。"
       "建议一开始就按五层拆开，每层只做一件事、每层都能单独跑：")
table(doc,
      ["层", "文件", "职责", "输入 → 输出"],
      [["配置层", "config.py", "单位制、材料、载荷口径、网格参数、路径、并发数，全部集中在这里", "常量"],
       ["几何层", "geo.py（复用 aircraft.py）", "参数 → STEP + params.json（含体积、质量、包围盒）", "params → step/json"],
       ["转换层", "convert.py", "STEP → Parasolid（SpaceClaim 无界面），或直接出中面曲面", "step → x_t/igs"],
       ["求解层", "model.py", "PyMAPDL：导入、材料、单元、网格、约束、载荷、求解、后处理", "x_t + cfg → rst + results.json"],
       ["编排层", "runner.py", "任务队列、并发、断点续跑、失败隔离、日志、写 dataset.csv", "cases → dataset.csv"]],
      widths=[2.0, 4.2, 6.6, 4.0], font_size=8.5)

h2(doc, "6.2  单例求解的最小代码骨架")

p(doc, "下面这段是可直接跑的骨架（我的实测环境：ANSYS 2025 R2 + PyMAPDL 0.74.1，"
       "解释器用 D:\\vscodeProject\\crm\\.venv_fea\\Scripts\\python.exe）。壳模型只需把实体导入换成面导入、"
       "并把 ET/SECDATA 换成 SHELL181 版本：")
code(doc, "from ansys.mapdl.core import launch_mapdl\n"
          "\n"
          "def build_model(case_dir, xt_file, cfg):\n"
          "    mapdl = launch_mapdl(run_location=case_dir, jobname=cfg.jobname,\n"
          "                         nproc=cfg.nproc, override=True,\n"
          "                         loglevel=\"ERROR\", cleanup_on_exit=True)\n"
          "    mapdl.clear(); mapdl.run(\"FINISH\")\n"
          "    # ---- 单位制：mm-N-MPa-t ----\n"
          "    mapdl.aux15()\n"
          "    mapdl.parain(xt_file, \"x_t\")          # 实体；壳模型改为面导入\n"
          "    mapdl.run(\"FINISH\"); mapdl.prep7()\n"
          "\n"
          "    mapdl.et(1, \"SOLID186\")               # 壳：SHELL181 + SECDATA\n"
          "    mapdl.mp(\"EX\",   1, 3500.0)           # MPa\n"
          "    mapdl.mp(\"PRXY\", 1, 0.35)\n"
          "    mapdl.mp(\"DENS\", 1, 1.24e-9)          # t/mm^3，务必是 t 制\n"
          "\n"
          "    mapdl.smrtsize(cfg.smrt)               # 固定值，全样本一致\n"
          "    mapdl.mshape(1, \"3D\")\n"
          "    mapdl.vmesh(\"ALL\")\n"
          "    return mapdl")

code(doc, "def solve_case(mapdl, cfg):\n"
          "    # ---- 约束：机架与机身搭接区 ----\n"
          "    mapdl.nsel(\"S\", \"LOC\", \"X\", cfg.x_fix_min, cfg.x_fix_max)\n"
          "    mapdl.d(\"ALL\", \"ALL\")\n"
          "    mapdl.nsel(\"ALL\")\n"
          "\n"
          "    # ---- 载荷：四电机座拉力（+X）+ 自重（acel 沿 -X）----\n"
          "    for xs in cfg.motor_x_faces:\n"
          "        mapdl.nsel(\"S\", \"LOC\", \"X\", xs - 0.5, xs + 0.5)\n"
          "        n = int(mapdl.get_value(entity=\"NODE\", item1=\"COUNT\"))\n"
          "        mapdl.f(\"ALL\", \"FX\", cfg.F_motor / max(n, 1))\n"
          "    mapdl.nsel(\"ALL\")\n"
          "    mapdl.run(\"ACEL,-9810,0,0\")           # 注意符号：力向 -X\n"
          "\n"
          "    mapdl.finish(); mapdl.slashsolu()\n"
          "    mapdl.antype(\"STATIC\")\n"
          "    mapdl.solve()\n"
          "    mapdl.finish()\n"
          "\n"
          "    # ---- 后处理 ----\n"
          "    mapdl.post1(); mapdl.set(\"LAST\")\n"
          "    disp = mapdl.post_processing.nodal_displacement(\"NORM\")\n"
          "    eqv  = mapdl.post_processing.nodal_eqv_stress()\n"
          "    return {\"max_disp\": float(disp.max()),\n"
          "            \"max_eqv\":  float(eqv.max())}")

note(doc, "LOC 选取法（按坐标挑面）在批量里很脆：构型一变坐标就变。更稳的做法是让 CadQuery 在导出时把“电机座面”、"
          "“搭接区面”写成命名选择（named selection），或在 MAPDL 里用面法向 + 包围盒筛选。这条要早点定，"
          "否则每个构型都要手调坐标，就不叫批量了。")

h2(doc, "6.3  载荷与约束的“可定位化”方案（批量的关键）")

p(doc, "这是我认为你原文里最容易被忽略、但在批量阶段最痛的一点：约束和载荷要能“按语义自动找到位置”，"
       "而不是靠人工坐标。推荐三选一：")
table(doc,
      ["方案", "做法", "优点", "缺点"],
      [["命名选择", "CadQuery 导出 STEP 时给电机座面/搭接面打上组名，SpaceClaim 转换后保留为 named selection，MAPDL 里 NSEL,S,NAME", "最稳，语义清晰", "STEP→Parasolid→MAPDL 链路上组名可能丢失，需验证"],
       ["集合筛选", "按几何特征筛：电机座 = 半径 φ28 圆柱面上、x 在给定区间的节点；搭接区 = 机身内壁与中心盘交界的环带", "不依赖 CAD 属性", "构型变化时需要稳健的筛选规则，容易误选"],
       ["参数化定位", "由参数直接算出面位置（如电机座 x = 0.5·(wheelbase/√2) 等），每例现算坐标", "最简单", "要求几何规则完全受控，容差要留够"]],
      widths=[2.4, 7.8, 3.2, 4.0], font_size=8.5)

p(doc, "建议先用“参数化定位 + 容差”快速跑通，同时验证命名选择能否在整条链上保留；能保留就升级到命名选择，稳定性差一个量级。")

# ============================================================
h1(doc, "7  批量化工程细节（原文未涉及，但决定能不能跑完）")

h2(doc, "7.1  进程隔离与失败处理")

bullet(doc, "每个算例在独立子进程里跑（subprocess 调用 model.py），而不是在一个 Python 进程里循环 launch_mapdl。"
            "gRPC 会话崩过一次，主进程会被污染，后面全部算例都不可信。", bold_prefix="① ")
bullet(doc, "子进程设超时（单例 5~10 min），超时即杀进程 + 清理残留 lock 文件和 ANSYS 进程，标记该例 failed 继续下一个。", bold_prefix="② ")
bullet(doc, "每例写 meta.json：状态、耗时、单元数、最大应力/位移、错误摘要。dataset.csv 只从成功的 meta 汇总。", bold_prefix="③ ")
bullet(doc, "断点续跑：启动时扫 dataset.csv 与 meta.json，已完成的跳过。80 例中断一次不至于重来。", bold_prefix="④ ")

h2(doc, "7.2  并发与资源预算")

table(doc,
      ["资源", "现状", "建议配置"],
      [["CPU", "i7-13700H，14 核 / 20 线程", "单例 nproc=2~4；并发 3~4 例（别把 20 线程喂满，MAPDL 并行效率不高且抢内存）"],
       ["内存", "15.6 GB", "壳模型每例约 1~1.5 GB，并发 4 例安全；实体百万单元模型单例就可能 8 GB+，这也是不能走实体的现实理由"],
       ["许可证", "500 并发席位（ansys/mech_solve_level3/HPC 都有）", "不是瓶颈，可放心并发"],
       ["磁盘", "—", "壳模型每例 rst 约 5~50 MB，80 例 < 5 GB；实体模型每例 10 GB+ 不可行"]],
      widths=[2.2, 6.4, 8.4], font_size=8.5)

h2(doc, "7.3  路径与命名")

bullet(doc, "工作目录、文件名、jobname 全部用 ASCII（中文路径在 MAPDL/ SpaceClaim 各环节都可能出问题，排错成本极高）；")
bullet(doc, "每例一个目录：out/fea/case_0001/{input.step, input.x_t, case_0001.rst, meta.json, log.txt}；")
bullet(doc, "jobname 与本例编号绑定（case_0001），不要用固定 file，避免并行时互相覆盖数据库（这条我们昨天刚踩过："
            "残留 file.lock 导致启动失败）。")

h2(doc, "7.4  版本与可复现性")

p(doc, "论文附录里能写、也真的有用的一张表：")
code(doc, "ANSYS 版本 2025 R2 (v252)        许可证 1055@localhost\n"
          "PyMAPDL 0.74.1                    Python 3.11.2\n"
          "几何参数表    samples.csv (OLHS, seed=1, N=80)\n"
          "材料参数      E=3500 MPa, nu=0.35, rho=1.24e-9 t/mm^3\n"
          "网格参数      SMRTSIZE=4（或壳：单元尺寸 x mm）, 全样本一致\n"
          "载荷口径      k=1.5, 等载荷基准 m0=0.8 kg\n"
          "提取规则      max von Mises（排除约束区 3t）, max |U|\n"
          "求解设置      ANTYPE=0, NLGEOM=OFF, 稀疏直接求解器")
p(doc, "这些信息写进去，别人（包括答辩后的你自己）才能复现出同一组数。")

# ============================================================
h1(doc, "8  数据集 Schema（代理模型的输入输出）")

p(doc, "原文的输出项（最大应力、最大变形、质量、容积）是对的，但作为训练数据还缺一些字段。建议直接定成一张表：")
table(doc,
      ["字段", "类型", "来源", "为什么要它"],
      [["case_id", "str", "编排层", "唯一键，断点续跑与重跑定位"],
       ["L, d, wheelbase", "float", "DOE", "三个主设计变量"],
       ["a_ratio, b, c, n, theta, t", "float", "派生", "几何细节，代理模型可能需要"],
       ["arm_w, arm_t, disc_d", "float", "派生", "机架尺寸变量"],
       ["mass_geo_g", "float", "CAD", "几何质量，与 FEA 质量互校"],
       ["mass_fea_g", "float", "FEA", "有限元质量，与 CAD 差 < 1% 视为建模正确"],
       ["max_eqv_mpa", "float", "FEA", "优化目标之一（强度）"],
       ["max_disp_mm", "float", "FEA", "优化目标之一（刚度）"],
       ["disp_motor_mm", "float", "FEA", "电机座位移，物理意义比整体最大值更清楚"],
       ["volume_mm3", "float", "CAD", "目标之一（体积/容积）"],
       ["n_elem, mesh_smrt", "int", "FEA", "网格一致性审计：同一样本族应相同"],
       ["solve_time_s", "float", "FEA", "性能与异常检测"],
       ["status, err_msg", "str", "编排层", "失败样本的归类（哪些构型算不动）"],
       ["cfg_hash", "str", "配置层", "参数集/网格/载荷口径的指纹，改配置后旧数据自动失配"]],
      widths=[3.8, 1.8, 3.2, 8.2], font_size=8.5)

p(doc, "两个容易被忽略但很有用的字段：n_elem 用来审计“网格确实一致”，cfg_hash 用来防止“改了网格参数却混用旧数据”——"
       "后者是批量里最隐蔽的数据污染源。")

# ============================================================
h1(doc, "9  输出的模型/结果要注意什么")

h2(doc, "9.1  每个算例的自检清单（建议做成自动断言）")

table(doc,
      ["检查项", "判据", "不通过说明什么"],
      [["实体/面数量", "等于预期（机身+机架=1 或按设计）", "导入时几何丢失或分裂"],
       ["FEA 质量 vs CAD 质量", "相对误差 < 1%", "密度单位错、几何缺失"],
       ["单元数", "在预算区间内（如 2~6 万）", "网格参数错、几何有细碎特征"],
       ["求解警告", "无刚体位移、无负体积、无长宽比超限", "约束不足或网格退化"],
       ["最大应力位置", "不在约束面上（可视化抽查）", "应力奇异污染输出"],
       ["变形量级", "与解析估算同量级（数量级一致）", "载荷方向或单位错"],
       ["求解耗时", "< 目标阈值", "模型退化，需排查"]],
      widths=[4.4, 6.0, 6.4], font_size=8.5)

p(doc, "把这 7 条写成脚本里的 assert，80 例跑完才敢直接拿去训练代理模型。")

h2(doc, "9.2  结果可视化要“可比”")

p(doc, "批量结果图最容易犯的错是每张图自动配色标，读者无法横向比较。规范：")
bullet(doc, "同一批样本用统一的应力图例范围（如 0~5 MPa）与统一的变形放大系数（如 20×，并在图注注明放大倍数）；")
bullet(doc, "统一视角与剖切位置，最好固定为同一相机参数；")
bullet(doc, "图注写清单位、工况、约束位置；")
bullet(doc, "论文里放 2~3 张典型构型云图（最好取最优、最差、中位三个样本）即可，不必全放。")

h2(doc, "9.3  质量口径要在论文里显式收口")

p(doc, "三个质量（几何/打印/起飞）在论文里必须各出现一次并说明用途，否则“质量 997.7 g”和“基准 0.8 kg”会互相打脸。"
       "建议在方法章节直接给一张三行小表，后面所有数字都注明用的是哪一个口径。")

# ============================================================
h1(doc, "10  论文里怎么把“不做网格无关性”写圆")

p(doc, "原文的辩护（统一网格、只做相对比较）方向是对的，但要补三个动作才算完整论证：")
num(doc, "给出网格收敛抽查（1 个构型、3~4 档网格、两条曲线），说明所选网格已进入“变化 < 5%”的平台区；")
num(doc, "说明“绝对应力值不作为强度判据，仅用于构型间排序”，并给出理由（薄壳、约束奇异、打印材料各向异性）；")
num(doc, "给出至少一次模型验证：壳中面模型 vs 细网格实体模型（或解析梁理论）的位移对比，误差应在 10% 量级。")
p(doc, "这三条加起来，比单纯说“算力有限所以不做”要有说服力得多，而且成本只有 4~5 个额外算例。")

# ============================================================
h1(doc, "11  我发现但你原文未提到的问题（按重要性排序）")

table(doc,
      ["#", "问题", "影响", "建议"],
      [["1", "约束与载荷同点（2.1）", "载荷被约束吃掉，机臂不受弯，结果整体无效", "按方案 B 改约束位置，这是第一优先"],
       ["2", "薄壁实体四面体网格不可行（5.1）", "80 例根本算不完，或直接报错", "改 SHELL181 中面模型"],
       ["3", "应力量级过低（2.2）", "代理模型学不到趋势，优化目标退化", "先做灵敏度扫描，必要时改工况/加大过载"],
       ["4", "约束处应力奇异（5.3）", "最大应力由网格噪声决定，不可比", "划定提取区/用截面平均应力"],
       ["5", "acel 只覆盖结构自重（3.4）", "电池电机质量漏算，总重与拉力不匹配", "MASS21 点质量挂在对应位置"],
       ["6", "三个质量口径混用（3.3）", "载荷与模型质量不自洽，论文数字打脸", "质量清单 + 三口径表"],
       ["7", "载荷是否随质量缩放未定义（4.3）", "可比性被破坏", "明确等载荷口径并写进论文"],
       ["8", "约束/载荷位置靠人工坐标（6.3）", "每例都要手调，无法真正批量", "命名选择或参数化定位"],
       ["9", "Z 轴与 +X 矛盾（2.3）", "载荷方向搞错，前后文不一致", "统一 +X"],
       ["10", "无失败案例处理机制（7.1）", "一个算例崩掉污染整批", "子进程隔离 + 超时 + meta 状态"],
       ["11", "结果图各自动配色标（9.2）", "图无法横向比较，答辩扣分", "统一图例与放大系数"],
       ["12", "打印填充率与实体密度不一致（3.3）", "质量高估 3~5 倍", "等效密度或按切片质量标定"]],
      widths=[1.0, 6.2, 5.4, 5.2], font_size=8.5)

# ============================================================
h1(doc, "12  实施顺序建议（每步都有可交付物）")

table(doc,
      ["阶段", "目标", "完成标志", "预计"]
      , [["M0 选型", "确定工况（B 为主）与模型形式（壳中面）", "本文第 2、5 节结论拍板", "0.5 天"],
         ["M1 单例打通", "真实构型跑通一次，含约束/载荷/后处理", "得到 max σ、max δ、mass，且通过 9.1 自检", "1~2 天"],
         ["M2 模型验证", "壳中面 vs 细网格实体（或梁理论）对比", "位移差 < 10%，写进论文", "1 天"],
         ["M3 网格收敛抽查", "1 个构型 3~4 档网格", "δ 变化 < 3%、σ 变化 < 5%", "0.5 天"],
         ["M4 流水线", "geo → convert → model → runner 全自动", "3 个构型端到端无人值守跑完", "2~3 天"],
         ["M5 灵敏度扫描", "9~12 例，看输出动态范围", "确认应力有区分度，或据此改工况", "1 天"],
         ["M6 批量 80 例", "全样本计算", "dataset.csv 完整，失败率 < 5%", "1~2 天（算力决定）"],
         ["M7 数据质检", "质量/网格/量级三项审计", "无异常样本，可交付代理模型", "0.5 天"]],
      widths=[2.4, 6.6, 6.0, 2.4], font_size=8.5)

# ============================================================
h1(doc, "13  附：平台可用性验证记录（可直接写进论文章节）")

p(doc, "为确认仿真平台本身可靠，正式批量计算前做了一次基线验证：")
table(doc,
      ["项目", "结果"],
      [["ANSYS 版本", "2025 R2（v252），MAPDL 25.2，许可证本地服务 1055@localhost"],
       ["PyMAPDL", "ansys-mapdl-core 0.74.1，launch_mapdl 连接耗时 2.4~2.7 s"],
       ["基准算例", "100×10×10 mm 钢悬臂梁，端部 1000 N 集中力"],
       ["最大位移", "解析 1.905 mm / 有限元 1.9094 mm（偏差 0.2%）"],
       ["最大等效应力", "解析 600 MPa / 有限元 604.06 MPa（偏差 0.7%）"],
       ["结论", "求解器与后处理链路正确，可进入批量计算"]],
      widths=[3.6, 12.9], font_size=8.5)

p(doc, "这一段在论文里对应“有限元模型验证”，是审阅人最想看的内容之一，成本几乎为零，建议保留。")

h1(doc, "14  一句话总结")

p(doc, "你的工况思路和输出项设计是对的，问题集中在三件事：约束位置要把“加载端”和“支撑端”分开（否则白算）；"
       "薄壁结构必须走壳单元（否则算不完）；输出要避开约束奇异并留出足够动态范围（否则代理模型学不到东西）。"
       "这三条解决后，剩下的都是工程细节，按第 12 节的顺序推即可。")

doc.save(OUT)

# 校验
d2 = Document(OUT)
print("生成:", OUT)
print("段落数:", len(d2.paragraphs), " 表格数:", len(d2.tables))
print("字数(近似):", sum(len(x.text) for x in d2.paragraphs))
