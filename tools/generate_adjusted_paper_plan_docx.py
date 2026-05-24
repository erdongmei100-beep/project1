"""Generate adjusted academic-paper conversion plan as a DOCX."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = PROJECT_ROOT / "docs" / "项目学术论文转化研究方案_调整版_20260507.docx"
ABLATION_XLSX = PROJECT_ROOT / "docs" / "experiments" / "事件级消融实验结果_M1-M4.xlsx"


ACCENT = RGBColor(31, 78, 121)
LIGHT_BLUE = "D9EAF7"
LIGHT_GRAY = "F2F4F7"
LIGHT_GREEN = "E2F0D9"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_text(cell, text: object, bold: bool = False, color: RGBColor | None = None, size: int = 9) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(str(text))
    run.bold = bold
    run.font.size = Pt(size)
    if color is not None:
        run.font.color.rgb = color
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def set_table_borders(table) -> None:
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = f"w:{edge}"
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), "B7C9D6")


def style_table(table, header_fill: str = LIGHT_BLUE) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    set_table_borders(table)
    for row_idx, row in enumerate(table.rows):
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.paragraph_format.line_spacing = 1.08
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if row_idx == 0:
                set_cell_shading(cell, header_fill)
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        run.bold = True
                        run.font.color.rgb = RGBColor(0, 51, 91)


def add_kv_table(doc: Document, rows: list[tuple[str, str]]) -> None:
    table = doc.add_table(rows=1, cols=2)
    table.autofit = True
    hdr = table.rows[0].cells
    set_cell_text(hdr[0], "项目", bold=True)
    set_cell_text(hdr[1], "内容", bold=True)
    for key, value in rows:
        cells = table.add_row().cells
        set_cell_text(cells[0], key, bold=True, size=9)
        cells[0].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT
        cells[1].text = value
        for p in cells[1].paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            for run in p.runs:
                run.font.size = Pt(9)
    style_table(table)


def add_df_table(
    doc: Document,
    headers: list[str],
    rows: list[list[object]],
    *,
    header_fill: str = LIGHT_BLUE,
    font_size: int = 8,
) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.autofit = True
    for idx, header in enumerate(headers):
        set_cell_text(table.rows[0].cells[idx], header, bold=True, size=font_size)
    for row_data in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row_data):
            set_cell_text(cells[idx], value, size=font_size)
            if isinstance(value, str) and len(value) > 16:
                cells[idx].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT
    style_table(table, header_fill=header_fill)


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(item)


def add_numbered(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Number")
        p.add_run(item)


def add_note(doc: Document, text: str, fill: str = LIGHT_GREEN) -> None:
    table = doc.add_table(rows=1, cols=1)
    cell = table.rows[0].cells[0]
    cell.text = text
    set_cell_shading(cell, fill)
    for p in cell.paragraphs:
        p.paragraph_format.space_after = Pt(0)
        for run in p.runs:
            run.font.size = Pt(9)
            run.font.bold = True
            run.font.color.rgb = RGBColor(42, 80, 42)
    set_table_borders(table)


def format_doc(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Microsoft YaHei"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.18
    normal.paragraph_format.space_after = Pt(6)

    for name, size in [("Heading 1", 15), ("Heading 2", 12.5), ("Heading 3", 11)]:
        style = styles[name]
        style.font.name = "Microsoft YaHei"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = ACCENT
        style.paragraph_format.space_before = Pt(12)
        style.paragraph_format.space_after = Pt(6)


def add_cover(doc: Document) -> None:
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_before = Pt(70)
    run = title.add_run("项目学术论文转化研究方案（调整版）")
    run.font.name = "Microsoft YaHei"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    run.font.size = Pt(22)
    run.font.bold = True
    run.font.color.rgb = ACCENT

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("面向动态 ROI 稳定与事件重连的应急车道占用检测")
    run.font.size = Pt(13)
    run.font.color.rgb = RGBColor(89, 89, 89)

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta.paragraph_format.space_before = Pt(24)
    run = meta.add_run("依据当前黄金测试集、事件级标注、M1-M4 消融实验和文献调研整理")
    run.font.size = Pt(10.5)

    date_p = doc.add_paragraph()
    date_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    date_p.paragraph_format.space_before = Pt(10)
    date_p.add_run("生成日期：2026-05-07").font.size = Pt(10)

    doc.add_page_break()


def add_section_1(doc: Document) -> None:
    doc.add_heading("一、黄金数据集构建与人工标定规则", level=1)
    doc.add_paragraph(
        "本项目论文实验必须先建立稳定的黄金测试集和事件级人工标注表。黄金测试集不参与训练，"
        "不用于模型调参，只用于版本对比、论文实验和长期复核。训练集、演示集、测试集必须严格隔离。"
    )

    doc.add_heading("1.1 数据集角色划分", level=2)
    add_df_table(
        doc,
        ["数据集", "用途", "是否参与训练", "是否用于论文实验"],
        [
            ["训练集", "模型训练、增量加训、困难样本学习", "是", "否"],
            ["黄金测试集", "固定评估、消融实验、论文结果", "否", "是"],
            ["演示集", "领导汇报、产品演示、典型案例展示", "否", "否"],
        ],
    )

    doc.add_heading("1.2 视频命名与入库规则", level=2)
    add_bullets(
        doc,
        [
            "统一采用 7 位纯数字编码 AAABCCD.ext：AAA 为唯一编号，B 为样本级别，CC 为事件数量，D 为主困难类型。",
            "正常样本使用 B=0、D=0；困难样本使用 B=1，并在 D 中记录夜晚、遮挡、低画质、拥堵重叠等主困难类型。",
            "测试集以视频段为基本单位，不按单个事件拆分；原因是 ROI 稳定、跟踪重连、事件起止都依赖连续时序上下文。",
            "同一原始视频被裁剪为多个片段时，每个片段必须分配独立编号；编号一经纳入黄金测试集，不建议反复更改。",
        ],
    )

    doc.add_heading("1.3 黄金测试集入选标准", level=2)
    add_bullets(
        doc,
        [
            "真值清晰：人工可以稳定判断占用是否发生、起止时间和车辆主体。",
            "场景代表性强：能覆盖正常、夜晚、遮挡、低画质、拥堵/并行重叠、混合困难等关键工况。",
            "失败模式典型：可以稳定暴露 ROI 抖动、分割失败、跟踪断裂、重复事件、伪目标误检等问题。",
            "长期复用价值高：后续模型训练、规则修改、论文实验均使用同一批视频复测。",
            "不与训练集交叉：一旦进入黄金测试集，不再作为训练样本或调参样本。",
        ],
    )

    doc.add_heading("1.4 人工事件级标注规则", level=2)
    add_bullets(
        doc,
        [
            "标注对象为“车辆占用应急车道事件”，不是单帧车辆框。",
            "每个事件至少记录视频名、事件编号、开始时间、结束时间、样本级别、困难类型、车辆描述和备注。",
            "人工标注允许精确到秒；脚本可根据视频 FPS 自动换算为帧号。",
            "密集车流中，如果前一事件尚未完全结束、后一事件已开始，应按车辆主体分别标注，不强行合并。",
            "同一车辆原则上只标一个真实事件；程序重复输出时应归为重复事件或事件边界问题，而不是新增真实事件。",
            "存在争议的事件应在备注中记录原因，优先进入复核列表，不作为训练调参依据。",
        ],
    )

    doc.add_heading("1.5 当前黄金测试集概况", level=2)
    add_df_table(
        doc,
        ["项目", "数量/说明"],
        [
            ["视频段数", "20 段"],
            ["人工标注事件数", "75 个"],
            ["正常样本", "9 段，37 个事件"],
            ["困难样本", "11 段，38 个事件"],
            ["已覆盖困难类型", "夜晚、遮挡、低画质/压缩失真、拥堵/并行重叠、混合困难"],
            ["仍建议补充", "雨天、强反光、明显模糊等样本"],
        ],
        header_fill=LIGHT_GRAY,
    )


def add_section_2(doc: Document) -> None:
    doc.add_heading("二、调研现状、现有问题与研究意义", level=1)
    doc.add_paragraph(
        "根据《面向动态 ROI 稳定与事件重连的应急车道占用检测文献调研报告》，现有研究可以概括为四条技术脉络："
        "直接应急车道或车道违法检测、一般交通事件检测、道路区域/车道区域分割、多目标跟踪与轨迹关联。"
    )

    doc.add_heading("2.1 研究现状", level=2)
    add_df_table(
        doc,
        ["方向", "现状", "与本项目关系"],
        [
            ["应急车道/车道违法检测", "多采用车辆检测、车道归属判断和规则判定。", "证明任务存在，但多数停留在违法识别层面。"],
            ["交通事件检测", "从帧级分类逐步走向视频级和时空事件检测。", "提供事件级建模范式，但较少关注规则型持续占道事件。"],
            ["道路区域与车道分割", "多任务驾驶感知、车道线和可行驶区域分割已较成熟。", "为动态应急车道 ROI 提供技术基础。"],
            ["多目标跟踪与轨迹重连", "ByteTrack、DeepSORT、tracklet association 等关注 ID 连续性。", "可作为基础，但 MOT 指标不能直接替代事件质量。"],
        ],
    )

    doc.add_heading("2.2 现有研究问题", level=2)
    add_numbered(
        doc,
        [
            "多数研究输出的是检测结果或报警结果，而不是带起止时间、事件归属和证据材料的交通事件对象。",
            "动态 ROI 分割研究多关注单帧精度，缺少面向连续视频的 ROI 抖动、短时失效和回退机制建模。",
            "MOT 研究主要用 MOTA、IDF1、HOTA 等轨迹指标评价，不能直接回答同一车辆是否被重复统计为多个占道事件。",
            "夜晚、遮挡、压缩失真、低画质和密集车流等复杂工况下的事件级评测仍不充分。",
            "事件级标注和匹配协议不统一，很多工程测试仍停留在事件数量差值层面。",
        ],
    )

    doc.add_heading("2.3 本研究意义", level=2)
    add_note(
        doc,
        "本项目的论文价值不在于提出新的 YOLO 检测器，而在于将车辆检测、动态 ROI 分割、多目标跟踪和事件规则组织成稳定、可复核、可统计的应急车道占用事件检测框架。"
    )
    add_bullets(
        doc,
        [
            "方法意义：把不稳定的帧级视觉感知结果转化为稳定的事件级交通记录。",
            "工程意义：输出事件 CSV、证据截图、事件视频和人工复核材料，贴近交通管理使用场景。",
            "实验意义：建立黄金测试集、事件级人工标注表和 M1-M4 消融实验矩阵，使系统改进可量化、可复现。",
        ],
    )

    doc.add_heading("2.4 推荐投稿期刊", level=2)
    add_df_table(
        doc,
        ["期刊", "国际分区", "中科院分区", "推荐定位"],
        [
            ["Transportation Research Part C: Emerging Technologies", "Q1", "1区（公开查询，需最终核验）", "高难度冲刺；需要更强交通系统贡献和更大数据规模。"],
            ["IEEE Transactions on Intelligent Transportation Systems", "Q1", "1-2区口径不一，需以单位分区库核验", "高难度冲刺；适合方法和实验充分后投稿。"],
            ["IEEE Transactions on Intelligent Vehicles", "Q1", "1-2区口径不一，需核验", "偏智能车辆/路侧感知；要求算法表达更强。"],
            ["IET Intelligent Transport Systems", "Q2/Q3公开口径不一", "3-4区公开口径不一，需核验", "相对现实；适合工程应用型+方法改进型论文。"],
            ["Journal of Intelligent Transportation Systems", "Q2/Q3公开口径不一", "3区左右，需核验", "现实备选；适合智能交通系统和应用评估。"],
        ],
        font_size=7,
    )
    doc.add_paragraph(
        "投稿建议：当前 20 段、75 个事件的数据规模可支撑组会汇报和小闭环验证，但若冲击 Q1/TOP 期刊，建议继续扩充数据、补充雨天/反光/模糊样本，并完善 ROI 诊断指标。"
    )


def add_section_3(doc: Document) -> None:
    doc.add_heading("三、论文主线", level=1)
    doc.add_paragraph("建议论文主线定位为：")
    add_note(doc, "复杂道路视频中基于动态 ROI 时序稳定与事件级轨迹重连的应急车道占用检测方法")
    doc.add_paragraph(
        "该主线避开“重新设计检测模型”的弱创新风险，将研究重点放在真实道路视频中更难、更贴近落地的问题："
        "如何将车辆检测、应急车道分割和目标跟踪等上游结果，转化为稳定的应急车道占用事件。"
    )

    doc.add_heading("3.1 核心科学与工程问题", level=2)
    add_bullets(
        doc,
        [
            "动态应急车道 ROI 在遮挡、低画质、夜晚和密集车流下会短时失败或抖动，如何避免事件被误切断。",
            "同一车辆可能因为跟踪断裂或 ID 切换被重复统计，如何形成事件级一致性记录。",
            "系统输出不能只给出车辆框，而要形成可复核的事件、证据帧和统计结果。",
        ],
    )


def add_section_4(doc: Document) -> None:
    doc.add_heading("四、凝练的主要创新点", level=1)
    add_df_table(
        doc,
        ["创新点", "核心内容", "实验支撑"],
        [
            ["动态 ROI 时序稳定机制", "对动态分割得到的应急车道 ROI 进行有效性校验、短时失效保持和时序回退。", "M1 -> M2 消融提升最大，证明 ROI 稳定和事件起止约束是主要贡献。"],
            ["事件级轨迹重连与去重", "将跟踪结果进一步转化为事件对象，减少同一车辆因短时丢失或 ID 断裂导致的事件拆分。", "M2 -> M3 FP/FN 各减少 2，F1 提升 0.0282。"],
            ["复杂工况事件级评价协议", "建立黄金测试集、事件级人工标注表、自适应事件匹配和分困难类型评测。", "M1-M4 全流程评估，困难样本 F1 提升至 0.6269。"],
            ["标注质量与 ROI 鲁棒性补充观察", "更高锚点密度的 ROI 标注可能降低边界噪声，提高遮挡场景 ROI 边缘贴合度。", "建议后续作为补充实验验证，不作为当前主结论。"],
        ],
        font_size=8,
    )


def add_section_5(doc: Document) -> None:
    doc.add_heading("五、辅助内容的论文定位", level=1)
    add_df_table(
        doc,
        ["模块", "论文定位", "写作注意"],
        [
            ["车辆检测与多目标跟踪", "作为基础感知模块。", "不把 YOLO 或 ByteTrack 写成主要创新。"],
            ["车辆类别白名单与伪目标过滤", "作为误报抑制策略。", "放在完整系统或补充消融 M4 中说明。"],
            ["证据截图、事件短片、车牌识别", "体现工程落地和复核闭环。", "用于系统展示，不宜占据核心方法篇幅。"],
            ["演示材料与汇报结果", "服务产品展示和部门介绍。", "与论文测试集分离，避免污染实验结论。"],
        ],
    )


def add_section_6(doc: Document) -> None:
    doc.add_heading("六、设计的核心实验与当前结果", level=1)
    doc.add_paragraph(
        "当前已经完成 M1-M4 消融实验。所有实验使用同一黄金测试集、同一事件级人工标注表和同一评估脚本。"
        "主指标采用事件级 Precision、Recall、F1，并保留严格 IoU F1 作为对照。"
    )

    summary_df = pd.read_excel(ABLATION_XLSX, sheet_name="overall_ablation")
    rows = []
    for _, row in summary_df.iterrows():
        rows.append(
            [
                row["experiment_id"],
                row["description"],
                int(row["tp"]),
                int(row["fp"]),
                int(row["fn"]),
                f"{row['precision']:.4f}",
                f"{row['recall']:.4f}",
                f"{row['f1']:.4f}",
                f"{row['strict_f1']:.4f}",
            ]
        )
    add_df_table(
        doc,
        ["实验", "方法", "TP", "FP", "FN", "Precision", "Recall", "F1", "严格F1"],
        rows,
        header_fill=LIGHT_BLUE,
        font_size=7,
    )

    doc.add_heading("6.1 实验结论", level=2)
    add_numbered(
        doc,
        [
            "M1 到 M2 提升最大，F1 从 0.1457 提升至 0.7183，说明 ROI 稳定和事件起止约束是当前系统的核心贡献。",
            "M2 到 M3 的 F1 提升为 0.0282，FP/FN 各减少 2，说明事件重连有效，但贡献幅度小于 ROI 稳定。",
            "M3 到 M4 的 F1 提升为 0.0106，主要表现为 FP 从 14 降到 12，说明白名单、边缘框过滤和静态伪目标过滤主要用于抑制误报。",
            "困难样本 F1 从 M2 的 0.5672、M3 的 0.5970 提升到 M4 的 0.6269，可以支撑“复杂工况鲁棒性增强”的论述。",
            "遮挡、低画质和拥堵重叠场景仍是短板，后续应继续作为模型加训、标注策略优化和 ROI 稳定增强的重点。",
        ],
    )

    doc.add_heading("6.2 后续补充实验建议", level=2)
    add_bullets(
        doc,
        [
            "补充 ROI 诊断指标：ROI 失效帧率、短时保持次数、异常跳变次数、因 ROI 失败导致的 FN。",
            "补充标注锚点密度实验：同一批训练图分别采用低锚点和高锚点 ROI 标注，比较复杂遮挡场景下 ROI 边界贴合度与事件级指标。",
            "补充更多雨天、强反光、模糊样本，避免困难工况分组结论受样本规模限制。",
        ],
    )


def add_sources(doc: Document) -> None:
    doc.add_heading("资料来源与备注", level=1)
    add_df_table(
        doc,
        ["类别", "来源"],
        [
            ["项目本地资料", "docs/测试集构建规则.md；docs/事件级人工标注表.xlsx；docs/experiments/事件级消融实验结果_M1-M4.xlsx"],
            ["文献调研", "docs/面向动态 ROI 稳定与事件重连的应急车道占用检测文献调研报告.docx"],
            ["期刊分区公开查询", "SCImago Journal Rank；LetPub/维普等公开期刊信息页面。中科院分区需以学校或单位可访问的正式分区库最终核验。"],
        ],
        font_size=8,
    )


def main() -> int:
    doc = Document()
    format_doc(doc)
    add_cover(doc)
    add_section_1(doc)
    add_section_2(doc)
    add_section_3(doc)
    add_section_4(doc)
    add_section_5(doc)
    add_section_6(doc)
    add_sources(doc)

    for section in doc.sections:
        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        footer.text = "项目学术论文转化研究方案（调整版）"
        for run in footer.runs:
            run.font.size = Pt(8)
            run.font.color.rgb = RGBColor(120, 120, 120)

    doc.save(OUT_PATH)
    print(OUT_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
