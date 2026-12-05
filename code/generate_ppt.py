"""
Generates a formal, white-background, black-text PowerPoint presentation (.pptx)
for the Multimodal Hybrid Document Retrieval System.

Output:
  - report/Multimodal_Hybrid_Document_Retrieval_Presentation.pptx
"""

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt
from pptx.oxml.xmlchemy import OxmlElement

BLACK = RGBColor(0x00, 0x00, 0x00)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT_NAME = "Times New Roman"


def set_slide_white_bg(slide) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = WHITE


def add_header(slide, title_text: str, slide_num: int) -> None:
    # Title box
    tb = slide.shapes.add_textbox(Inches(0.65), Inches(0.35), Inches(11.4), Inches(0.65))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = title_text
    run.font.name = FONT_NAME
    run.font.size = Pt(26)
    run.font.bold = True
    run.font.color.rgb = BLACK

    # Thin black horizontal rule under title
    line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.02), Inches(12.03), Inches(0.025)
    )
    line.fill.solid()
    line.fill.fore_color.rgb = BLACK
    line.line.fill.background()

    # Slide number in bottom-right
    nb = slide.shapes.add_textbox(Inches(11.8), Inches(7.05), Inches(0.9), Inches(0.3))
    np_ = nb.text_frame.paragraphs[0]
    np_.alignment = PP_ALIGN.RIGHT
    nr = np_.add_run()
    nr.text = str(slide_num)
    nr.font.name = FONT_NAME
    nr.font.size = Pt(11)
    nr.font.color.rgb = BLACK


def add_bullets(slide, left: float, top: float, width: float, height: float, items: list, font_size: int = 16, space_after: int = 10) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.2
        if isinstance(item, tuple):
            lead, rest = item
            r1 = p.add_run()
            r1.text = f"• {lead}: "
            r1.font.name = FONT_NAME
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = BLACK

            r2 = p.add_run()
            r2.text = rest
            r2.font.name = FONT_NAME
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = BLACK
        else:
            r = p.add_run()
            r.text = f"• {item}"
            r.font.name = FONT_NAME
            r.font.size = Pt(font_size)
            r.font.color.rgb = BLACK


def set_cell_border(cell, border_color="000000", border_width="12700") -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        ln = OxmlElement(f"a:{edge}")
        ln.set("w", border_width)
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        solidFill = OxmlElement("a:solidFill")
        srgbClr = OxmlElement("a:srgbClr")
        srgbClr.set("val", border_color)
        solidFill.append(srgbClr)
        ln.append(solidFill)
        tcPr.append(ln)


def style_table(table, col_widths: list, headers: list, rows: list, font_size: int = 12) -> None:
    for i, w in enumerate(col_widths):
        table.columns[i].width = Inches(w)

    # Header row
    for c_idx, h in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = WHITE
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        set_cell_border(cell, "000000", "19050")
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT if c_idx >= 1 and len(headers) > 4 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        r.font.name = FONT_NAME
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = BLACK

    # Body rows
    for r_idx, row in enumerate(rows, start=1):
        is_bold_row = r_idx == len(rows) and "Hybrid" in str(row[0])
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            set_cell_border(cell, "000000", "9525")
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if c_idx >= 1 and len(headers) > 4 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_NAME
            r.font.size = Pt(font_size)
            r.font.bold = is_bold_row
            r.font.color.rgb = BLACK


def build_presentation(report_dir: Path) -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # SLIDE 1: Title Slide
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    set_slide_white_bg(s1)

    top_rule = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1.0), Inches(1.9), Inches(11.333), Inches(0.04))
    top_rule.fill.solid()
    top_rule.fill.fore_color.rgb = BLACK
    top_rule.line.fill.background()

    tb1 = s1.shapes.add_textbox(Inches(1.0), Inches(2.2), Inches(11.333), Inches(1.8))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p1 = tf1.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    r1 = p1.add_run()
    r1.text = "Multimodal Hybrid Document Retrieval System"
    r1.font.name = FONT_NAME
    r1.font.size = Pt(38)
    r1.font.bold = True
    r1.font.color.rgb = BLACK

    tb_sub = s1.shapes.add_textbox(Inches(1.2), Inches(3.8), Inches(10.933), Inches(1.2))
    tf_sub = tb_sub.text_frame
    tf_sub.word_wrap = True
    psub = tf_sub.paragraphs[0]
    psub.alignment = PP_ALIGN.CENTER
    rsub = psub.add_run()
    rsub.text = (
        "Pure-Image Multi-Crop Late Interaction, Lexical Indexing, Reciprocal Rank Fusion,\n"
        "and Spatial Patch Relevance Grounding"
    )
    rsub.font.name = FONT_NAME
    rsub.font.size = Pt(18)
    rsub.font.italic = True
    rsub.font.color.rgb = BLACK

    bot_rule = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1.0), Inches(5.3), Inches(11.333), Inches(0.04))
    bot_rule.fill.solid()
    bot_rule.fill.fore_color.rgb = BLACK
    bot_rule.line.fill.background()

    # ------------------------------------------------------------------
    # SLIDE 2: Table of Contents
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    set_slide_white_bg(s2)
    add_header(s2, "Table of Contents", 2)

    toc_tb = s2.shapes.add_textbox(Inches(1.2), Inches(1.45), Inches(10.8), Inches(5.3))
    toc_tf = toc_tb.text_frame
    toc_tf.word_wrap = True
    toc_items = [
        "1.  Introduction",
        "2.  Problem Statement",
        "3.  System Architecture and Data Flow",
        "4.  Dataset and Experimental Setup",
        "5.  Experimental Results — Quantitative Benchmarks",
        "6.  Experimental Results — Visual Comparison and Patch Grounding",
        "7.  Conclusion",
        "8.  References",
    ]
    for idx, line in enumerate(toc_items):
        p = toc_tf.paragraphs[0] if idx == 0 else toc_tf.add_paragraph()
        p.space_after = Pt(16)
        r = p.add_run()
        r.text = line
        r.font.name = FONT_NAME
        r.font.size = Pt(20)
        r.font.color.rgb = BLACK

    # ------------------------------------------------------------------
    # SLIDE 3: Introduction
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    set_slide_white_bg(s3)
    add_header(s3, "1. Introduction", 3)

    add_bullets(
        s3,
        left=0.8, top=1.4, width=11.7, height=5.4,
        font_size=18, space_after=14,
        items=[
            ("Motivation", "Modern PDFs combine prose, financial tables, scientific plots, flowcharts, and scanned slides that text-only retrieval pipelines fail to preserve."),
            ("Dual-Branch Retrieval", "Integrates pure-image Multi-Crop Vision Late Interaction (CLIP-ViT-B/32 and ColPali-v1.2 support) with boilerplate-filtered BM25Okapi lexical search."),
            ("Vector Storage & MaxSim", "Stores multi-vector page representations in Qdrant using Cosine distance and the MAX_SIM late-interaction comparator."),
            ("Hybrid Fusion", "Combines visual and lexical rank lists via weighted Reciprocal Rank Fusion (RRF, k = 20) to maximize recall and ranking precision."),
            ("Explainability", "Generates 3x3 spatial patch relevance heatmaps highlighting page regions that contributed to the retrieval score."),
        ],
    )

    # ------------------------------------------------------------------
    # SLIDE 4: Problem Statement
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    set_slide_white_bg(s4)
    add_header(s4, "2. Problem Statement", 4)

    add_bullets(
        s4,
        left=0.8, top=1.4, width=11.7, height=5.4,
        font_size=18, space_after=16,
        items=[
            ("OCR and Text-Only Blind Spots", "Lexical retrievers such as BM25 cannot index scanned or image-only pages (yielding zero recall) and discard spatial layout in charts, tables, and system diagrams."),
            ("Single-Vector Visual Information Loss", "Compressing an entire high-resolution document page into one global embedding blurs fine-grained text and figures, achieving only 35.4% Recall@5."),
            ("Unaligned ViT Patch Tokens", "Standard CLIP models optimize their projection head on the global [CLS] token rather than raw 7x7 spatial tokens (0.086 NDCG@5), requiring either VLM patch pretraining (ColPali) or multi-scale high-resolution cropping."),
            ("Running Header/Footer Noise", "Repetitive headers and author footers across multi-page documents distort lexical term-frequency scores unless filtered prior to indexing."),
        ],
    )

    # ------------------------------------------------------------------
    # SLIDE 5: System Architecture
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    set_slide_white_bg(s5)
    add_header(s5, "3. System Architecture and Data Flow", 5)

    arch_img = report_dir / "architecture_flow.png"
    if arch_img.exists():
        s5.shapes.add_picture(str(arch_img), Inches(0.85), Inches(1.25), width=Inches(11.6))

    cap5 = s5.shapes.add_textbox(Inches(0.85), Inches(6.55), Inches(11.6), Inches(0.45))
    pc5 = cap5.text_frame.paragraphs[0]
    pc5.alignment = PP_ALIGN.CENTER
    rc5 = pc5.add_run()
    rc5.text = "Figure 1: Dual-branch pure-image visual MaxSim and lexical BM25 retrieval fused via Reciprocal Rank Fusion (RRF)."
    rc5.font.name = FONT_NAME
    rc5.font.size = Pt(13)
    rc5.font.italic = True
    rc5.font.color.rgb = BLACK

    # ------------------------------------------------------------------
    # SLIDE 6: Dataset and Experimental Setup
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    set_slide_white_bg(s6)
    add_header(s6, "4. Dataset and Experimental Setup", 6)

    add_bullets(
        s6,
        left=0.8, top=1.25, width=11.7, height=1.8,
        font_size=15, space_after=6,
        items=[
            ("Corpus", "11 unique PDFs rendered at 150 DPI -> 71 total pages (24 pages with figures/charts, 9 scanned image-only pages)."),
            ("Two-Tier Benchmark (96 Queries)", "Split A: 62 lexical keyword queries | Split B: 34 semantic and visual-document queries."),
        ],
    )

    tbl6 = s6.shapes.add_table(12, 4, Inches(0.8), Inches(2.65), Inches(11.7), Inches(4.25)).table
    style_table(
        tbl6,
        col_widths=[3.8, 3.0, 1.5, 3.4],
        headers=["Document Filename", "Domain / Content Type", "Pages (Total)", "Characteristics"],
        rows=[
            ["Apple_10K_2023.pdf", "SEC Form 10-K Filing", "7 (80)", "Corporate filings, risk tables"],
            ["Federal_Reserve_Annual_Report_2023.pdf", "Central Bank Annual Report", "7 (222)", "Monetary overview, budgets"],
            ["ColPali_2024_Paper.pdf", "Vision-Language Retrieval", "7 (26)", "Latency vs. NDCG charts"],
            ["ColBERT_2020_Paper.pdf", "Late Interaction IR", "7 (10)", "Architecture diagrams, MaxSim"],
            ["LLaVA_2023_Paper.pdf", "Multimodal Instruction Tuning", "7 (25)", "Visual QA examples, tables"],
            ["RAG_Lewis_2020_Paper.pdf", "Retrieval-Augmented Gen.", "7 (19)", "System flow diagram, QA tables"],
            ["fuchs2016.pdf", "District Energy Simulation", "7 (7)", "Modelica network diagrams"],
            ["GeoAI_minor.pdf", "Urban Building Energy ML", "7 (8)", "Spatial energy heatmaps"],
            ["BrainPassword_202511048.pdf", "EEG Biometric Learning", "7 (26)", "Spectrogram pipeline"],
            ["SanskritNet33.pdf", "Cross-Lingual Style Transfer", "1 (1)", "System overview"],
            ["The_Calibration_Imperative.pdf", "Calibration Slide Deck", "7 (10)", "Pure scanned slides (0% text)"],
        ],
        font_size=10,
    )

    # ------------------------------------------------------------------
    # SLIDE 7: Experimental Results (Tables)
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    set_slide_white_bg(s7)
    add_header(s7, "5. Experimental Results — Quantitative Benchmarks", 7)

    sub7a = s7.shapes.add_textbox(Inches(0.8), Inches(1.2), Inches(11.7), Inches(0.4))
    p7a = sub7a.text_frame.paragraphs[0]
    r7a = p7a.add_run()
    r7a.text = "Combined Overall Benchmark (96 Queries: 62 Lexical + 34 Semantic/Visual)"
    r7a.font.name = FONT_NAME
    r7a.font.size = Pt(15)
    r7a.font.bold = True
    r7a.font.color.rgb = BLACK

    tbl7 = s7.shapes.add_table(6, 9, Inches(0.8), Inches(1.65), Inches(11.7), Inches(2.55)).table
    style_table(
        tbl7,
        col_widths=[3.7, 0.9, 0.9, 0.9, 0.9, 1.0, 1.15, 1.15, 1.1],
        headers=["Pipeline", "R@1", "R@3", "R@5", "MRR", "NDCG@5", "Mean(ms)", "P50(ms)", "P95(ms)"],
        rows=[
            ["BM25 Lexical Only (Robertson 2009)", "0.865", "0.990", "1.000", "0.927", "0.942", "0.39", "0.35", "0.51"],
            ["Global Single-Vec CLIP (Radford 2021)", "0.198", "0.292", "0.354", "0.251", "0.267", "87.63", "82.11", "119.32"],
            ["ViT-49 Patch CLIP MaxSim (7x7 Patches)", "0.031", "0.125", "0.135", "0.072", "0.086", "102.75", "97.16", "134.10"],
            ["Multi-Crop CLIP MaxSim (Pure Image)", "0.479", "0.771", "0.844", "0.622", "0.665", "96.23", "89.62", "127.26"],
            ["Hybrid RRF (Visual+BM25 0.4/0.6)", "0.740", "0.958", "0.979", "0.845", "0.874", "100.51", "93.14", "130.23"],
        ],
        font_size=12,
    )

    add_bullets(
        s7,
        left=0.8, top=4.45, width=11.7, height=2.4,
        font_size=15, space_after=8,
        items=[
            ("Split A (62 Lexical Queries)", "Hybrid RRF achieves 0.984 R@5 and 0.904 NDCG@5; Multi-Crop CLIP achieves 0.855 R@5 (pure image, 0% OCR)."),
            ("Split B (34 Semantic/Visual Queries)", "Multi-Crop CLIP reaches 0.529 R@1 / 0.824 R@5 vs. Global CLIP 0.324 R@1 / 0.471 R@5; Hybrid RRF reaches 0.971 R@5 and 0.820 NDCG@5."),
            ("ColPali-v1.2 Reference (Faysse et al., 2025)", "Published ViDoRe NDCG@5: 0.813 (vs. Unstructured+BM25 0.670); supported natively on CUDA via --use-colpali."),
        ],
    )

    # ------------------------------------------------------------------
    # SLIDE 8: Visual Results & Patch Explainability
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    set_slide_white_bg(s8)
    add_header(s8, "6. Experimental Results — Visual Comparison and Grounding", 8)

    res_img = report_dir / "results_comparison.png"
    hm_img = report_dir / "top1_patch_heatmap.png"
    if res_img.exists():
        s8.shapes.add_picture(str(res_img), Inches(0.65), Inches(1.45), width=Inches(8.5))
    if hm_img.exists():
        s8.shapes.add_picture(str(hm_img), Inches(9.55), Inches(1.35), height=Inches(4.7))

    cap8 = s8.shapes.add_textbox(Inches(0.65), Inches(6.25), Inches(12.0), Inches(0.55))
    p8 = cap8.text_frame.paragraphs[0]
    p8.alignment = PP_ALIGN.CENTER
    r8 = p8.add_run()
    r8.text = "Left: Accuracy and median P50 latency across all five pipelines.   Right: 3x3 spatial patch relevance overlay (ColPali_2024_Paper.pdf, Page 5)."
    r8.font.name = FONT_NAME
    r8.font.size = Pt(12)
    r8.font.italic = True
    r8.font.color.rgb = BLACK

    # ------------------------------------------------------------------
    # SLIDE 9: Conclusion
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    set_slide_white_bg(s9)
    add_header(s9, "7. Conclusion", 9)

    add_bullets(
        s9,
        left=0.8, top=1.45, width=11.7, height=5.3,
        font_size=18, space_after=16,
        items=[
            ("Multi-Crop Late Interaction Gain", "Decomposing page images into 10 overlapping crops with Qdrant MaxSim boosts pure-image NDCG@5 by +149% relative (0.267 to 0.665) and Recall@5 from 35.4% to 84.4% over Global Single-Vector CLIP."),
            ("Patch Alignment Finding", "Raw un-finetuned 7x7 ViT patch tokens achieve only 0.086 NDCG@5, empirically confirming why multi-crop framing or ColPali pretraining is essential."),
            ("Hybrid RRF Effectiveness", "Combining Multi-Crop CLIP MaxSim with boilerplate-filtered BM25 via RRF (k = 20) reaches 97.9% Recall@5, 0.845 MRR, and 0.874 NDCG@5 at 93.14 ms median CPU latency."),
            ("Future Scope", "CUDA benchmarking of ColPali-v1.2 and ColQwen2 alongside CLIP, quantized VLM answer evaluation, and adaptive 4x4 table cropping."),
        ],
    )

    # ------------------------------------------------------------------
    # SLIDE 10: References (IEEE Format)
    # ------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    set_slide_white_bg(s10)
    add_header(s10, "8. References", 10)

    refs = [
        "[1] S. Robertson and H. Zaragoza, \"The Probabilistic Relevance Framework: BM25 and Beyond,\" Foundations and Trends in Information Retrieval, vol. 3, no. 4, pp. 333–389, 2009.",
        "[2] G. V. Cormack, C. L. A. Clarke, and S. Buettcher, \"Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods,\" in Proc. 32nd Int. ACM SIGIR Conf., 2009, pp. 758–759.",
        "[3] O. Khattab and M. Zaharia, \"ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT,\" in Proc. 43rd Int. ACM SIGIR Conf., 2020, pp. 39–48.",
        "[4] P. Lewis et al., \"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,\" in Advances in Neural Information Processing Systems (NeurIPS), vol. 33, 2020, pp. 9459–9474.",
        "[5] A. Radford et al., \"Learning Transferable Visual Models From Natural Language Supervision,\" in Proc. 38th Int. Conf. Machine Learning (ICML), PMLR, vol. 139, 2021, pp. 8748–8763.",
        "[6] H. Liu, C. Li, Q. Wu, and Y. J. Lee, \"Visual Instruction Tuning,\" in Advances in Neural Information Processing Systems (NeurIPS), vol. 36, 2023.",
        "[7] M. Faysse, H. Sibille, T. Wu, B. Omrani, G. Viaud, C. Hudelot, and P. Colombo, \"ColPali: Efficient Document Retrieval with Vision Language Models,\" in Proc. Int. Conf. Learning Representations (ICLR), 2025.",
    ]
    rtb = s10.shapes.add_textbox(Inches(0.8), Inches(1.35), Inches(11.7), Inches(5.5))
    rtf = rtb.text_frame
    rtf.word_wrap = True
    for idx, ref in enumerate(refs):
        p = rtf.paragraphs[0] if idx == 0 else rtf.add_paragraph()
        p.space_after = Pt(11)
        p.line_spacing = 1.15
        r = p.add_run()
        r.text = ref
        r.font.name = FONT_NAME
        r.font.size = Pt(14)
        r.font.color.rgb = BLACK

    # ------------------------------------------------------------------
    # SLIDE 11: Thank You
    # ------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    set_slide_white_bg(s11)

    t11_top = s11.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(2.0), Inches(2.5), Inches(9.333), Inches(0.03))
    t11_top.fill.solid()
    t11_top.fill.fore_color.rgb = BLACK
    t11_top.line.fill.background()

    tb11 = s11.shapes.add_textbox(Inches(1.0), Inches(2.9), Inches(11.333), Inches(1.4))
    p11 = tb11.text_frame.paragraphs[0]
    p11.alignment = PP_ALIGN.CENTER
    r11 = p11.add_run()
    r11.text = "Thank You"
    r11.font.name = FONT_NAME
    r11.font.size = Pt(48)
    r11.font.bold = True
    r11.font.color.rgb = BLACK

    tb11_sub = s11.shapes.add_textbox(Inches(1.0), Inches(4.1), Inches(11.333), Inches(0.6))
    p11s = tb11_sub.text_frame.paragraphs[0]
    p11s.alignment = PP_ALIGN.CENTER
    r11s = p11s.add_run()
    r11s.text = "Questions and Discussion"
    r11s.font.name = FONT_NAME
    r11s.font.size = Pt(20)
    r11s.font.italic = True
    r11s.font.color.rgb = BLACK

    t11_bot = s11.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(2.0), Inches(5.0), Inches(9.333), Inches(0.03))
    t11_bot.fill.solid()
    t11_bot.fill.fore_color.rgb = BLACK
    t11_bot.line.fill.background()

    out_path = report_dir / "Multimodal_Hybrid_Document_Retrieval_Presentation.pptx"
    prs.save(str(out_path))
    return out_path


if __name__ == "__main__":
    out = build_presentation(Path("./report"))
    print("Generated PPT:", out.resolve())
