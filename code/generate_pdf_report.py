"""
Generates the formal black-and-white PDF technical report with IEEE-format
references, architecture flow diagram, and experimental comparison charts.

Outputs:
  - report/architecture_flow.png
  - report/results_comparison.png
  - report/Multimodal_Hybrid_Document_Retrieval_Report.pdf
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

try:
    import pymupdf as fitz
except ImportError:
    import fitz


def create_architecture_diagram(out_path: Path) -> None:
    """Generates a strictly black-and-white system architecture flow diagram."""
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=220, facecolor="white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, title, subtitle=""):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.08",
            facecolor="#ffffff", edgecolor="#000000", linewidth=1.3
        )
        ax.add_patch(rect)
        if subtitle:
            ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                    fontsize=9.2, fontweight="bold", color="#000000")
            ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                    fontsize=7.6, color="#000000")
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=9.2, fontweight="bold", color="#000000")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.32",
                                    color="#000000", lw=1.2))

    box(0.25, 2.15, 2.05, 1.0, "1. PDF Ingestion", "PyMuPDF 150 DPI PNG\n+ Header Filtering")
    box(2.90, 3.60, 2.45, 1.0, "2A. Pure-Image Vision", "10-Crop CLIP-ViT-B/32\nor ColPali-v1.2 (CUDA)")
    box(2.90, 0.75, 2.45, 1.0, "2B. Lexical Indexing", "BM25Okapi Corpus\nStopword Filtered")

    arrow(2.36, 2.90, 2.84, 4.00)
    arrow(2.36, 2.40, 2.84, 1.35)

    box(5.95, 3.60, 2.30, 1.0, "3A. Qdrant MAX_SIM", "Multi-Vector [N, 10, 512]\nLate Interaction S(q, d)")
    box(5.95, 0.75, 2.30, 1.0, "3B. Lexical Scoring", "Top-K Ranked\nExact Term Matches")

    arrow(5.41, 4.10, 5.89, 4.10)
    arrow(5.41, 1.25, 5.89, 1.25)

    box(5.95, 2.15, 2.30, 1.0, "Query Encoder", "Multi-Phrase CLIP Text\n+ Tokenized Terms")
    arrow(7.10, 3.21, 7.10, 3.54)
    arrow(7.10, 2.09, 7.10, 1.81)

    box(8.80, 2.15, 1.95, 1.0, "4. Hybrid RRF", "k=20 Fusion\nw_v=0.4, w_l=0.6")
    arrow(8.31, 3.90, 8.74, 2.90)
    arrow(8.31, 1.45, 8.74, 2.45)

    box(8.80, 3.75, 1.95, 0.90, "5A. Patch Heatmap", "3x3 Spatial Relevance\nmax_i (q_i . v_j)")
    box(8.80, 0.70, 1.95, 0.90, "5B. Grounded Answer", "VLM / Extractive\nPage Citations")
    arrow(9.77, 3.21, 9.77, 3.69)
    arrow(9.77, 2.09, 9.77, 1.66)

    ax.set_title("System Architecture and Data Flow Diagram", fontsize=11.5, fontweight="bold", color="#000000", pad=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def create_results_chart(out_path: Path) -> None:
    """Generates a strictly black-and-white/grayscale accuracy & latency chart."""
    pipelines = [
        "BM25\n(2009)",
        "Global CLIP\n(2021)",
        "ViT-49\nMaxSim",
        "Multi-Crop\nMaxSim",
        "Hybrid RRF\n(0.4/0.6)",
    ]
    r5 = [1.000, 0.354, 0.135, 0.844, 0.979]
    mrr = [0.927, 0.251, 0.072, 0.622, 0.845]
    ndcg5 = [0.942, 0.267, 0.086, 0.665, 0.874]
    p50_ms = [0.35, 82.11, 97.16, 89.62, 93.14]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0), dpi=220, facecolor="white")
    for ax in (ax1, ax2):
        ax.set_facecolor("white")
        for spine in ax.spines.values():
            spine.set_color("#000000")
        ax.tick_params(colors="#000000")

    x = np.arange(len(pipelines))
    w = 0.25
    ax1.bar(x - w, r5, width=w, label="Recall@5", color="#ffffff", edgecolor="#000000", hatch="///")
    ax1.bar(x, mrr, width=w, label="MRR", color="#a3a3a3", edgecolor="#000000")
    ax1.bar(x + w, ndcg5, width=w, label="NDCG@5", color="#262626", edgecolor="#000000")
    ax1.set_xticks(x)
    ax1.set_xticklabels(pipelines, fontsize=8.2, color="#000000")
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("Score", color="#000000", fontsize=9)
    ax1.set_title("Combined Retrieval Accuracy (96 Queries)", fontsize=10, fontweight="bold", color="#000000")
    ax1.legend(frameon=True, facecolor="white", edgecolor="#000000", fontsize=8, loc="upper right")
    ax1.grid(axis="y", linestyle=":", color="#737373", alpha=0.6)

    bars = ax2.bar(x, p50_ms, width=0.50, color="#d4d4d4", edgecolor="#000000", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(pipelines, fontsize=8.2, color="#000000")
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Median P50 Latency (ms)", color="#000000", fontsize=9)
    ax2.set_title("Query Retrieval Latency (CPU)", fontsize=10, fontweight="bold", color="#000000")
    ax2.grid(axis="y", linestyle=":", color="#737373", alpha=0.6)
    for bar, val in zip(bars, p50_ms):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 2.5, f"{val:.1f} ms",
                 ha="center", va="bottom", fontsize=7.8, color="#000000")

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_pdf_report(report_dir: Path) -> Path:
    arch_png = report_dir / "architecture_flow.png"
    chart_png = report_dir / "results_comparison.png"

    create_architecture_diagram(arch_png)
    create_results_chart(chart_png)

    # Convert figures to optimized JPEG for compact, universally renderable PDF
    for img_name, max_w in [("architecture_flow.png", 1400), ("results_comparison.png", 1400), ("top1_patch_heatmap.png", 800)]:
        src_p = report_dir / img_name
        if src_p.exists():
            im = Image.open(src_p).convert("RGB")
            if im.width > max_w:
                ratio = max_w / im.width
                im = im.resize((max_w, int(im.height * ratio)), Image.Resampling.LANCZOS)
            im.save(str(report_dir / img_name.replace(".png", ".jpg")), "JPEG", quality=90, optimize=True)

    html = """
    <html>
    <head>
    <style>
        body {
            font-family: "Times New Roman", Times, Georgia, serif;
            font-size: 10pt;
            line-height: 1.42;
            color: #000000;
            background-color: #ffffff;
        }
        h1 {
            font-size: 16pt;
            color: #000000;
            text-align: center;
            margin-top: 0pt;
            margin-bottom: 4pt;
            padding-bottom: 6pt;
            border-bottom: 1.5pt solid #000000;
        }
        .subtitle {
            font-size: 9.5pt;
            color: #000000;
            text-align: center;
            font-style: italic;
            margin-bottom: 12pt;
        }
        h2 {
            font-size: 12pt;
            color: #000000;
            margin-top: 13pt;
            margin-bottom: 5pt;
            border-bottom: 0.75pt solid #000000;
            padding-bottom: 2pt;
            page-break-after: avoid;
        }
        h3 {
            font-size: 10.5pt;
            color: #000000;
            margin-top: 9pt;
            margin-bottom: 3pt;
            page-break-after: avoid;
        }
        p {
            margin-top: 3pt;
            margin-bottom: 6pt;
            text-align: justify;
        }
        ul, ol {
            margin-top: 3pt;
            margin-bottom: 6pt;
            padding-left: 16pt;
        }
        li {
            margin-bottom: 3pt;
            text-align: justify;
        }
        .abstract-box {
            border: 1pt solid #000000;
            background-color: #ffffff;
            padding: 8pt 10pt;
            margin: 8pt 0 12pt 0;
        }
        .eq {
            border-top: 0.5pt solid #000000;
            border-bottom: 0.5pt solid #000000;
            background-color: #ffffff;
            padding: 5pt 8pt;
            font-family: "Courier New", Courier, monospace;
            font-size: 9pt;
            text-align: center;
            margin: 6pt 0;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin: 6pt 0 10pt 0;
            font-size: 8.3pt;
            background-color: #ffffff;
            page-break-inside: avoid;
        }
        th {
            background-color: #ffffff;
            color: #000000;
            font-weight: bold;
            padding: 4pt 5pt;
            border-top: 1.5pt solid #000000;
            border-bottom: 1.5pt solid #000000;
            border-left: 0.5pt solid #000000;
            border-right: 0.5pt solid #000000;
            text-align: left;
        }
        td {
            background-color: #ffffff;
            color: #000000;
            padding: 3.5pt 5pt;
            border: 0.5pt solid #000000;
            text-align: left;
        }
        .num {
            text-align: right;
        }
        .fig-block {
            text-align: center;
            margin: 10pt 0;
            page-break-inside: avoid;
        }
        .caption {
            font-size: 8.5pt;
            color: #000000;
            font-style: italic;
            margin-top: 4pt;
            text-align: center;
        }
        .ref {
            font-size: 9pt;
            margin-bottom: 4pt;
            text-align: left;
            padding-left: 20pt;
            text-indent: -20pt;
        }
    </style>
    </head>
    <body>
        <h1>Multimodal Hybrid Document Retrieval System: Technical Report</h1>
        <div class="subtitle">
            Pure-Image Multi-Crop Late Interaction, Lexical Indexing, Reciprocal Rank Fusion, and Spatial Grounding
        </div>

        <div class="abstract-box">
            <strong>Abstract.</strong> Modern PDF documents combine prose, financial tables, scientific plots, system flowcharts,
            and scanned presentation slides. Standard text-only Retrieval-Augmented Generation (RAG) pipelines depend on Optical
            Character Recognition (OCR) or text extraction, discarding visual layout and failing on image-only pages. Conversely,
            encoding an entire page image into a single dense vector collapses local semantics. This report presents a reproducible
            Multimodal Hybrid Document Retrieval System that integrates pure-image Multi-Crop Vision Late Interaction (10 overlapping
            views per page via CLIP-ViT-B/32, with native ColPali-v1.2 support on CUDA) stored in Qdrant using the MAX_SIM comparator,
            alongside a boilerplate-filtered BM25Okapi lexical index fused via Reciprocal Rank Fusion (RRF). Across 11 unique multi-domain
            PDFs (71 rendered pages) and 96 benchmark queries (62 lexical and 34 semantic/visual queries), Multi-Crop CLIP MaxSim
            achieves <strong>0.665 NDCG@5</strong> and <strong>84.4% Recall@5</strong> from raw page images alone, outperforming
            Global Single-Vector CLIP (0.267 NDCG@5, 35.4% Recall@5) by <strong>+149% relative NDCG@5</strong> and un-finetuned
            7x7 ViT patch tokens (0.086 NDCG@5). Hybrid RRF fusion reaches <strong>0.874 NDCG@5</strong>, <strong>0.845 MRR</strong>,
            and <strong>97.9% Recall@5</strong> at 93.14 ms median latency.
        </div>

        <h2>1. Problem Statement</h2>
        <p>
            Enterprise and technical document collections exhibit heterogeneous structures: multi-column research articles, SEC
            filings with dense financial balance sheets, engineering manuscripts containing system block diagrams, and scanned slide
            decks lacking embedded text layers. Three specific bottlenecks limit existing retrieval pipelines:
        </p>
        <ul>
            <li><strong>OCR and Text-Only Blind Spots:</strong> Lexical retrievers such as BM25 cannot index scanned or image-only
            pages (resulting in zero recall) and lose spatial context inside bar charts, tables, and architecture flow diagrams.</li>
            <li><strong>Single-Vector Visual Information Loss:</strong> Compressing an entire high-resolution document page into one
            global embedding blurs localized text and figures, yielding only 35.4% Recall@5 on multi-page technical corpora.</li>
            <li><strong>Unaligned ViT Patch Tokens:</strong> Standard Vision-Language encoders such as CLIP optimize their projection
            head on the global [CLS] token rather than individual 7x7 spatial patch tokens. Directly applying MaxSim over raw ViT
            patches yields 0.086 NDCG@5, demonstrating the need for either task-specific VLM late-interaction pretraining (ColPali)
            or multi-scale high-resolution cropping.</li>
        </ul>

        <h2>2. Novelty and Key Contributions</h2>
        <p>
            This work introduces four concrete engineering and methodological contributions over standard single-vector visual RAG
            and naive text-only baselines:
        </p>
        <ol>
            <li><strong>Zero-OCR Multi-Scale Overlapping Crop Late Interaction (10-Crop CLIP MaxSim):</strong> Rather than relying on
            a single global page vector or heavy 3B-parameter GPU-only VLM weights, each rendered page is decomposed into 1 global view
            and 9 overlapping high-resolution 3x3 crops (15% boundary overlap). Each crop is encoded independently in the CLIP
            Vision-Language space ([10, 512]) and scored via Qdrant MAX_SIM, preserving fine-grained chart labels and table rows
            and improving pure-image NDCG@5 by +149% relative over single-vector CLIP.</li>
            <li><strong>Empirical Ablation of Raw ViT Patch Tokens vs. Multi-Crop Regions:</strong> We provide a controlled ablation
            comparing Global Single-Vector CLIP ([1, 512]), Raw 7x7 ViT Patch Tokens ([49, 512]), and Multi-Crop Regions ([10, 512])
            on the same 96-query corpus, proving quantitatively why un-finetuned ViT patch tokens underperform without ColPali-style
            patch alignment or multi-crop framing.</li>
            <li><strong>Document-Level Running Header/Footer Boilerplate Filtering:</strong> Before BM25 indexing, repeating lines
            appearing across more than 45% of pages within a document are automatically stripped, preventing repetitive running titles
            and author footers from distorting term-frequency scores.</li>
            <li><strong>Query-Dependent Spatial Patch Explainability with Hybrid RRF (k=20):</strong> Weighted Reciprocal Rank Fusion
            combines pure-image MaxSim rankings with lexical BM25 rankings while mapping per-crop MaxSim scores back to 3x3 image
            coordinates to generate query-specific patch relevance overlays.</li>
        </ol>

        <h2>3. Dataset Used in Detail</h2>
        <p>
            The evaluation corpus contains <strong>11 unique, deduplicated PDF documents</strong> spanning financial disclosures,
            central bank reports, machine learning papers, engineering simulations, and scanned slides. Up to 7 pages per document
            were rendered at 150 DPI, producing <strong>71 total pages</strong> (24 pages with embedded figures/charts and 9 scanned
            image-only pages with zero extractable text).
        </p>
        <table>
            <tr>
                <th style="width: 34%;">Document Filename</th>
                <th style="width: 26%;">Domain / Content Type</th>
                <th style="width: 14%;" class="num">Pages (Total)</th>
                <th style="width: 26%;">Visual / Scanned Characteristics</th>
            </tr>
            <tr><td>Apple_10K_2023.pdf</td><td>SEC Form 10-K Filing</td><td class="num">7 (80)</td><td>Corporate filings, TOC, risk tables</td></tr>
            <tr><td>Federal_Reserve_Annual_Report_2023.pdf</td><td>Central Bank Annual Report</td><td class="num">7 (222)</td><td>Monetary overview, budget tables</td></tr>
            <tr><td>ColPali_2024_Paper.pdf</td><td>Vision-Language Retrieval</td><td class="num">7 (26)</td><td>Latency vs. NDCG charts, ViDoRe</td></tr>
            <tr><td>ColBERT_2020_Paper.pdf</td><td>Late Interaction IR</td><td class="num">7 (10)</td><td>Architecture diagrams, MaxSim math</td></tr>
            <tr><td>LLaVA_2023_Paper.pdf</td><td>Multimodal Instruction Tuning</td><td class="num">7 (25)</td><td>Visual QA examples, training tables</td></tr>
            <tr><td>RAG_Lewis_2020_Paper.pdf</td><td>Retrieval-Augmented Gen.</td><td class="num">7 (19)</td><td>MIPS + Seq2Seq flow diagram, QA</td></tr>
            <tr><td>fuchs2016.pdf</td><td>District Energy Simulation</td><td class="num">7 (7)</td><td>Modelica network &amp; workflow charts</td></tr>
            <tr><td>GeoAI_minor.pdf</td><td>Urban Building Energy ML</td><td class="num">7 (8)</td><td>Spatial energy heatmaps, equations</td></tr>
            <tr><td>BrainPassword_202511048.pdf</td><td>EEG Biometric Learning</td><td class="num">7 (26)</td><td>Spectrogram pipeline, hypersphere</td></tr>
            <tr><td>SanskritNet33.pdf</td><td>Cross-Lingual Style Transfer</td><td class="num">1 (1)</td><td>System overview and summary</td></tr>
            <tr><td>The_Calibration_Imperative.pdf</td><td>Calibration Slide Deck</td><td class="num">7 (10)</td><td>Pure scanned slides (0% text layer)</td></tr>
        </table>
        <p>
            <strong>Two-Tier Benchmark Queries (96 Total):</strong> Split A consists of <strong>62 lexical keyword queries</strong>
            constructed from distinctive non-boilerplate terms across text-bearing pages. Split B consists of <strong>34 semantic
            and visual-document queries</strong> referencing figures, diagrams, financial disclosures, and paraphrased concepts mapped
            to verified ground-truth pages.
        </p>

        <h2 style="page-break-before: always;">4. System Architecture and Data Flow</h2>
        <p>
            Figure 1 illustrates the complete dual-branch retrieval and grounding pipeline implemented in
            <code>code/main_rag_standalone.py</code>.
        </p>
        <div class="fig-block">
            <img src="architecture_flow.jpg" width="490"/>
            <div class="caption">Figure 1: System architecture and data flow diagram of the Multimodal Hybrid Document Retrieval System.</div>
        </div>

        <h2>5. Methodology and Mathematical Formulation</h2>
        <h3>5.1 Pure-Image Multi-Crop Visual Late Interaction</h3>
        <p>
            Each rendered page image is split into 10 pure-image views (1 global page image plus 9 overlapping 3x3 crops with 15%
            padding) and encoded via CLIP-ViT-B/32 into an L2-normalized [10, 512] multi-vector tensor. On CUDA GPUs
            (<code>--use-colpali</code>), the system additionally supports <code>vidore/colpali-v1.2</code> side-by-side.
        </p>
        <h3>5.2 Qdrant MaxSim Late Interaction</h3>
        <p>
            Given query sub-vectors Q = [q_1, ..., q_M] and page visual vectors V = [v_1, ..., v_N], Qdrant computes late-interaction
            similarity using the MAX_SIM comparator over Cosine distance:
        </p>
        <div class="eq">S(Q, V) = sum_{i=1..M} max_{j=1..N} (q_i . v_j^T)</div>
        <h3>5.3 Boilerplate-Filtered BM25 and Reciprocal Rank Fusion</h3>
        <p>
            After stripping running headers/footers (&gt;45% page frequency), Visual MaxSim and BM25Okapi rank lists (candidate pool
            k_fetch = 30) are fused via weighted RRF (k = 20):
        </p>
        <div class="eq">RRF(d) = w_visual / (k + rank_visual(d)) + w_lexical / (k + rank_lexical(d)),   (w_visual = 0.4, w_lexical = 0.6)</div>
        <h3>5.4 Spatial Patch Relevance Heatmap</h3>
        <p>
            For the top-1 retrieved page, per-region relevance is computed across the 3x3 spatial crops as r_j = max_i (q_i . v_j^T),
            normalized to [0, 1], upsampled bilinearly, and overlaid onto the original page render.
        </p>

        <h2 style="page-break-before: always;">6. Detailed Experimental Results</h2>
        <h3>6.1 Split A: Lexical / Keyword Queries (62 Queries)</h3>
        <table>
            <tr>
                <th style="width: 36%;">Pipeline</th>
                <th class="num">R@1</th><th class="num">R@3</th><th class="num">R@5</th>
                <th class="num">MRR</th><th class="num">NDCG@5</th>
                <th class="num">Mean (ms)</th><th class="num">P50 (ms)</th><th class="num">P95 (ms)</th>
            </tr>
            <tr><td>BM25 Lexical Only (Robertson 2009)</td><td class="num">0.887</td><td class="num">1.000</td><td class="num">1.000</td><td class="num">0.944</td><td class="num">0.958</td><td class="num">0.31</td><td class="num">0.29</td><td class="num">0.38</td></tr>
            <tr><td>Global Single-Vec CLIP (Radford 2021)</td><td class="num">0.129</td><td class="num">0.242</td><td class="num">0.290</td><td class="num">0.186</td><td class="num">0.212</td><td class="num">82.27</td><td class="num">82.14</td><td class="num">100.38</td></tr>
            <tr><td>ViT-49 Patch CLIP MaxSim (7x7 Patches)</td><td class="num">0.016</td><td class="num">0.113</td><td class="num">0.129</td><td class="num">0.060</td><td class="num">0.077</td><td class="num">93.81</td><td class="num">92.99</td><td class="num">107.46</td></tr>
            <tr><td>Multi-Crop CLIP MaxSim (Pure Image)</td><td class="num">0.452</td><td class="num">0.790</td><td class="num">0.855</td><td class="num">0.614</td><td class="num">0.675</td><td class="num">86.78</td><td class="num">87.38</td><td class="num">96.21</td></tr>
            <tr><td><strong>Hybrid RRF (Visual+BM25 0.4/0.6)</strong></td><td class="num"><strong>0.790</strong></td><td class="num"><strong>0.968</strong></td><td class="num"><strong>0.984</strong></td><td class="num"><strong>0.877</strong></td><td class="num"><strong>0.904</strong></td><td class="num">87.70</td><td class="num">86.26</td><td class="num">98.22</td></tr>
        </table>

        <h3>6.2 Split B: Semantic &amp; Visual-Document Queries (34 Queries)</h3>
        <table>
            <tr>
                <th style="width: 36%;">Pipeline</th>
                <th class="num">R@1</th><th class="num">R@3</th><th class="num">R@5</th>
                <th class="num">MRR</th><th class="num">NDCG@5</th>
                <th class="num">Mean (ms)</th><th class="num">P50 (ms)</th><th class="num">P95 (ms)</th>
            </tr>
            <tr><td>BM25 Lexical Only (Robertson 2009)</td><td class="num">0.824</td><td class="num">0.971</td><td class="num">1.000</td><td class="num">0.898</td><td class="num">0.912</td><td class="num">0.59</td><td class="num">0.55</td><td class="num">0.93</td></tr>
            <tr><td>Global Single-Vec CLIP (Radford 2021)</td><td class="num">0.324</td><td class="num">0.382</td><td class="num">0.471</td><td class="num">0.369</td><td class="num">0.366</td><td class="num">108.94</td><td class="num">108.27</td><td class="num">125.26</td></tr>
            <tr><td>ViT-49 Patch CLIP MaxSim (7x7 Patches)</td><td class="num">0.059</td><td class="num">0.147</td><td class="num">0.147</td><td class="num">0.093</td><td class="num">0.101</td><td class="num">122.08</td><td class="num">123.25</td><td class="num">137.88</td></tr>
            <tr><td>Multi-Crop CLIP MaxSim (Pure Image)</td><td class="num">0.529</td><td class="num">0.735</td><td class="num">0.824</td><td class="num">0.637</td><td class="num">0.647</td><td class="num">115.19</td><td class="num">115.31</td><td class="num">132.86</td></tr>
            <tr><td><strong>Hybrid RRF (Visual+BM25 0.4/0.6)</strong></td><td class="num"><strong>0.647</strong></td><td class="num"><strong>0.941</strong></td><td class="num"><strong>0.971</strong></td><td class="num"><strong>0.787</strong></td><td class="num"><strong>0.820</strong></td><td class="num">116.07</td><td class="num">117.46</td><td class="num">132.28</td></tr>
        </table>

        <h3>6.3 Combined Overall Benchmark (96 Queries)</h3>
        <table>
            <tr>
                <th style="width: 36%;">Pipeline</th>
                <th class="num">R@1</th><th class="num">R@3</th><th class="num">R@5</th>
                <th class="num">MRR</th><th class="num">NDCG@5</th>
                <th class="num">Mean (ms)</th><th class="num">P50 (ms)</th><th class="num">P95 (ms)</th>
            </tr>
            <tr><td>BM25 Lexical Only (Robertson 2009)</td><td class="num">0.865</td><td class="num">0.990</td><td class="num">1.000</td><td class="num">0.927</td><td class="num">0.942</td><td class="num">0.39</td><td class="num">0.35</td><td class="num">0.51</td></tr>
            <tr><td>Global Single-Vec CLIP (Radford 2021)</td><td class="num">0.198</td><td class="num">0.292</td><td class="num">0.354</td><td class="num">0.251</td><td class="num">0.267</td><td class="num">87.63</td><td class="num">82.11</td><td class="num">119.32</td></tr>
            <tr><td>ViT-49 Patch CLIP MaxSim (7x7 Patches)</td><td class="num">0.031</td><td class="num">0.125</td><td class="num">0.135</td><td class="num">0.072</td><td class="num">0.086</td><td class="num">102.75</td><td class="num">97.16</td><td class="num">134.10</td></tr>
            <tr><td>Multi-Crop CLIP MaxSim (Pure Image)</td><td class="num">0.479</td><td class="num">0.771</td><td class="num">0.844</td><td class="num">0.622</td><td class="num">0.665</td><td class="num">96.23</td><td class="num">89.62</td><td class="num">127.26</td></tr>
            <tr><td><strong>Hybrid RRF (Visual+BM25 0.4/0.6)</strong></td><td class="num"><strong>0.740</strong></td><td class="num"><strong>0.958</strong></td><td class="num"><strong>0.979</strong></td><td class="num"><strong>0.845</strong></td><td class="num"><strong>0.874</strong></td><td class="num">100.51</td><td class="num">93.14</td><td class="num">130.23</td></tr>
        </table>

        <div class="fig-block">
            <img src="results_comparison.jpg" width="490"/>
            <div class="caption">Figure 2: Combined retrieval accuracy (Recall@5, MRR, NDCG@5) and median P50 query latency across all five pipelines.</div>
        </div>

        <h3>6.4 Published ColPali-v1.2 Literature Reference vs. Local Hardware Execution</h3>
        <p>
            Because the 3B-parameter <code>vidore/colpali-v1.2</code> model exceeds the 8 GB RAM budget of CPU-only hardware, local
            benchmarks were measured using <code>openai/clip-vit-base-patch32</code>. On CUDA GPUs (<code>--use-colpali</code>),
            the system runs <code>ColPali-v1.2</code> side-by-side with CLIP. Table 4 summarizes published ViDoRe benchmarks from [7].
        </p>
        <table>
            <tr><th style="width: 40%;">Reference Method (Published Literature)</th><th style="width: 16%;">Benchmark</th><th style="width: 14%;" class="num">NDCG@5</th><th style="width: 30%;">Notes</th></tr>
            <tr><td>Unstructured + BM25 [7]</td><td>ViDoRe</td><td class="num">0.670</td><td>Text-only OCR baseline</td></tr>
            <tr><td>Captioning + Dense Retrieval [7]</td><td>ViDoRe</td><td class="num">0.732</td><td>VLM captioning + dense text</td></tr>
            <tr><td><strong>ColPali-v1.2 [7]</strong></td><td>ViDoRe</td><td class="num"><strong>0.813</strong></td><td>End-to-end PaliGemma MaxSim (GPU)</td></tr>
        </table>

        <div class="fig-block">
            <img src="top1_patch_heatmap.jpg" width="210"/>
            <div class="caption">Figure 3: Sample 3x3 spatial patch relevance overlay for the top-1 retrieved page (ColPali_2024_Paper.pdf, Page 5).</div>
        </div>

        <h2>7. Conclusion</h2>
        <p>
            Decomposing rendered PDF pages into 10 overlapping high-resolution crops scored via Qdrant MaxSim late interaction
            (Multi-Crop CLIP MaxSim) yields a <strong>+149% relative improvement in NDCG@5</strong> (0.267 to 0.665) and boosts
            Recall@5 from 35.4% to 84.4% over Global Single-Vector CLIP using pure page images alone. Furthermore, raw un-finetuned
            7x7 ViT patch tokens achieve only 0.086 NDCG@5, confirming why multi-crop framing or ColPali pretraining is essential.
            Combining Multi-Crop Visual MaxSim with boilerplate-filtered BM25 via RRF achieves 97.9% Recall@5, 0.845 MRR, and
            0.874 NDCG@5 across 96 queries at 93.14 ms median CPU latency.
        </p>

        <h2>8. Limitations</h2>
        <ul>
            <li><strong>Memory Constraints for Full ColPali-v1.2:</strong> Executing the 3B-parameter PaliGemma-based ColPali-v1.2
            model requires CUDA VRAM or 16+ GB RAM; on an 8 GB CPU-only machine, Multi-Crop CLIP-ViT-B/32 serves as the pure-image
            late-interaction engine.</li>
            <li><strong>CLIP Context Window:</strong> The CLIP text encoder is capped at 77 BPE tokens, requiring long queries to be
            partitioned into multi-vector sub-phrases.</li>
            <li><strong>Offline Synthesis on Scanned Pages:</strong> Without an external Vision-Language Model endpoint (Ollama LLaVA
            or OpenAI), extractive grounding cannot read text inside purely scanned image-only pages and returns visual citations.</li>
        </ul>

        <h2>9. Future Scope</h2>
        <ul>
            <li><strong>GPU Deployment of ColPali-v1.2 and ColQwen2:</strong> Evaluating full VLM patch embeddings alongside Multi-Crop
            CLIP on CUDA GPUs using the built-in <code>--use-colpali</code> pipeline.</li>
            <li><strong>End-to-End VLM Answer Quality Evaluation:</strong> Integrating a quantized local VLM (e.g., Qwen2-VL or LLaVA)
            to measure Faithfulness, Context Precision, and Answer Correctness on scanned charts and financial tables.</li>
            <li><strong>Cross-Encoder Reranking and Adaptive Cropping:</strong> Adding a multimodal reranker over top-10 RRF candidates
            and finer 4x4 cropping for dense tabular disclosures.</li>
        </ul>

        <h2>References</h2>
        <div class="ref">[1] S. Robertson and H. Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond," <em>Foundations and Trends in Information Retrieval</em>, vol. 3, no. 4, pp. 333–389, 2009.</div>
        <div class="ref">[2] G. V. Cormack, C. L. A. Clarke, and S. Buettcher, "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods," in <em>Proc. 32nd Int. ACM SIGIR Conf. Research and Development in Information Retrieval (SIGIR)</em>, Boston, MA, USA, 2009, pp. 758–759.</div>
        <div class="ref">[3] O. Khattab and M. Zaharia, "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT," in <em>Proc. 43rd Int. ACM SIGIR Conf. Research and Development in Information Retrieval (SIGIR)</em>, 2020, pp. 39–48.</div>
        <div class="ref">[4] P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," in <em>Advances in Neural Information Processing Systems (NeurIPS)</em>, vol. 33, 2020, pp. 9459–9474.</div>
        <div class="ref">[5] A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision," in <em>Proc. 38th Int. Conf. Machine Learning (ICML)</em>, PMLR, vol. 139, 2021, pp. 8748–8763.</div>
        <div class="ref">[6] H. Liu, C. Li, Q. Wu, and Y. J. Lee, "Visual Instruction Tuning," in <em>Advances in Neural Information Processing Systems (NeurIPS)</em>, vol. 36, 2023.</div>
        <div class="ref">[7] M. Faysse, H. Sibille, T. Wu, B. Omrani, G. Viaud, C. Hudelot, and P. Colombo, "ColPali: Efficient Document Retrieval with Vision Language Models," in <em>Proc. Int. Conf. Learning Representations (ICLR)</em>, 2025. [Online]. Available: https://arxiv.org/abs/2407.01449</div>
    </body>
    </html>
    """

    raw_pdf = report_dir / "_raw_report.pdf"
    pdf_path = report_dir / "Multimodal_Hybrid_Document_Retrieval_Report.pdf"
    story = fitz.Story(html=html, archive=fitz.Archive(str(report_dir)))
    writer = fitz.DocumentWriter(str(raw_pdf))
    mediabox = fitz.paper_rect("letter")
    where = mediabox + (46, 46, -46, -46)
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev, None)
        writer.end_page()
    writer.close()

    doc = fitz.open(str(raw_pdf))
    doc.save(str(pdf_path), garbage=4, deflate=True)
    doc.close()
    del doc
    try:
        raw_pdf.unlink(missing_ok=True)
    except PermissionError:
        pass
    for jpg in ["architecture_flow.jpg", "results_comparison.jpg", "top1_patch_heatmap.jpg"]:
        (report_dir / jpg).unlink(missing_ok=True)
    return pdf_path


if __name__ == "__main__":
    out = build_pdf_report(Path("./report"))
    print("Generated PDF report:", out.resolve())
