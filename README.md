# Multimodal Hybrid Document Retrieval System

A self-contained multimodal Information Retrieval and Retrieval-Augmented Generation (RAG) system combining pure-image multi-vector late interaction (`CLIP-ViT-B/32` 10-Crop and 49-Patch ViT tokens, plus native `ColPali-v1.2` support via `transformers.ColPaliForRetrieval` on CUDA with Qdrant `MaxSim`), lexical retrieval (`BM25Okapi`), and Reciprocal Rank Fusion (`RRF`).

---

## Repository Structure

```text
MultiModalRAG_IR_Poject/
├── code/
│   ├── main_rag_standalone.py                        # Standalone retrieval, generation, and 5-way benchmark pipeline
│   ├── generate_pdf_report.py                        # Generates flow diagram, accuracy/latency charts, and PDF report
│   └── requirements.txt                              # Python dependencies
├── data/                                             # Input PDF documents (11 unique documents, 71 evaluated pages)
│   ├── Apple_10K_2023.pdf
│   ├── BrainPassword_202511048.pdf
│   ├── ColBERT_2020_Paper.pdf
│   ├── ColPali_2024_Paper.pdf
│   ├── Federal_Reserve_Annual_Report_2023.pdf
│   ├── fuchs2016.pdf
│   ├── GeoAI_minor.pdf
│   ├── LLaVA_2023_Paper.pdf
│   ├── RAG_Lewis_2020_Paper.pdf
│   ├── SanskritNet33.pdf
│   └── The_Calibration_Imperative.pdf
├── report/
│   ├── Multimodal_Hybrid_Document_Retrieval_Report.pdf  # Complete 5-page formal PDF technical report
│   ├── project_report.md                                # Markdown summary report
│   ├── benchmark_report.md                              # Generated 5-way benchmark tables
│   ├── architecture_flow.png                            # System architecture and data flow diagram
│   ├── results_comparison.png                           # Accuracy and latency comparison charts
│   └── top1_patch_heatmap.png                           # Example 3x3 spatial patch relevance overlay
├── .gitignore
└── README.md
```

---

## Prerequisites

- Python 3.10 or higher
- 8 GB RAM (CPU execution) or NVIDIA CUDA GPU (optional, for `--use-colpali`)
- Internet access on the first run to download `openai/clip-vit-base-patch32` from Hugging Face Hub (cached locally afterward)

---

## How to Reproduce

### 1. Clone the Repository

```bash
git clone https://github.com/ssj27072002/MultiModalRAG_IR_Poject.git
cd MultiModalRAG_IR_Poject
```

### 2. Create and Activate a Virtual Environment

Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux / macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r code/requirements.txt
```

### 4. Run the Pipeline and 5-Way Benchmark

Run from the repository root (automatically detects `./data`):

```bash
python code/main_rag_standalone.py
```

This command will:
1. Discover and deduplicate all 11 PDFs in `data/`.
2. Render the first 7 pages of each document (71 pages total) to PNG images at 150 DPI.
3. Encode each page image using `CLIP-ViT-B/32` into Global (`[1, 512]`), ViT-49 Patch (`[49, 512]`), and Multi-Crop (`[10, 512]`) embeddings, storing them in Qdrant collections alongside a boilerplate-filtered `BM25Okapi` index.
4. Execute an end-to-end retrieval and grounded generation query and save the spatial patch relevance heatmap to `standalone_output/top1_patch_heatmap.png`.
5. Run the 96-query two-tier benchmark (Split A: 62 lexical queries; Split B: 34 semantic/visual queries) and write `standalone_output/benchmark_report.md`.

### 5. Regenerate the PDF Report (Optional)

```bash
python code/generate_pdf_report.py
```

---

## Optional CLI Flags

```bash
# Run a custom natural-language query
python code/main_rag_standalone.py --query "Architecture diagram comparing all-to-all interaction versus late interaction MaxSim"

# Adjust number of retrieved pages (Top-K) or fusion weights
python code/main_rag_standalone.py --top-k 5 --maxsim-weight 0.5 --bm25-weight 0.5

# Use ColPali-v1.2 (transformers.ColPaliForRetrieval) on a CUDA GPU machine
python code/main_rag_standalone.py --use-colpali
```

---

## Summary of Benchmark Results (96 Queries, 71 Pages)

| Pipeline | R@1 | R@3 | R@5 | MRR | NDCG@5 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| BM25 Lexical Only (Robertson 2009) | 0.865 | 0.990 | 1.000 | 0.927 | 0.942 | 0.35 |
| Global Single-Vec CLIP (Radford 2021) | 0.198 | 0.292 | 0.354 | 0.251 | 0.267 | 82.11 |
| ViT-49 Patch CLIP MaxSim (7x7 Patches) | 0.031 | 0.125 | 0.135 | 0.072 | 0.086 | 97.16 |
| Multi-Crop CLIP MaxSim (Pure Image) | 0.479 | 0.771 | 0.844 | 0.622 | 0.665 | 89.62 |
| Hybrid RRF (Visual+BM25 0.4/0.6) | 0.740 | 0.958 | 0.979 | 0.845 | 0.874 | 93.14 |

Full analysis, architecture flow diagram, dataset breakdown, conclusion, limitations, and future scope are available in `report/Multimodal_Hybrid_Document_Retrieval_Report.pdf`.
