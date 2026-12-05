# Multimodal Document RAG — Experimental Benchmark Report

- **Visual Engine**: `Multi-Crop Visual MaxSim (10-Crop CLIP-ViT-B/32, Pure Image)` (0% OCR / Pure Page Images)
- **Corpus**: `11` unique PDFs, `71` rendered pages (`24` with embedded figures/charts, `9` image-only/scanned)
- **Compute Device**: `cpu` | **Multi-Vector Shape**: `(71, 10, 512)` | **Single-Vector Shape**: `(71, 512)`
- **Hybrid RRF (k=20)**: `0.4` Visual MaxSim / `0.6` BM25

### Split A: Lexical / Keyword Queries (62 Queries)

| Pipeline | R@1 | R@3 | R@5 | MRR | NDCG@5 | Mean (ms) | P50 (ms) | P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 Lexical Only (Robertson 2009) | 0.887 | 1.000 | 1.000 | 0.944 | 0.958 | 0.31 | 0.29 | 0.38 |
| Global Single-Vec CLIP (Radford 2021) | 0.129 | 0.242 | 0.290 | 0.186 | 0.212 | 82.27 | 82.14 | 100.38 |
| ViT-49 Patch CLIP MaxSim (7x7 Patches) | 0.016 | 0.113 | 0.129 | 0.060 | 0.077 | 93.81 | 92.99 | 107.46 |
| Multi-Crop CLIP MaxSim (Pure Image) | 0.452 | 0.790 | 0.855 | 0.614 | 0.675 | 86.78 | 87.38 | 96.21 |
| Hybrid RRF (Visual+BM25 0.4/0.6) | 0.790 | 0.968 | 0.984 | 0.877 | 0.904 | 87.70 | 86.26 | 98.22 |

### Split B: Semantic & Visual-Document Queries (34 Queries)

| Pipeline | R@1 | R@3 | R@5 | MRR | NDCG@5 | Mean (ms) | P50 (ms) | P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 Lexical Only (Robertson 2009) | 0.824 | 0.971 | 1.000 | 0.898 | 0.912 | 0.59 | 0.55 | 0.93 |
| Global Single-Vec CLIP (Radford 2021) | 0.324 | 0.382 | 0.471 | 0.369 | 0.366 | 108.94 | 108.27 | 125.26 |
| ViT-49 Patch CLIP MaxSim (7x7 Patches) | 0.059 | 0.147 | 0.147 | 0.093 | 0.101 | 122.08 | 123.25 | 137.88 |
| Multi-Crop CLIP MaxSim (Pure Image) | 0.529 | 0.735 | 0.824 | 0.637 | 0.647 | 115.19 | 115.31 | 132.86 |
| Hybrid RRF (Visual+BM25 0.4/0.6) | 0.647 | 0.941 | 0.971 | 0.787 | 0.820 | 116.07 | 117.46 | 132.28 |

### Combined Overall Benchmark (96 Queries)

| Pipeline | R@1 | R@3 | R@5 | MRR | NDCG@5 | Mean (ms) | P50 (ms) | P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 Lexical Only (Robertson 2009) | 0.865 | 0.990 | 1.000 | 0.927 | 0.942 | 0.39 | 0.35 | 0.51 |
| Global Single-Vec CLIP (Radford 2021) | 0.198 | 0.292 | 0.354 | 0.251 | 0.267 | 87.63 | 82.11 | 119.32 |
| ViT-49 Patch CLIP MaxSim (7x7 Patches) | 0.031 | 0.125 | 0.135 | 0.072 | 0.086 | 102.75 | 97.16 | 134.10 |
| Multi-Crop CLIP MaxSim (Pure Image) | 0.479 | 0.771 | 0.844 | 0.622 | 0.665 | 96.23 | 89.62 | 127.26 |
| Hybrid RRF (Visual+BM25 0.4/0.6) | 0.740 | 0.958 | 0.979 | 0.845 | 0.874 | 100.51 | 93.14 | 130.23 |
