"""
================================================================================
Multimodal Hybrid Document Retrieval System
================================================================================
Self-contained implementation of Pure-Image Visual Late-Interaction and
Multimodal Hybrid Retrieval-Augmented Generation (RAG).

Architecture:
  1. Pure-Image Multi-Crop Visual Late Interaction (Zero OCR):
       - Extracts 1 Global + 3x3 Overlapping High-Res Visual Crops (10 regions/page)
       - Encodes pixels via CLIP ViT-B/32 (or ColPali-v1.2 on CUDA)
       - Computes MaxSim late interaction in Qdrant:
             S(q, d) = sum_i max_j (q_i · v_j^T)
  2. Global Single-Vector CLIP Baseline (Radford et al., 2021)
  3. BM25Okapi Lexical Baseline (Robertson & Zaragoza, 2009)
  4. Hybrid Reciprocal Rank Fusion (Cormack et al., 2009)
  5. Query-Dependent 3x3 Spatial Patch Relevance Heatmap Overlay
  6. Grounded Answer Generation (VLM or Extractive Grounding)
  7. Two-Tier Retrieval Evaluation Benchmark (11 PDFs, 71 Pages, 96 Queries)

Usage:
  python code/main_rag_standalone.py
  python code/main_rag_standalone.py --pdf-dir ./data --max-docs 11 --max-pages 7
  python code/main_rag_standalone.py --query "How does ColPali simplify document retrieval?"
  python code/main_rag_standalone.py --use-colpali
================================================================================
"""

from __future__ import annotations

import argparse
import base64
import math
import os
import re
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

try:
    import pymupdf as fitz  # PyMuPDF
except ImportError:
    import fitz  # PyMuPDF fallback

import numpy as np
import torch
from PIL import Image
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi
from transformers import CLIPModel, CLIPProcessor

# Optional VLM client
try:
    import openai
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

# Optional heatmap rendering
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib as mpl
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ==============================================================================
# 1. DATA STRUCTURES
# ==============================================================================

@dataclass
class PageRecord:
    """Represents a single rendered PDF page."""
    doc_id: str
    doc_name: str
    page_number: int
    total_pages: int
    image_path: Path
    extracted_text: str
    clean_text: str = ""
    has_embedded_images: int = 0


@dataclass
class RetrievalResult:
    """Represents a single retrieved page with component and fused scores."""
    doc_id: str
    doc_name: str
    page_number: int
    visual_score: float
    lexical_score: float
    fused_score: float
    image_path: str
    extracted_text: str


@dataclass
class EvalQueryItem:
    """Ground-truth benchmark item supporting one or more valid target pages."""
    query: str
    targets: Set[Tuple[str, int]]


# ==============================================================================
# 2. UNIQUE DOCUMENT DISCOVERY & DEMO CHART/FLOW PDF GENERATOR
# ==============================================================================

def canonical_doc_name(filename: str) -> str:
    """Strips OS copy suffixes like ' (1)', ' (1) (1)' to detect duplicate files."""
    stem = Path(filename).stem
    clean_stem = re.sub(r"(\s*\(\d+\))+$", "", stem).strip()
    return f"{clean_stem}{Path(filename).suffix}".lower()


def discover_unique_pdfs(pdf_dir: Path, max_docs: int = 12) -> List[Path]:
    """
    Selects unique, content-rich PDFs from pdf_dir:
      - Filters out Turnitin receipts and personal resumes
      - Deduplicates copy variants (prefers original clean filename)
    """
    if not pdf_dir.exists():
        return []

    all_pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not all_pdfs:
        return []

    substantive = [
        p for p in all_pdfs
        if not p.name.lower().startswith("receipt_")
        and "resume" not in p.name.lower()
    ]
    candidates = substantive if substantive else all_pdfs

    by_canonical: Dict[str, Path] = {}
    for p in candidates:
        key = canonical_doc_name(p.name)
        if key not in by_canonical or len(p.name) < len(by_canonical[key].name):
            by_canonical[key] = p

    return sorted(by_canonical.values(), key=lambda x: x.name.lower())[:max_docs]


def create_demo_pdfs(output_dir: Path) -> List[Path]:
    """Creates sample PDFs with vector bar charts & flowcharts if --pdf-dir is empty."""
    output_dir.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []

    fin_path = output_dir / "financial_report_charts_demo.pdf"
    if not fin_path.exists():
        doc = fitz.open()
        p1 = doc.new_page(width=595, height=842)
        p1.insert_text((50, 60), "Annual Financial Overview 2025 — Revenue & Margin", fontsize=15)
        p1.insert_textbox(
            fitz.Rect(50, 90, 545, 200),
            "Total revenue reached $412.8 million in FY2025, representing an 18.4% year-over-year "
            "increase driven by enterprise cloud subscriptions. Gross margin improved to 71.2%.",
            fontsize=11,
        )
        bars = [("Q1", 82), ("Q2", 95), ("Q3", 110), ("Q4", 125.8)]
        base_y = 420
        for idx, (lbl, val) in enumerate(bars):
            x0 = 90 + idx * 105
            h = val * 1.2
            p1.draw_rect(fitz.Rect(x0, base_y - h, x0 + 55, base_y), color=(0.15, 0.35, 0.7), fill=(0.25, 0.5, 0.85))
            p1.insert_text((x0 + 12, base_y + 18), lbl, fontsize=10)
            p1.insert_text((x0 + 8, base_y - h - 8), f"${val}M", fontsize=9)
        p1.draw_line((70, base_y), (510, base_y), color=(0, 0, 0), width=1.2)
        doc.save(str(fin_path))
        doc.close()
    created.append(fin_path)
    return created


def remove_repeating_headers_footers(pages: List[PageRecord]) -> None:
    """Filters repeating running headers/footers for cleaner BM25 indexing."""
    by_doc: Dict[str, List[PageRecord]] = {}
    for p in pages:
        by_doc.setdefault(p.doc_id, []).append(p)

    for doc_pages in by_doc.values():
        if len(doc_pages) < 3:
            for p in doc_pages:
                p.clean_text = p.extracted_text
            continue

        line_counts: Counter[str] = Counter()
        for p in doc_pages:
            seen = set()
            for ln in p.extracted_text.splitlines():
                norm = re.sub(r"\s+", " ", ln.strip().lower())
                if norm and len(norm) < 140:
                    seen.add(norm)
            for ln in seen:
                line_counts[ln] += 1

        threshold = max(3, int(len(doc_pages) * 0.45))
        boilerplate = {ln for ln, cnt in line_counts.items() if cnt >= threshold}

        for p in doc_pages:
            kept = [
                ln for ln in p.extracted_text.splitlines()
                if re.sub(r"\s+", " ", ln.strip().lower()) not in boilerplate
            ]
            p.clean_text = "\n".join(kept).strip() or p.extracted_text


def ingest_pdfs(
    pdf_paths: List[Path],
    render_dir: Path,
    dpi: int = 150,
    max_pages_per_doc: int = 7,
) -> List[PageRecord]:
    """Renders PDF pages to high-res PNGs and extracts text for BM25 baseline."""
    render_dir.mkdir(parents=True, exist_ok=True)
    records: List[PageRecord] = []
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    for pdf_path in pdf_paths:
        doc_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, pdf_path.name))
        doc_render_dir = render_dir / doc_id
        doc_render_dir.mkdir(parents=True, exist_ok=True)

        try:
            doc = fitz.open(str(pdf_path))
        except Exception as e:
            print(f"[WARN] Skipping unreadable PDF {pdf_path.name}: {e}")
            continue

        total_pages = min(len(doc), max_pages_per_doc)
        for page_idx in range(total_pages):
            page = doc[page_idx]
            page_num = page_idx + 1
            img_path = doc_render_dir / f"page_{page_num:04d}.png"
            if not img_path.exists():
                pix = page.get_pixmap(matrix=matrix)
                pix.save(str(img_path))

            text = page.get_text("text") or ""
            img_count = len(page.get_images())
            records.append(
                PageRecord(
                    doc_id=doc_id,
                    doc_name=pdf_path.name,
                    page_number=page_num,
                    total_pages=len(doc),
                    image_path=img_path,
                    extracted_text=text.strip(),
                    has_embedded_images=img_count,
                )
            )
        doc.close()

    remove_repeating_headers_footers(records)
    return records


# ==============================================================================
# 3. LEXICAL BASELINE (BM25Okapi — Robertson & Zaragoza, 2009)
# ==============================================================================

GENERAL_STOPWORDS = {
    "the", "is", "at", "which", "on", "in", "a", "an", "and", "or", "to",
    "for", "of", "with", "by", "as", "this", "that", "these", "those", "from",
    "it", "its", "they", "their", "we", "our", "be", "was", "were", "has",
    "have", "had", "are", "not", "but", "all", "any", "other", "such",
}


class StandaloneBM25:
    """Page-level BM25Okapi lexical retriever."""

    def __init__(self, pages: List[PageRecord]):
        self.pages = pages
        self.corpus_tokens = [self.tokenize(p.clean_text or p.extracted_text) for p in pages]
        self.bm25 = BM25Okapi(self.corpus_tokens) if self.corpus_tokens else None

    @staticmethod
    def tokenize(text: str) -> List[str]:
        clean = re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())
        return [t for t in clean.split() if t and t not in GENERAL_STOPWORDS]

    def search(self, query: str, top_k: int = 5) -> List[Tuple[PageRecord, float]]:
        if not self.bm25 or not self.pages:
            return []
        q_tokens = self.tokenize(query)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        ranked_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score > 0:
                results.append((self.pages[idx], score))
        return results


# ==============================================================================
# 4. PURE-IMAGE VISUAL MULTI-VECTOR EMBEDDER (ZERO OCR / ZERO TEXT EXTRACTION)
# ==============================================================================

class PureImageVisionEmbedder:
    """
    Pure Image-Based Visual Document Embedder (0% OCR / 0% extracted_text).

    Modes:
      - `colpali`: Full `vidore/colpali-v1.2` on CUDA (--use-colpali)
      - `multicrop_clip`: Multi-Scale Tiled CLIP-ViT-B/32 (1 Global + 3x3 Overlapping
        High-Res Visual Crops = 10 visual regions x 512 dims per page) on CPU/CUDA.
        Also provides Global Single-Vector [1, 512] embeddings (index 0) for ablation!
    """

    def __init__(self, use_colpali: bool = False, colpali_name: str = "vidore/colpali-v1.2"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.engine_type = "multicrop_clip"
        self.mode_label = "Multi-Crop Visual MaxSim (10-Crop CLIP-ViT-B/32, Pure Image)"
        self.short_label = "Multi-Crop CLIP MaxSim"
        self.embedding_dim = 512
        self.model = None
        self.processor = None

        if use_colpali:
            if self.device != "cuda":
                print("[INFO] --use-colpali requires CUDA; using pure-image CLIP-ViT-B/32 (49-Patch & 10-Crop) on CPU.")
            else:
                try:
                    from transformers import ColPaliForRetrieval, ColPaliProcessor
                    self.model = ColPaliForRetrieval.from_pretrained(colpali_name, torch_dtype=torch.bfloat16).to(self.device).eval()
                    self.processor = ColPaliProcessor.from_pretrained(colpali_name)
                    self.engine_type = "colpali"
                    self.mode_label = "ColPali-v1.2 Visual MaxSim (CUDA, Pure Image)"
                    self.short_label = "ColPali MaxSim (CUDA)"
                    dummy = self._colpali_embed_images([Image.new("RGB", (224, 224), "white")])
                    self.embedding_dim = dummy.shape[-1]
                    return
                except Exception as e:
                    print(f"[INFO] Native ColPali not loaded ({e}); using pure-image CLIP-ViT-B/32.")

        clip_name = "openai/clip-vit-base-patch32"
        try:
            self.model = CLIPModel.from_pretrained(clip_name, local_files_only=True).to(self.device).eval()
            self.processor = CLIPProcessor.from_pretrained(clip_name, local_files_only=True)
        except Exception:
            self.model = CLIPModel.from_pretrained(clip_name).to(self.device).eval()
            self.processor = CLIPProcessor.from_pretrained(clip_name)

    @property
    def default_weights(self) -> Tuple[float, float]:
        if self.engine_type == "colpali":
            return 0.7, 0.3
        # Pure-image Multi-Crop CLIP + BM25 balanced/lexical-assisted default
        return 0.4, 0.6

    @staticmethod
    def _extract_multiscale_crops(image: Image.Image) -> List[Image.Image]:
        """
        Extracts 10 pure-image views from a rendered PDF page:
          - View 0: Full Global Page Image
          - Views 1..9: 3x3 overlapping high-resolution crops (with 15% overlap
            so charts, headings, and table rows spanning boundaries stay intact).
        """
        w, h = image.size
        crops: List[Image.Image] = [image]
        grid = 3
        overlap = 0.15
        cell_w = w / grid
        cell_h = h / grid
        pad_w = cell_w * overlap
        pad_h = cell_h * overlap

        for r in range(grid):
            for c in range(grid):
                x0 = max(0, int(c * cell_w - pad_w))
                y0 = max(0, int(r * cell_h - pad_h))
                x1 = min(w, int((c + 1) * cell_w + pad_w))
                y1 = min(h, int((r + 1) * cell_h + pad_h))
                crops.append(image.crop((x0, y0, x1, y1)))
        return crops

    @torch.inference_mode()
    def _colpali_embed_images(self, images: List[Image.Image]) -> torch.Tensor:
        inputs = self.processor.process_images(images).to(self.device)
        outputs = self.model(**inputs)
        emb = outputs if isinstance(outputs, torch.Tensor) else outputs.get("embeddings", outputs[0])
        return torch.nn.functional.normalize(emb.cpu().float(), dim=-1)

    @torch.inference_mode()
    def embed_vit_patches(self, pages: List[PageRecord], cache_path: Optional[Path] = None) -> torch.Tensor:
        """
        Extracts CLIP ViT-B/32 internal 7x7 = 49 spatial patch tokens ([N, 49, 512])
        projected into the shared Vision-Language space for fine-grained patch MaxSim.
        """
        if self.engine_type == "colpali":
            return self.embed_pages(pages, cache_path=cache_path)

        cache: Dict[str, torch.Tensor] = {}
        if cache_path and cache_path.exists():
            try:
                cache = torch.load(str(cache_path), map_location="cpu", weights_only=True)
            except Exception:
                cache = {}

        patch_tensors: List[torch.Tensor] = []
        updated = False
        for page in pages:
            key = f"{page.doc_id}:{page.page_number}:vit49"
            if key in cache:
                patch_tensors.append(cache[key])
                continue
            img = Image.open(page.image_path).convert("RGB")
            inputs = self.processor(images=[img], return_tensors="pt").to(self.device)
            v_out = self.model.vision_model(pixel_values=inputs["pixel_values"])
            # Drop CLS token (index 0), keep 7x7 = 49 spatial patch tokens
            raw_patches = v_out.last_hidden_state[:, 1:, :]
            proj = self.model.visual_projection(self.model.vision_model.post_layernorm(raw_patches))
            normed = torch.nn.functional.normalize(proj.squeeze(0).cpu().float(), dim=-1)  # [49, 512]
            cache[key] = normed
            patch_tensors.append(normed)
            updated = True

        if updated and cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(cache, str(cache_path))

        return torch.stack(patch_tensors, dim=0)

    @torch.inference_mode()
    def embed_pages(self, pages: List[PageRecord], cache_path: Optional[Path] = None) -> torch.Tensor:
        """
        Encodes rendered page PNGs into [N, 10, 512] L2-normalized multi-vector tensors
        (or ColPali patch tensors on CUDA), with disk caching for instant re-runs.
        """
        if self.engine_type == "colpali":
            pil_images = [Image.open(p.image_path).convert("RGB") for p in pages]
            return self._colpali_embed_images(pil_images)

        cache: Dict[str, torch.Tensor] = {}
        if cache_path and cache_path.exists():
            try:
                cache = torch.load(str(cache_path), map_location="cpu", weights_only=True)
            except Exception:
                cache = {}

        page_tensors: List[torch.Tensor] = []
        updated = False

        for idx, page in enumerate(pages):
            key = f"{page.doc_id}:{page.page_number}:{self.engine_type}"
            if key in cache:
                page_tensors.append(cache[key])
                continue

            img = Image.open(page.image_path).convert("RGB")
            crops = self._extract_multiscale_crops(img)  # 10 images
            inputs = self.processor(images=crops, return_tensors="pt").to(self.device)
            out = self.model.get_image_features(**inputs)
            feats = out.pooler_output if hasattr(out, "pooler_output") else out
            feats = torch.nn.functional.normalize(feats.cpu().float(), dim=-1)  # [10, 512]
            cache[key] = feats
            page_tensors.append(feats)
            updated = True

            if (idx + 1) % 10 == 0 or (idx + 1) == len(pages):
                print(f"      Encoded {idx + 1}/{len(pages)} pure page images via CLIP-ViT-B/32...")

        if updated and cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(cache, str(cache_path))

        return torch.stack(page_tensors, dim=0)  # [N, 10, 512]

    @torch.inference_mode()
    def embed_query(self, query: str) -> torch.Tensor:
        """
        Encodes a query into multi-vector text embeddings [1, M, 512]
        (full query + key phrases) in the CLIP Vision-Language space.
        """
        if self.engine_type == "colpali":
            inputs = self.processor.process_queries([query]).to(self.device)
            outputs = self.model(**inputs)
            emb = outputs if isinstance(outputs, torch.Tensor) else outputs.get("embeddings", outputs[0])
            return torch.nn.functional.normalize(emb.cpu().float(), dim=-1)

        # Construct multi-vector query views: full question + meaningful content terms
        terms = [t for t in re.findall(r"[A-Za-z0-9\-]+", query) if len(t) > 3 and t.lower() not in GENERAL_STOPWORDS]
        # Build sliding 2-word phrases + full query (capped at 6 sub-queries for fast CLIP encoding)
        phrases = [query]
        for i in range(len(terms) - 1):
            phrases.append(f"{terms[i]} {terms[i + 1]}")
        if len(phrases) == 1 and terms:
            phrases.extend(terms[:4])
        query_units = phrases[:6]

        inputs = self.processor(text=query_units, padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
        out = self.model.get_text_features(**inputs)
        feats = out.pooler_output if hasattr(out, "pooler_output") else out
        feats = torch.nn.functional.normalize(feats.cpu().float(), dim=-1)
        return feats.unsqueeze(0)  # [1, M, 512]


# ==============================================================================
# 5. QDRANT VECTOR STORES (SINGLE-VECTOR BASELINE & MULTI-VECTOR MAXSIM)
# ==============================================================================

class StandaloneQdrantStore:
    """In-memory Qdrant store supporting both Single-Vector Cosine & Multi-Vector MaxSim."""

    def __init__(self, embedding_dim: int, collection_name: str, multivector: bool = True):
        self.client = QdrantClient(":memory:")
        self.collection_name = collection_name
        mv_cfg = (
            models.MultiVectorConfig(comparator=models.MultiVectorComparator.MAX_SIM)
            if multivector
            else None
        )
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=embedding_dim,
                distance=models.Distance.COSINE,
                multivector_config=mv_cfg,
            ),
        )

    def upsert_pages(self, pages: List[PageRecord], embeddings: torch.Tensor) -> None:
        points = []
        for idx, (page, emb) in enumerate(zip(pages, embeddings)):
            points.append(
                models.PointStruct(
                    id=idx + 1,
                    vector=emb.tolist(),
                    payload={
                        "doc_id": page.doc_id,
                        "doc_name": page.doc_name,
                        "page_number": page.page_number,
                        "total_pages": page.total_pages,
                        "image_path": str(page.image_path),
                        "extracted_text": page.extracted_text[:2000],
                    },
                )
            )
        self.client.upsert(collection_name=self.collection_name, points=points)

    def count_points(self) -> int:
        return int(self.client.count(collection_name=self.collection_name).count)

    def search(self, query_embedding, top_k: int = 5) -> List[Tuple[Dict, float]]:
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=top_k,
            with_payload=True,
        )
        return [(pt.payload, float(pt.score)) for pt in response.points]


def compute_patch_relevance_heatmap(
    query_vecs: torch.Tensor,
    page_vecs: torch.Tensor,
    image_path: Path,
    output_path: Optional[Path] = None,
) -> np.ndarray:
    """
    Computes ColBERT-style per-patch relevance:
        relevance_j = max_i (q_i · v_j^T)
    Uses the 3x3 spatial visual crop vectors (indices 1..9) to build a 3x3
    heatmap overlay (or sqrt(N)xsqrt(N) for ColPali).
    """
    if query_vecs.dim() == 3:
        query_vecs = query_vecs.squeeze(0)
    if page_vecs.dim() == 3:
        page_vecs = page_vecs.squeeze(0)

    # If 10 vectors (1 global + 9 spatial crops), use the 9 spatial crops for 3x3 heatmap
    spatial_vecs = page_vecs[1:10] if page_vecs.shape[0] == 10 else page_vecs
    q_norm = torch.nn.functional.normalize(query_vecs.float(), dim=-1)
    d_norm = torch.nn.functional.normalize(spatial_vecs.float(), dim=-1)
    sim_matrix = torch.matmul(q_norm, d_norm.T)
    patch_scores = sim_matrix.max(dim=0).values.cpu().numpy()

    side = int(math.sqrt(len(patch_scores)))
    grid = patch_scores[: side * side].reshape(side, side)
    rmin, rmax = float(grid.min()), float(grid.max())
    norm_grid = (grid - rmin) / (rmax - rmin) if rmax > rmin else np.zeros_like(grid)

    if output_path and HAS_MPL and image_path.exists():
        orig = Image.open(image_path).convert("RGB")
        cmap = mpl.colormaps["jet"]
        hm_rgba = (cmap(norm_grid) * 255).astype(np.uint8)
        hm_img = Image.fromarray(hm_rgba, "RGBA").resize(orig.size, Image.Resampling.BILINEAR)
        r, g, b, a = hm_img.split()
        a = a.point(lambda x: int(x * 0.38))
        overlay = Image.alpha_composite(orig.convert("RGBA"), Image.merge("RGBA", (r, g, b, a))).convert("RGB")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        overlay.save(str(output_path))

    return norm_grid


# ==============================================================================
# 6. RETRIEVAL PIPELINES (SINGLE-VEC, MULTI-CROP MAXSIM, HYBRID RRF)
# ==============================================================================

class HybridRetriever:
    """Orchestrates BM25, Global Single-Vec CLIP, ViT-49 Patch MaxSim, Multi-Crop MaxSim, and Hybrid RRF."""

    def __init__(
        self,
        bm25: StandaloneBM25,
        qdrant_single: StandaloneQdrantStore,
        qdrant_vit_patches: StandaloneQdrantStore,
        qdrant_multivec: StandaloneQdrantStore,
        embedder: PureImageVisionEmbedder,
        rrf_k: int = 20,
    ):
        self.bm25 = bm25
        self.qdrant_single = qdrant_single
        self.qdrant_vit_patches = qdrant_vit_patches
        self.qdrant_multivec = qdrant_multivec
        self.embedder = embedder
        self.rrf_k = rrf_k

    def retrieve_bm25(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        hits = self.bm25.search(query, top_k=top_k)
        return [
            RetrievalResult(
                doc_id=p.doc_id,
                doc_name=p.doc_name,
                page_number=p.page_number,
                visual_score=0.0,
                lexical_score=score,
                fused_score=score,
                image_path=str(p.image_path),
                extracted_text=p.extracted_text,
            )
            for p, score in hits
        ]

    def retrieve_single_vector(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        q_emb = self.embedder.embed_query(query).squeeze(0)[0].tolist()  # Global query vector
        hits = self.qdrant_single.search(q_emb, top_k=top_k)
        return [
            RetrievalResult(
                doc_id=pl["doc_id"],
                doc_name=pl["doc_name"],
                page_number=pl["page_number"],
                visual_score=score,
                lexical_score=0.0,
                fused_score=score,
                image_path=pl["image_path"],
                extracted_text=pl["extracted_text"],
            )
            for pl, score in hits
        ]

    def retrieve_vit_patches(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        q_emb = self.embedder.embed_query(query).squeeze(0).tolist()
        hits = self.qdrant_vit_patches.search(q_emb, top_k=top_k)
        return [
            RetrievalResult(
                doc_id=pl["doc_id"],
                doc_name=pl["doc_name"],
                page_number=pl["page_number"],
                visual_score=score,
                lexical_score=0.0,
                fused_score=score,
                image_path=pl["image_path"],
                extracted_text=pl["extracted_text"],
            )
            for pl, score in hits
        ]

    def retrieve_maxsim(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        q_emb = self.embedder.embed_query(query).squeeze(0).tolist()
        hits = self.qdrant_multivec.search(q_emb, top_k=top_k)
        return [
            RetrievalResult(
                doc_id=pl["doc_id"],
                doc_name=pl["doc_name"],
                page_number=pl["page_number"],
                visual_score=score,
                lexical_score=0.0,
                fused_score=score,
                image_path=pl["image_path"],
                extracted_text=pl["extracted_text"],
            )
            for pl, score in hits
        ]

    def retrieve_hybrid(
        self,
        query: str,
        top_k: int = 5,
        maxsim_weight: float = 0.4,
        bm25_weight: float = 0.6,
        rrf_k_override: Optional[int] = None,
    ) -> List[RetrievalResult]:
        k = rrf_k_override if rrf_k_override is not None else self.rrf_k
        fetch_k = max(top_k * 6, 30)
        bm25_hits = self.bm25.search(query, top_k=fetch_k)

        q_emb = self.embedder.embed_query(query).squeeze(0).tolist()
        maxsim_hits = self.qdrant_multivec.search(q_emb, top_k=fetch_k)

        meta: Dict[Tuple[str, int], Dict] = {}
        rrf_scores: Dict[Tuple[str, int], Dict[str, float]] = {}

        for rank, (page, score) in enumerate(bm25_hits, start=1):
            key = (page.doc_id, page.page_number)
            meta[key] = {
                "doc_id": page.doc_id,
                "doc_name": page.doc_name,
                "page_number": page.page_number,
                "image_path": str(page.image_path),
                "extracted_text": page.extracted_text,
                "lexical_score": score,
                "visual_score": 0.0,
            }
            rrf_scores.setdefault(key, {"lex": 0.0, "maxsim": 0.0})
            rrf_scores[key]["lex"] = 1.0 / (k + rank)

        for rank, (pl, score) in enumerate(maxsim_hits, start=1):
            key = (pl["doc_id"], pl["page_number"])
            if key not in meta:
                meta[key] = {
                    "doc_id": pl["doc_id"],
                    "doc_name": pl["doc_name"],
                    "page_number": pl["page_number"],
                    "image_path": pl["image_path"],
                    "extracted_text": pl["extracted_text"],
                    "lexical_score": 0.0,
                    "visual_score": score,
                }
            else:
                meta[key]["visual_score"] = score
            rrf_scores.setdefault(key, {"lex": 0.0, "maxsim": 0.0})
            rrf_scores[key]["maxsim"] = 1.0 / (k + rank)

        results = []
        for key, s in rrf_scores.items():
            m = meta[key]
            fused = (maxsim_weight * s["maxsim"]) + (bm25_weight * s["lex"])
            results.append(
                RetrievalResult(
                    doc_id=m["doc_id"],
                    doc_name=m["doc_name"],
                    page_number=m["page_number"],
                    visual_score=m["visual_score"],
                    lexical_score=m["lexical_score"],
                    fused_score=fused,
                    image_path=m["image_path"],
                    extracted_text=m["extracted_text"],
                )
            )

        results.sort(key=lambda x: x.fused_score, reverse=True)
        return results[:top_k]


# ==============================================================================
# 7. GROUNDED ANSWER GENERATOR (VLM + EXTRACTIVE FALLBACK)
# ==============================================================================

def generate_grounded_answer(query: str, evidence: List[RetrievalResult]) -> Tuple[str, str]:
    if not evidence:
        return "Insufficient evidence in indexed documents to answer this query.", "none"

    vlm_endpoint = os.getenv("VLM_ENDPOINT", "http://localhost:11434/v1")
    vlm_model = os.getenv("VLM_MODEL", "llava")
    vlm_key = os.getenv("VLM_API_KEY", "not-needed")

    if HAS_OPENAI:
        try:
            client = openai.OpenAI(base_url=vlm_endpoint, api_key=vlm_key, timeout=2.0)
            client.models.list()
            content = [{"type": "text", "text": f"Question: {query}\n\nEvidence:\n"}]
            for ev in evidence[:3]:
                content.append({
                    "type": "text",
                    "text": f"--- {ev.doc_name} (Page {ev.page_number}) ---\n{ev.extracted_text[:1000]}\n",
                })
                img_p = Path(ev.image_path)
                if img_p.exists():
                    b64 = base64.b64encode(img_p.read_bytes()).decode("utf-8")
                    content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
            resp = client.chat.completions.create(
                model=vlm_model,
                messages=[
                    {"role": "system", "content": "Answer concisely using ONLY the provided evidence."},
                    {"role": "user", "content": content},
                ],
                timeout=30.0,
            )
            ans = (resp.choices[0].message.content or "").strip()
            if ans:
                return ans, f"VLM ({vlm_model})"
        except Exception:
            pass

    q_terms = set(re.findall(r"\w+", query.lower())) - GENERAL_STOPWORDS
    scored_sentences = []
    for ev in evidence[:3]:
        for sent in re.split(r"[.\n]+", ev.extracted_text):
            sent = sent.strip()
            if len(sent) < 25:
                continue
            overlap = sum(1 for t in q_terms if t in sent.lower())
            if overlap > 0:
                scored_sentences.append((overlap, sent))

    scored_sentences.sort(key=lambda x: x[0], reverse=True)
    if scored_sentences:
        unique = []
        for _, s in scored_sentences:
            if s not in unique:
                unique.append(s)
            if len(unique) == 3:
                break
        return ". ".join(unique) + ".", "Extractive Grounding (Offline VLM Fallback)"

    top = evidence[0]
    if top.extracted_text:
        return (top.extracted_text[:300].replace("\n", " ") + "..."), "Extractive Snippet (Offline VLM Fallback)"
    return (
        f"Visual match retrieved from scanned/image-only page [{top.doc_name}, Page {top.page_number}]. "
        "Inspect the rendered page and patch heatmap.",
        "Pure Visual Grounding",
    )


# ==============================================================================
# 8. LARGE-SCALE TWO-TIER IEEE BENCHMARK (11 DOCS, ~90+ QUERIES)
# ==============================================================================

def build_lexical_split(pages: List[PageRecord]) -> List[EvalQueryItem]:
    """Split A: Keyword queries across all text-bearing pages."""
    items: List[EvalQueryItem] = []
    for page in pages:
        src = page.clean_text or page.extracted_text
        words = [
            w for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]{4,}", src)
            if w.lower() not in GENERAL_STOPWORDS
        ]
        if len(words) >= 4:
            unique_words = list(dict.fromkeys(words[:14]))[:5]
            items.append(
                EvalQueryItem(
                    query=" ".join(unique_words),
                    targets={(page.doc_id, page.page_number)},
                )
            )
    return items


def build_semantic_split(pages: List[PageRecord]) -> List[EvalQueryItem]:
    """Split B: 30+ verified natural-language conceptual & visual-document queries."""
    lookup: Dict[Tuple[str, int], str] = {
        (p.doc_name, p.page_number): p.doc_id for p in pages
    }

    specs: List[Tuple[str, List[Tuple[str, int]]]] = [
        # Apple 10-K 2023
        ("Apple Inc SEC Form 10-K annual report cover filing for fiscal year 2023", [("Apple_10K_2023.pdf", 1)]),
        ("Apple Form 10-K table of contents listing business, risk factors, and properties", [("Apple_10K_2023.pdf", 3)]),
        ("Forward-looking statements and Private Securities Litigation Reform Act risks", [("Apple_10K_2023.pdf", 4)]),
        ("Apple advertising services, third-party licensing, and AppleCare support offerings", [("Apple_10K_2023.pdf", 5)]),
        ("Competition and timely introduction of innovative new products and technologies", [("Apple_10K_2023.pdf", 6)]),
        # Federal Reserve Annual Report 2023
        ("110th Annual Report to Congress by the Board of Governors of the Federal Reserve System", [("Federal_Reserve_Annual_Report_2023.pdf", 1)]),
        ("Federal Reserve Annual Report table of contents and overview chapters", [("Federal_Reserve_Annual_Report_2023.pdf", 3)]),
        ("Board of Governors budgets and Federal Reserve Banks operating budgets", [("Federal_Reserve_Annual_Report_2023.pdf", 4)]),
        ("History of the Federal Reserve created by Congress in 1913 for financial stability", [("Federal_Reserve_Annual_Report_2023.pdf", 5)]),
        # ColPali 2024 Paper
        ("ColPali efficient document retrieval with vision language models ICLR 2025", [("ColPali_2024_Paper.pdf", 1)]),
        ("Figure 1 comparing ColPali retrieval latency and performance against standard pipelines", [("ColPali_2024_Paper.pdf", 2)]),
        ("Limitations of statistical text retrieval like TF-IDF and BM25 in OCR pipelines", [("ColPali_2024_Paper.pdf", 3)]),
        ("Introduction of the ViDoRe benchmark for evaluating visual document retrieval", [("ColPali_2024_Paper.pdf", 4)]),
        ("Industrial requirements for query latency and indexing throughput in document search", [("ColPali_2024_Paper.pdf", 5)]),
        ("Adapting vision-language models for late interaction architecture", [("ColPali_2024_Paper.pdf", 6)]),
        # ColBERT 2020 Paper
        ("ColBERT efficient passage search via contextualized late interaction over BERT", [("ColBERT_2020_Paper.pdf", 1)]),
        ("Architecture diagram comparing all-to-all interaction versus late interaction MaxSim", [("ColBERT_2020_Paper.pdf", 2)]),
        ("Leveraging ColBERT for re-ranking and full-collection vector similarity search", [("ColBERT_2020_Paper.pdf", 3)]),
        ("End-to-end differentiable MaxSim similarity equation over query and document tokens", [("ColBERT_2020_Paper.pdf", 5)]),
        # LLaVA 2023 Paper
        ("Visual instruction tuning for multimodal large language models LLaVA", [("LLaVA_2023_Paper.pdf", 1)]),
        ("GPT-4 generated multimodal instruction-following data with captions and reasoning", [("LLaVA_2023_Paper.pdf", 3), ("LLaVA_2023_Paper.pdf", 4)]),
        ("Visual reasoning example showing a man ironing clothes on the back of a moving vehicle", [("LLaVA_2023_Paper.pdf", 6)]),
        # RAG Lewis 2020 Paper
        ("Retrieval-augmented generation for knowledge-intensive NLP tasks", [("RAG_Lewis_2020_Paper.pdf", 1)]),
        ("Diagram of query encoder, MIPS retriever, and parametric seq2seq generator", [("RAG_Lewis_2020_Paper.pdf", 2)]),
        ("Table 1 open-domain QA test scores comparing RAG against closed-book T5", [("RAG_Lewis_2020_Paper.pdf", 6)]),
        # BrainPassword
        ("Brainwave electrical recordings verifying identity with deep metric learning", [("BrainPassword_202511048.pdf", 1), ("BrainPassword_202511048.pdf", 4)]),
        ("Transforming noisy raw EEG signals into spectrograms for convolutional neural networks", [("BrainPassword_202511048.pdf", 6), ("BrainPassword_202511048.pdf", 7)]),
        # Fuchs 2016
        ("Workflow automation for combined modeling of buildings and district energy systems", [("fuchs2016.pdf", 1), ("fuchs2016.pdf", 2)]),
        ("Automated district heating network modeling with Modelica uesmodels components", [("fuchs2016.pdf", 4)]),
        ("Primary energy demand reduction from building retrofits and heating curve optimization", [("fuchs2016.pdf", 6)]),
        # GeoAI
        ("Urban building energy modeling using geospatial features and machine learning", [("GeoAI_minor.pdf", 1), ("GeoAI_minor.pdf", 2)]),
        ("Building typology classification into residential, commercial, or mixed using Random Forest", [("GeoAI_minor.pdf", 4)]),
        ("Spatial energy heatmap of Sector 21 showing high and low electricity consumption", [("GeoAI_minor.pdf", 6)]),
        # SanskritNet
        ("End-to-end cross-lingual poetic style transfer web application for Sanskrit", [("SanskritNet33.pdf", 1)]),
    ]

    items: List[EvalQueryItem] = []
    for query, candidates in specs:
        valid_targets = {
            (lookup[(doc_name, pnum)], pnum)
            for doc_name, pnum in candidates
            if (doc_name, pnum) in lookup
        }
        if valid_targets:
            items.append(EvalQueryItem(query=query, targets=valid_targets))
    return items


def compute_ir_metrics(
    retrieved: List[Tuple[str, int]],
    targets: Set[Tuple[str, int]],
) -> Tuple[float, float, float, float, float]:
    r1 = 1.0 if any(item in targets for item in retrieved[:1]) else 0.0
    r3 = 1.0 if any(item in targets for item in retrieved[:3]) else 0.0
    r5 = 1.0 if any(item in targets for item in retrieved[:5]) else 0.0

    mrr = 0.0
    for idx, item in enumerate(retrieved[:5], start=1):
        if item in targets:
            mrr = 1.0 / idx
            break

    dcg = 0.0
    for idx, item in enumerate(retrieved[:5], start=1):
        if item in targets:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(targets), 5)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    ndcg5 = dcg / idcg if idcg > 0 else 0.0
    return r1, r3, r5, mrr, ndcg5


def evaluate_split(
    split_title: str,
    eval_items: List[EvalQueryItem],
    pipelines: List[Tuple[str, Callable[[str], List[RetrievalResult]]]],
) -> List[Dict]:
    rows: List[Dict] = []
    print("\n" + "=" * 112)
    print(f"{split_title} ({len(eval_items)} Queries)")
    print("=" * 112)
    header = (
        f"{'Pipeline':<44} | {'R@1':>6} | {'R@3':>6} | {'R@5':>6} | "
        f"{'MRR':>6} | {'NDCG@5':>6} | {'Mean(ms)':>8} | {'P50(ms)':>7} | {'P95(ms)':>7}"
    )
    print(header)
    print("-" * len(header))

    for name, fn in pipelines:
        r1s, r3s, r5s, mrrs, ndcgs, lats = [], [], [], [], [], []
        for item in eval_items:
            t0 = time.perf_counter()
            res = fn(item.query)
            lats.append((time.perf_counter() - t0) * 1000.0)

            ret_keys = [(r.doc_id, r.page_number) for r in res]
            r1, r3, r5, mrr, ndcg = compute_ir_metrics(ret_keys, item.targets)
            r1s.append(r1)
            r3s.append(r3)
            r5s.append(r5)
            mrrs.append(mrr)
            ndcgs.append(ndcg)

        arr = np.array(lats)
        row = {
            "pipeline": name,
            "r1": float(np.mean(r1s)),
            "r3": float(np.mean(r3s)),
            "r5": float(np.mean(r5s)),
            "mrr": float(np.mean(mrrs)),
            "ndcg5": float(np.mean(ndcgs)),
            "mean_ms": float(np.mean(arr)),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
        }
        rows.append(row)
        print(
            f"{row['pipeline']:<44} | "
            f"{row['r1']:>6.3f} | {row['r3']:>6.3f} | {row['r5']:>6.3f} | "
            f"{row['mrr']:>6.3f} | {row['ndcg5']:>6.3f} | "
            f"{row['mean_ms']:>8.2f} | {row['p50_ms']:>7.2f} | {row['p95_ms']:>7.2f}"
        )
    print("=" * 112)
    return rows


def format_markdown_table(title: str, count: int, rows: List[Dict]) -> str:
    lines = [
        f"### {title} ({count} Queries)",
        "",
        "| Pipeline | R@1 | R@3 | R@5 | MRR | NDCG@5 | Mean (ms) | P50 (ms) | P95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['pipeline']} | {r['r1']:.3f} | {r['r3']:.3f} | {r['r5']:.3f} | "
            f"{r['mrr']:.3f} | {r['ndcg5']:.3f} | {r['mean_ms']:.2f} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


# ==============================================================================
# 9. MAIN EXECUTION ENTRYPOINT
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Multimodal Hybrid Document Retrieval System & Benchmark")
    parser.add_argument("--pdf-dir", type=str, default=None, help="Directory containing PDF files (auto-detects ./data or ../data)")
    parser.add_argument("--max-docs", type=int, default=11, help="Max unique PDFs to index")
    parser.add_argument("--max-pages", type=int, default=7, help="Max pages per PDF")
    parser.add_argument("--query", type=str, default=None, help="Optional custom query")
    parser.add_argument("--top-k", type=int, default=3, help="Number of retrieved pages")
    parser.add_argument("--use-colpali", action="store_true", help="Use full HuggingFace ColPali on CUDA")
    parser.add_argument("--maxsim-weight", type=float, default=None, help="Override Hybrid RRF MaxSim weight")
    parser.add_argument("--bm25-weight", type=float, default=None, help="Override Hybrid RRF BM25 weight")
    args = parser.parse_args()

    work_dir = Path("./standalone_output")
    if args.pdf_dir:
        pdf_dir = Path(args.pdf_dir)
    elif Path("./data").exists():
        pdf_dir = Path("./data")
    elif Path("../data").exists():
        pdf_dir = Path("../data")
    else:
        pdf_dir = Path("./data/raw_uploads")

    print("\n[1/5] Discovering Unique Substantive PDFs...")
    pdf_files = discover_unique_pdfs(pdf_dir, max_docs=args.max_docs)
    if not pdf_files:
        print(f"      No PDFs found in '{pdf_dir}'. Generating demo PDFs...")
        pdf_files = create_demo_pdfs(work_dir / "demo_pdfs")
    print(f"      Selected {len(pdf_files)} unique PDF(s): {[p.name for p in pdf_files]}")

    print("\n[2/5] Rendering PDF Pages to High-Res Images...")
    t_ing = time.perf_counter()
    pages = ingest_pdfs(pdf_files, work_dir / "page_renders", dpi=150, max_pages_per_doc=args.max_pages)
    img_pages = sum(1 for p in pages if p.has_embedded_images > 0)
    scanned_pages = sum(1 for p in pages if not p.extracted_text)
    print(
        f"      Rendered {len(pages)} pages ({img_pages} with embedded figures/charts, "
        f"{scanned_pages} image-only/scanned) in {(time.perf_counter() - t_ing):.2f}s"
    )

    print("\n[3/5] Encoding Pure Page Images & Building Qdrant Indexes...")
    t_idx = time.perf_counter()
    embedder = PureImageVisionEmbedder(use_colpali=False)
    page_embeddings = embedder.embed_pages(pages, cache_path=work_dir / "clip_multicrop_cache.pt")
    vit_patch_embeddings = embedder.embed_vit_patches(pages, cache_path=work_dir / "clip_vit49_cache.pt")
    global_embeddings = page_embeddings[:, 0, :]  # View 0 = Global full-page vector

    bm25 = StandaloneBM25(pages)
    qdrant_single = StandaloneQdrantStore(embedding_dim=embedder.embedding_dim, collection_name="rag_single", multivector=False)
    qdrant_single.upsert_pages(pages, global_embeddings)

    qdrant_vit_patches = StandaloneQdrantStore(embedding_dim=embedder.embedding_dim, collection_name="rag_vit49", multivector=True)
    qdrant_vit_patches.upsert_pages(pages, vit_patch_embeddings)

    qdrant_multivec = StandaloneQdrantStore(embedding_dim=embedder.embedding_dim, collection_name="rag_multivec", multivector=True)
    qdrant_multivec.upsert_pages(pages, page_embeddings)

    colpali_retriever: Optional[HybridRetriever] = None
    if args.use_colpali:
        if torch.cuda.is_available():
            colpali_emb = PureImageVisionEmbedder(use_colpali=True)
            if colpali_emb.engine_type == "colpali":
                cp_vecs = colpali_emb.embed_pages(pages)
                qdrant_colpali = StandaloneQdrantStore(embedding_dim=colpali_emb.embedding_dim, collection_name="rag_colpali", multivector=True)
                qdrant_colpali.upsert_pages(pages, cp_vecs)
                colpali_retriever = HybridRetriever(
                    bm25=bm25,
                    qdrant_single=qdrant_single,
                    qdrant_vit_patches=qdrant_vit_patches,
                    qdrant_multivec=qdrant_colpali,
                    embedder=colpali_emb,
                    rrf_k=20,
                )
        else:
            print("[INFO] --use-colpali skipped on CPU (requires CUDA GPU). Running CLIP + BM25 pipelines.")

    def_maxsim_w, def_bm25_w = embedder.default_weights
    maxsim_w = args.maxsim_weight if args.maxsim_weight is not None else def_maxsim_w
    bm25_w = args.bm25_weight if args.bm25_weight is not None else def_bm25_w

    print(
        f"      Visual Engine : {embedder.mode_label}\n"
        f"      Multi-Crop    : {tuple(page_embeddings.shape)} | ViT-49 Patches: {tuple(vit_patch_embeddings.shape)} | Single-Vec: {tuple(global_embeddings.shape)}\n"
        f"      Qdrant Points : {qdrant_multivec.count_points()} (COSINE + MAX_SIM)\n"
        f"      Hybrid RRF    : k=20 | Weights = {maxsim_w:.1f} Visual MaxSim / {bm25_w:.1f} BM25\n"
        f"      Index Time    : {(time.perf_counter() - t_idx):.2f}s"
    )

    retriever = HybridRetriever(
        bm25=bm25,
        qdrant_single=qdrant_single,
        qdrant_vit_patches=qdrant_vit_patches,
        qdrant_multivec=qdrant_multivec,
        embedder=embedder,
        rrf_k=20,
    )

    print("\n[4/5] Running End-to-End Pure-Image + Hybrid RAG Query...")
    sample_query = args.query or "Figure 1 comparing ColPali retrieval latency and performance against standard pipelines"
    t_ret = time.perf_counter()
    results = retriever.retrieve_hybrid(sample_query, top_k=args.top_k, maxsim_weight=maxsim_w, bm25_weight=bm25_w)
    ret_ms = (time.perf_counter() - t_ret) * 1000.0
    answer, gen_mode = generate_grounded_answer(sample_query, results)

    if results:
        top_res = results[0]
        top_page_idx = next(
            i for i, p in enumerate(pages)
            if p.doc_id == top_res.doc_id and p.page_number == top_res.page_number
        )
        q_vecs = embedder.embed_query(sample_query)
        heatmap_out = work_dir / "top1_patch_heatmap.png"
        compute_patch_relevance_heatmap(
            query_vecs=q_vecs,
            page_vecs=page_embeddings[top_page_idx],
            image_path=Path(top_res.image_path),
            output_path=heatmap_out,
        )
    else:
        heatmap_out = None

    print("\n" + "-" * 112)
    print(f"QUERY: {sample_query}")
    print(f"MODE : {embedder.mode_label} | WEIGHTS: {maxsim_w:.1f} Visual MaxSim / {bm25_w:.1f} BM25")
    print(f"RETRIEVAL LATENCY: {ret_ms:.2f} ms | GENERATOR: {gen_mode}")
    print("-" * 112)
    print("ANSWER:")
    print(f"  {answer}\n")
    print("VERIFIED SOURCES & SCORES:")
    for rank, r in enumerate(results, start=1):
        print(
            f"  #{rank} [Doc: {r.doc_name}, Page: {r.page_number}] "
            f"| Hybrid RRF: {r.fused_score:.4f} "
            f"| Visual MaxSim: {r.visual_score:.4f} "
            f"| BM25: {r.lexical_score:.4f}"
        )
    if heatmap_out and heatmap_out.exists():
        print(f"\nPATCH RELEVANCE HEATMAP SAVED TO: {heatmap_out.resolve()}")
    print("-" * 112)

    print("\n[5/5] Running Two-Tier Quantitative Evaluation Benchmark...")
    split_a = build_lexical_split(pages)
    split_b = build_semantic_split(pages)
    combined = split_a + split_b

    pipelines: List[Tuple[str, Callable[[str], List[RetrievalResult]]]] = [
        ("BM25 Lexical Only (Robertson 2009)", lambda q: retriever.retrieve_bm25(q, top_k=5)),
        ("Global Single-Vec CLIP (Radford 2021)", lambda q: retriever.retrieve_single_vector(q, top_k=5)),
        ("ViT-49 Patch CLIP MaxSim (7x7 Patches)", lambda q: retriever.retrieve_vit_patches(q, top_k=5)),
        (f"{embedder.short_label} (Pure Image)", lambda q: retriever.retrieve_maxsim(q, top_k=5)),
        (f"Hybrid RRF (Visual+BM25 {maxsim_w:.1f}/{bm25_w:.1f})", lambda q: retriever.retrieve_hybrid(q, top_k=5, maxsim_weight=maxsim_w, bm25_weight=bm25_w)),
    ]
    if colpali_retriever is not None:
        pipelines.append(("ColPali-v1.2 Visual MaxSim (CUDA)", lambda q: colpali_retriever.retrieve_maxsim(q, top_k=5)))
        pipelines.append(("Hybrid RRF (ColPali-v1.2+BM25 0.7/0.3)", lambda q: colpali_retriever.retrieve_hybrid(q, top_k=5, maxsim_weight=0.7, bm25_weight=0.3)))

    rows_a = evaluate_split(f"SPLIT A: LEXICAL / KEYWORD QUERIES [{embedder.mode_label}]", split_a, pipelines) if split_a else []
    rows_b = evaluate_split(f"SPLIT B: SEMANTIC / VISUAL-DOC QUERIES [{embedder.mode_label}]", split_b, pipelines) if split_b else []
    rows_all = evaluate_split(f"COMBINED OVERALL BENCHMARK [{embedder.mode_label}]", combined, pipelines) if combined else []

    report_path = work_dir / "benchmark_report.md"
    report_md = [
        "# Multimodal Document RAG — Experimental Benchmark Report",
        "",
        f"- **Visual Engine**: `{embedder.mode_label}` (0% OCR / Pure Page Images)",
        f"- **Corpus**: `{len(pdf_files)}` unique PDFs, `{len(pages)}` rendered pages (`{img_pages}` with embedded figures/charts, `{scanned_pages}` image-only/scanned)",
        f"- **Compute Device**: `{embedder.device}` | **Multi-Vector Shape**: `{tuple(page_embeddings.shape)}` | **Single-Vector Shape**: `{tuple(global_embeddings.shape)}`",
        f"- **Hybrid RRF (k=20)**: `{maxsim_w:.1f}` Visual MaxSim / `{bm25_w:.1f}` BM25",
        "",
    ]
    if rows_a:
        report_md.append(format_markdown_table("Split A: Lexical / Keyword Queries", len(split_a), rows_a))
    if rows_b:
        report_md.append(format_markdown_table("Split B: Semantic & Visual-Document Queries", len(split_b), rows_b))
    if rows_all:
        report_md.append(format_markdown_table("Combined Overall Benchmark", len(combined), rows_all))

    report_path.write_text("\n".join(report_md), encoding="utf-8")
    print(f"\nMARKDOWN REPORT SAVED TO: {report_path.resolve()}")


if __name__ == "__main__":
    main()
