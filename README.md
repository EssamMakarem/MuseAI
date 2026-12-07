MuseAI — Intelligent Virtual Museum of Ancient Egypt

Machine Learning Engineering Case Study: Open-Set Computer Vision, Pairwise Neural-Ranked Bilingual RAG, Personalized Tour Ranking & MLOps

Graduation Project — Digital Egypt Pioneers Initiative (DEPI) | Microsoft Machine Learning Engineer Track

📌 Repository Scope (Technical Showcase): To protect academic and project intellectual property, the implementation source code and trained model weights are maintained in a private repository. This public repository documents the full ML system architecture, neural network specifications, evaluation benchmarks, and REST inference contracts. Live code walkthroughs are available upon request for hiring teams and technical interviews.

Project Overview

Static virtual museums present identical descriptions to every visitor, while naive AI wrappers hallucinate historical facts or misclassify out-of-distribution photos with high confidence.

MuseAI engineers a source-grounded, zero-hallucination multimodal ML platform unifying 11,158 canonical Ancient Egyptian artifact records curated from The Metropolitan Museum of Art, The Grand Egyptian Museum, The Global Egyptian Museum, The British Museum, The Cleveland Museum of Art, and the University of Bonn—designed to run 100% locally on CPU behind an interactive 3D museum client.

Custom-Built Neural Networks vs. Frozen Pretrained Backbones

Rather than relying on off-the-shelf classifier wrappers, pretrained weights are used strictly as frozen base feature/language backbones, while all task-specific neural architectures, training loops, hard-negative mining pipelines, and verification engines were designed, coded, and trained from scratch:

Computer Vision (PyTorch — Built & Trained From Scratch): Only DINOv2 ViT-S/14 is used as a frozen 384-d visual backbone. All four downstream neural networks—ArtifactMetricNet (channel-gated residual metric projection), OpenSetGateNet (9-feature margin/Z-score residual MLP rejection gate), ArtifactResNet (custom 4-stage Squeeze-and-Excitation CNN built from scratch without torchvision pretrained weights), and CategoryFusionNet (learned sigmoid cross-stream ViT+CNN fusion)—were custom-architected and trained from scratch, alongside custom EXIF/lighting preprocessing, multi-orientation indexing, and dual-consensus inference logic.
RAG Ranking & Grounding (Keras & Python — Built & Trained From Scratch): Over frozen Multilingual MiniLM-L12-v2 embeddings, Qwen2.5-7B-Instruct (GGUF), and MarianMT translation backbones, the 17-signal feature engineering pipeline, the Pairwise Keras Neural Re-Ranker (Normalization → Dense 32 → Dense 16 → 1 trained with custom hard-negative mining), the hybrid IDF lexical + entity-alias scorer, and the post-generation citation/numeric/terminology validators were all engineered and trained from scratch.
Evaluated ML Capabilities Summary
ML Subsystem	Neural & Algorithmic Stack	Held-Out Evaluation Metric
Computer Vision & Open-Set Search	Frozen DINOv2 ViT-S/14 (384-d) + ArtifactMetricNet + OpenSetGateNet + CategoryFusionNet (ViT + SE-ResNet)	94.6% 4-Category Acc (86.4% Macro-F1) · 44% → 59% Unseen Top-1 (73% Top-5) · 90.6% Open-Set Gate Precision (50/52 unknowns rejected)
Grounded Bilingual RAG (AR/EN)	Multilingual MiniLM-L12-v2 + FAISS IndexFlatIP + Hybrid IDF/Alias Scorer + 17-Feature Pairwise Keras Re-Ranker + Qwen2.5-7B-Instruct (GGUF)	48 / 48 Benchmark Catalog Hit@1 (up from 25/48 baseline) · Validation MRR@10: 0.476 → 1.000
Personalized Tour Recommender	Metadata-weighted Sublinear TF-IDF (1–2 n-grams) + Cosine Similarity + Class/Period/Material Boost + Diversity Filter	96.67% Tour Alignment over 30 test cases · 35.40 ms per inference · 0.0% failure rate
Cited Storytelling & Adaptive Quiz	Multi-artifact evidence-policy narrative generator + session-persisted adaptive quiz engine (Simple / Normal / Detailed)	100% source-linked museum citations; strictly constrained to explored artifacts
ML Serving, MLOps & Analytics	FastAPI (11 OpenAPI 3.1 endpoints) + SHA-256 bundle verification + MLflow + SQLite telemetry + K-Means++ visitor clustering	0.0% pipeline error rate; real-time per-module latency & drift warning signals
1. Computer Vision & Open-Set Visual Retrieval

Computer Vision Architecture

Real-world museum visitors upload cropped photos, angled views, harsh gallery shadows, or unrelated non-Egyptian images. Our multi-stage vision pipeline bridges this domain gap without sacrificing precision:

Neural Architecture Breakdown
Preprocessing & Visual Backbone: EXIF-transposed RGB images letterboxed to 224×224 with ImageNet normalization, encoded via frozen Meta DINOv2 ViT-S/14 (12 Transformer blocks, 14×14 patch tokens) into L2-normalized 384-d descriptors across 15,823 reference views spanning 10,568 distinct artifact identities, with 4-angle orientation checks (0°, 90°, 180°, 270°) when upright cosine confidence < 0.78.
Learned Metric Head (ArtifactMetricNet): A channel-gated residual metric projection (LayerNorm(384) → Linear(96) → GELU → Linear(384) → Sigmoid residual gate + 384→384 zero-initialized bottleneck + L2 normalization) that lifts Top-1 retrieval on unseen angles and simulated shadow views from 44.0% → 59.0% (and Top-5 to 73.0%).
Open-Set Rejection Gate (OpenSetGateNet): A 32-d LayerNorm-GELU residual MLP consuming 9 distribution & margin signals (raw cosine top-1 & margin, metric-space top-1 & margin, blended top-1/top-2/top-5 gaps, Z-score sharpness over top-10 candidates, and raw-vs-metric Top-1 consensus). Rejects 50 / 52 out-of-distribution inputs while achieving 90.6% gate precision on accepted matches.
Dual-Branch Category Classifier (CategoryFusionNet): Combines DINOv2 semantic features (384→160) with local texture/shape features from a custom Squeeze-and-Excitation ArtifactResNet (4 residual stages 32→64→96→144→192 with ChannelGate, dual AvgPool ⊕ MaxPool → 384-d) through a learned sigmoid fusion gate (v + 0.5 * g * c), achieving 94.6% 4-category accuracy (Statue, Coffin, Stela, Document) across 1,064 catalog images.

Open-Set Rejection Live Inference
Above: Uploading an out-of-distribution photo of a modern desk mouse triggers OpenSetGateNet rejection (status: unknown / "No confident match yet") instead of forcing a false pharaonic classification.

2. Grounded Bilingual RAG & Pairwise Neural Re-Ranker

Grounded RAG & Re-Ranker Architecture

MuseAI answers free-form historical and artifact questions in English, Modern Standard Arabic (فصحى), and Egyptian Colloquial Arabic (مصري) using a strict retrieval-then-verification architecture:

Retrieval, Neural Ranking & Grounding Pipeline
Standardization & Sliding-Window Indexing: Cleaned and deduplicated 11,158 museum records (including reducing the raw 55-column Global Egyptian Museum export to 29 audit-ready ML columns while preserving original provenance URLs). Catalog narratives are segmented into 100-token sliding windows (20-token overlap) and encoded into normalized 384-d vectors via paraphrase-multilingual-MiniLM-L12-v2 inside FAISS IndexFlatIP.
Hybrid Historical Readings Scorer: Pairs dense contextual cosine similarity (0.72 contextualized query + 0.28 raw query) with an inverted IDF lexical term scorer (+0.24) and Pharaoh/Deity entity-alias boosting (+0.22), capped at ≤ 2 passages per source article to maximize evidence diversity.
17-Feature Pairwise Keras Neural Re-Ranker:
Architecture: Input(17) → Normalization → Dense(32, ReLU, L2=1e-4) → Dense(16, ReLU) → Dense(1).
Trained pairwise via hard-negative mining (pairing each positive record against the top-12 highest-scoring baseline false positives + 8 random negatives using BinaryCrossentropy(from_logits=True) on score(pos) - score(neg)).
Lifted validation Hit@1 (66 held-out queries) from 36.4% → 100.0% (MRR@10: 0.476 → 1.000, nDCG@5: 0.334 → 1.000) and benchmark catalog Hit@1 from 25/48 → 48/48.
Zero-Hallucination Local Generation & Bilingual Bridge: Local Qwen2.5-7B-Instruct (Q4_K_M GGUF) paired with a local MarianMT (Opus-MT) bilingual pipeline and domain terminology lexicon. Post-generation checks enforce valid artifact_ids, exact digit/date consistency, and source attribution—falling back cleanly when evidence is absent.

English Grounded RAG Demo

Arabic Bilingual Grounded RAG Demo
Above: Cross-lingual retrieval answering an Egyptian Arabic query ("قناع توت عنخ آمون مصنوع من إيه؟") directly from verified Grand Egyptian Museum catalog evidence with linked citation.

3. Personalization, Serving & MLOps Monitoring
Cold-Start Personalized Tours: Sublinear 1–2 n-gram TF-IDF + Cosine Similarity boosted by matching class (+0.20), historical period (+0.15), and material (+0.10) builds time-budgeted (10 / 15 / 30 / 45 min) museum routes in 35.40 ms (96.67% alignment across 30 test cases).
Evidence-Constrained Storytelling & Adaptive Quizzes: Synthesizes multi-artifact visit narratives without fabricating unrecorded historical links between objects, and generates post-visit quizzes exclusively from artifacts the visitor explored (adapting field difficulty at <50% and ≥80% accuracy thresholds).
FastAPI Microservice & Drift Monitoring: Exposes 11 typed OpenAPI 3.1 endpoints backed by SHA-256 model-bundle checksums, MLflow experiment tracking, SQLite request/session telemetry, and K-Means++ (k = 2..8 over 8 standardized interaction features) visitor segmentation.

MLOps & Monitoring Dashboard

👉 See BENCHMARKS_AND_API_SPEC.md for detailed ablation tables, feature schemas, and REST API endpoint contracts.

Museum Data & Photogrammetry Attribution

Artifact metadata, historical references, and 3D scans in the MuseAI research collection originate from documented museum archives including The Metropolitan Museum of Art, The Cleveland Museum of Art, The Grand Egyptian Museum, The Global Egyptian Museum, The British Museum (photogrammetric sculptures courtesy of Daniel Pett & Trustees of the British Museum), Fraunhofer IGD / CultLab3D, and the University of Bonn Egyptian Museum (Ta-ir-kap coffins & GV 175 lid scans by Matthias Lang, Philippe Pathé & Adriana Günzel).
