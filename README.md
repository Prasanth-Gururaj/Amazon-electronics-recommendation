# Amazon Electronics Recommender System

A production-grade two-stage personalized recommendation engine built on 15.47M real interactions across 1.64M users. The system predicts the top-10 Electronics products a user is most likely to engage with next, handling cold start for 76% of users and monitoring preference drift over time.

**Live Demo** · **[GitHub](https://github.com/Prasanth-Gururaj)** · Built by [Prasanth Gururaj](https://www.linkedin.com/in/prasanth-gururaj/)

---

## Why This Project Exists

I previously built a recommender on MovieLens 25M. The model was scoring correctly, the pipeline was clean, and three weeks in I ran one check I should have run on day one.

**Retrieval ceiling: 14%.**

The retrieval ceiling is the percentage of test-set positives that actually exist in the training catalog. At 14%, even a perfect ranker fails 86% of the time. The model had no path to success.

The root cause was in the timestamps. 79.8% of MovieLens ratings were for movies more than 5 years old at time of rating. Users were not logging what they watched last week. They were sitting down once and reconstructing their entire film history. The temporal split became invalid because test items were not new releases — they were old films the user simply had not gotten around to rating yet.

I ran the same pre-modeling validation on Amazon Electronics 2023 before writing a single model line. The results were different:

| Check | MovieLens 25M | Amazon Electronics 2023 |
|---|---|---|
| Same-day rating dumpers | High — retrospective behavior | 2.45% — genuine ongoing behavior |
| Retrieval ceiling | 14% | **53.41%** |
| ALS vs popularity MAP@10 lift | Near zero ceiling | **163.6% confirmed** |
| Evaluation contamination | Not checked | **0.00%** |

This project is built on data that actually supports next-item recommendation.

---

## The Problem

Given a user's Electronics rating history on Amazon, rank the top-10 unseen products most likely to receive a 4+ star rating — beating a popularity baseline by at least 20% on warm-user MAP@10, correctly handling cold start for the 76% of users with fewer than 10 interactions, and staying fresh as preferences drift over time.

---

## Dataset

**Source:** [Amazon Reviews 2023](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/) — Electronics category, 5-core filtered

| Fact | Value |
|---|---|
| Total ratings | 15,473,536 |
| Unique users | 1,641,026 |
| Unique items | 368,228 |
| Matrix sparsity | 99.9974% |
| Positive rate (≥4.0 stars) | 80.12% |
| Five-star rate | 65.96% (J-shaped distribution) |
| Median user history | 7 ratings |
| Preference drift (mean) | 0.981 stars over 4 years |
| Users shifted >0.5 stars | 50.61% |
| Evaluation contamination | 0.00% |

**Train / Val / Test Split**

| Split | Date Range | Size |
|---|---|---|
| Train | Before 2022-01-01 | 13.59M ratings (87.8%) |
| Val | 2022-01-01 to 2022-06-30 | 621K ratings (4.0%) |
| Test | 2022-07-01 to 2023-09-12 | 1.27M ratings (8.2%) |

Recency weighting applied to training data only: `weight = exp(−days_before_cutoff / 730)`. Half-life of 730 days was chosen after measuring that a 365-day half-life assigned near-zero weights to 47.38% of training data.

---

## System Architecture

Two-stage retrieval then ranking — the same pattern used in production at Amazon, Netflix, and Spotify.

```
User Request
     │
     ▼
┌─────────────────────────────────────┐
│         Stage 1 — Retrieval         │
│  ALS (CF)  +  Popularity  +         │
│  Co-engagement graph  +  Content KNN│
│  → Union → Dedup → Cap at 300       │
└─────────────────────────────────────┘
     │  300 candidates
     ▼
┌─────────────────────────────────────┐
│         Stage 2 — Ranking           │
│  XGBoost learning-to-rank           │
│  50+ features: user, item,          │
│  interaction, temporal              │
│  → Top-10 recommendations           │
└─────────────────────────────────────┘
```

**Infrastructure (docker-compose, one command to start everything)**

| Service | Purpose |
|---|---|
| FastAPI | Recommendation serving — all inference logic |
| PostgreSQL | Feature store — user features, item features, rated items |
| Redis | Feature cache — 24h user TTL, 6h item TTL, 1h candidate TTL |
| MLflow | Experiment tracking and model registry |
| Prometheus | Metrics scraping |
| Grafana | Dashboards, A/B monitoring, drift alerts |

---

## User Tiers and Cold Start

76% of users have fewer than 10 interactions. Every user gets a recommendation regardless of history depth.

| Tier | Definition | Users | Recommendation Path |
|---|---|---|---|
| Warm | ≥10 train ratings | 378K (23.4%) | Full two-stage ranker |
| Light | 5–9 train ratings | 1,003K (62.2%) | ALS + simplified ranker |
| Cold | 1–4 train ratings | 232K (14.4%) | Popularity + content fallback |
| New | 0 ratings | ~58K at inference | Pure popularity fallback |

Cold items (46% of catalog, 169K items) are scored using MiniLM-L6-v2 sentence embeddings on title and feature text. Items that were never seen in training (29,507 test-only items) receive content-only scoring with no collaborative filtering signal.

---

## Features

50+ features across four groups, all computed from training data only with zero leakage.

**User features (16):** log_total_ratings, mean_rating, mean_rating_90d, rating_drift_score, rating_std, is_uniform_rater, positive_ratio, genre_affinity by sub-category, activity signals, user tier flags

**Item features (15):** log_rating_count, avg_rating, category encodings (l2/l3/l4), product_age_days, popularity_pct, popularity_pct_90d, trending_score, price + has_price flag, brand_encoded, is_cold flag

**Interaction features (10):** category overlap, genre_affinity_score, rating_gap, price_gap, als_score, content_score, brand_affinity, category_history_count, co_engagement_score

**Temporal features (6):** request_month, request_dayofweek, days_since_user_active, days_since_item_rated, user_recency_score, item_recency_score

Feature column order is locked to `configs/feature_columns.json` after the first training run. Inference uses `df.reindex(columns=feature_columns, fill_value=0.0)` — training and inference shapes are guaranteed identical.

---

## Model Variants — All Logged to MLflow

Nine variants trained in sequence to isolate the contribution of each component.

| Run | Model | Features | Purpose |
|---|---|---|---|
| 1 | popularity_baseline | None | Floor to beat |
| 2 | als_baseline | ALS score only | Confirms retrieval ceiling |
| 3 | content_baseline | Content score only | Cold item ceiling |
| 4 | xgb_user_item | User + Item | First real ranker |
| 5 | xgb_plus_interaction | + Interaction | Isolate interaction contribution |
| 6 | xgb_plus_temporal | + Temporal | Isolate temporal contribution |
| 7 | xgb_plus_embeddings | + ALS + Content scores | Isolate embedding contribution |
| 8 | lgbm_full | All features, LightGBM | Compare to XGBoost |
| 9 | xgb_full_tuned | All features, tuned XGBoost | **Production candidate** |

Best model is registered to the MLflow Production stage and loaded by name at API startup.

---

## Evaluation

Two-track evaluation is mandatory. Warm and cold users are never combined into a single metric.

**Retrieval ceiling documented before any ranker metrics: 53.41%**

This means even a perfect ranker can surface the right item at most 53.41% of the time. All metrics below are reported in this context.

**Baseline results (confirmed before ranker training)**

| Metric | Popularity Baseline | ALS Baseline | Lift |
|---|---|---|---|
| warm_map_at_10 | ~0.0009 | Confirmed higher | +163.6% |
| warm_category_hit_at_10 | ~0.2755 | Confirmed higher | +147.0% |

**KPI targets for production model**

| Metric | Target |
|---|---|
| warm_map_at_10 | ≥0.005 |
| warm_category_hit_at_10 | ≥0.70 |
| A/B MAP@10 lift vs popularity | >20% relative, p<0.05 |
| Catalog coverage | >10% |
| P95 latency (warm, cached) | <200ms |
| P95 latency (cold fallback) | <50ms |

---

## A/B Testing

Offline statistical test plus live API routing with the same deterministic bucket assignment.

```python
bucket = int(hashlib.md5(str(user_id).encode()).hexdigest(), 16) % 100
# bucket 0-49  → control (popularity baseline)
# bucket 50-99 → treatment (XGBoost ranker)
```

Same user always gets the same bucket. Statistical test: Mann-Whitney U (non-parametric — correct for MAP@10 distributions). Significance threshold: p < 0.05. Full report logged as MLflow artifact including effect size percentage and 95% confidence interval.

---

## Drift Monitoring

Justified by measured 0.981 star mean preference drift over 4 years and 50.61% of users shifting by more than 0.5 stars.

| Monitor | Method | Alert Threshold |
|---|---|---|
| Feature drift | KS test on rating distribution and category distribution monthly | KS statistic > 0.1 |
| Prediction drift | Score distribution shift, cold-item exposure rate | Mean score shift > 0.1 |
| Performance drift | MAP@10 on monthly test slices 2022-07 through 2023-09 | MAP@10 drops >10% from val baseline |

---

## Repository Structure

```
├── src/
│   ├── config/          # 7 dataclass configs — DataConfig, SplitConfig, FeatureConfig, etc.
│   ├── ingestion/       # loader.py, cleaner.py, splitter.py
│   ├── features/        # user_features.py, item_features.py, interaction_features.py, time_features.py
│   ├── candidates/      # als_retrieval.py, popularity_model.py, co_engagement_graph.py, content_knn.py, hybrid_generator.py
│   ├── ranking/         # base_ranker.py, xgb_ranker.py, lgbm_ranker.py, ranker_factory.py, two_stage_recommender.py, cold_start.py
│   ├── evaluation/      # ranking_evaluator.py, diversity_evaluator.py, ab_testing.py
│   ├── monitoring/      # feature_drift.py, prediction_drift.py, performance_drift.py
│   ├── api/             # main.py, routes.py, inference_assembler.py, schemas.py
│   └── scripts/         # build_co_engagement_graph.py, build_item_embeddings.py, populate_feature_store.py, warm_cache.py
├── configs/
│   ├── experiments/     # 9 YAML files — one per model variant
│   └── feature_columns.json   # LOCKED after first training run
├── notebooks/
│   ├── 01_data_validation.ipynb   # All 34 validation checks
│   ├── 02_eda.ipynb
│   ├── 03_baseline_models.ipynb
│   └── 04_feature_analysis.ipynb
├── data/
│   ├── raw/             # Never modified — source of truth
│   └── processed/       # Parquet files, embeddings, FAISS index
├── tests/               # 12 test files — 80% coverage gate enforced by CI
├── infra/               # docker-compose.yml, Dockerfile, prometheus.yml, grafana dashboards
└── .github/workflows/   # ci.yml (lint + test + coverage), docker.yml (build + health check)
```

---

## Quickstart

**1. Download data**
```bash
# Ratings (5-core filtered)
wget https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/5core/rating_only/Electronics.csv.gz -P data/raw/

# Metadata
wget https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Electronics.jsonl.gz -P data/raw/
```

**2. Run data pipeline**
```bash
python src/ingestion/loader.py          # Validate and load ratings
python src/ingestion/cleaner.py         # Clean metadata
python src/ingestion/splitter.py        # Temporal split + recency weights
python src/scripts/build_co_engagement_graph.py
python src/scripts/build_item_embeddings.py
python src/features/feature_store.py   # Build all features, lock feature_columns.json
```

**3. Train all 9 model variants**
```bash
python train.py --config configs/experiments/popularity_baseline.yaml
python train.py --config configs/experiments/als_baseline.yaml
python train.py --config configs/experiments/xgb_full_tuned.yaml
# ... remaining 6 variants
```

**4. Start the full stack**
```bash
docker-compose up --build
python src/scripts/populate_feature_store.py
python src/scripts/warm_cache.py
```

**5. Get recommendations**
```bash
curl -X POST http://localhost:8000/recommend/AGCI7FAH123
```

**6. Open dashboards**
- MLflow: http://localhost:5000
- Grafana: http://localhost:3000
- API docs: http://localhost:8000/docs

---

## API Response

```json
{
  "user_id": "AGCI7FAH123",
  "user_tier": "warm",
  "ab_variant": "treatment",
  "recommendations": [
    {
      "rank": 1,
      "parent_asin": "B09XYZ123",
      "title": "Sony WH-1000XM5 Headphones",
      "cat_l2": "Headphones, Earbuds & Accessories",
      "score": 0.847,
      "reason_code": "matches your Headphones preference"
    }
  ],
  "model_version": "3",
  "retrieval_count": 287,
  "latency_ms": 94
}
```

---

## Tech Stack

```
ML          implicit (ALS)  ·  XGBoost  ·  LightGBM  ·  sentence-transformers (MiniLM-L6-v2)  ·  FAISS
Serving     FastAPI  ·  Redis  ·  PostgreSQL  ·  Docker Compose
MLOps       MLflow  ·  Prometheus  ·  Grafana  ·  GitHub Actions
Language    Python 3.11
```

---

## Key Design Decisions and Why

**Why 730-day recency half-life and not 365 days**
A 365-day half-life assigned near-zero weight to 47.38% of training data. With 730 days only 5.67% of training data gets near-zero weight. The longer half-life preserves signal without ignoring recent behavior.

**Why 1:1 negative sampling and not 4:1 or higher**
65.96% of ratings are five stars (J-shaped distribution). With so many natural positives, aggressive negative oversampling would distort the label distribution. 1:1 is the correct ratio for this specific dataset.

**Why Category-Hit@10 alongside MAP@10**
28,000 items in the Electronics catalog are highly substitutable — a user searching for USB cables has dozens of acceptable alternatives. MAP@10 penalizes a recommendation of a slightly different cable even when it is actually a good recommendation. Category-Hit@10 captures this correctly.

**Why co-engagement graph instead of bought_together**
The bought_together field has 0% coverage in this dataset. The co-engagement graph derives the same signal from behavior — items co-rated within 90 days by the same user, keeping pairs with 3 or more co-engagements. This produces ~467K strong item-item pairs.

**Why PostgreSQL for the feature store and not a file**
PostgreSQL allows async lookups at serving time, supports indexed queries by user_id and parent_asin, and mirrors production feature store patterns. File-based feature stores cannot support low-latency serving under concurrent load.

---

## What This Project Demonstrates

| Skill | Implementation |
|---|---|
| Recommendation systems | Two-stage retrieval + ranking on 15.47M interactions |
| Feature engineering | 50+ features across user, item, interaction, temporal groups |
| Learning to rank | XGBoost rank:pairwise + LightGBM lambdarank |
| A/B testing | Offline Mann-Whitney U + live API routing with deterministic bucketing |
| Statistical evaluation | MAP@10, Category-Hit@10, NDCG@10, MRR@10 with retrieval ceiling context |
| Collaborative filtering | ALS with recency weighting on 99.9974% sparse matrix |
| Drift monitoring | KS test + monthly MAP@10 slices + retraining trigger |
| Data validation | 34-check systematic validation before any modeling |
| Cold start handling | Three-tier user routing + content embeddings for cold items |
| SQL at scale | PostgreSQL feature store with async query patterns |
| Sentence transformers | MiniLM-L6-v2 embeddings for cold item content features |
| MLOps | MLflow registry + Docker Compose + GitHub Actions CI/CD |

---

*Dataset: [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) by McAuley Lab, UC San Diego. Used for academic and portfolio purposes.*