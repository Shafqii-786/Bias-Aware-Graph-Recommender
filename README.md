# Bias-Aware Graph Recommender System

A recommender system that compares Matrix Factorization with LightGCN
on the MovieLens dataset, measures popularity bias in the
recommendations, and reduces that bias using popularity-penalized
re-ranking.

## Problem

Recommender systems tend to recommend already-popular items again and
again. This creates a feedback loop where popular movies get more
exposure and tail movies are almost never recommended, even when they
match a user's taste.

## Dataset

- MovieLens dataset
- Ratings are split into train, validation and test sets
- Evaluation uses a leave-one-out style test set with candidate movies

## Models

| Model | Description |
| --- | --- |
| Matrix Factorization | Learns user and movie embeddings from the rating matrix |
| LightGCN | Graph convolutional model that propagates embeddings over the user-movie bipartite graph |

## Evaluation

Models are evaluated with Recall@10, NDCG@10 and Hit Rate@10.

| Model | Recall@10 |
| --- | --- |
| Matrix Factorization | 0.0980 |
| LightGCN | 0.0896 |

## Popularity Bias Analysis

Movies are divided into head (top 20% most popular) and tail items.

| Model | Head Recommendations (%) | Catalog Coverage (%) |
| --- | --- | --- |
| Matrix Factorization | 99.63 | 12.85 |
| LightGCN | 99.46 | 5.10 |

Almost all recommendations come from head movies, which confirms
strong popularity bias in both models.

## Debiasing

Recommendations are re-ranked by penalizing popularity:

    adjusted_score = score - alpha * log(1 + popularity)

Different values of alpha are tested to study the trade-off between
accuracy, head exposure and catalog coverage. Higher alpha reduces
head exposure and increases coverage, with a small drop in Recall.

## Robustness Analysis

Gaussian noise of increasing strength (sigma = 0.00, 0.01, 0.05, 0.10)
is added to the movie embeddings and Recall@10 is measured again to
check how stable each model is under perturbation.

## How to Run

1. Open Bias_Aware_Graph_Recommender.ipynb
2. Upload the MovieLens data files when prompted
3. Run all cells from top to bottom: Runtime > Run all

## Tech Stack

- Python
- PyTorch
- NumPy, Pandas
- Matplotlib
- Google Colab

## Conclusion

Both models show severe popularity bias, with over 99% of
recommendations coming from head movies. Popularity-penalized
re-ranking reduces head exposure and improves catalog coverage at a
small cost in accuracy, showing that fairness and accuracy need to be
balanced rather than optimized separately.
