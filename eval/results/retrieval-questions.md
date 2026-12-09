| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR@10 |
|---|---|---|---|---|
| BM25, question en anglais | 0.529 | 0.588 | 0.588 | 0.562 |
| BM25, question en français | 0.412 | 0.471 | 0.471 | 0.44 |
| + liaison d'identifiants | 0.588 | 0.765 | 0.794 | 0.682 |
| + glossaire FR→EN | 0.794 | 0.882 | 0.912 | 0.844 |
| Embeddings e5 seuls | 0.412 | 0.559 | 0.588 | 0.487 |
| Hybride BM25 + e5 + identifiants + glossaire | 0.647 | 0.882 | 0.882 | 0.76 |
| + réécriture Claude | 0.735 | 0.882 | 0.882 | 0.804 |
