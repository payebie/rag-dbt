| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR@10 |
|---|---|---|---|---|
| BM25, question en anglais | 0.643 | 0.643 | 0.714 | 0.679 |
| BM25, question en français | 0.357 | 0.357 | 0.357 | 0.378 |
| + liaison d'identifiants | 0.429 | 0.5 | 0.5 | 0.485 |
| + glossaire FR→EN | 0.429 | 0.571 | 0.643 | 0.535 |
| Embeddings e5 seuls | 0.429 | 0.571 | 0.643 | 0.54 |
| Hybride BM25 + e5 + identifiants + glossaire | 0.571 | 0.714 | 0.714 | 0.669 |
| + réécriture Claude | 0.643 | 0.786 | 0.786 | 0.732 |
