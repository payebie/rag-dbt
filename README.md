# Assistant RAG sur la documentation d'un projet dbt

Un assistant qui répond **en français** à des questions sur la documentation d'un entrepôt dbt rédigée en anglais : définition d'une colonne, granularité d'un modèle, tests d'unicité, lignage. Chaque réponse cite ses sources, et l'assistant dit « je ne trouve pas » plutôt que d'inventer.

Corpus : le package open source [fivetran/dbt_stripe](https://github.com/fivetran/dbt_stripe) (licence Apache 2.0), 44 modèles et 27 tables sources documentés, soit 1 551 chunks.

```
$ python -m ragdbt ask "Quelle différence entre month_contract_mrr et month_billed_mrr ?"
```

## Ce que le projet démontre

- **Un découpage qui suit la structure de la documentation** : un chunk par modèle, par colonne, par table source et par lignage, plutôt qu'une fenêtre de caractères. On peut ainsi citer « la colonne X du modèle Y ».
- **Une recherche mesurée étape par étape** : BM25, liaison d'identifiants, glossaire français-anglais, embeddings multilingues, réécriture de la question par Claude, avec des résultats chiffrés pour chaque ajout.
- **Le code calcule, le modèle rédige** : le lignage vient du graphe des `ref()` et `source()`, les citations sont vérifiées par le code, l'abstention est détectée.
- **Une évaluation séparée en deux jeux** : un jeu de mise au point et un jeu de contrôle écrit après le gel du code, pour mesurer l'écart dû au réglage.

## Architecture

```mermaid
flowchart LR
    A[Projet dbt<br/>YAML, docs.md, SQL] --> B[Parsing<br/>modèles, colonnes, tests,<br/>sources, blocs doc]
    B --> C[Chunks structurés<br/>1 551]
    B --> D[Graphe de lignage<br/>ref / source]
    D --> C
    Q[Question en français] --> R[Réécriture anglaise<br/>Claude Haiku]
    Q --> G[Glossaire FR→EN]
    Q --> E[Liaison d'identifiants]
    C --> S{Recherche}
    R --> S
    G --> S
    E --> S
    S -->|BM25 + embeddings e5<br/>fusion RRF| K[8 sources]
    K --> L[Réponse citée<br/>Claude Sonnet]
    L --> V[Contrôle des citations<br/>et de l'abstention]
    V --> O[CLI, API FastAPI,<br/>interface Streamlit]
    V --> J[Journal JSONL]
```

| Étape | Choix | Pourquoi |
|---|---|---|
| Parsing | Lecture directe des YAML, `docs.md` et SQL, sans exécuter dbt | Reproductible et testable. Les `{{ doc() }}` sont résolus ; les modèles techniques `*_tmp` sont fusionnés avec leur source. |
| Chunks | Un par modèle, colonne, source et lignage | La réponse à une question porte presque toujours sur un objet précis. |
| Lexical | BM25 écrit à la main (`retrieval.py`) | Une vingtaine de lignes, sans dépendance, avec une tokenisation qui garde les identifiants `snake_case` entiers et découpés. |
| Identifiants | Reconnaissance des noms de modèles, colonnes et tables sources | Un nom cité exactement doit remonter en premier, quelle que soit la langue de la question. |
| Glossaire | 83 termes de facturation et de paiement, français → anglais | Une correction sans coût, mais qui généralise mal (voir les résultats). |
| Sémantique | `intfloat/multilingual-e5-base`, optionnel | Une question française retrouve un passage anglais. |
| Fusion | Reciprocal Rank Fusion | Combine des classements sans normaliser leurs scores. |
| Stockage | Index en mémoire, embeddings en cache `.npy` | 1 551 chunks : une base vectorielle n'apporterait rien à cette échelle. |
| Génération | Claude Sonnet, prompt en français, sources numérotées | Citations `[S1]` obligatoires, phrase d'abstention imposée, interdiction de compléter avec des connaissances générales. |
| Contrôle | `parse_citations` | Une citation vers une source qui n'a pas été fournie, ou une réponse sans citation, est signalée. |
| Orchestration | Python simple, sans LangChain | Chaque étape reste lisible, testable et mesurable. |

## Résultats mesurés

Mesures du 6 décembre 2026, en recherche lexicale (sans clé API ni GPU). Hit@k : part des questions dont un chunk contenant la réponse figure dans les k premiers résultats. MRR@10 : rang moyen inverse du premier bon chunk.

**Jeu de mise au point** (`eval/questions.yaml`, 34 questions avec réponse et 4 hors corpus)

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR@10 |
|---|---|---|---|---|
| BM25, question en anglais | 53 % | 59 % | 59 % | 0,56 |
| BM25, question en français | 41 % | 47 % | 47 % | 0,44 |
| + liaison d'identifiants | 59 % | 76 % | 79 % | 0,68 |
| + glossaire FR→EN | 79 % | 88 % | **91 %** | 0,84 |

**Jeu de contrôle** (`eval/questions_holdout.yaml`, 14 questions avec réponse et 2 hors corpus, écrit après le gel du code de recherche, sur d'autres modèles)

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR@10 |
|---|---|---|---|---|
| BM25, question en anglais | 64 % | 64 % | 71 % | 0,68 |
| BM25, question en français | 36 % | 36 % | 36 % | 0,38 |
| + liaison d'identifiants | 43 % | 50 % | 50 % | 0,49 |
| + glossaire FR→EN | 43 % | 57 % | **64 %** | 0,54 |

**Lecture**
- Poser la question en français fait perdre beaucoup en recherche lexicale sur une documentation anglaise (de 71 % à 36 % sur le jeu de contrôle) : c'est le problème central du projet.
- La liaison d'identifiants et le glossaire ont été conçus en regardant le jeu de mise au point. Le score de 91 % y est donc optimiste : sur le jeu de contrôle, la même configuration atteint 64 %. Le glossaire, en particulier, ne couvre pas le vocabulaire de questions qu'il n'a pas vues.
- Les réponses détaillées, question par question, sont dans `eval/results/`.

**Mesures à exécuter avec une clé API** (`make eval-full`) : embeddings e5 seuls et en hybride, réécriture par Claude, puis évaluation de bout en bout des réponses (taux d'abstention sur les questions hors corpus, réponses appuyées sur une source valide, citation de la bonne source, exactitude jugée par Claude par rapport à la référence). Les résultats s'écrivent dans `eval/results/`.

## Démarrage

Python 3.10 ou plus récent.

```bash
pip install -e ".[dev,api,ui]"
python -m ragdbt fetch          # clone fivetran/dbt_stripe au commit figé 348c8954
python -m ragdbt index          # 1 551 chunks dans data/chunks.jsonl
pytest -q                       # 17 tests, sans clé ni réseau
python -m ragdbt eval-retrieval # mesures de recherche, sans clé
```

Avec une clé Anthropic (copier `.env.example` ou exporter `ANTHROPIC_API_KEY`) :

```bash
python -m ragdbt ask "Que représente une ligne de stripe__daily_overview ?"
python -m ragdbt lineage stripe__balance_transactions --depth 1
uvicorn ragdbt.api:app --reload          # POST /ask, GET /lineage/{model}, GET /health
streamlit run app/streamlit_app.py
```

Recherche hybride avec embeddings (environ 1 Go à télécharger la première fois) : `pip install -e ".[dense]"`, puis l'option `--dense`.

Coût : une question appelle Claude deux fois (réécriture avec Haiku, réponse avec Sonnet), pour environ 700 jetons d'entrée côté réponse. L'évaluation de bout en bout ajoute un appel de juge par question.

## Évaluation

Chaque question est annotée avec les chunks qui contiennent la réponse (motifs glob acceptés, vérifiés à chaque exécution), une réponse de référence et une catégorie : définition de colonne, granularité, test, lignage, table source, hors corpus. Les questions existent en français et en anglais pour isoler l'effet de la langue.

| Métrique | Ce qu'elle mesure |
|---|---|
| Hit@k, MRR@10 | Qualité de la recherche, sans LLM |
| Réponse quand la doc la contient | Le système ne s'abstient pas à tort |
| Abstention hors corpus | Le système refuse d'inventer |
| Réponses appuyées sur une source | Au moins une citation valide, ou une abstention |
| Citation de la bonne source | Une des sources citées est un chunk de référence |
| Exactitude (juge) | Claude compare la réponse à la référence et renvoie un verdict JSON |

## Limites

- Un seul annotateur et 48 questions : les écarts de quelques points ne sont pas significatifs.
- Le juge LLM peut se tromper ; ses verdicts sont conservés avec leur justification pour relecture.
- Le lignage est extrait par expressions régulières. Le `manifest.json` produit par `dbt parse` serait une source plus robuste (macros, packages, modèles désactivés).
- Seule la documentation est indexée, pas la logique SQL : l'assistant ne sait pas expliquer un calcul qui n'est pas décrit en YAML.
- L'API n'a ni authentification ni limitation de débit : elle est prévue pour une démonstration locale.

## Pistes

Mesurer la réécriture et les embeddings sur le jeu de contrôle ; ajouter un reranker ; lire le `manifest.json` ; enrichir le jeu d'évaluation avec un second annotateur ; brancher l'assistant sur la documentation d'un projet dbt interne.

## Structure

```
src/ragdbt/
  parsing.py     lecture du projet dbt (YAML, blocs doc, refs SQL)
  chunks.py      découpage structuré
  lineage.py     graphe amont / aval
  glossary.py    expansion de requête français → anglais
  retrieval.py   BM25, embeddings e5, liaison d'identifiants, fusion RRF
  llm.py         prompts, appel Claude, contrôle des citations et de l'abstention
  pipeline.py    orchestration et journal JSONL
  evaluate.py    métriques de recherche et de génération, juge
  cli.py, api.py
app/streamlit_app.py
eval/            questions annotées et résultats
tests/           tests unitaires sur un mini projet dbt
```

## Licences

Code sous licence MIT. Le corpus n'est pas redistribué : il est téléchargé depuis son dépôt d'origine (Apache 2.0, © Fivetran) au commit `348c8954`.
