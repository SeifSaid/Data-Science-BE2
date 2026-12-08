# Recherche d'information dans la littérature scientifique

Projet du MOD 7.2 (Introduction à la science des données), Centrale Lyon, BE séances 4 à 6.

**Groupe :** Mohamed Souhaieb Zabi, Seifeddine Said, Abdelhak Tantaoui Elaraqi

Pour un article « requête », le moteur classe une trentaine d'articles candidats afin de retrouver
les articles qu'il cite (en général 5 positifs) parmi des articles tirés au hasard (négatifs).

Trois familles de représentations sont comparées, puis combinées par apprentissage supervisé :

- **creuse** : TF, TF-IDF (avec mots-outils retirés, racinisation), BM25 ;
- **dense** : LSA, Word2Vec, sentence-transformers (all-MiniLM-L6-v2), avec retour de pertinence simulé (Rocchio) ;
- **structure** : graphe de citations (lien direct, co-citation, couplage, chemins de longueur 2,
  PageRank, popularité), lissage des vecteurs par les voisins, DeepWalk.

## Contenu du dépôt

| Fichier / dossier | Rôle |
|---|---|
| `moteur_recherche.py` | chaîne complète en ligne de commande : chargement, représentations, évaluation, combinaisons, figures, prédictions |
| `BE_recherche_information.ipynb` | notebook qui suit les mêmes étapes, avec les résultats commentés |
| `resultats/` | tableaux (`methodes_seules.csv`, `combinaisons.csv`) et figures produits par le script |
| `rapport/` | rapport et figures |
| `analyse.ipynb` | notebook du sujet, complété en parallèle (parties 1 à 5, branche `seif`) |
| `consignes/` | consignes du BE |
| `requirements.txt` | dépendances |

## Installation

Python 3.12 est conseillé. Le code tourne aussi en Python 3.14 et 3.15, mais **gensim n'est pas
encore disponible pour ces versions** : Word2Vec et DeepWalk sont alors automatiquement sautés
(le reste fonctionne normalement).

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate     Linux / macOS : source .venv/bin/activate
pip install -r requirements.txt
```

## Données

Les données ne sont pas versionnées. Placer les fichiers fournis par les enseignants dans `data/` :

```
data/
├── corpus.jsonl      # ~25 700 articles (titre, résumé, auteurs, année, références, cited_by)
├── queries.jsonl     # 1 000 requêtes (le champ "text" contient le titre)
├── valid.tsv         # 700 requêtes annotées : query-id, corpus-id, score (1 = cité)
└── test_final.tsv    # paires du test final, quand il sera fourni
```

## Utilisation

```bash
# toutes les méthodes sauf sentence-transformers (~1 min 30)
python moteur_recherche.py --data data --figures

# + encodeur sentence-transformers (téléchargement du modèle au premier lancement ;
#   l'encodage du corpus prend ~35 min sur CPU, puis les embeddings sont rechargés depuis cache/)
python moteur_recherche.py --data data --figures --sbert

# + thèmes LDA (exploration)
python moteur_recherche.py --data data --sbert --lda

# prédictions sur le test final (modèle « toutes les informations » entraîné sur les 700 requêtes)
python moteur_recherche.py --data data --sbert --test data/test_final.tsv --out predictions.tsv
```

`predictions.tsv` reprend le format de `valid.tsv` (1 pour les 5 candidats retenus par requête) ;
`predictions_scores.tsv` contient les scores continus.

Le notebook s'exécute de haut en bas après avoir placé les données dans `data/`
(paramètres `USE_SBERT` et `SBERT_MODEL` dans la première cellule).

## Évaluation

Pour chaque requête, les candidats sont triés par score et les 5 premiers sont renvoyés.
Mesures moyennées sur les requêtes : précision@5, rappel@5, F-mesure@5, AUC et MAP.
Les combinaisons sont évaluées par validation croisée à 5 blocs **groupés par requête**
(une requête n'est jamais à la fois en apprentissage et en test).

Quatre scénarios de combinaison sont comparés :

- **A. texte seul** : scores creux et denses ;
- **B. nouvel article** : A + métadonnées connues pour un article neuf (auteurs, années, popularité du candidat) ;
- **C. structure seule** : signaux du graphe de citations ;
- **D. toutes les informations**.

Les scénarios C et D utilisent les références de la requête, fournies dans `queries.jsonl` :
une partie des articles cités y figure directement, ce qui explique des scores proches du maximum.
Les scénarios A et B mesurent la difficulté du problème sans cette information.
