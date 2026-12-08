# BE2 : notes sur le travail fait (étapes 1 à 3)

## 1. Le sujet

Une requête = un article (on n'a que son titre). Pour chaque requête, environ 30 candidats : en général 5 cités (positifs) et 25 tirés au hasard (négatifs). Le moteur donne un score à chaque candidat, les cités doivent être en haut.

- `corpus.jsonl` : 25 657 articles (titre, résumé, auteurs, année, références, cité par)
- `queries.jsonl` : 1 000 requêtes, titre seulement
- `valid.tsv` : labels pour 700 requêtes (requête, candidat, 0 ou 1)

Minimum demandé : une approche creuse, une dense, une avec le graphe de citations. Plus le rapport (5 à 8 pages) et les prédictions sur le test, pour le 17/12/26.

Fait : creuse et dense (parties 1 à 5). Reste : graphe, LDA, combinaison, test, rapport.

## 2. Chargement et exploration (parties 1 et 2)

On charge tout dans des dictionnaires `{id: article}` pour retrouver un article par son id instantanément. `qrels[requete][candidat]` vaut 1 si cité, 0 sinon.

| | valeur |
|---|---|
| paires requête / candidat | 20 950 |
| paires positives | 3 450 (16,5 %) |
| requêtes avec 5 positifs | 661 sur 700 |
| articles sans résumé | 344 |

Aucune requête n'est dans le corpus : côté requête on n'a que le titre, côté candidat titre + résumé.

`CountVectorizer` sur les titres donne une matrice 25 657 x 20 075 (articles x mots) remplie à 0,05 % seulement, donc stockée en matrice creuse. Les mots les plus fréquents sont "of", "and", "for" (inutiles), et la moitié du vocabulaire n'apparaît qu'une fois (loi de Zipf). D'où l'idée de pondérer les mots avec TF-IDF.

![Les 30 mots les plus fréquents](../rapport/figures/top_mots.png)

## 3. Approche creuse (partie 3)

**Cosinus** : mesure l'angle entre deux vecteurs, entre 0 (aucun mot commun) et 1. Ne dépend pas de la longueur du texte.

**TF-IDF** : un mot pèse plus s'il est fréquent dans le document mais rare dans le corpus. "of" pèse presque 0.

**Évaluation**, moyennée sur les 700 requêtes, avec k = 5 car il faut retrouver 5 citations :

- précision@5 : part de vrais cités dans le top 5
- rappel@5 : part des vrais cités qui sont dans le top 5
- F1@5 : moyenne harmonique des deux
- AUC : probabilité qu'un positif ait un meilleur score qu'un négatif (0,5 = hasard, 1 = parfait). Regarde tout le classement, pas seulement le top 5.

Précision et rappel sont presque égaux car presque toutes les requêtes ont exactement 5 positifs.

**Le code** :

- `evaluer(fonction_score, qrels)` prend n'importe quelle fonction de score, donc le même code évalue tous les moteurs. Elle renvoie une ligne par requête (pour les histogrammes).
- `creer_score_tfidf(avec_resume, **params)` apprend le vectoriseur une seule fois puis renvoie la fonction de score. Les `**params` vont direct dans `TfidfVectorizer` pour tester des variantes.
- Pour la requête on fait `transform` et pas `fit_transform`, pour garder le même vocabulaire que les documents.

| variante | F1@5 | AUC |
|---|---|---|
| comptage, titres | 0,462 | 0,717 |
| TF-IDF, titres | 0,515 | 0,734 |
| TF-IDF, titres, sans mots-outils | 0,506 | 0,723 |
| TF-IDF, titre+résumé, sans mots-outils | 0,617 | 0,805 |
| + sublinear_tf | 0,618 | 0,805 |
| + bigrammes | 0,615 | 0,804 |

- Le résumé aide le plus (+0,10) : un titre seul a souvent zéro mot en commun avec la requête.
- TF-IDF bat le comptage (+0,05) grâce au poids faible des mots courants.
- Mots-outils, sublinear_tf, bigrammes : aucun effet, TF-IDF gère déjà les mots courants.

## 4. Approche dense (parties 4 et 5)

Un sentence-transformer transforme un texte en vecteur, entraîné pour que deux textes sur le même sujet soient proches même sans mot commun ("CNN" et "convolutional network").

- **all-MiniLM-L6-v2** : petit, rapide, généraliste, 384 dimensions, coupe à 256 tokens.
- **allenai-specter** : entraîné sur des articles scientifiques et leurs citations, 768 dimensions, format "titre[SEP]résumé".

**Le code** :

- `calculer_embeddings` encode articles et requêtes, vecteurs normalisés (donc cosinus = produit scalaire), et sauvegarde en `.npy` dans `data/embeddings/`.
- `charger_embeddings` recharge le fichier s'il existe, sinon calcule. Calcul : 1 min (MiniLM) et 7 min 30 (SPECTER) sur GPU.
- `creer_score_dense` renvoie une fonction de score, donc `evaluer` marche sans changement.
- `moteur(q_id, candidats, fonction_score)` trie les candidats. Il prend la liste en argument pour servir aussi sur le test.

| moteur | F1@5 | AUC |
|---|---|---|
| meilleur TF-IDF | 0,618 | 0,805 |
| MiniLM | 0,809 | 0,956 |
| SPECTER | 0,804 | 0,962 |

![AUC par requête](../rapport/figures/auc_par_requete.png)

- Gros saut : +0,19 en F1@5, +0,15 en AUC.
- MiniLM et SPECTER à égalité, MiniLM 8 fois plus rapide.
- Avec le dense, 86 % (MiniLM) et 90 % (SPECTER) des requêtes ont une AUC d'au moins 0,9.
- Erreurs typiques : des articles du même domaine général mais pas cités. Le graphe peut aider là.

## 5. Questions possibles

**Pourquoi le cosinus ?** Insensible à la longueur : un titre et un long résumé sur le même sujet restent proches.

**Pourquoi l'AUC en plus du F1 ?** Le F1@5 ne voit que le top 5. L'AUC voit si une citation est 6e ou 25e.

**Pourquoi sauvegarder les embeddings ?** Plusieurs minutes de calcul (bien plus sans GPU), toujours le même résultat.

**Pourquoi SPECTER pas meilleur ?** Pas sûr. Pistes : MiniLM est entraîné sur beaucoup plus de données, et nos requêtes n'ont que le titre alors que SPECTER est entraîné avec titre + résumé.

## 6. Pour la suite

- Graphe : `metadata.references` des requêtes contient 65 % des positifs de `valid.tsv` (2 260 sur 3 450). C'est presque la réponse : demander aux profs si c'est autorisé.
- Combiner : score = a x dense + (1 - a) x TF-IDF, a choisi sur valid.
- Test : `moteur` prend déjà une liste de candidats.

Relancer : données dans `data/`, `pip install -r requirements.txt`, puis toutes les cellules dans l'ordre (environ 9 min la première fois).
