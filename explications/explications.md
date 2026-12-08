# BE2 : notes sur le travail fait (étapes 1 à 3)

## 1. Le problème, en une image

Imagine un article scientifique, par exemple "Bearish-Bullish Sentiment Analysis on Financial Microblogs". À la fin de cet article il y a une bibliographie : les articles qu'il cite.

Le jeu du BE : on nous donne le titre de cet article (la **requête**) et une liste d'environ 30 articles (les **candidats**). Parmi eux, 5 sont vraiment dans sa bibliographie (les **positifs**), et environ 25 ont été pris au hasard (les **négatifs**). On doit deviner lesquels sont les 5 cités.

Notre programme ne "devine" pas directement. Il fait toujours la même chose :

1. il donne une **note** (un score) à chaque candidat : plus la note est haute, plus le candidat ressemble à la requête,
2. il **trie** les candidats par note,
3. on regarde si les 5 vrais cités sont bien en haut de la liste.

Tout le projet consiste à trouver la meilleure façon de calculer cette note. On en teste plusieurs et on compare.

## 2. Les données

| fichier | contenu | taille |
|---|---|---|
| `corpus.jsonl` | tous les articles : titre, résumé, auteurs, année, références | 25 657 articles |
| `queries.jsonl` | les requêtes : **titre seulement**, pas de résumé | 1 000 requêtes |
| `valid.tsv` | la correction : pour chaque (requête, candidat), 1 si cité, 0 sinon | 700 requêtes |

`valid.tsv` est notre "corrigé" : c'est grâce à lui qu'on peut mesurer si notre moteur marche. Plus tard on recevra `test_final.tsv`, sans corrigé, et on enverra nos prédictions au leaderboard.

Ce qu'on a vérifié en explorant (partie 2 du notebook) :

- 20 950 paires (requête, candidat), dont 3 450 positives (16,5 %). Donc si on choisissait au hasard, on aurait raison environ 1 fois sur 6.
- 661 requêtes sur 700 ont exactement 5 positifs et 30 candidats.
- Tous les candidats sont dans le corpus, donc on a toujours leur titre et leur résumé (sauf 344 articles qui n'ont pas de résumé).
- Aucune requête n'est dans le corpus : pour la requête on n'a **que le titre**. C'est déséquilibré : peu de texte d'un côté, beaucoup de l'autre.

**Ce qu'il faut rendre** : au moins une méthode de chaque famille (creuse, dense, graphe), un rapport de 5 à 8 pages, les prédictions sur le test. Avant le 17/12/26.
**Où on en est** : les familles creuse et dense sont faites. Il reste le graphe, LDA, la combinaison des méthodes, le test et le rapport.

## 3. Comment on sait si un moteur est bon

Avant de construire des moteurs, il faut une façon de les noter. On utilise 4 mesures. Prenons un petit exemple : 2 positifs (P1, P2) et 3 négatifs (N1, N2, N3), et notre moteur les classe dans cet ordre :

**P1, N1, P2, N2, N3**

Ici on regarde le top 2 (dans le vrai projet c'est le top 5, car il y a 5 citations à trouver).

- **Précision@2** : dans le top 2 (P1, N1), combien sont de vrais cités ? 1 sur 2, donc 0,5.
- **Rappel@2** : parmi les vrais cités (P1, P2), combien sont dans le top 2 ? 1 sur 2, donc 0,5.
- **F1** : une moyenne des deux (moyenne harmonique). Ici 0,5.
- **AUC** : on fait tous les duels "un positif contre un négatif" (2 x 3 = 6 duels) et on compte combien de fois le positif est classé plus haut. P1 bat N1, N2, N3 (3 duels gagnés). P2 bat N2 et N3 mais pas N1 (2 gagnés). AUC = 5/6 = 0,83.

À retenir :

- précision, rappel et F1 ne regardent **que le haut de la liste** ;
- l'AUC regarde **toute la liste** : un cité classé 6e au lieu de 25e améliore l'AUC, même s'il n'est pas dans le top 5 ;
- AUC = 0,5 c'est le hasard, 1 c'est parfait ;
- dans nos données, presque toutes les requêtes ont exactement 5 positifs et on prend le top 5, donc précision et rappel sont presque égaux.

On calcule ces mesures pour chacune des 700 requêtes, puis on fait la moyenne.

**Dans le code**, c'est la fonction `evaluer(fonction_score, qrels)`. On lui donne une fonction qui sait noter des candidats, et elle fait tout le reste : pour chaque requête, elle note les candidats, les trie, calcule les 4 mesures, et renvoie un tableau (une ligne par requête). Comme elle accepte n'importe quelle fonction de note, on réutilise exactement la même pour tous les moteurs. C'est ce qui rend la comparaison honnête.

## 4. Famille 1 : l'approche creuse (compter les mots)

### L'idée

Deux articles qui parlent du même sujet utilisent les mêmes mots. Donc on représente chaque texte par la liste des mots qu'il contient, et on compare les listes.

### Transformer un texte en vecteur

On fait un grand tableau : une ligne par article, une colonne par mot du vocabulaire, et dans chaque case le nombre de fois que le mot apparaît. C'est la **matrice Documents x Termes**, faite par `CountVectorizer` :

- `fit` : lit tous les titres et construit la liste des mots (le vocabulaire) ;
- `transform` : remplit le tableau.

Pour nos titres, le tableau fait 25 657 lignes x 20 075 colonnes. Mais un titre a une dizaine de mots, donc presque toutes les cases valent 0 (seulement 0,05 % sont remplies). On appelle ça une matrice **creuse**, d'où le nom de l'approche. Python ne stocke que les cases non nulles, sinon ça prendrait une mémoire énorme.

### Le problème des mots courants

En comptant les mots de tous les titres, on voit que les plus fréquents sont "of", "and", "for", "in", "the".

![Les 30 mots les plus fréquents](../rapport/figures/top_mots.png)

Ces mots sont partout et ne disent rien du sujet. Pourtant, avec un simple comptage, deux titres qui n'ont que "of" en commun ont une note non nulle. Et à l'autre bout, la moitié du vocabulaire n'apparaît qu'une seule fois (c'est la loi de Zipf : quelques mots très fréquents, énormément de mots rares).

### La solution : TF-IDF

TF-IDF donne un **poids** à chaque mot au lieu de juste le compter :

- **TF** (term frequency) : le mot est-il souvent dans **ce** document ? Si oui, il compte plus.
- **IDF** (inverse document frequency) : le mot est-il rare dans **le corpus** ? Si oui, il compte plus.

Résultat : "of", qui est dans des milliers de titres, a un poids presque nul. "microfluidically", qui est très rare, a un gros poids. Les mots qui comptent sont les mots spécifiques au sujet.

### Comparer deux vecteurs : le cosinus

Une fois qu'on a deux vecteurs, on calcule leur **similarité cosinus** : on regarde l'angle entre les deux. Même direction (mêmes mots, mêmes proportions) donne 1 ; aucun mot en commun donne 0. L'avantage : ça ne dépend pas de la longueur du texte, donc un titre court et un long résumé sur le même sujet peuvent quand même avoir une note élevée.

Exemple réel du notebook, avec la requête "A Microfluidically Reconfigurable Dual-Band Slot Antenna..." :

- un candidat **cité** ("...Reconfigurable Folded Slot Antenna...") : cosinus 0,286, mots communs : antenna, reconfigurable, slot ;
- un candidat **non cité** ("Integration of Modular Process Units...") : cosinus 0,095, seul mot commun : "of".

Le comptage marche déjà un peu, mais "of" donne des points pour rien. C'est ce que TF-IDF corrige.

### Ce que fait le code

- `recherche(mots_cles)` : un petit moteur de démonstration. On tape des mots clés, il renvoie les 10 articles du corpus les plus proches. Important : pour la requête on utilise `transform` et pas `fit`, pour qu'elle utilise **le même vocabulaire** que les articles (sinon les colonnes ne correspondraient pas).
- `score_count(q_id, candidats)` : note les candidats avec le simple comptage.
- `creer_score_tfidf(avec_resume, **params)` : prépare un moteur TF-IDF. Elle apprend le vocabulaire et les poids **une seule fois** sur tout le corpus, puis renvoie une fonction qui note les candidats d'une requête. `avec_resume` choisit si un candidat est représenté par son titre seul ou par titre + résumé. `**params` permet de passer des options au `TfidfVectorizer` (retirer les mots-outils, etc.) sans réécrire la fonction.

### Résultats

On a changé **une seule chose à la fois**, pour savoir ce qui aide vraiment :

| variante | F1@5 | AUC |
|---|---|---|
| comptage simple, titres | 0,462 | 0,717 |
| TF-IDF, titres | 0,515 | 0,734 |
| TF-IDF, titres, sans mots-outils | 0,506 | 0,723 |
| TF-IDF, titre + résumé, sans mots-outils | 0,617 | 0,805 |
| + sublinear_tf | 0,618 | 0,805 |
| + paires de mots (bigrammes) | 0,615 | 0,804 |

Comment le lire :

- **comptage vers TF-IDF : +0,05.** Les mots courants ne donnent plus de points pour rien.
- **ajouter le résumé : +0,10, le plus gros gain.** Avec seulement deux titres, il y a souvent zéro mot en commun, donc une note de 0 pour tout le monde. Le résumé donne beaucoup plus de mots, donc plus de chances d'en avoir en commun avec la requête.
- **retirer les mots-outils : aucun gain.** TF-IDF leur donnait déjà un poids presque nul.
- **sublinear_tf et bigrammes : aucun gain** (écarts plus petits que 0,005).

**À retenir** : le meilleur moteur creux trouve environ 62 % des citations dans son top 5. Sa limite : il ne voit que les mots **identiques**. "CNN" et "convolutional neural network" sont pour lui deux choses sans rapport.

## 5. Famille 2 : l'approche dense (comprendre le sens)

### L'idée

Au lieu de compter les mots, on utilise un réseau de neurones déjà entraîné (un **sentence-transformer**) qui lit un texte et le transforme en une liste de quelques centaines de nombres : un **embedding**. On peut voir ça comme un point dans un espace. Le modèle a été entraîné pour que deux textes qui ont le même **sens** donnent des points proches, même s'ils n'ont aucun mot en commun.

On l'appelle "dense" parce que, contrairement à la matrice creuse, tous les nombres du vecteur sont utilisés (pas de zéros partout).

La note d'un candidat reste le cosinus, mais entre embeddings au lieu de vecteurs de mots.

### Les deux modèles testés

| | all-MiniLM-L6-v2 | allenai-specter |
|---|---|---|
| entraîné sur | des textes généraux (paires de phrases) | des articles scientifiques et leurs citations |
| taille du vecteur | 384 | 768 |
| texte lu au maximum | 256 tokens (la suite est coupée) | 512 tokens |
| temps de calcul (GPU) | environ 1 min | environ 7 min 30 |

MiniLM est le modèle conseillé dans le sujet. SPECTER est intéressant car il a été entraîné exactement pour notre tâche : rapprocher un article de ceux qu'il cite.

### Ce que fait le code

- `calculer_embeddings(nom_modele, sep)` : passe tous les articles (titre + résumé) et toutes les requêtes (titre) dans le modèle, et **sauvegarde** le résultat dans `data/embeddings/`. Pourquoi sauvegarder : le calcul est long (et beaucoup plus long sans GPU), et il donne toujours le même résultat. On le fait une fois, après on recharge. `sep` est le séparateur entre titre et résumé : SPECTER a été entraîné avec "[SEP]", donc on lui donne ce format.
- On demande des vecteurs **normalisés** (`normalize_embeddings=True`) : ils ont tous une longueur de 1. Dans ce cas le cosinus est juste un produit scalaire, plus simple et plus rapide.
- `charger_embeddings(nom_modele)` : si le fichier existe, on le lit ; sinon on lance le calcul.
- `creer_score_dense(nom)` : renvoie une fonction de note, exactement comme pour TF-IDF. Donc `evaluer` marche sans rien changer.
- `moteur(q_id, candidats, fonction_score)` : renvoie les candidats triés du plus proche au moins proche. On lui donne la liste des candidats en argument (au lieu de la lire dans `valid.tsv`) pour pouvoir l'utiliser tel quel sur le fichier de test.

### Résultats

| moteur | F1@5 | AUC |
|---|---|---|
| meilleur TF-IDF | 0,618 | 0,805 |
| MiniLM | 0,809 | 0,956 |
| SPECTER | 0,804 | 0,962 |

On passe d'environ 62 % à 81 % des citations retrouvées dans le top 5. C'est de loin le plus gros gain du projet.

![AUC par requête](../rapport/figures/auc_par_requete.png)

Ce graphique montre, pour chaque moteur, combien de requêtes ont telle AUC. Avec TF-IDF (en bleu), beaucoup de requêtes sont moyennes (entre 0,5 et 0,9). Avec les modèles denses, presque tout est collé à droite : 86 % (MiniLM) et 90 % (SPECTER) des requêtes ont une AUC d'au moins 0,9.

Comment le lire :

- **le dense bat largement le creux**, parce qu'il reconnaît les synonymes et les sujets proches ;
- **MiniLM et SPECTER sont à égalité**, alors qu'on attendait mieux de SPECTER. MiniLM est 8 fois plus rapide, donc c'est un bon choix par défaut ;
- **les erreurs qui restent** : en regardant des exemples, les faux positifs sont souvent des articles du **même domaine général** mais pas cités (par exemple un article sur "Business Intelligence" pour une requête sur le partage de données de recherche). Le texte seul ne peut pas savoir qui cite qui. C'est là que le graphe de citations pourra aider.

## 6. Récapitulatif

| | creux (TF-IDF) | dense (embeddings) |
|---|---|---|
| un texte devient | un vecteur de comptes de mots, presque que des zéros | un vecteur de 384 ou 768 nombres |
| deux textes sont proches si | ils ont les mêmes mots | ils ont le même sens |
| point fort | simple, rapide, explicable | comprend les synonymes |
| point faible | rate les synonymes | plus lent, boîte noire |
| meilleur F1@5 | 0,618 | 0,809 |

## 7. Questions que le prof peut poser

**Pourquoi le cosinus et pas la distance ?** Le cosinus ne dépend pas de la longueur du texte. Notre requête est un titre court et le candidat un long résumé : avec une distance, ils seraient loin même sur le même sujet.

**Pourquoi l'AUC en plus du F1 ?** Le F1@5 ne regarde que le top 5. L'AUC regarde tout le classement, donc elle voit aussi les progrès en dessous du top 5.

**Pourquoi précision et rappel sont presque identiques ?** On prend le top 5 et presque toutes les requêtes ont 5 positifs : on divise le même nombre par 5 dans les deux cas.

**Pourquoi `transform` et pas `fit_transform` pour la requête ?** Pour que la requête utilise le même vocabulaire et les mêmes poids que les articles.

**Pourquoi retirer les mots-outils n'aide pas ?** TF-IDF leur donne déjà un poids presque nul.

**Pourquoi sauvegarder les embeddings ?** Calcul long, résultat toujours identique.

**Pourquoi SPECTER n'est pas meilleur ?** On n'a pas de réponse sûre. Deux pistes : MiniLM a été entraîné sur beaucoup plus de données, et nos requêtes n'ont que le titre alors que SPECTER a été entraîné avec titre + résumé des deux côtés.

## 8. La suite

- **Graphe de citations** (parties 7 et 8). Attention : le champ `references` des requêtes contient déjà 65 % des positifs de `valid.tsv` (2 260 sur 3 450). L'utiliser, c'est presque lire la correction. Il faut demander aux profs si c'est autorisé.
- **Combiner creux et dense** : note finale = a x note dense + (1 - a) x note TF-IDF, en choisissant a sur `valid.tsv`.
- **Test** : `moteur` prend déjà une liste de candidats, il suffira de lire `test_final.tsv`.

Pour relancer le notebook : mettre les données dans `data/`, faire `pip install -r requirements.txt`, puis lancer toutes les cellules dans l'ordre (environ 9 minutes la première fois, le temps de calculer les embeddings).

## 9. Petit lexique

- **requête** : l'article dont on cherche les citations (on n'a que son titre).
- **candidat** : un article à noter pour une requête.
- **positif / négatif** : candidat vraiment cité / pas cité.
- **vecteur** : une liste de nombres qui représente un texte.
- **matrice creuse** : un tableau presque rempli de zéros, stocké en ne gardant que les cases non nulles.
- **mot-outil** (stop word) : mot très courant sans sens propre ("of", "the", "and").
- **TF-IDF** : poids d'un mot, élevé s'il est fréquent dans le document et rare dans le corpus.
- **cosinus** : similarité entre deux vecteurs, de 0 (rien en commun) à 1 (identiques en direction).
- **embedding** : vecteur dense produit par un réseau de neurones, qui représente le sens d'un texte.
- **normaliser** : ramener un vecteur à une longueur de 1.
- **token** : morceau de mot lu par le modèle ; un mot fait un ou plusieurs tokens.
