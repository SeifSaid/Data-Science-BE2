#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BE MOD 7.2 — Recherche d'information dans la littérature scientifique
=====================================================================

Problème : pour un article « requête », classer ~30 articles candidats afin de
retrouver les articles qu'il cite (en général 5 positifs) parmi ~25 articles
tirés au hasard (négatifs). C'est un problème de classement (ranking), que l'on
traite comme une classification binaire « cité / pas cité » (cours ch. 2, 2.7).

Organisation du code (le notebook suit les mêmes étapes) :
     1. Chargement des données
     2. Analyse du dataset et signaux de structure                  (cours ch. 2 et ch. 7)
     3. Évaluation : précision, rappel, F-mesure @5, AUC, MAP      (cours ch. 2 ; ch. 5-6, 3.8)
     4. Approche creuse : TF, TF-IDF, BM25 et prétraitements       (cours ch. 5-6, 3.4 à 3.8)
     5. Approche dense : LSA, Word2Vec, sentence-transformers       (cours ch. 5-6, 3.10 à 3.13 et partie 5)
     6. Retour de pertinence simulé (Rocchio)                       (initiative, hors cours)
     7. Modèle thématique LDA (exploration)                         (lien avec les modèles de mélange, ch. 3)
     8. Graphe de citations : statistiques et centralités           (cours ch. 7, parties 1 à 3)
     9. Approche structure : voisinage, DeepWalk                    (cours ch. 7, parties 5 et 6)
    10. Calcul de toutes les caractéristiques d'un ensemble de paires
    11. Combinaison des approches : modèle appris + validation croisée (cours ch. 2)
    12. Prédictions sur le jeu de test
    13. Figures
    14. Programme principal

Utilisation (voir README.md) :
    python moteur_recherche.py --data data --figures                 # toutes les méthodes sauf sentence-transformers
    python moteur_recherche.py --data data --figures --sbert         # + encodeur pré-entraîné all-MiniLM-L6-v2
    python moteur_recherche.py --data data --sbert --test data/test_final.tsv --out predictions.tsv
"""

# ---------------------------------------------------------------------------
# 0. Imports et paramètres
# ---------------------------------------------------------------------------
import argparse
import json
import math
import os
import time
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import networkx as nx
from scipy import sparse
from scipy.stats import rankdata
from sklearn.decomposition import LatentDirichletAllocation, TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42   # graine aléatoire : mêmes résultats à chaque exécution
K = 5       # chaque requête cite en général 5 candidats → on renvoie et on évalue le top 5
np.random.seed(SEED)


# ---------------------------------------------------------------------------
# 1. Chargement des données
# ---------------------------------------------------------------------------
def load_corpus(file_path):
    """Charge un fichier JSONL (une ligne = un article) dans un dictionnaire {identifiant: article}."""
    with open(file_path, encoding="utf-8") as f:
        return {d["_id"]: d for d in map(json.loads, f)}


def load_queries(file_path):
    """Les requêtes ont le même format que le corpus, mais leur champ « text » contient le titre."""
    return load_corpus(file_path)


def load_qrels(file_path):
    """Charge les jugements de pertinence : {requête: {candidat: 0 ou 1}}."""
    qrels = defaultdict(dict)
    with open(file_path, encoding="utf-8") as f:
        next(f)  # en-tête : query-id, corpus-id, score
        for line in f:
            q, c, s = line.rstrip("\n").split("\t")[:3]
            qrels[q][c] = int(float(s))
    return dict(qrels)


def load_pairs_file(file_path):
    """Lit un fichier de paires (valid.tsv ou test_final.tsv). Le test n'a pas forcément de colonne score."""
    df = pd.read_csv(file_path, sep="\t", dtype=str)
    df = df.rename(columns={"query-id": "query", "corpus-id": "cand", "score": "label"})
    if "label" in df:
        label = pd.to_numeric(df["label"], errors="coerce")
        if label.notna().all():
            df["label"] = label.astype(int)
        else:
            df = df.drop(columns="label")
    return df[[c for c in ("query", "cand", "label") if c in df]].reset_index(drop=True)


def make_pairs(qrels, seed=SEED):
    """Transforme les jugements en tableau (requête, candidat, label), lignes mélangées.

    Mélanger est une précaution : quand plusieurs candidats ont le même score, le tri garde
    l'ordre des lignes. Si l'ordre du fichier dépendait du label, une méthode faible en
    profiterait (fuite d'information). Avec des lignes mélangées, les ex aequo sont départagés
    au hasard.
    """
    rows = [(q, c, s) for q, cands in qrels.items() for c, s in cands.items()]
    pairs = pd.DataFrame(rows, columns=["query", "cand", "label"])
    return pairs.sample(frac=1, random_state=seed).reset_index(drop=True)


def doc_text(doc, field="title+abstract"):
    """Texte utilisé pour un article du corpus : le titre, ou le titre suivi du résumé."""
    title = (doc.get("title") or "").strip()
    if field == "title":
        return title
    abstract = (doc.get("text") or "").strip()   # 344 articles n'ont pas de résumé : il reste le titre
    return f"{title}. {abstract}"


def query_text(query):
    """Pour une requête, le champ « text » contient seulement le titre de l'article."""
    return (query.get("text") or "").strip()


def _year(meta):
    """Année de publication (None si elle est absente)."""
    y = meta.get("year")
    return int(y) if isinstance(y, (int, float)) and not math.isnan(y) else None


def print_feats(vectorizer, X, i, top=15):
    """Mots présents dans le document i (colonnes non nulles de la ligne i) et leur poids."""
    row = X[i].tocoo()
    vocab = vectorizer.get_feature_names_out()
    order = np.argsort(-row.data, kind="mergesort")[:top]
    return pd.DataFrame({"mot": vocab[row.col[order]], "poids": row.data[order].round(3)})


def display_side_by_side(*tables, titles=()):
    """Affiche plusieurs tableaux côte à côte dans le notebook."""
    from IPython.display import HTML, display
    titles = list(titles) + [""] * len(tables)
    html = "".join(f'<div style="display:inline-block;vertical-align:top;margin-right:28px">'
                   f"<b>{t}</b>{df.to_html()}</div>" for df, t in zip(tables, titles))
    display(HTML(html))


# ---------------------------------------------------------------------------
# 2. Analyse du dataset et signaux de structure
# ---------------------------------------------------------------------------
def dataset_summary(corpus, queries, qrels):
    """Chiffres clés : taille du corpus, nombre de paires, proportion de positifs…"""
    n_pairs = sum(len(c) for c in qrels.values())
    n_pos = sum(s for c in qrels.values() for s in c.values())
    sizes = pd.Series([len(c) for c in qrels.values()])
    pos = pd.Series([sum(c.values()) for c in qrels.values()])
    abstracts = pd.Series([len((d.get("text") or "").split()) for d in corpus.values()])
    titles = pd.Series([len(query_text(q).split()) for q in queries.values()])
    return pd.Series({
        "articles dans le corpus": len(corpus),
        "requêtes (queries.jsonl)": len(queries),
        "requêtes annotées (valid.tsv)": len(qrels),
        "requêtes sans annotation (futur test)": len(set(queries) - set(qrels)),
        "paires requête / candidat": n_pairs,
        "paires positives": n_pos,
        "part de positifs": round(n_pos / n_pairs, 3),
        "candidats par requête (médiane)": int(sizes.median()),
        "positifs par requête (min - max)": f"{pos.min()} - {pos.max()}",
        "mots par titre de requête (médiane)": int(titles.median()),
        "mots par résumé du corpus (médiane)": int(abstracts.median()),
        "articles du corpus sans résumé": int((abstracts == 0).sum()),
        "requêtes présentes dans le corpus": sum(q in corpus for q in queries),
    })


def compare_query_groups(corpus, queries, qrels):
    """Les requêtes du futur test (sans annotation) ressemblent-elles à celles de la validation ?"""
    rows = []
    for q, d in queries.items():
        m = d.get("metadata") or {}
        refs, cited_by = m.get("references") or [], m.get("cited_by") or []
        rows.append({"groupe": "validation (700)" if q in qrels else "test (300)",
                     "mots du titre": len(query_text(d).split()),
                     "année": _year(m),
                     "références connues": len(refs),
                     "références dans le corpus": sum(r in corpus for r in refs),
                     "citants dans le corpus": sum(c in corpus for c in cited_by)})
    return pd.DataFrame(rows).groupby("groupe").mean().T.round(2)


def word_frequencies(texts, top=20):
    """Mots les plus fréquents : somme des occurrences sur chaque colonne de la matrice documents × termes."""
    vec = CountVectorizer()
    X = vec.fit_transform(texts)
    freq = np.asarray(X.sum(axis=0)).ravel()
    order = np.argsort(-freq, kind="mergesort")
    vocab = vec.get_feature_names_out()
    table = pd.DataFrame({"mot": vocab[order[:top]], "occurrences": freq[order[:top]]})
    return table, freq[order]


SIGNALS = {
    "lien_direct": "la requête cite le candidat",
    "chemins_2": "chemin requête → x → candidat",
    "co_citation": "co-citation (un article cite les deux)",
    "couplage": "couplage (une référence commune)",
    "auteurs_communs": "au moins un auteur commun",
    "plus_recent": "candidat publié après la requête",
}


def signal_table(pairs, struct):
    """Part des paires positives et négatives où chaque signal de structure est présent (en %)."""
    rows = {}
    for col, name in SIGNALS.items():
        present = struct[col].to_numpy() > 0
        rows[name] = {"positifs": 100 * present[pairs["label"].to_numpy() == 1].mean(),
                      "négatifs": 100 * present[pairs["label"].to_numpy() == 0].mean()}
    return pd.DataFrame(rows).T.round(1)


COUNT_FEATURES = ["co_citation", "couplage", "chemins_2", "auteurs_communs"]   # comptes : passés au log


def structure_features(pairs, corpus, queries, pagerank=None):
    """Caractéristiques de structure de chaque paire (requête q, candidat c).

    Avec les citations de la requête (ses références et cited_by) :
    - lien_direct : q cite c, c'est-à-dire un arc q → c du graphe       (ch. 7, 1.1)
    - co_citation : nombre d'articles qui citent à la fois q et c        (voisins communs, ch. 7, 2.3)
    - couplage    : nombre de références communes à q et c               (voisins communs, ch. 7, 2.3)
    - chemins_2   : nombre de chemins q → x → c (q cite x qui cite c), c'est (A²)[q, c] (ch. 7, 1.4)
    Sans les citations de la requête (connues même pour un article tout neuf) :
    - auteurs_communs : les chercheurs citent souvent leurs propres travaux
    - plus_recent     : c est publié après q, donc q ne peut presque jamais le citer
    - ecart_annees    : âge du candidat au moment où la requête est écrite
    - popularite      : log(1 + nombre d'articles qui citent c, sans compter q) : centralité de degré.
                        Les articles déjà très cités le sont encore plus (attachement préférentiel, ch. 7, 3.1)
    - pagerank        : PageRank de c dans le graphe du corpus (sans les requêtes)
    """
    cache = {}

    def info(pid):
        if pid not in cache:
            d = corpus.get(pid) or queries.get(pid) or {}
            m = d.get("metadata") or {}
            cache[pid] = (set(m.get("references") or []), set(m.get("cited_by") or []),
                          set(m.get("authors") or []), _year(m))
        return cache[pid]

    pagerank = pagerank or {}
    rows = []
    for q, c in zip(pairs["query"], pairs["cand"]):
        q_ref, q_cb, q_au, q_year = info(q)
        c_ref, c_cb, c_au, c_year = info(c)
        known = q_year is not None and c_year is not None
        rows.append((
            float(c in q_ref or q in c_cb),
            len(q_cb & c_cb),
            len(q_ref & c_ref),
            len(q_ref & c_cb),
            len(q_au & c_au),
            float(known and c_year > q_year),
            float(q_year - c_year) if known else 0.0,   # année inconnue (0,3 % des articles) : écart mis à 0
            math.log1p(len(c_cb) - (q in c_cb)),
            pagerank.get(c, 0.0),
        ))
    cols = ["lien_direct", "co_citation", "couplage", "chemins_2", "auteurs_communs",
            "plus_recent", "ecart_annees", "popularite", "pagerank"]
    return pd.DataFrame(rows, columns=cols, index=pairs.index)


# ---------------------------------------------------------------------------
# 3. Évaluation (cours ch. 2 : précision, rappel, F-mesure, ROC/AUC ; ch. 5-6, 3.8)
# ---------------------------------------------------------------------------
def auc_score(labels, scores):
    """AUC = probabilité qu'un positif ait un meilleur score qu'un négatif, une égalité comptant 1/2.

    Astuce de calcul du cours (ch. 2) : compter, pour chaque positif, les négatifs classés en dessous.
    Ce compte se lit sur la somme des rangs des positifs (formule de Mann-Whitney).
    """
    r = rankdata(scores)                      # rangs croissants, ex aequo → rang moyen
    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    return (r[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def evaluate(pairs, score_col, k=K):
    """Évalue un score requête par requête, puis fait la moyenne sur les requêtes.

    Pour chaque requête, le moteur trie ses ~30 candidats et renvoie les k = 5 premiers :
      - précision@5 = citations parmi les 5 renvoyés / 5          VP / (VP + FP)
      - rappel@5    = citations parmi les 5 renvoyés / citations   VP / (VP + FN)
      - F-mesure@5  = 2PR / (P + R)
      - AUC         = qualité du classement complet (0,5 = hasard, 1 = parfait)
      - MAP         = précision moyenne : récompense les citations placées tout en haut
    Quand une requête a exactement 5 citations, précision@5 = rappel@5 = F-mesure@5.
    """
    y_all = pairs["label"].to_numpy()
    s_all = pairs[score_col].to_numpy(dtype=float)
    res = []
    for rows in pairs.groupby("query", sort=False).indices.values():
        y, s = y_all[rows], s_all[rows]
        y_sorted = y[np.argsort(-s, kind="mergesort")]   # tri stable : ex aequo départagés par l'ordre mélangé
        n_pos = y.sum()
        hits = y_sorted[:k].sum()
        p, r = hits / k, hits / n_pos
        f = 2 * p * r / (p + r) if hits else 0.0
        ap = np.mean(np.arange(1, n_pos + 1) / (np.flatnonzero(y_sorted) + 1))
        res.append((p, r, f, auc_score(y, s), ap))
    p, r, f, auc, ap = np.mean(res, axis=0)
    return {"précision@5": p, "rappel@5": r, "F-mesure@5": f, "AUC": auc, "MAP": ap}


def compare(pairs, columns):
    """Tableau comparatif : une ligne par méthode, une colonne par mesure."""
    return pd.DataFrame({c: evaluate(pairs, c) for c in columns}).T.round(3)


def max_precision_at_k(pairs, k=K):
    """Meilleure précision@5 possible : une requête qui n'a que 4 citations plafonne à 4/5."""
    n_pos = pairs.groupby("query")["label"].sum()
    return float(np.minimum(n_pos, k).mean() / k)


def ranked_candidates(pairs, query_id, score_col, corpus, k=K):
    """Candidats d'une requête triés par score ; ✓ marque les vraies citations."""
    g = pairs[pairs["query"] == query_id]
    g = g.iloc[np.argsort(-g[score_col].to_numpy(), kind="mergesort")]
    return pd.DataFrame({
        "score": g[score_col].round(3).to_numpy(),
        "cité ?": np.where(g["label"].to_numpy() == 1, "✓", ""),
        "renvoyé (top 5)": np.where(np.arange(len(g)) < k, "oui", ""),
        "titre du candidat": [corpus[c]["title"][:85] for c in g["cand"]],
    }, index=pd.RangeIndex(1, len(g) + 1, name="rang"))


# ---------------------------------------------------------------------------
# 4. Approche creuse : TF, TF-IDF, BM25 (cours ch. 5-6, 3.4 à 3.8)
# ---------------------------------------------------------------------------
def make_analyzer(stem=False, stop_words="english"):
    """Découpe un texte en mots (tokens), en minuscules (cours ch. 5-6, 3.6).

    - stop_words : on retire les mots-outils (the, of, and…), qui ne distinguent pas les articles ;
    - stem : racinisation de Porter (« networks » → « network », « optimization » → « optim »),
      pour que les variantes d'un même mot tombent dans la même colonne (bateau / bateaux, 3.9).
    """
    base = CountVectorizer(stop_words=stop_words).build_analyzer()
    if not stem:
        return base
    from nltk.stem import PorterStemmer
    stemmer, cache = PorterStemmer(), {}

    def analyzer(text):
        out = []
        for tok in base(text):
            s = cache.get(tok)
            if s is None:
                s = cache[tok] = stemmer.stem(tok)
            out.append(s)
        return out
    return analyzer


# Variantes testées, de la plus simple à la plus travaillée (démarche progressive).
SPARSE_VARIANTS = {
    # 1er encodage demandé par le sujet : CountVectorizer par défaut sur les titres
    "tf_titre": dict(field="title", weighting="tf", stop_words=None, stem=False),
    # on ajoute le résumé : beaucoup plus de mots pour décrire chaque candidat
    "tf_titre_resume": dict(field="title+abstract", weighting="tf", stop_words=None, stem=False),
    # pondération TF-IDF + suppression des mots-outils, des mots trop rares et trop fréquents
    "tfidf": dict(field="title+abstract", weighting="tfidf", stop_words="english", stem=False),
    # + racinisation
    "tfidf_stem": dict(field="title+abstract", weighting="tfidf", stop_words="english", stem=True),
}


def sparse_representation(doc_texts, q_texts, weighting="tfidf", stop_words="english", stem=False):
    """Matrice documents × termes du corpus, et vecteurs des requêtes dans le même vocabulaire.

    TF : nombre d'occurrences. TF-IDF : TF × log(N / df) ; un mot présent partout pèse 0 (ch. 5-6, 3.5).
    sublinear_tf remplace TF par 1 + log(TF) (un mot répété 10 fois ne compte pas 10 fois plus) ;
    min_df=2 retire les hapax et max_df=0.5 les mots présents dans plus de la moitié des articles (3.6).
    """
    analyzer = make_analyzer(stem=stem, stop_words=stop_words)
    if weighting == "tf":
        vec = CountVectorizer(analyzer=analyzer)
    else:
        vec = TfidfVectorizer(analyzer=analyzer, sublinear_tf=True, min_df=2, max_df=0.5)
    D = vec.fit_transform(doc_texts)   # fit : le vocabulaire est construit sur le corpus
    Q = vec.transform(q_texts)         # transform : les requêtes sont projetées dans le même espace
    return vec, D, Q


def pair_cosine(Q, D, qi, di):
    """Cosinus entre la requête qi[k] et le candidat di[k], pour toutes les paires d'un coup.

    cos(x, y) = x·y / (‖x‖ ‖y‖) : on normalise les lignes, puis on fait le produit scalaire (ch. 5-6, 3.7).
    Le cosinus ne dépend pas de la longueur des textes : utile ici, car la requête est un titre
    court et le candidat un titre suivi d'un résumé.
    """
    Qn, Dn = normalize(Q), normalize(D)
    if sparse.issparse(Qn):
        return np.asarray(Qn[qi].multiply(Dn[di]).sum(axis=1)).ravel()
    return np.einsum("ij,ij->i", Qn[qi], Dn[di])


def bm25_weights(counts, k1=1.2, b=0.75):
    """Pondération Okapi BM25, variante probabiliste du TF-IDF (ch. 5-6, 3.5).

    Par rapport au TF-IDF, le poids d'un mot sature quand il est répété (paramètre k1)
    et les documents longs sont pénalisés (paramètre b). k1 = 1,2 et b = 0,75 sont les valeurs usuelles.
    """
    counts = counts.tocsr().astype(np.float64)
    n_docs = counts.shape[0]
    df = np.bincount(counts.indices, minlength=counts.shape[1])
    idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5))
    doc_len = np.asarray(counts.sum(axis=1)).ravel()
    rows = np.repeat(np.arange(n_docs), np.diff(counts.indptr))
    W = counts.copy()
    tf = W.data
    W.data = tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len[rows] / doc_len.mean())) * idf[W.indices]
    return W


def bm25_pair_scores(Q_counts, W, qi, di):
    """Score BM25 d'une paire : somme des poids BM25 du candidat pour les mots de la requête."""
    Qb = (Q_counts > 0).astype(np.float64)
    return np.asarray(Qb[qi].multiply(W[di]).sum(axis=1)).ravel()


def search(keywords, vectorizer, D, doc_ids, corpus, top=10):
    """Petit moteur de recherche sur tout le corpus (algorithme du cours, ch. 5-6, 3.8).

    1) vecteur de la requête avec le même vocabulaire, 2) cosinus avec tous les documents,
    3) tri par similarité décroissante, 4) affichage des 10 premiers.
    """
    q = normalize(vectorizer.transform([keywords]))
    scores = (normalize(D) @ q.T).toarray().ravel()
    best = np.argsort(-scores, kind="mergesort")[:top]
    return pd.DataFrame({"cosinus": scores[best].round(3),
                         "titre": [corpus[doc_ids[i]]["title"][:100] for i in best]},
                        index=pd.RangeIndex(1, len(best) + 1, name="rang"))


# ---------------------------------------------------------------------------
# 5. Approche dense : LSA, Word2Vec, sentence-transformers (cours ch. 5-6)
# ---------------------------------------------------------------------------
def lsa_representation(D_tfidf, Q_tfidf, n_components=200, seed=SEED):
    """LSA : décomposition en valeurs singulières (SVD) tronquée de la matrice TF-IDF.

    Chaque article devient un vecteur dense de 200 nombres. Les axes sont des « variables
    latentes » (ch. 5-6, 3.3) : des groupes de mots qui apparaissent ensemble. Deux textes
    sans mot commun peuvent alors être proches s'ils parlent du même thème.
    """
    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    D_lsa = svd.fit_transform(D_tfidf)
    Q_lsa = svd.transform(Q_tfidf)
    return svd, normalize(D_lsa), normalize(Q_lsa)


def gensim_available():
    """gensim (Word2Vec, DeepWalk) n'a pas encore de version pour Python 3.14 : on vérifie sa présence."""
    try:
        import gensim  # noqa: F401
        return True
    except ImportError:
        return False


def train_word2vec(token_lists, dim=100, window=5, min_count=3, epochs=5, seed=SEED):
    """Word2Vec Skip-gram entraîné sur NOTRE corpus (ch. 5-6, 3.12).

    Skip-gram : à partir d'un mot, prédire les mots de sa fenêtre (±5 mots). Deux mots qui ont les
    mêmes voisins finissent avec des vecteurs proches. Avec plusieurs threads, le résultat peut
    varier très légèrement d'une exécution à l'autre.
    """
    from gensim.models import Word2Vec
    return Word2Vec(sentences=token_lists, vector_size=dim, window=window, min_count=min_count,
                    sg=1, negative=5, epochs=epochs, workers=min(4, os.cpu_count() or 1), seed=seed)


def w2v_text_vectors(token_lists, model, idf=None):
    """Vecteur d'un texte = moyenne des vecteurs de ses mots, pondérée par l'IDF.

    La pondération IDF donne plus de poids aux mots rares, qui portent le sujet de l'article.
    """
    out = np.zeros((len(token_lists), model.vector_size), dtype=np.float32)
    for i, toks in enumerate(token_lists):
        known = [t for t in toks if t in model.wv]
        if known:
            weights = [idf.get(t, 1.0) for t in known] if idf else None
            out[i] = np.average([model.wv[t] for t in known], axis=0, weights=weights)
    return normalize(out)


def sbert_embeddings(texts, model_name, cache_file, batch_size=64):
    """Encodeur dense pré-entraîné (sentence-transformers), conseillé par le sujet.

    Ces modèles sont des Transformers de type BERT (ch. 5-6, partie 5) entraînés à rapprocher les
    phrases de même sens ; on les compare sur le classement MTEB (ch. 5-6, 6.1). On encode une seule
    fois et on sauvegarde les vecteurs dans un fichier .npy (rechargé ensuite en une seconde).
    Avec 25 657 articles, le produit matriciel exact est instantané : un index FAISS n'est utile
    qu'à partir de millions de documents.
    """
    if os.path.exists(cache_file):
        return np.load(cache_file)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    E = model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                     normalize_embeddings=True, convert_to_numpy=True)
    os.makedirs(os.path.dirname(cache_file) or ".", exist_ok=True)
    np.save(cache_file, E)
    return E


# ---------------------------------------------------------------------------
# 6. Retour de pertinence simulé (méthode de Rocchio) — initiative, pas vue en cours
# ---------------------------------------------------------------------------
def prf_scores(pairs, first_scores, Q, D, qi, di, m=3, beta=1.0):
    """Retour de pertinence simulé (« pseudo-relevance feedback »).

    La requête n'est qu'un titre de 9 mots : on l'enrichit. Pour chaque requête,
      1) on prend les m = 3 candidats les mieux classés par une première méthode ;
      2) nouvelle requête = requête + β × moyenne de ces 3 vecteurs (formule de Rocchio, 1971) ;
      3) on recalcule le cosinus avec tous les candidats.
    La requête reste un « pseudo-document » (ch. 5-6, 3.3), mais plus riche. On n'utilise aucun
    label : seulement les candidats fournis, comme sur le vrai test.
    """
    Qn, Dn = normalize(Q), normalize(D)
    out = np.zeros(len(pairs))
    for rows in pairs.groupby("query", sort=False).indices.values():
        C = Dn[di[rows]]
        C = C.toarray() if sparse.issparse(C) else C
        q = Qn[qi[rows[0]]]
        q = q.toarray().ravel() if sparse.issparse(q) else q
        top = np.argsort(-first_scores[rows], kind="mergesort")[:m]
        q_new = q + beta * C[top].mean(axis=0)
        out[rows] = C @ (q_new / (np.linalg.norm(q_new) + 1e-12))
    return out


# ---------------------------------------------------------------------------
# 7. Modèle thématique LDA — partie exploratoire du sujet
# ---------------------------------------------------------------------------
def lda_topics(texts, n_topics=15, n_words=10, max_features=5000, seed=SEED):
    """LDA : chaque document est un mélange de thèmes, chaque thème une distribution sur les mots.

    Même idée que les modèles de mélange du clustering (ch. 3, 3.11) : un document appartient
    « plus ou moins » à chaque thème. LDA travaille sur des comptes (TF), pas sur du TF-IDF.
    """
    cv = CountVectorizer(stop_words="english", max_df=0.5, min_df=5, max_features=max_features)
    X = cv.fit_transform(texts)
    lda = LatentDirichletAllocation(n_components=n_topics, learning_method="online", max_iter=10,
                                    batch_size=512, random_state=seed)
    lda.fit(X)
    vocab = cv.get_feature_names_out()
    top = [", ".join(vocab[np.argsort(-comp)[:n_words]]) for comp in lda.components_]
    topics = pd.DataFrame({"mots les plus probables": top}, index=pd.RangeIndex(1, n_topics + 1, name="thème"))
    return cv, lda, topics


# ---------------------------------------------------------------------------
# 8. Graphe de citations (cours ch. 7)
# ---------------------------------------------------------------------------
def build_citation_graph(corpus, queries):
    """Graphe orienté : un arc A → B veut dire « A cite B » (ch. 7, 1.1).

    Nœuds : les articles du corpus et les requêtes. Pour chaque article, les métadonnées donnent ses
    références (articles qu'il cite) et cited_by (articles qui le citent). On ne garde que les arcs
    entre articles connus : les millions d'identifiants extérieurs n'ont ni titre ni résumé.
    """
    nodes = set(corpus) | set(queries)
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    for source in (corpus, queries):
        for pid, d in source.items():
            meta = d.get("metadata") or {}
            G.add_edges_from((pid, ref) for ref in meta.get("references") or [] if ref in nodes)
            G.add_edges_from((citer, pid) for citer in meta.get("cited_by") or [] if citer in nodes)
    return G


def graph_stats(G):
    """Indicateurs élémentaires du graphe (ch. 7, 1.3 et partie 3)."""
    indeg = np.array([d for _, d in G.in_degree()])
    outdeg = np.array([d for _, d in G.out_degree()])
    comps = list(nx.weakly_connected_components(G))
    return pd.Series(dtype=object, data={
        "nœuds": G.number_of_nodes(),
        "arcs (citations)": G.number_of_edges(),
        "densité": round(nx.density(G), 6),
        "degré entrant moyen": round(indeg.mean(), 2),
        "variance du degré entrant": round(indeg.var(), 1),
        "degré entrant maximum": indeg.max(),
        "degré sortant moyen": round(outdeg.mean(), 2),
        "variance du degré sortant": round(outdeg.var(), 1),
        "degré sortant maximum": outdeg.max(),
        "nœuds isolés": nx.number_of_isolates(G),
        "composantes faiblement connexes": len(comps),
        "taille de la plus grande composante": max(len(c) for c in comps),
    })


def centralities(G):
    """Centralités : quels sont les articles les plus influents ? (ch. 7, 2.4 à 2.6)

    - degré entrant : nombre de fois où l'article est cité dans notre graphe ;
    - PageRank : distribution stationnaire de la marche aléatoire avec téléportation (β = 0,85) ;
    - HITS : une bonne autorité est citée par de bons hubs.
    """
    pagerank = nx.pagerank(G, alpha=0.85)
    try:
        hubs, authorities = nx.hits(G, max_iter=500, normalized=True)
    except nx.PowerIterationFailedConvergence:
        hubs = authorities = {n: np.nan for n in G}
    return pd.DataFrame({"degré entrant": dict(G.in_degree()), "PageRank": pagerank,
                         "autorité HITS": authorities, "hub HITS": hubs})


def top_articles(cent, column, corpus, queries, n=5):
    """Les n articles les plus centraux selon une mesure."""
    best = cent.sort_values(column, ascending=False).head(n)
    titles = [(corpus.get(i) or {}).get("title") or query_text(queries.get(i, {})) for i in best.index]
    return pd.DataFrame({column: best[column].round(5).to_numpy(), "titre": titles},
                        index=pd.RangeIndex(1, n + 1, name="rang"))


# ---------------------------------------------------------------------------
# 9. Approche structure (cours ch. 7)
# ---------------------------------------------------------------------------
def neighbor_smoothing(E_docs, E_queries, doc_ids, q_ids, corpus, queries, alpha=0.5):
    """Meilleure représentation des nœuds grâce à leurs voisins (section 8 du sujet).

    Nouveau vecteur = (1 − α) × vecteur du texte + α × moyenne des vecteurs des voisins
    (références et articles citants présents dans le corpus).
    C'est le passage de messages d'un GNN / GCN, sans apprentissage : chaque nœud agrège
    l'information de ses voisins (ch. 7, 6.2 et 6.3).
    """
    doc_index = {d: i for i, d in enumerate(doc_ids)}

    def smooth(E_own, ids, source):
        out = E_own.copy()
        for k, pid in enumerate(ids):
            m = source[pid].get("metadata") or {}
            nb = [doc_index[x] for x in set(m.get("references") or []) | set(m.get("cited_by") or [])
                  if x in doc_index]
            if nb:
                out[k] = (1 - alpha) * E_own[k] + alpha * E_docs[nb].mean(axis=0)
        return normalize(out)

    return smooth(E_docs, doc_ids, corpus), smooth(E_queries, q_ids, queries)


def deepwalk_embeddings(G, dim=64, walks_per_node=10, walk_length=20, window=5, epochs=3, seed=SEED):
    """DeepWalk (ch. 7, 5.3) : une marche aléatoire est une « phrase », et les nœuds sont ses « mots ».

    On lance 10 marches de 20 pas depuis chaque nœud (sans tenir compte du sens des arcs), puis
    Word2Vec Skip-gram apprend un vecteur par nœud : deux articles qui apparaissent sur les
    mêmes marches ont des vecteurs proches. Nécessite gensim.
    """
    from gensim.models import Word2Vec
    rng = np.random.default_rng(seed)
    U = G.to_undirected(as_view=True)
    nodes = sorted(n for n in U.nodes if U.degree(n) > 0)
    neighbors = {n: list(U.neighbors(n)) for n in nodes}
    walks = []
    for _ in range(walks_per_node):
        for start in rng.permutation(nodes):
            walk = [start]
            for _ in range(walk_length - 1):
                nb = neighbors[walk[-1]]
                walk.append(nb[rng.integers(len(nb))])
            walks.append(walk)
    model = Word2Vec(sentences=walks, vector_size=dim, window=window, min_count=1, sg=1,
                     negative=5, epochs=epochs, workers=min(4, os.cpu_count() or 1), seed=seed)
    return model.wv


def deepwalk_pair_scores(wv, pairs):
    """Cosinus entre les vecteurs DeepWalk de la requête et du candidat (0 si l'un des deux est isolé)."""
    out = np.zeros(len(pairs))
    for k, (q, c) in enumerate(zip(pairs["query"], pairs["cand"])):
        if q in wv and c in wv:
            a, b = wv[q], wv[c]
            out[k] = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return out


# ---------------------------------------------------------------------------
# 10. Calcul de toutes les caractéristiques d'un ensemble de paires
# ---------------------------------------------------------------------------
DENSE_NAMES = ["lsa", "w2v", "sbert"]
PRF_ON = ["tfidf_stem", "lsa", "w2v", "sbert"]


def init_representations(corpus, queries):
    """Dictionnaire R qui contiendra toutes les représentations du corpus et de TOUTES les requêtes.

    On les calcule une fois pour toutes ; on peut ensuite scorer n'importe quelle paire
    (validation ou test) sans rien recalculer. Creux : R[nom] = (vectoriseur, D, Q). Dense : R[nom] = (D, Q).
    """
    R = {"doc_ids": list(corpus), "q_ids": list(queries)}
    R["doc_index"] = {d: i for i, d in enumerate(R["doc_ids"])}
    R["q_index"] = {q: i for i, q in enumerate(R["q_ids"])}
    R["doc_texts"] = [doc_text(corpus[d]) for d in R["doc_ids"]]
    R["q_texts"] = [query_text(queries[q]) for q in R["q_ids"]]
    R["title_texts"] = [doc_text(corpus[d], "title") for d in R["doc_ids"]]
    return R


def add_sparse(R, verbose=True):
    """Approche creuse : les 4 variantes de SPARSE_VARIANTS, puis BM25."""
    for name, cfg in SPARSE_VARIANTS.items():
        texts = R["title_texts"] if cfg["field"] == "title" else R["doc_texts"]
        R[name] = sparse_representation(texts, R["q_texts"], cfg["weighting"], cfg["stop_words"], cfg["stem"])
        if verbose:
            print(f"  [creux] {name:16s} vocabulaire de {len(R[name][0].vocabulary_)} mots")
    # BM25 : mêmes mots que tfidf_stem, mais à partir des comptes bruts
    vec_stem = R["tfidf_stem"][0]
    counter = CountVectorizer(analyzer=vec_stem.build_analyzer(), vocabulary=vec_stem.vocabulary_)
    R["bm25"] = (bm25_weights(counter.transform(R["doc_texts"])), counter.transform(R["q_texts"]))


def add_lsa(R, n_components=200):
    """Approche dense 1 : LSA sur le TF-IDF racinisé."""
    _, D, Q = lsa_representation(R["tfidf_stem"][1], R["tfidf_stem"][2], n_components)
    R["lsa"] = (D, Q)


def add_word2vec(R, verbose=True):
    """Approche dense 2 : Word2Vec entraîné sur le corpus (si gensim est installé)."""
    if not gensim_available():
        if verbose:
            print("  [dense] Word2Vec ignoré : gensim n'est pas installé (pas encore disponible pour Python 3.14)")
        return
    analyzer = make_analyzer(stem=False, stop_words="english")
    doc_tokens = [analyzer(t) for t in R["doc_texts"]]
    model = train_word2vec(doc_tokens)
    vec = R["tfidf"][0]
    idf = dict(zip(vec.get_feature_names_out(), vec.idf_))
    R["w2v"] = (w2v_text_vectors(doc_tokens, model, idf),
                w2v_text_vectors([analyzer(t) for t in R["q_texts"]], model, idf))
    R["w2v_model"] = model


def add_sbert(R, model_name="sentence-transformers/all-MiniLM-L6-v2", cache_dir="cache", verbose=True):
    """Approche dense 3 : encodeur pré-entraîné (besoin d'internet au premier lancement)."""
    tag = model_name.rstrip("/").split("/")[-1]
    try:
        E_docs = sbert_embeddings(R["doc_texts"], model_name, os.path.join(cache_dir, f"{tag}_corpus.npy"))
        E_q = sbert_embeddings(R["q_texts"], model_name, os.path.join(cache_dir, f"{tag}_queries.npy"))
        R["sbert"] = (E_docs, E_q)
    except Exception as e:  # pas d'internet, bibliothèque absente…
        if verbose:
            print(f"  [dense] sentence-transformers indisponible ({type(e).__name__}: {str(e).splitlines()[0][:150]})")


def add_neighbors(R, corpus, queries, alpha=0.5):
    """Vecteurs lissés par les voisins du graphe, à partir de la meilleure représentation dense."""
    base = "sbert" if "sbert" in R else ("w2v" if "w2v" in R else "lsa")
    D_s, Q_s = neighbor_smoothing(R[base][0], R[base][1], R["doc_ids"], R["q_ids"], corpus, queries, alpha)
    R["voisins"] = (D_s, Q_s, base)
    return base


def build_representations(corpus, queries, use_word2vec=True, use_sbert=False,
                          sbert_model="sentence-transformers/all-MiniLM-L6-v2", cache_dir="cache", verbose=True):
    """Toutes les représentations d'un coup (utilisé par le programme principal)."""
    t0 = time.time()
    R = init_representations(corpus, queries)
    add_sparse(R, verbose)
    add_lsa(R)
    if use_word2vec:
        add_word2vec(R, verbose)
    if use_sbert:
        add_sbert(R, sbert_model, cache_dir, verbose)
    base = add_neighbors(R, corpus, queries)
    if verbose:
        dense = [n for n in DENSE_NAMES if n in R]
        print(f"  [dense] {', '.join(dense)} ; voisinage calculé sur {base}  ({time.time() - t0:.0f} s)")
    return R


def _indices(pairs, R):
    qi, di = pairs["query"].map(R["q_index"]), pairs["cand"].map(R["doc_index"])
    if qi.isna().any() or di.isna().any():
        raise ValueError("identifiant inconnu : chaque requête doit être dans queries.jsonl "
                         "et chaque candidat dans corpus.jsonl")
    return qi.to_numpy(dtype=int), di.to_numpy(dtype=int)


def text_features(pairs, R):
    """Scores texte de chaque paire : cosinus creux et denses, BM25, retour de pertinence simulé."""
    qi, di = _indices(pairs, R)
    out = pd.DataFrame(index=pairs.index)
    for name in SPARSE_VARIANTS:
        _, D, Q = R[name]
        out[name] = pair_cosine(Q, D, qi, di)
    W, Qc = R["bm25"]
    out["bm25"] = bm25_pair_scores(Qc, W, qi, di)
    for name in DENSE_NAMES:
        if name in R:
            out[name] = pair_cosine(R[name][1], R[name][0], qi, di)
    for name in PRF_ON:
        if name in out:
            Q, D = (R[name][2], R[name][1]) if name in SPARSE_VARIANTS else (R[name][1], R[name][0])
            out["prf_" + name] = prf_scores(pairs, out[name].to_numpy(), Q, D, qi, di)
    return out


def neighbor_features(pairs, R):
    """Cosinus entre vecteurs lissés par les voisins du graphe (texte + structure)."""
    qi, di = _indices(pairs, R)
    D_s, Q_s, base = R["voisins"]
    D, Q = R[base]
    return pd.DataFrame({
        "voisins_candidat": np.einsum("ij,ij->i", Q[qi], D_s[di]),    # seul le candidat est lissé
        "voisins_requete": np.einsum("ij,ij->i", Q_s[qi], D[di]),     # la requête est lissée par ses citations
        "voisins_deux": np.einsum("ij,ij->i", Q_s[qi], D_s[di]),      # les deux sont lissés
    }, index=pairs.index)


def all_features(pairs, R, corpus, queries, pagerank, deepwalk=None):
    """Toutes les caractéristiques (texte, voisinage, structure) d'un ensemble de paires."""
    parts = [text_features(pairs, R), neighbor_features(pairs, R),
             structure_features(pairs, corpus, queries, pagerank)]
    feats = pd.concat(parts, axis=1)
    if deepwalk is not None:
        feats["deepwalk"] = deepwalk_pair_scores(deepwalk, pairs)
    return feats


# Les trois familles de caractéristiques utilisées par les modèles combinés
TEXT_FEATURES = ["tfidf_stem", "bm25", "prf_tfidf_stem", "lsa", "prf_lsa", "w2v", "prf_w2v", "sbert", "prf_sbert"]
# connues même pour un article neuf (année, auteurs, popularité des candidats)
META_FEATURES = ["auteurs_communs", "plus_recent", "ecart_annees", "popularite", "pagerank", "voisins_candidat"]
# utilisent les citations de la requête (ses références et cited_by)
CITATION_FEATURES = ["lien_direct", "co_citation", "couplage", "chemins_2", "deepwalk", "voisins_requete", "voisins_deux"]
STRUCTURE_ONLY = ["lien_direct", "co_citation", "couplage", "chemins_2", "deepwalk",
                  "auteurs_communs", "plus_recent", "ecart_annees", "popularite", "pagerank"]


def feature_sets(columns):
    """Les 4 scénarios comparés (seules les colonnes réellement calculées sont gardées)."""
    keep = lambda cols: [c for c in cols if c in columns]  # noqa: E731
    return {
        "A. texte seul": keep(TEXT_FEATURES),
        "B. nouvel article": keep(TEXT_FEATURES + META_FEATURES),
        "C. structure seule": keep(STRUCTURE_ONLY),
        "D. toutes les informations": keep(TEXT_FEATURES + META_FEATURES + CITATION_FEATURES),
    }


# ---------------------------------------------------------------------------
# 11. Combinaison des approches (apprentissage supervisé, cours ch. 2)
# ---------------------------------------------------------------------------
MODELS = {"logreg": "régression logistique", "hgb": "boosting d'arbres"}


def make_model(kind="logreg"):
    """Deux modèles pour combiner les scores.

    - régression logistique sur variables centrées-réduites (ch. 2) : simple, un poids par variable ;
    - boosting de gradient d'arbres : modèle non linéaire plus avancé, qui capte les interactions
      (ex. « pas de lien direct, mais beaucoup de co-citations »). Paramètres prudents (petits
      arbres, taux d'apprentissage faible, régularisation) pour limiter le sur-apprentissage.
    """
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          l2_regularization=1.0, random_state=SEED)


def feature_matrix(pairs, features):
    """Les comptes (beaucoup de 0, quelques très grandes valeurs) sont passés au log."""
    X = pairs[features].astype(float).copy()
    for c in features:
        if c in COUNT_FEATURES:
            X[c] = np.log1p(X[c])
    return X.to_numpy()


def cross_val_scores(pairs, features, kind="logreg", n_splits=5):
    """Validation croisée à 5 blocs, PAR REQUÊTE (ch. 2).

    Toutes les paires d'une même requête sont dans le même bloc : le modèle est toujours évalué
    sur des requêtes qu'il n'a jamais vues, comme sur le vrai test. Renvoie, pour chaque paire,
    le score donné par le modèle entraîné sans son bloc.
    """
    X, y, groups = feature_matrix(pairs, features), pairs["label"].to_numpy(), pairs["query"].to_numpy()
    oof = np.zeros(len(pairs))
    for train, test in GroupKFold(n_splits=n_splits).split(X, y, groups):
        model = make_model(kind).fit(X[train], y[train])
        oof[test] = model.predict_proba(X[test])[:, 1]
    return oof


def fit_final_model(pairs, features, kind="logreg"):
    """Modèle entraîné sur toutes les requêtes annotées (pour le test)."""
    return make_model(kind).fit(feature_matrix(pairs, features), pairs["label"].to_numpy())


def coefficients_table(pairs, features):
    """Poids de la régression logistique : quelles variables comptent, et dans quel sens ?"""
    model = fit_final_model(pairs, features, "logreg")
    return pd.Series(model[-1].coef_.ravel(), index=features).sort_values()


# ---------------------------------------------------------------------------
# 12. Prédictions sur le jeu de test
# ---------------------------------------------------------------------------
def predict_test(test_pairs, train_data, features, R, corpus, queries, pagerank, deepwalk=None, kind="hgb", k=K):
    """Entraîne le modèle final sur les 700 requêtes annotées, puis score les paires du test.

    Renvoie le score de chaque paire et une colonne 0/1 : 1 pour les 5 meilleurs candidats de
    chaque requête (les citations prédites).
    """
    model = fit_final_model(train_data, features, kind)
    feats = all_features(test_pairs, R, corpus, queries, pagerank, deepwalk)
    test = pd.concat([test_pairs[["query", "cand"]], feats], axis=1)
    test["score"] = model.predict_proba(feature_matrix(test, features))[:, 1]
    test["rang"] = test.groupby("query")["score"].rank(ascending=False, method="first")
    test["prediction"] = (test["rang"] <= k).astype(int)
    return test[["query", "cand", "score", "prediction"]]


def save_predictions(pred, path):
    """Écrit deux fichiers : le format de valid.tsv (1 = cité, 0 = pas cité) et les scores continus."""
    out = pred.rename(columns={"query": "query-id", "cand": "corpus-id"})
    out[["query-id", "corpus-id", "prediction"]].rename(columns={"prediction": "score"}).to_csv(path, sep="\t", index=False)
    scores_path = os.path.splitext(path)[0] + "_scores.tsv"
    out[["query-id", "corpus-id", "score"]].to_csv(scores_path, sep="\t", index=False)
    return path, scores_path


# ---------------------------------------------------------------------------
# 13. Figures
# ---------------------------------------------------------------------------
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # ordre fixe : bleu, orange, turquoise, jaune
ENCRE, ENCRE_2, GRILLE, AXE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FAMILLES = {"creux": PALETTE[0], "dense": PALETTE[1], "structure": PALETTE[2], "combinaison": PALETTE[3]}


def _axes(ax=None, size=(7, 4)):
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=size, dpi=110)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXE)
    ax.tick_params(colors=ENCRE_2, labelsize=9)
    ax.xaxis.label.set_color(ENCRE_2)
    ax.yaxis.label.set_color(ENCRE_2)
    ax.set_axisbelow(True)
    return ax.figure, ax


def _title(ax, title, subtitle):
    ax.set_title(title, loc="left", color=ENCRE, fontsize=11, fontweight="bold", pad=22)
    ax.annotate(subtitle, xy=(0, 1), xycoords="axes fraction", xytext=(0, 7), textcoords="offset points",
                color=ENCRE_2, fontsize=9, va="bottom")


def _legend(ax, **kw):
    leg = ax.legend(frameon=False, fontsize=9, **kw)
    for text in leg.get_texts():
        text.set_color(ENCRE_2)
    return leg


def plot_zipf(freqs, ax=None):
    """Fréquence des mots selon leur rang, en log-log (loi de Zipf, ch. 5-6, partie 2)."""
    fig, ax = _axes(ax)
    ranks = np.arange(1, len(freqs) + 1)
    ax.loglog(ranks, freqs, color=PALETTE[0], lw=2, label="mots du corpus")
    ax.loglog(ranks, freqs[0] / ranks, color=ENCRE_2, lw=1, label="loi de Zipf : f = C / rang")
    ax.grid(color=GRILLE, lw=0.8)
    ax.set_xlabel("rang du mot (1 = le plus fréquent)")
    ax.set_ylabel("nombre d'occurrences")
    _legend(ax)
    _title(ax, "Loi de Zipf sur le corpus", "titres et résumés des 25 657 articles, échelles logarithmiques")
    fig.tight_layout()
    return fig


def plot_signals(table, ax=None):
    """Signaux de structure : présents chez les positifs, presque jamais chez les négatifs."""
    fig, ax = _axes(ax, (7.5, 3.9))
    y = np.arange(len(table))[::-1].astype(float)
    h = 0.36
    for k, col in enumerate(table.columns):
        pos = y + (h / 2 + 0.02) * (1 if k == 0 else -1)
        vals = table[col].to_numpy()
        label = {"positifs": "paires positives (citées)", "négatifs": "paires négatives"}.get(col, col)
        ax.barh(pos, vals, height=h, color=PALETTE[k], label=label)
        for yy, v in zip(pos, vals):
            ax.text(v + 1, yy, f"{v:.1f} %", va="center", fontsize=8.5, color=ENCRE)
    ax.set_yticks(y, table.index, fontsize=9, color=ENCRE)
    ax.set_xlim(0, 100)
    ax.grid(axis="x", color=GRILLE, lw=0.8)
    ax.set_xlabel("part des paires où le signal est présent (%)")
    _legend(ax, loc="lower right")
    _title(ax, "Signaux de structure : positifs contre négatifs", "700 requêtes annotées de valid.tsv")
    fig.tight_layout()
    return fig


def plot_degrees(G, ax=None):
    """Distribution des degrés du graphe de citations, en log-log (loi puissance, ch. 7, 3.1)."""
    fig, ax = _axes(ax)
    for (name, deg), color in zip([("degré entrant (nombre de fois cité)", G.in_degree()),
                                   ("degré sortant (nombre de références)", G.out_degree())], PALETTE):
        values = np.array([d for _, d in deg])
        k, n = np.unique(values[values > 0], return_counts=True)
        ax.loglog(k, n / len(values), "o", ms=5.5, color=color, mec="white", mew=0.8, label=name)
    ax.grid(color=GRILLE, lw=0.8)
    ax.set_xlabel("degré k")
    ax.set_ylabel("proportion des nœuds P(k)")
    _legend(ax)
    _title(ax, "Distribution des degrés du graphe de citations", "corpus + requêtes, échelles logarithmiques")
    fig.tight_layout()
    return fig


def plot_method_comparison(results, family, metric="précision@5", ceiling=None, ax=None):
    """Barres horizontales : une barre par méthode, couleur = famille de méthode."""
    from matplotlib.patches import Patch
    s = results[metric].sort_values()
    fig, ax = _axes(ax, (8, 0.3 * len(s) + 1.3))
    subtitle = f"{metric} : part des 5 candidats renvoyés qui sont de vraies citations"
    if ceiling is not None:   # 39 requêtes ont moins de 5 citations : la précision@5 ne peut pas atteindre 1
        ax.axvline(ceiling, color=ENCRE_2, lw=1)
        subtitle += f" · trait gris : maximum possible ({ceiling:.3f})"
    ax.barh(range(len(s)), s.to_numpy(), height=0.62, color=[FAMILLES[family[m]] for m in s.index])
    for i, v in enumerate(s):
        ax.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=8.5, color=ENCRE)
    ax.set_yticks(range(len(s)), s.index, fontsize=9, color=ENCRE)
    ax.set_xlim(0, 1.09)
    ax.grid(axis="x", color=GRILLE, lw=0.8)
    ax.set_xlabel(metric + " (moyenne sur les 700 requêtes)")
    used = [f for f in FAMILLES if f in set(family[m] for m in s.index)]
    _legend(ax, handles=[Patch(color=FAMILLES[f], label=f) for f in used], loc="lower right")
    _title(ax, "Comparaison des méthodes", subtitle)
    fig.tight_layout()
    return fig


def plot_roc(data, columns, labels=None, ax=None):
    """Courbes ROC globales (toutes les paires mélangées) de quelques méthodes."""
    fig, ax = _axes(ax, (5.6, 5.2))
    labels = labels or {}
    ax.plot([0, 1], [0, 1], color=AXE, lw=1, label="hasard (AUC = 0,5)")
    y = data["label"].to_numpy()
    for col, color in zip(columns, PALETTE):
        fpr, tpr, _ = roc_curve(y, data[col])
        auc = auc_score(y, data[col].to_numpy())
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{labels.get(col, col)} (AUC = {auc:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.grid(color=GRILLE, lw=0.8)
    ax.set_xlabel("taux de faux positifs (1 − spécificité)")
    ax.set_ylabel("taux de vrais positifs (sensibilité)")
    _legend(ax, loc="lower right")
    _title(ax, "Courbes ROC", "toutes les paires de validation, scores hors bloc")
    fig.tight_layout()
    return fig


def plot_coefficients(coef, subtitle="scénario D, entraînée sur les 700 requêtes", ax=None):
    """Poids de la régression logistique (variables centrées-réduites)."""
    fig, ax = _axes(ax, (7, 0.3 * len(coef) + 1.3))
    ax.barh(range(len(coef)), coef.to_numpy(), height=0.6, color=PALETTE[0])
    ax.axvline(0, color=AXE, lw=1)
    ax.set_yticks(range(len(coef)), coef.index, fontsize=9, color=ENCRE)
    ax.grid(axis="x", color=GRILLE, lw=0.8)
    ax.set_xlabel("poids (> 0 : rend la citation plus probable)")
    _title(ax, "Ce que regarde la régression logistique", subtitle)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 14. Programme principal
# ---------------------------------------------------------------------------
def method_family(name):
    """Famille d'une méthode, pour les couleurs des figures."""
    if name in SPARSE_VARIANTS or name in ("bm25", "prf_tfidf_stem"):
        return "creux"
    if name in DENSE_NAMES or name in ("prf_lsa", "prf_w2v", "prf_sbert", "lda"):
        return "dense"
    if "·" in name:
        return "combinaison"
    return "structure"


SINGLE_METHODS = (list(SPARSE_VARIANTS) + ["bm25", "prf_tfidf_stem", "lsa", "prf_lsa", "w2v", "prf_w2v",
                  "sbert", "prf_sbert", "popularite", "pagerank", "voisins_candidat", "lien_direct",
                  "co_citation", "couplage", "chemins_2", "deepwalk", "voisins_requete", "voisins_deux"])


def main():
    parser = argparse.ArgumentParser(description="BE MOD 7.2 — moteur de recherche d'articles scientifiques")
    parser.add_argument("--data", default="data", help="dossier contenant corpus.jsonl, queries.jsonl, valid.tsv")
    parser.add_argument("--sbert", action="store_true", help="utiliser un encodeur sentence-transformers")
    parser.add_argument("--sbert-model", default="sentence-transformers/all-MiniLM-L6-v2",
                        help="modèle sentence-transformers (ex. sentence-transformers/allenai-specter)")
    parser.add_argument("--no-word2vec", action="store_true", help="ne pas entraîner Word2Vec ni DeepWalk")
    parser.add_argument("--lda", action="store_true", help="afficher les thèmes LDA (exploration, ~1 min)")
    parser.add_argument("--figures", action="store_true", help="enregistrer les figures dans le dossier --results")
    parser.add_argument("--results", default="resultats", help="dossier des tableaux et figures")
    parser.add_argument("--test", default=None, help="paires à prédire (ex. data/test_final.tsv)")
    parser.add_argument("--out", default="predictions.tsv", help="fichier de sortie des prédictions")
    parser.add_argument("--cache", default="cache", help="dossier où sauvegarder les embeddings")
    args = parser.parse_args()
    os.makedirs(args.results, exist_ok=True)
    pd.set_option("display.width", 160)

    t0 = time.time()
    print("1. Chargement et analyse des données")
    corpus = load_corpus(os.path.join(args.data, "corpus.jsonl"))
    queries = load_queries(os.path.join(args.data, "queries.jsonl"))
    qrels = load_qrels(os.path.join(args.data, "valid.tsv"))
    pairs = make_pairs(qrels)
    print(dataset_summary(corpus, queries, qrels).to_string(), "\n")

    print("2. Graphe de citations")
    G = build_citation_graph(corpus, queries)
    print(graph_stats(G).to_string(), "\n")
    pagerank = nx.pagerank(G.subgraph(corpus), alpha=0.85)   # graphe du corpus seul : la requête n'influence pas le score

    print("3-4. Représentations creuses et denses")
    R = build_representations(corpus, queries, use_word2vec=not args.no_word2vec,
                              use_sbert=args.sbert, sbert_model=args.sbert_model, cache_dir=args.cache)
    deepwalk = None
    if not args.no_word2vec and gensim_available():
        print("  [structure] DeepWalk…")
        deepwalk = deepwalk_embeddings(G)
    if args.lda:
        _, _, topics = lda_topics([doc_text(d) for d in corpus.values()])
        print("\nThèmes LDA :\n" + topics.to_string())

    print("\n5. Chaque méthode seule (700 requêtes annotées)")
    feats = all_features(pairs, R, corpus, queries, pagerank, deepwalk)
    data = pd.concat([pairs, feats], axis=1)
    print(signal_table(pairs, feats).to_string(), "\n")
    single = compare(data, [c for c in SINGLE_METHODS if c in data])
    print(single.to_string(), "\n")

    print("6. Combinaisons apprises (validation croisée à 5 blocs, par requête)")
    sets = feature_sets(data.columns)
    combos = {}
    for set_name, cols in sets.items():
        for kind, model_name in MODELS.items():
            col = f"{set_name} · {model_name}"
            data[col] = cross_val_scores(data, cols, kind)
            combos[col] = evaluate(data, col)
    combos = pd.DataFrame(combos).T.round(3)
    print(combos.to_string(), "\n")
    single.to_csv(os.path.join(args.results, "methodes_seules.csv"))
    combos.to_csv(os.path.join(args.results, "combinaisons.csv"))

    if args.figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        _, freqs = word_frequencies([doc_text(d) for d in corpus.values()])
        all_results = pd.concat([single, combos])
        family = {m: method_family(m) for m in all_results.index}
        roc_cols = ["tfidf_stem", next(c for c in ["sbert", "w2v", "lsa"] if c in data),
                    "B. nouvel article · régression logistique", "D. toutes les informations · boosting d'arbres"]
        figures = {
            "zipf.png": plot_zipf(freqs),
            "signaux_structure.png": plot_signals(signal_table(pairs, feats)),
            "degres.png": plot_degrees(G),
            "comparaison_methodes.png": plot_method_comparison(all_results, family, ceiling=max_precision_at_k(pairs)),
            "courbes_roc.png": plot_roc(data, roc_cols),
            "poids_regression.png": plot_coefficients(coefficients_table(data, sets["D. toutes les informations"])),
        }
        for name, fig in figures.items():
            fig.savefig(os.path.join(args.results, name), bbox_inches="tight")
            plt.close(fig)
        print(f"Figures enregistrées dans {args.results}/")

    if args.test:
        d_models = [c for c in combos.index if c.startswith("D.")]
        best = max(d_models, key=lambda c: combos.loc[c, "MAP"])
        kind = "logreg" if best.endswith(MODELS["logreg"]) else "hgb"
        print(f"\n7. Prédictions sur {args.test} avec « {best} »")
        test_pairs = load_pairs_file(args.test)
        pred = predict_test(test_pairs, data, sets["D. toutes les informations"], R, corpus, queries,
                            pagerank, deepwalk, kind=kind)
        paths = save_predictions(pred, args.out)
        print(f"  {len(pred)} paires, {pred['query'].nunique()} requêtes → {paths[0]} et {paths[1]}")
    print(f"\nTerminé en {time.time() - t0:.0f} s.")


if __name__ == "__main__":
    main()
