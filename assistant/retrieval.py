"""Handbook retrieval strategies: BM25, Vector (TF-IDF + LSA), and Hybrid.

Implements all three approaches behind a common interface so they can be
benchmarked in RESEARCH.md and combined in the production HybridRetriever.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .chunking import Chunk

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "get", "gets", "got", "had",
    "has", "have", "he", "her", "here", "him", "his", "how", "i", "if", "in",
    "into", "is", "it", "its", "many", "may", "me", "might", "more", "much",
    "must", "my", "no", "not", "of", "on", "or", "our", "out", "per", "please",
    "shall", "she", "should", "so", "some", "such", "tell", "than", "that",
    "the", "their", "them", "then", "there", "these", "they", "this", "those",
    "to", "under", "up", "us", "was", "we", "were", "what", "when", "where",
    "which", "who", "whom", "whose", "why", "will", "with", "would", "you",
    "your",
})

# General HR synonym expansions for paraphrased employee questions
_SYNONYMS: dict[str, list[str]] = {
    "ram": ["memory", "laptop"],
    "memory": ["ram", "laptop"],
    "computer": ["laptop"],
    "notebook": ["laptop"],
    "quit": ["resign", "resignation", "notice period"],
    "resign": ["resignation", "notice period"],
    "resigning": ["resignation", "notice period"],
    "leaving": ["resign", "notice period", "settlement"],
    "fired": ["dismissal", "disciplinary", "notice period"],
    "pto": ["earned leave", "leave"],
    "vacation": ["earned leave", "leave"],
    "annual": ["earned", "year"],
    "remote": ["work from home", "wfh"],
    "telecommute": ["work from home", "wfh"],
    "tardy": ["late arrival", "grace period"],
    "late": ["late arrival", "grace period"],
    "coverage": ["sum insured", "insurance", "cover"],
    "covered": ["insurance", "cover", "policy"],
    "insure": ["insurance", "sum insured"],
    "insured": ["insurance", "sum insured"],
    "reimburse": ["reimbursement", "claim", "allowance"],
    "reimbursed": ["reimbursement", "claim", "allowance"],
    "encash": ["earned leave", "paid out", "settlement"],
    "encashed": ["earned leave", "paid out", "settlement"],
    "budget": ["pays up to", "limit", "allowance"],
    "bond": ["repay", "months", "leaving"],
    "perdiem": ["daily allowance"],
    "overseas": ["international", "outside india"],
    "abroad": ["international", "outside india"],
    "foreign": ["international", "outside india"],
    "personal": ["casual leave", "personal needs"],
    "paycheck": ["salary", "payroll"],
    "wage": ["salary", "pay"],
    "compensation": ["salary", "ctc"],
    "dad": ["paternity", "male"],
    "father": ["paternity"],
    "pregnant": ["maternity"],
    "pregnancy": ["maternity"],
    "mother": ["maternity"],
    "childbirth": ["maternity", "paternity"],
    "wedding": ["marriage"],
    "funeral": ["bereavement"],
    "death": ["bereavement"],
    "cab": ["taxi", "transport"],
    "commute": ["home", "office", "travel"],
    "bike": ["two-wheeler", "vehicle"],
    "scooter": ["two-wheeler", "vehicle"],
    "motorcycle": ["two-wheeler", "vehicle"],
    "hotel": ["accommodation", "hotel limit"],
    "lodging": ["hotel"],
    "stay": ["hotel", "deputation"],
    "certification": ["certifications", "learning", "courses"],
    "course": ["learning", "training"],
    "training": ["learning", "mandatory"],
    "harass": ["harassment"],
    "complaint": ["grievance", "ic"],
    "retire": ["gratuity", "provident fund"],
    "appraisal": ["performance review", "rating"],
    "promotion": ["performance", "internal job"],
    "transfer": ["internal job", "deputation"],
    "refer": ["referral", "bonus"],
    "ill": ["sick", "illness", "medical"],
    "doctor": ["medical certificate", "sick"],
    "hospital": ["health insurance", "claim"],
    "password": ["passwords", "it"],
    "passcode": ["password"],
    "unpaid": ["leave without pay", "lwp"],
    "compoff": ["compensatory off"],
    "weekend": ["weekly off", "compensatory off"],
}


def normalize_numbers(text: str) -> str:
    """Normalize currency symbols and Indian/Western thousand separators."""
    cleaned = text.replace("₹", " ")
    return re.sub(r"(?<=\d),(?=\d)", "", cleaned)


def _stem_token(tok: str) -> str:
    """Apply lightweight suffix stripping suitable for English HR terms."""
    if len(tok) <= 3 or tok.isdigit():
        return tok
    for suffix in ("ations", "ation", "ments", "ment", "ness", "ings", "ing", "ies", "ied", "ers", "er", "es", "ed", "s"):
        if tok.endswith(suffix) and len(tok) - len(suffix) >= 3:
            if suffix in ("ies", "ied"):
                return tok[: -len(suffix)] + "y"
            return tok[: -len(suffix)]
    return tok


def tokenize(text: str, remove_stopwords: bool = True, stem: bool = True) -> list[str]:
    """Tokenize text into normalized lowercase terms."""
    norm = normalize_numbers(text.lower())
    raw_tokens = re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)*", norm)
    tokens: list[str] = []
    for tok in raw_tokens:
        if remove_stopwords and tok in _STOPWORDS:
            continue
        tokens.append(_stem_token(tok) if stem else tok)
    return tokens


def expand_query(query: str, abbreviations: dict[str, str] | None = None) -> str:
    """Expand a query with handbook abbreviations and HR synonyms without dropping original terms."""
    abbrevs = abbreviations or {}
    norm = normalize_numbers(query.lower())
    raw_words = re.findall(r"[a-z0-9&-]+", norm)
    extras: list[str] = []

    for word in raw_words:
        if word in abbrevs:
            extras.append(abbrevs[word])
        if word in _SYNONYMS:
            extras.extend(_SYNONYMS[word])

    # Check common multi-word phrases
    if "per diem" in norm:
        extras.append("daily allowance")
    if "time off" in norm:
        extras.append("leave casual earned")
    if "personal reason" in norm or "personal need" in norm:
        extras.append("casual leave personal needs")
    if "work from home" in norm:
        extras.append("wfh hybrid")
    if "full and final" in norm:
        extras.append("settlement")
    if "sum insured" in norm:
        extras.append("health insurance cover")

    if not extras:
        return query
    return f"{query} {' '.join(extras)}"


@dataclass
class RetrievalResult:
    """Scored chunk returned by a retriever."""

    chunk: Chunk
    score: float
    bm25_score: float = 0.0
    vector_score: float = 0.0


class BM25Retriever:
    """Okapi BM25 keyword retriever with section/chapter heading weighting."""

    def __init__(self, chunks: list[Chunk], abbreviations: dict[str, str] | None = None, k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.abbreviations = abbreviations or {}
        self.k1 = k1
        self.b = b

        self._doc_tokens: list[list[str]] = []
        self._doc_freqs: list[Counter[str]] = []
        self._df: Counter[str] = Counter()
        self._avg_len = 1.0

        for ch in chunks:
            # Weight section title terms higher without amplifying chapter title across sibling sections
            combined = f"{ch.section_title} {ch.section_title} {ch.body}"
            toks = tokenize(combined)
            self._doc_tokens.append(toks)
            tf = Counter(toks)
            self._doc_freqs.append(tf)
            for term in tf:
                self._df[term] += 1

        if self._doc_tokens:
            self._avg_len = max(1.0, sum(len(t) for t in self._doc_tokens) / len(self._doc_tokens))

    def score_all(self, query: str) -> list[float]:
        """Compute raw BM25 scores for every chunk."""
        if not self.chunks:
            return []
        expanded = expand_query(query, self.abbreviations)
        orig_tokens = tokenize(query)
        exp_tokens = tokenize(expanded)
        # Original terms count twice relative to expanded synonym terms
        q_weights: Counter[str] = Counter()
        for t in exp_tokens:
            q_weights[t] += 0.5
        for t in orig_tokens:
            q_weights[t] += 1.0

        n_docs = len(self.chunks)
        scores = [0.0] * n_docs

        for idx, tf in enumerate(self._doc_freqs):
            doc_len = len(self._doc_tokens[idx]) or 1
            s = 0.0
            for term, q_w in q_weights.items():
                f = tf.get(term, 0)
                if f == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = f + self.k1 * (1.0 - self.b + self.b * (doc_len / self._avg_len))
                s += q_w * idf * ((f * (self.k1 + 1.0)) / denom)
            scores[idx] = s
        return scores

    def search(self, query: str, top_k: int = 5, include_superseded: bool = False) -> list[RetrievalResult]:
        raw = self.score_all(query)
        results = [
            RetrievalResult(chunk=ch, score=sc, bm25_score=sc)
            for ch, sc in zip(self.chunks, raw)
            if include_superseded or not ch.is_superseded
        ]
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]


class VectorRetriever:
    """Dense vector retriever using word/char TF-IDF + TruncatedSVD (LSA) cosine similarity."""

    def __init__(self, chunks: list[Chunk], abbreviations: dict[str, str] | None = None):
        self.chunks = chunks
        self.abbreviations = abbreviations or {}
        self._word_vec: TfidfVectorizer | None = None
        self._char_vec: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self._word_mat = None
        self._char_mat = None
        self._lsa_mat = None

        if not chunks:
            return

        corpus = [normalize_numbers(f"{ch.section_title} {ch.section_title} {ch.body}".lower()) for ch in chunks]
        self._word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        self._word_mat = self._word_vec.fit_transform(corpus)

        self._char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
        self._char_mat = self._char_vec.fit_transform(corpus)

        n_docs, n_feats = self._word_mat.shape
        n_comp = min(48, n_docs - 1, n_feats - 1)
        if n_comp >= 2:
            self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
            lsa_raw = self._svd.fit_transform(self._word_mat)
            self._lsa_mat = normalize(lsa_raw)

    def score_all(self, query: str) -> list[float]:
        """Compute semantic similarity scores in [0, 1] for every chunk."""
        if not self.chunks or self._word_vec is None or self._char_vec is None:
            return []

        expanded = normalize_numbers(expand_query(query, self.abbreviations).lower())
        q_word = self._word_vec.transform([expanded])
        q_char = self._char_vec.transform([expanded])

        word_sim = (self._word_mat @ q_word.T).toarray().ravel()
        char_sim = (self._char_mat @ q_char.T).toarray().ravel()

        if self._svd is not None and self._lsa_mat is not None:
            q_lsa = normalize(self._svd.transform(q_word))
            lsa_sim = np.clip((self._lsa_mat @ q_lsa.T).ravel(), 0.0, 1.0)
            combined = 0.45 * word_sim + 0.25 * char_sim + 0.30 * lsa_sim
        else:
            combined = 0.65 * word_sim + 0.35 * char_sim

        return [float(x) for x in combined]

    def search(self, query: str, top_k: int = 5, include_superseded: bool = False) -> list[RetrievalResult]:
        raw = self.score_all(query)
        results = [
            RetrievalResult(chunk=ch, score=sc, vector_score=sc)
            for ch, sc in zip(self.chunks, raw)
            if include_superseded or not ch.is_superseded
        ]
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]


class HybridRetriever:
    """Combines normalized BM25 and Vector scores plus heading/section-ID cues."""

    def __init__(
        self,
        chunks: list[Chunk],
        abbreviations: dict[str, str] | None = None,
        bm25_weight: float = 0.55,
        vector_weight: float = 0.45,
    ):
        self.chunks = chunks
        self.abbreviations = abbreviations or {}
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.bm25 = BM25Retriever(chunks, abbreviations=abbreviations)
        self.vector = VectorRetriever(chunks, abbreviations=abbreviations)
        self._by_sid = {ch.section_id: ch for ch in chunks}

    def _compute_all_results(self, query: str) -> list[RetrievalResult]:
        if not self.chunks:
            return []
        bm25_raw = self.bm25.score_all(query)
        vec_raw = self.vector.score_all(query)

        max_bm25 = max(bm25_raw) if bm25_raw else 0.0
        max_vec = max(vec_raw) if vec_raw else 0.0

        q_tokens = set(tokenize(query))
        q_sid_matches = set(m.upper() for m in re.findall(r"\b([A-Za-z]\.\d+|\d+\.\d+)\b", query))

        all_results: list[RetrievalResult] = []
        for idx, ch in enumerate(self.chunks):
            b_norm = (bm25_raw[idx] / max_bm25) if max_bm25 > 0 else 0.0
            v_norm = (vec_raw[idx] / max_vec) if max_vec > 0 else 0.0

            # Bonus if query terms directly hit the section title or cover the entire section title
            title_tokens = set(tokenize(ch.section_title))
            title_overlap = len(q_tokens & title_tokens) / max(1, len(title_tokens)) if q_tokens else 0.0
            full_title_bonus = 0.15 if (title_tokens and title_tokens.issubset(q_tokens)) else 0.0
            sid_bonus = 0.25 if ch.section_id in q_sid_matches else 0.0

            combined = (
                self.bm25_weight * b_norm
                + self.vector_weight * v_norm
                + 0.12 * title_overlap
                + full_title_bonus
                + sid_bonus
            )
            all_results.append(
                RetrievalResult(
                    chunk=ch,
                    score=combined,
                    bm25_score=bm25_raw[idx],
                    vector_score=vec_raw[idx],
                )
            )
        return all_results

    def search(self, query: str, top_k: int = 5, include_superseded: bool = False) -> list[RetrievalResult]:
        all_res = self._compute_all_results(query)
        filtered = [r for r in all_res if include_superseded or not r.chunk.is_superseded]
        filtered.sort(key=lambda r: r.score, reverse=True)
        return filtered[:top_k]

    def search_active_or_resolve_superseded(
        self,
        query: str,
        top_k: int = 5,
    ) -> tuple[list[RetrievalResult], bool, bool]:
        """Search active sections, safely resolving queries that point to superseded policies.

        Returns (results, unresolvable_superseded, redirected_from_superseded).
        If the query strongly targets a superseded policy:
        - Redirects to its `superseded_by` active section if present.
        - Returns ([], True, False) if the superseded policy has no active replacement.
        """
        all_res = self._compute_all_results(query)
        if not all_res:
            return [], False, False

        active = sorted((r for r in all_res if not r.chunk.is_superseded), key=lambda r: r.score, reverse=True)
        superseded = sorted((r for r in all_res if r.chunk.is_superseded), key=lambda r: r.score, reverse=True)

        # Check if query explicitly references a superseded section ID or old-policy year/wording
        q_sids = {m.upper() for m in re.findall(r"\b([A-Za-z]\.\d+|\d+\.\d+)\b", query)}
        if superseded:
            top_sup = superseded[0]
            top_act_raw = active[0].bm25_score if active else 0.0
            explicitly_superseded_query = (
                top_sup.chunk.section_id in q_sids
                or (
                    any(yr in query.lower() for yr in ("2020", "2021", "2022", "2023", "old ", "previous ", "superseded"))
                    and top_sup.bm25_score >= top_act_raw
                )
            )
            if explicitly_superseded_query:
                target_sid = top_sup.chunk.superseded_by
                if target_sid and target_sid in self._by_sid and not self._by_sid[target_sid].is_superseded:
                    target_chunk = self._by_sid[target_sid]
                    # Put the superseding active section at the top
                    promoted = [
                        RetrievalResult(
                            chunk=target_chunk,
                            score=max(top_sup.score, active[0].score if active else 1.0),
                            bm25_score=max(top_sup.bm25_score, active[0].bm25_score if active else 1.0),
                            vector_score=max(top_sup.vector_score, active[0].vector_score if active else 0.5),
                        )
                    ]
                    for r in active:
                        if r.chunk.section_id != target_sid:
                            promoted.append(r)
                    return promoted[:top_k], False, True
                return [], True, False

        return active[:top_k], False, False
