import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import Normalizer


def _build_corpus_text(record: Dict) -> str:
    """Combine structured faculty fields into a single searchable document."""
    areas = " ".join(record.get("research_areas", []))
    keywords = " ".join(record.get("keywords", []))
    return (
        f"{record.get('department', '')} "
        f"{areas} {areas} "
        f"{keywords} {keywords} "
        f"{record.get('bio', '')} "
        f"{record.get('recent_topics', '')}"
    )


class FacultySearchEngine:
    """Hybrid TF-IDF + Latent Semantic Analysis (LSA) faculty search engine."""

    def __init__(self, profiles: List[Dict]):
        self.profiles = profiles
        self.df = pd.DataFrame(profiles)
        self.corpus = [_build_corpus_text(p) for p in profiles]

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.corpus)

        # Latent Semantic Analysis (LSA) for topic-level semantic similarity
        n_components = min(8, max(2, len(profiles) - 1))
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.normalizer = Normalizer(copy=False)
        lsa_raw = self.svd.fit_transform(self.tfidf_matrix)
        self.lsa_matrix = self.normalizer.fit_transform(lsa_raw)

        # 2D projection for visualizing the research landscape
        self.svd_2d = TruncatedSVD(n_components=2, random_state=42)
        self.coords_2d = self.svd_2d.fit_transform(self.tfidf_matrix)

    @classmethod
    def from_json(cls, path: Path) -> "FacultySearchEngine":
        with open(path, "r", encoding="utf-8") as f:
            profiles = json.load(f)
        return cls(profiles)

    def _keyword_overlap_scores(self, query: str) -> np.ndarray:
        q_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
        if not q_tokens:
            return np.zeros(len(self.profiles))
        scores = []
        for text in self.corpus:
            doc_tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
            overlap = len(q_tokens & doc_tokens) / len(q_tokens)
            scores.append(overlap)
        return np.array(scores, dtype=float)

    def _matched_terms(self, query: str, record: Dict) -> List[str]:
        q_tokens = set(re.findall(r"[a-z0-9]{3,}", query.lower()))
        tags = record.get("research_areas", []) + record.get("keywords", [])
        hits = []
        for tag in tags:
            tag_tokens = set(re.findall(r"[a-z0-9]{3,}", tag.lower()))
            if q_tokens & tag_tokens:
                hits.append(tag)
        return hits

    def search(
        self,
        query: str,
        mode: str = "Hybrid (TF-IDF + Semantic LSA)",
        top_k: int = 10,
    ) -> pd.DataFrame:
        results = self.df.copy()
        if not query.strip():
            results["match_score"] = 0.0
            results["lexical_score"] = 0.0
            results["semantic_score"] = 0.0
            results["matched_tags"] = [[] for _ in range(len(results))]
            return results.head(top_k)

        q_tfidf = self.vectorizer.transform([query])
        lexical = cosine_similarity(q_tfidf, self.tfidf_matrix).flatten()

        q_lsa = self.normalizer.transform(self.svd.transform(q_tfidf))
        semantic = np.clip(cosine_similarity(q_lsa, self.lsa_matrix).flatten(), 0.0, 1.0)

        keyword = self._keyword_overlap_scores(query)

        if mode == "Lexical (TF-IDF Only)":
            final = lexical
        elif mode == "Keyword Overlap":
            final = keyword
        else:
            # Hybrid weighting balances exact domain terms with latent topic overlap
            final = 0.55 * lexical + 0.35 * semantic + 0.10 * keyword

        results["match_score"] = np.round(final * 100, 1)
        results["lexical_score"] = np.round(lexical * 100, 1)
        results["semantic_score"] = np.round(semantic * 100, 1)
        results["matched_tags"] = [
            self._matched_terms(query, p) for p in self.profiles
        ]
        return results.sort_values("match_score", ascending=False).head(top_k)

    def get_landscape_df(self) -> pd.DataFrame:
        df_2d = self.df[["id", "name", "department", "lab", "accepting_students"]].copy()
        df_2d["x"] = self.coords_2d[:, 0]
        df_2d["y"] = self.coords_2d[:, 1]
        df_2d["areas"] = self.df["research_areas"].apply(lambda x: ", ".join(x))
        return df_2d


def generate_outreach_email(
    student_name: str,
    background: str,
    interest_query: str,
    professor_row: pd.Series,
) -> str:
    areas = ", ".join(professor_row["research_areas"][:2])
    return f"""Subject: Research Inquiry — {areas} ({student_name})

Dear {professor_row['name']},

I am {student_name}, {background}. I came across your work at the {professor_row['lab']}—particularly your recent focus on {professor_row['recent_topics'].lower()}

My current interests align closely with {interest_query or areas}. I would love the opportunity to contribute to an ongoing project or assist with data/modeling work in your group this semester.

I have attached my CV and GitHub portfolio for your reference. Would you have 15 minutes this week for a brief discussion?

Best regards,
{student_name}"""
