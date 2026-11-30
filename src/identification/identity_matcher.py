"""Conservative identity matching for registered livestock profiles.

Scores are cosine similarities, NOT probabilities.
This matcher prefers same-species profiles and returns uncertain candidates
for manual review rather than forcing an identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.identification.animal_registry import Profile


@dataclass
class IdentityResult:
    animal_id: Optional[str]
    name: Optional[str]
    similarity: float
    status: str  # registered | review | unknown
    reason: str = ""
    second_similarity: float = 0.0
    margin: float = 0.0


class IdentityMatcher:
    def __init__(
        self,
        profiles: list[Profile],
        threshold: float = 0.80,
        margin: float = 0.05,
        review_threshold: float = 0.45,
        top_k: int = 3,
    ):
        if not 0.0 <= review_threshold <= threshold <= 1.0:
            raise ValueError(
                "Thresholds must satisfy 0 <= review_threshold "
                "<= threshold <= 1."
            )
        if margin < 0:
            raise ValueError("margin cannot be negative.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        self.profiles = list(profiles)
        self.threshold = float(threshold)
        self.review_threshold = float(review_threshold)
        self.margin = float(margin)
        self.top_k = int(top_k)

    @staticmethod
    def _normalize(vector):
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)

        if vector.size == 0 or not np.all(np.isfinite(vector)):
            return None

        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= 1e-12:
            return None

        return vector / norm

    def _profile_score(self, query, profile):
        stored = np.asarray(profile.embeddings, dtype=np.float32)

        if stored.ndim == 1:
            stored = stored.reshape(1, -1)

        if (
            stored.ndim != 2
            or stored.shape[0] == 0
            or stored.shape[1] != query.shape[0]
        ):
            return None

        valid_rows = np.all(np.isfinite(stored), axis=1)
        stored = stored[valid_rows]

        if stored.shape[0] == 0:
            return None

        norms = np.linalg.norm(stored, axis=1)
        valid_norms = norms > 1e-12
        stored = stored[valid_norms]
        norms = norms[valid_norms]

        if stored.shape[0] == 0:
            return None

        stored = stored / norms[:, None]
        similarities = np.clip(stored @ query, -1.0, 1.0)

        # Average several strongest references rather than trusting one
        # potentially accidental maximum similarity.
        count = min(self.top_k, similarities.size)
        strongest = np.sort(similarities)[-count:]

        return float(np.mean(strongest))

    def match(
        self,
        embedding: np.ndarray,
        species: Optional[str] = None,
    ) -> IdentityResult:
        query = self._normalize(embedding)

        if query is None:
            return IdentityResult(
                None, None, 0.0, "unknown",
                "Query embedding is empty, non-finite, or zero.",
            )

        detected_species = (
            str(species).strip().lower() if species else None
        )

        same_species = []
        other_species = []

        for profile in self.profiles:
            profile_species = str(profile.species).strip().lower()
            score = self._profile_score(query, profile)

            if score is None:
                continue

            candidate = (score, profile)

            if (
                detected_species is None
                or profile_species == detected_species
            ):
                same_species.append(candidate)
            else:
                other_species.append(candidate)

        same_species.sort(key=lambda item: item[0], reverse=True)

        if same_species:
            best_score, best_profile = same_species[0]
            second_score = (
                same_species[1][0] if len(same_species) > 1 else 0.0
            )
            score_margin = best_score - second_score

            if (
                best_score >= self.threshold
                and score_margin >= self.margin
            ):
                return IdentityResult(
                    best_profile.animal_id,
                    best_profile.name,
                    best_score,
                    "registered",
                    "Same-species candidate passed configured score "
                    "and separation checks. Validate thresholds on "
                    "labelled livestock test data.",
                    second_score,
                    score_margin,
                )

            if best_score >= self.review_threshold:
                reason = (
                    "Candidate requires manual review: "
                    "similarity is below the automatic threshold."
                    if best_score < self.threshold
                    else "Candidate requires manual review: "
                         "top candidates are too close."
                )
                return IdentityResult(
                    best_profile.animal_id,
                    best_profile.name,
                    best_score,
                    "review",
                    reason,
                    second_score,
                    score_margin,
                )

        # Cross-species candidates are never automatically registered.
        other_species.sort(key=lambda item: item[0], reverse=True)

        if other_species:
            cross_score, cross_profile = other_species[0]
            if cross_score >= self.review_threshold:
                return IdentityResult(
                    cross_profile.animal_id,
                    cross_profile.name,
                    cross_score,
                    "review",
                    "Possible candidate, but detected and registered "
                    "species differ. Manual review required.",
                    0.0,
                    0.0,
                )

        all_scores = [score for score, _ in same_species + other_species]
        best_score = max(all_scores, default=0.0)

        return IdentityResult(
            None,
            None,
            best_score,
            "unknown",
            "No candidate reached the manual-review threshold.",
        )
