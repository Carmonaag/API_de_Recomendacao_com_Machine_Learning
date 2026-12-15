"""Hybrid recommender: weighted blend of CF and content-based scores.

When not fitted (API endpoint, no trained artifact ships with the repo),
predict() falls back to a cold-start popularity baseline over
app.data.sample_data and returns product_id dicts for the API schema.
When fitted via fit(sample_data), predict() returns item_id dicts.
"""

from collections import defaultdict

from app.data.sample_data import get_sample_interactions
from app.ml.models.collaborative_filtering import CollaborativeFiltering
from app.ml.models.content_based import ContentBasedFiltering


class HybridModel:
    version = "hybrid-1.0"

    def __init__(self, cf_weight=0.5, cb_weight=0.5):
        self.cf_weight = cf_weight
        self.cb_weight = cb_weight
        self.cf_model = CollaborativeFiltering()
        self.cb_model = ContentBasedFiltering()
        self.is_trained = False

    def fit(self, sample_data):
        interactions = sample_data["interactions"]
        items = sample_data["items"]
        self.cf_model.fit(interactions)
        self.cb_model.fit(items, interactions)
        self.is_trained = True
        return self

    def predict(self, user_id, n_items=10, n_recommendations=None, strategy="hybrid", filters=None):
        n = n_recommendations if n_recommendations is not None else n_items
        if self.is_trained:
            combined = defaultdict(float)
            for rec in self.cf_model.predict(user_id, n_recommendations=50):
                combined[rec["item_id"]] += self.cf_weight * rec["score"]
            for rec in self.cb_model.predict(user_id, n_recommendations=50):
                combined[rec["item_id"]] += self.cb_weight * rec["score"]
            ranked = sorted(combined.items(), key=lambda pair: (-pair[1], str(pair[0])))
            return [
                {"item_id": item, "score": round(score, 4)}
                for item, score in ranked[:n]
            ]
        interactions = get_sample_interactions()
        ratings = defaultdict(list)
        seen = set()
        for row in interactions:
            ratings[row["item_id"]].append(row["rating"])
            if row["user_id"] == user_id:
                seen.add(row["item_id"])
        item_ids = {item: i + 1 for i, item in enumerate(sorted(ratings))}
        scored = [
            (item, sum(values) / len(values))
            for item, values in ratings.items()
            if item not in seen
        ]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return [
            {
                "product_id": item_ids[item],
                "score": round(score / 5.0, 4),
                "reason": "popular among sample users (cold-start baseline)",
            }
            for item, score in scored[:n]
        ]
