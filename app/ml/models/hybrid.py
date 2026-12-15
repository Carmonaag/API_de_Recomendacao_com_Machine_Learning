"""Hybrid recommender.

No trained artifact ships with the repo (models/ is empty), so this is an
explicit cold-start baseline over app.data.sample_data: items are ranked
by their mean sample rating (popularity), excluding items the user has
already rated when the user appears in the sample. Replace predict()
with the trained model once an artifact is available.
"""

from collections import defaultdict

from app.data.sample_data import get_sample_interactions


class HybridModel:
    version = "sample-popularity-1.0"

    def predict(self, user_id, n_items=10, strategy="hybrid", filters=None):
        interactions = get_sample_interactions()
        ratings = defaultdict(list)
        seen = set()
        for row in interactions:
            ratings[row["item_id"]].append(row["rating"])
            if row["user_id"] == user_id:
                seen.add(row["item_id"])
        # Map sample item labels (A, B, C, D) to stable integer product ids.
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
            for item, score in scored[:n_items]
        ]
