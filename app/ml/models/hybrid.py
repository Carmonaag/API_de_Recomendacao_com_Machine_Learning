"""Hybrid recommender: weighted blend of CF and content-based scores."""

from collections import defaultdict

from app.data.sample_data import get_sample_interactions, get_sample_items
from app.ml.models.collaborative_filtering import CollaborativeFilteringModel
from app.ml.models.content_based import ContentBasedModel


class HybridModel:
    version = "hybrid-1.0"

    def __init__(self, cf_weight=0.5, cb_weight=0.5):
        self.cf_weight = cf_weight
        self.cb_weight = cb_weight
        self.cf_model = CollaborativeFilteringModel()
        self.cb_model = ContentBasedModel()
        self.cf_model.load_model()
        self.cb_model.load_model()
        self.is_trained = False

    def fit(self, sample_data):
        interactions = sample_data["interactions"]
        items = sample_data["items"]
        self.cf_model.fit(interactions)
        self.cb_model.fit(items, interactions)
        self.is_trained = True
        return self

    def _ensure_trained(self):
        if self.is_trained:
            return
        data = get_sample_interactions()
        if isinstance(data, dict):
            interactions = data["interactions"]
            items = data.get("items")
        else:
            interactions = data
            items = None
        if getattr(self.cf_model, "train_data", None) is not None:
            interactions = self.cf_model.train_data
        if not self.cf_model.is_trained:
            self.cf_model.fit(interactions)
        if not self.cb_model.is_trained:
            cb_items = self.cb_model._items()
            if items is not None and not hasattr(self.cb_model, "item_data"):
                cb_items = items
            self.cb_model.fit(cb_items, interactions)
        self.is_trained = True

    def predict(self, user_id, n_items=10, n_recommendations=None, strategy="hybrid", filters=None):
        n = n_recommendations if n_recommendations is not None else n_items
        self._ensure_trained()
        if strategy == "collaborative":
            ranked = [
                (rec["item_id"], rec["score"])
                for rec in self.cf_model.predict(user_id, n_items=50)
            ]
        elif strategy == "content_based":
            ranked = [
                (rec["item_id"], rec["score"])
                for rec in self.cb_model.predict(user_id, n_items=50)
            ]
        else:
            combined = defaultdict(float)
            for rec in self.cf_model.predict(user_id, n_items=50):
                combined[rec["item_id"]] += self.cf_weight * rec["score"]
            for rec in self.cb_model.predict(user_id, n_items=50):
                combined[rec["item_id"]] += self.cb_weight * rec["score"]
            ranked = sorted(combined.items(), key=lambda pair: (-pair[1], str(pair[0])))
        if filters and filters.get("category"):
            category = {row.item_id: row.category for row in self.cb_model.items}
            ranked = [entry for entry in ranked if category.get(entry[0]) == filters["category"]]
        results = []
        for item, score in ranked[:n]:
            product_id = item if isinstance(item, int) else sum(ord(c) for c in str(item))
            results.append(
                {
                    "item_id": item,
                    "product_id": product_id,
                    "score": round(float(score), 4),
                    "reason": f"{strategy} recommendation",
                }
            )
        return results
