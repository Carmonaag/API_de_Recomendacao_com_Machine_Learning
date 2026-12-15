"""Content-based filtering over item categories."""

from collections import defaultdict


class ContentBasedFiltering:
    def __init__(self):
        self.is_trained = False
        self.items = []
        self.user_category_score = {}
        self.seen = {}

    def fit(self, items, interactions):
        self.items = list(items.itertuples())
        category = {row.item_id: row.category for row in self.items}
        scores = defaultdict(lambda: defaultdict(list))
        self.seen = defaultdict(set)
        for row in interactions.itertuples():
            self.seen[row.user_id].add(row.item_id)
            if row.item_id in category:
                scores[row.user_id][category[row.item_id]].append(row.rating)
        self.user_category_score = {
            user: {cat: sum(v) / len(v) for cat, v in cats.items()}
            for user, cats in scores.items()
        }
        self.is_trained = True
        return self

    def predict(self, user_id, n_recommendations=5):
        if not self.is_trained:
            return []
        seen = self.seen.get(user_id, set())
        prefs = self.user_category_score.get(user_id, {})
        scored = [
            (row.item_id, prefs.get(row.category, 0.0))
            for row in self.items
            if row.item_id not in seen
        ]
        scored.sort(key=lambda pair: (-pair[1], str(pair[0])))
        return [
            {"item_id": item, "score": round(score / 5.0, 4)}
            for item, score in scored[:n_recommendations]
        ]
