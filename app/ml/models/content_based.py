"""Content-based filtering over item categories/descriptions (TF-IDF)."""

from collections import defaultdict

from app.data.sample_data import get_sample_interactions, get_sample_items


class ContentBasedModel:
    def __init__(self):
        self.is_trained = False
        self.train_data = None
        self.items = []
        self.user_category_score = {}
        self.seen = {}
        self.tfidf_matrix = None
        self.vectorizer = None

    def load_model(self, path=None):
        return False

    def item_data(self):
        return get_sample_items()

    def _items(self):
        data = self.item_data
        if callable(data):
            data = data()
        return data

    def train_tfidf_matrix(self):
        items = self._items()
        self.items = list(items.itertuples())
        texts = [
            f"{getattr(row, 'category', '')} {getattr(row, 'description', '')}"
            for row in self.items
        ]
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            self.vectorizer = TfidfVectorizer()
            self.tfidf_matrix = self.vectorizer.fit_transform(texts)
        except Exception:
            self.tfidf_matrix = None
        return self.tfidf_matrix

    def train(self):
        interactions = self.train_data
        if interactions is None:
            interactions = get_sample_interactions()
            if isinstance(interactions, dict):
                interactions = interactions["interactions"]
        return self.fit(self._items(), interactions)

    def fit(self, items, interactions):
        self.train_data = interactions
        # Keep item_data as the fitted frame for later predict() calls.
        self.item_data = items
        self.items = list(items.itertuples())
        self.train_tfidf_matrix()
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

    def predict(self, user_id, n_items=5):
        if not self.is_trained:
            self.train()
        seen = self.seen.get(user_id, set())
        prefs = self.user_category_score.get(user_id, {})
        scored = [
            (row.item_id, prefs.get(row.category, 0.0), row.category)
            for row in self.items
            if row.item_id not in seen
        ]
        scored.sort(key=lambda entry: (-entry[1], str(entry[0])))
        return [
            {"item_id": item, "score": round(score / 5.0, 4), "category": category}
            for item, score, category in scored[:n_items]
        ]


ContentBasedFiltering = ContentBasedModel
