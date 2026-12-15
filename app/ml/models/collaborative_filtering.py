"""Collaborative filtering via matrix factorization (SGD)."""

import numpy as np


class CollaborativeFiltering:
    def __init__(self, n_factors=20, learning_rate=0.01, regularization=0.01, epochs=50):
        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.epochs = epochs
        self.is_trained = False
        self.user_index = {}
        self.item_index = {}
        self.seen = {}
        self.item_mean = {}

    def fit(self, interactions):
        users = sorted(interactions["user_id"].unique())
        items = sorted(interactions["item_id"].unique())
        self.user_index = {u: i for i, u in enumerate(users)}
        self.item_index = {it: i for i, it in enumerate(items)}
        self.items = items
        self.seen = {u: set() for u in users}
        for row in interactions.itertuples():
            self.seen[row.user_id].add(row.item_id)
        self.item_mean = interactions.groupby("item_id")["rating"].mean().to_dict()
        self.global_mean = float(interactions["rating"].mean())
        rng = np.random.default_rng(42)
        self.user_factors = rng.normal(0, 0.1, (len(users), self.n_factors))
        self.item_factors = rng.normal(0, 0.1, (len(items), self.n_factors))
        rows = list(interactions.itertuples())
        for _ in range(self.epochs):
            for row in rows:
                u = self.user_index[row.user_id]
                i = self.item_index[row.item_id]
                pred = self.global_mean + float(self.user_factors[u] @ self.item_factors[i])
                err = row.rating - pred
                uf = self.user_factors[u].copy()
                self.user_factors[u] += self.learning_rate * (err * self.item_factors[i] - self.regularization * uf)
                self.item_factors[i] += self.learning_rate * (err * uf - self.regularization * self.item_factors[i])
        self.is_trained = True
        return self

    def predict(self, user_id, n_recommendations=5):
        if not self.is_trained:
            return []
        seen = self.seen.get(user_id, set())
        scored = []
        for item in self.items:
            if item in seen:
                continue
            if user_id in self.user_index:
                u = self.user_index[user_id]
                i = self.item_index[item]
                score = self.global_mean + float(self.user_factors[u] @ self.item_factors[i])
            else:  # cold start: popularity by mean rating
                score = self.item_mean.get(item, self.global_mean)
            scored.append((item, max(0.0, min(5.0, score))))
        scored.sort(key=lambda pair: (-pair[1], str(pair[0])))
        return [
            {"item_id": item, "score": round(score / 5.0, 4)}
            for item, score in scored[:n_recommendations]
        ]
