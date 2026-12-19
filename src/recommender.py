"""Item cosine similarity over user-centered ratings."""
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class ItemRatings:
    def __init__(self, ratings):
        matrix = ratings.pivot(index="user_id", columns="restaurant_id", values="rating")
        self.global_mean = ratings.rating.mean()
        self.means = matrix.mean(axis=1).to_dict()
        self.items = matrix.columns.to_numpy()
        self.columns = {item: j for j, item in enumerate(self.items)}
        self.rows = {user: i for i, user in enumerate(matrix.index)}
        self.observed = matrix.notna().to_numpy()
        centered = matrix.sub(matrix.mean(axis=1), axis=0).fillna(0)
        self.centered = centered.to_numpy()
        self.similarities = cosine_similarity(self.centered.T)

    def predict(self, user, item):
        if user not in self.rows:
            return self.global_mean
        mean = self.means[user]
        if item not in self.columns:
            return mean
        row = self.rows[user]
        scores = self.similarities[self.columns[item]]
        neighbors = np.flatnonzero(self.observed[row] & (scores > 0))
        if not len(neighbors):
            return mean
        order = np.lexsort((self.items[neighbors], -scores[neighbors]))
        top = neighbors[order[:10]]
        return mean + np.dot(scores[top], self.centered[row, top]) / abs(scores[top]).sum()

    def recommend(self, user):
        unseen = self.items[~self.observed[self.rows[user]]] if user in self.rows else self.items
        predictions = [(int(item), round(float(self.predict(user, item)), 6)) for item in unseen]
        return sorted(predictions, key=lambda pair: (-pair[1], pair[0]))[:5]
