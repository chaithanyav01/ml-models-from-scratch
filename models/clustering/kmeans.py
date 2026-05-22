# models/clustering/kmeans.py

import numpy as np

class KMeans:

    def __init__(
        self,
        k=3,
        max_iters=100
    ):

        self.k = k
        self.max_iters = max_iters

    def fit(self, X):

        n_samples, n_features = X.shape

        random_indices = np.random.choice(
            n_samples,
            self.k,
            replace=False
        )

        self.centroids = X[random_indices]

        for _ in range(self.max_iters):

            clusters = [[] for _ in range(self.k)]

            for idx, sample in enumerate(X):

                distances = [
                    np.linalg.norm(sample - point)
                    for point in self.centroids
                ]

                centroid_idx = np.argmin(distances)

                clusters[centroid_idx].append(idx)

            old_centroids = self.centroids

            self.centroids = np.array([
                X[cluster].mean(axis=0)
                for cluster in clusters
            ])

            if np.all(old_centroids == self.centroids):
                break