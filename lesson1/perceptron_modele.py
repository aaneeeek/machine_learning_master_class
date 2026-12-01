# perceptron_modele.py
import numpy as np


class Perceptron:
    """Perceptron pour la classification binaire (classes 0 et 1)."""

    def __init__(self, t=0.01, n_iter=50, random_state=1):
        self.t = t                      # taux d'apprentissage (learning rate)
        self.n_iter = n_iter            # nombre d'itérations d'entraînement
        self.random_state = random_state
        self.w = None                   # vecteur de poids
        self.b = np.float64(0)          # biais (scalaire)
        self.errors_ = []               # nombre d'erreurs à chaque itération

    def net_input(self, xi):
        """Entrée nette : z = w^T x + b"""
        return np.dot(xi, self.w) + self.b

    def predict(self, xi):
        """Classe prédite : 1 si z >= 0, sinon 0"""
        return np.where(self.net_input(xi) >= 0.0, 1, 0)

    def entrainer(self, X, y):
        # rgen : état aléatoire qui génère toujours la même séquence
        rgen = np.random.RandomState(self.random_state)
        # w : séquence fixe tirée d'une loi normale centrée sur 0.0
        self.w = rgen.normal(loc=0.0, scale=0.01, size=X.shape[1])
        self.b = np.float64(0)
        self.errors_ = []

        for _ in range(self.n_iter):
            errors = 0
            for xi, categorie in zip(X, y):
                updt = self.t * (categorie - self.predict(xi))
                self.w += updt * xi     # somme de deux vecteurs
                self.b += updt
                errors += int(updt != 0.0)
            self.errors_.append(errors)
        return self
