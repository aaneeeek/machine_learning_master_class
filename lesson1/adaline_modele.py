# adaline_modele.py
import numpy as np


class Adaline:
    """Adaline (ADAptive LInear NEuron) entraîné par descente de gradient.
    Fonction de perte : Mean Squared Error (MSE)."""

    def __init__(self, t=0.01, n_iter=50, random_state=1):
        self.t = t                      # taux d'apprentissage (learning rate)
        self.n_iter = n_iter            # nombre d'itérations d'entraînement
        self.random_state = random_state
        self.w = None                   # vecteur de poids
        self.b = np.float64(0)          # biais (scalaire)
        self.losses_ = []               # valeur de la MSE à chaque itération

    def net_input(self, X):
        """Entrée nette : z = w^T x + b"""
        return np.dot(X, self.w) + self.b

    def activation(self, z):
        """Activation linéaire (identité) : f(z) = z"""
        return z

    def predict(self, X):
        """Classe prédite : 1 si f(z) >= 0.5, sinon 0 (les classes valent 0 ou 1)"""
        return np.where(self.activation(self.net_input(X)) >= 0.5, 1, 0)

    def entrainer(self, X, y):
        rgen = np.random.RandomState(self.random_state)
        self.w = rgen.normal(loc=0.0, scale=0.01, size=X.shape[1])
        self.b = np.float64(0)
        self.losses_ = []
        n = X.shape[0]

        for _ in range(self.n_iter):
            z = self.net_input(X)                    # entrée nette de tous les exemples
            y_chap = self.activation(z)              # sortie f(z)
            erreurs = y - y_chap                     # (y_i - y_chap_i)
            self.w += self.t * X.T.dot(erreurs) / n  # Δw_j = (t/n) Σ (y_i - y_chap_i) a_j(x_i)
            self.b += self.t * erreurs.mean()        # Δb   = (t/n) Σ (y_i - y_chap_i)
            self.losses_.append((erreurs ** 2).sum() / (2.0 * n))   # MSE = 1/(2n) Σ (y_i - y_chap_i)²
        return self
