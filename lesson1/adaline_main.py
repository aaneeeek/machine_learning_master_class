# adaline_main.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from adaline_modele import Adaline
from plot_decision_regions import plot_decision_regions

# ---------- 1. Données (mêmes que pour le perceptron) ----------
df = pd.read_csv(
    'https://archive.ics.uci.edu/ml/'
    'machine-learning-databases/iris/iris.data',
    header=None, encoding='utf-8')
y = np.where(df.iloc[0:100, 4].values == 'Iris-setosa', 0, 1)
X = df.iloc[0:100, [0, 2]].values

# ---------- 2. Effet du taux d'apprentissage SANS standardisation ----------
fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(10, 4))
ada1 = Adaline(t=0.1, n_iter=10).entrainer(X, y)
ax[0].plot(range(1, 11), np.log10(ada1.losses_), marker='o')
ax[0].set_title('Adaline : t = 0.1')
ada2 = Adaline(t=0.0001, n_iter=10).entrainer(X, y)
ax[1].plot(range(1, 11), np.log10(ada2.losses_), marker='o')
ax[1].set_title('Adaline : t = 0.0001')
for a in ax:
    a.set_xlabel('Itérations')
    a.set_ylabel('log10(MSE)')
plt.show()

# ---------- 3. AVEC standardisation des attributs ----------
X_std = (X - X.mean(axis=0)) / X.std(axis=0)

ada = Adaline(t=0.5, n_iter=20).entrainer(X_std, y)

plot_decision_regions(X_std, y, classifier=ada)
plt.xlabel('Longueur du sépale [standardisée]')
plt.ylabel('Longueur du pétale [standardisée]')
plt.legend(loc='upper left')
plt.show()

plt.plot(range(1, len(ada.losses_) + 1), ada.losses_, marker='o')
plt.xlabel('Itérations')
plt.ylabel('MSE')
plt.show()
