# perceptron_main.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from perceptron_modele import Perceptron
from plot_decision_regions import plot_decision_regions

# ---------- 1. Chargement des données (Iris) ----------
df = pd.read_csv(
    'https://archive.ics.uci.edu/ml/'
    'machine-learning-databases/iris/iris.data',
    header=None, encoding='utf-8')

y = df.iloc[0:100, 4].values                 # 100 premiers exemples : setosa et versicolor
y = np.where(y == 'Iris-setosa', 0, 1)       # setosa -> 0, versicolor -> 1
X = df.iloc[0:100, [0, 2]].values            # attributs : longueur du sépale et du pétale

# ---------- 2. Trois modèles avec des taux d'apprentissage différents ----------
ppn1 = Perceptron(t=0.1, n_iter=10)
ppn2 = Perceptron(t=0.01, n_iter=10)
ppn3 = Perceptron(t=1, n_iter=10)

for ppn in (ppn1, ppn2, ppn3):
    ppn.entrainer(X, y)

# ---------- 3. Courbes des erreurs ----------
fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(12, 3.5), sharey=True)
for axe, ppn in zip(ax, (ppn1, ppn2, ppn3)):
    axe.plot(range(1, len(ppn.errors_) + 1), ppn.errors_, marker='o')
    axe.set_title(f't = {ppn.t}')
    axe.set_xlabel('Itérations')
ax[0].set_ylabel("Nombre d'erreurs")
plt.tight_layout()
plt.show()

# ---------- 4. Frontière de décision de ppn1 ----------
plot_decision_regions(X, y, classifier=ppn1)
plt.xlabel('Longueur du sépale [cm]')
plt.ylabel('Longueur du pétale [cm]')
plt.legend(loc='upper left')
plt.show()
