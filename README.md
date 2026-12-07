# TP : Générateurs, Itération et Apprentissage

Apprentissage **Out-of-Core** (hors mémoire) d'un modèle de détection de fraude :
le fichier de transactions est lu **ligne par ligne** avec des générateurs Python,
regroupé en **paquets (batches)**, puis donné à un `SGDClassifier` via `partial_fit`,
sans jamais charger tout le jeu de données en mémoire.

- **Auteur** : Ibrahim Tomota
- **Cours** : Programmation Python (Python III) — Université d'Excellence Internationale
- **Enseignant** : Solemane Coulibaly

## Installation et lancement

```bash
git clone https://github.com/Tomota113/TP_Generateurs_Iteration.git
cd TP_Generateurs_Iteration
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook TP_Generateurs_Iteration.ipynb
```

Exécuter toutes les cellules (environ 2 minutes). La Partie 0 génère
`massive_transactions.csv` (500 000 lignes, ~200 Mo). Ce fichier n'est pas versionné
(trop lourd pour GitHub), il est recréé automatiquement au premier lancement.

## Contenu

```
TP_Generateurs_Iteration/
├── TP_Generateurs_Iteration.ipynb      # solution du TP (Parties 0 à 4), déjà exécutée
├── rapport.md                          # Partie 5 : réponses aux questions d'analyse
├── cours_iterateurs_generateurs.ipynb  # rappel de cours : iter, next, yield, classes
├── requirements.txt
└── README.md
```

| Partie | Fonction | Rôle |
|---|---|---|
| 0 | — | génère le jeu de données synthétique (5 % de fraudes) |
| 1 | `stream_csv(file_path)` | générateur qui lit le CSV ligne par ligne avec le module `csv` et produit `(features, cible)` |
| 2 | `batch_generator(iterator, batch_size)` | regroupe n'importe quel itérateur en tableaux NumPy `(X_batch, y_batch)` ; le dernier paquet incomplet est conservé |
| 3 | `train_streaming_model(...)` | `StandardScaler.partial_fit` + `SGDClassifier.partial_fit`, epoch par epoch ; évaluation elle aussi en flux |
| 4 | `filtrer(flux)` | pipeline de filtrage paresseux (generator expression) qui écarte les transactions nulles |
| 5 | [`rapport.md`](rapport.md) | mémoire, performance, scaling |

## Résultats

Entraînement sur 400 000 lignes, test sur les 100 000 suivantes, 3 epochs, batches de 1 024 :

| Modèle | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| `SGDClassifier` en flux | 0.959 | 0.806 | 0.329 | 0.468 |
| `LogisticRegression` (tout en mémoire) | 0.958 | 0.815 | 0.287 | 0.425 |
| Flux avec 50 % de bruit, sans filtre | 0.956 | 0.764 | 0.261 | 0.390 |
| Flux avec 50 % de bruit, filtré | 0.959 | 0.806 | 0.329 | 0.468 |

Pic mémoire mesuré pendant l'entraînement : **1,2 Mo**, pour un fichier de 196 Mo.

## Choix techniques

- **Découpage train / test avec `itertools.islice`** : les 400 000 premières lignes servent
  à l'entraînement, les 100 000 dernières au test. Le flux est coupé sans rien charger.
- **Scaler figé après la première epoch** : les epochs suivantes revoient les mêmes
  données, il n'y a rien de nouveau à apprendre sur la moyenne et l'écart-type.
- **Évaluation en flux** : les matrices de confusion de chaque paquet sont additionnées.
  On ne garde jamais toutes les prédictions en mémoire.
- **Flux passé en paramètre (`creer_flux`)** : la même fonction d'entraînement sert pour
  le flux normal (Partie 3) et pour le flux filtré (Partie 4).
