# Rapport — Partie 5 : Analyse

Résultats obtenus en exécutant [`TP_Generateurs_Iteration.ipynb`](TP_Generateurs_Iteration.ipynb)
(500 000 transactions, 5 % de fraudes ; entraînement sur les 400 000 premières lignes,
test sur les 100 000 dernières, 3 epochs, batches de 1 024 lignes).

| Modèle | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| `SGDClassifier` en flux (`partial_fit`) | 0.959 | 0.806 | 0.329 | 0.468 |
| `LogisticRegression` sur tout le fichier (`fit`) | 0.958 | 0.815 | 0.287 | 0.425 |
| `SGDClassifier` sur flux bruité (50 % de lignes nulles), sans filtre | 0.956 | 0.764 | 0.261 | 0.390 |
| `SGDClassifier` sur flux bruité, avec filtre (Partie 4) | 0.959 | 0.806 | 0.329 | 0.468 |

## 1. Mémoire : pourquoi `yield` est-il critique ici ?

Une liste Python garde **tous** ses éléments en mémoire en même temps. Avec 50 Go de
données et 8 Go de RAM, `list(...)` ou `pd.read_csv()` provoquerait un `MemoryError`
avant même le début de l'entraînement.

Un générateur avec `yield` ne produit qu'**un élément à la fois** et se met en pause entre
deux éléments. À chaque instant, la mémoire ne contient qu'une ligne (`stream_csv`) et un
paquet de 1 024 lignes (`batch_generator`). La mémoire utilisée dépend donc de
`batch_size`, **pas de la taille du fichier**.

Mesure avec `tracemalloc` : le pic mémoire pendant les 3 epochs est de **1,2 Mo**, pour un
fichier de 196 Mo. Le même fichier chargé en tableau NumPy occupe 80 Mo, et beaucoup plus
sous forme de DataFrame ou de liste de listes. Avec 50 Go, la consommation du flux resterait
d'environ 1 Mo.

## 2. Performance : le `SGDClassifier` converge-t-il aussi bien ?

Sur ce jeu de données, oui : le modèle en flux obtient un F1 de 0.468, contre 0.425 pour la
régression logistique entraînée d'un coup. **Ce n'est pas garanti en général**, pour
plusieurs raisons :

- **Gradient bruité** : chaque `partial_fit` ne voit qu'un paquet. La direction de descente
  est une estimation, pas le vrai gradient calculé sur toutes les données. Le modèle oscille
  autour de l'optimum au lieu de l'atteindre exactement comme le solveur `lbfgs` de
  `LogisticRegression`.
- **Ordre des données** : ici, `make_classification` mélange les lignes, chaque paquet est
  donc représentatif. Sur de vrais logs **triés par date** (ou par client), les derniers
  paquets pèsent plus lourd que les premiers. Le modèle « oublie » le début du fichier et
  suit la dérive des données. On ne peut pas mélanger 50 Go en mémoire : on utilise plutôt un
  *buffer* de mélange (mélanger par blocs de quelques milliers de lignes).
- **Learning rate** : avec le schéma `"optimal"`, le pas diminue au fil des itérations. Un
  pas trop grand fait diverger ou osciller le modèle, un pas trop petit le rend très lent.
  Il faut aussi faire **plusieurs epochs**, c'est-à-dire relire tout le fichier à chaque fois.

Remarque : les deux modèles ont un rappel faible (environ 30 % des fraudes détectées), car
la fraude ne représente que 5 % des lignes et le seuil de décision est 0,5. Pour la
détection de fraude, il faudrait pondérer les classes ou abaisser le seuil.

## 3. Scaling : pourquoi `MinMaxScaler` est dangereux sur un flux infini ?

`MinMaxScaler` ramène chaque variable dans [0, 1] avec le **minimum et le maximum globaux**.
Sur un flux infini, ces valeurs ne sont jamais connues :

- une nouvelle valeur extrême (une seule transaction aberrante suffit) change le min ou le
  max, et donc **l'échelle de toutes les données** ;
- les paquets déjà vus par le modèle ont été normalisés avec une autre échelle que les
  suivants : les poids appris ne correspondent plus ;
- les nouvelles données peuvent sortir de [0, 1], et un seul outlier écrase toutes les
  autres valeurs près de 0.

`StandardScaler.partial_fit` met à jour la moyenne et la variance **paquet par paquet**.
Ces statistiques sont exactes pour les données déjà vues et peu sensibles à une seule valeur
extrême. C'est pourtant une **approximation** :

- au début du flux, les premiers paquets sont normalisés avec une moyenne et un écart-type
  calculés sur très peu de lignes, donc imprécis ;
- la moyenne et l'écart-type continuent de bouger : un même `x` n'est pas transformé de la
  même façon au paquet 1 et au paquet 400 ;
- si la distribution dérive dans le temps, les statistiques cumulées mélangent l'ancien et
  le nouveau comportement.

Dans ce TP, le scaler n'apprend que pendant la première epoch puis est figé. Les epochs 2 et
3 utilisent donc toutes la même transformation.

## 4. Partie 4 : effet du filtrage

Sans filtre, le modèle apprend aussi sur les 400 000 transactions nulles (toutes étiquetées
« non fraude »). Le F1 baisse de 0.468 à **0.390**. Avec le pipeline de filtrage
`((x, y) for x, y in flux if est_valide(x))`, on retrouve exactement les résultats du
flux propre (F1 = 0.468). Les lignes invalides sont jetées une à une, sans jamais être
stockées, et l'epoch est plus courte.
