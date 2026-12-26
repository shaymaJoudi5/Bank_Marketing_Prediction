# 🏦 Bank Marketing Prediction

> **In short (EN):** can a bank predict which clients will subscribe to a term deposit? This project follows the CRISP-DM method on the UCI *Bank Marketing* dataset (45,211 clients). A Gradient Boosting model with class weights reaches a test PR-AUC of **0.466** (about 4 times better than random). It lets the bank call about 13% of its clients and reach about 53% of the subscribers, and the decision threshold can be adapted to the cost of a call and the gain of a deposit. A Streamlit app demonstrates the model.

Projet de Machine Learning réalisé à l'**Institut Supérieur de Gestion de Bizerte** (Université de Carthage), année universitaire 2026–2027.

**Auteurs :** Joudi Shayma et Bejaoui Roua

---

## 📌 Problématique

Les campagnes de marketing direct d'une banque sont **coûteuses** (temps des conseillers, appels) et **peu efficaces** : seule une petite minorité de clients accepte l'offre. La question posée :

> À partir des informations disponibles sur un client et sur la campagne de marketing, **peut-on prédire s'il souscrira à un dépôt à terme**, afin de mieux cibler les campagnes de la banque ?

C'est un problème de **classification binaire supervisée** (cible : le client a souscrit, oui / non).

**Objectifs du projet**

1. Identifier les facteurs associés à la souscription.
2. Comparer plusieurs algorithmes de classification.
3. Étudier le déséquilibre des classes et son effet sur les modèles.
4. Étudier le seuil de décision.
5. Proposer un scénario d'utilisation concret (application de démonstration).

---

## 📊 Données

| | |
|---|---|
| **Source** | [UCI Machine Learning Repository, *Bank Marketing* (ID 222)](https://archive.ics.uci.edu/dataset/222/bank+marketing), fichier `bank-full.csv` |
| **Contenu** | Campagnes d'appels téléphoniques d'une banque portugaise (2008–2010) |
| **Taille** | 45 211 clients, 17 variables (7 numériques, 9 catégorielles, 1 cible) |
| **Cible** | `y` : le client a souscrit un dépôt à terme. **11,7 % de « yes »** (5 289) contre 88,3 % de « no » (39 922) |
| **Qualité** | Aucune valeur manquante, aucun doublon ; les valeurs « unknown » sont gardées comme modalité à part |

> ⚠️ Le fichier de données n'est pas fourni dans ce dépôt : téléchargez `bank-full.csv` depuis le lien UCI ci-dessus.

---

## 🔬 Démarche (CRISP-DM)

Le projet suit les six phases de la méthodologie CRISP-DM, documentées dans le notebook et dans le rapport.

| Phase | Ce qui a été fait |
|---|---|
| **1. Compréhension métier** | Domaine, problématique, objectifs, type de problème |
| **2. Compréhension des données** | Statistiques, qualité des données, analyse exploratoire (V de Cramér, taux par modalité, relation en U avec l'âge) |
| **3. Préparation** | Nettoyage, encodage One-Hot, standardisation, nouvelles variables, séparation 80 % / 20 % |
| **4. Modélisation** | 3 modèles, validation croisée à 5 plis, gestion du déséquilibre, hyperparamètres, 4 expériences (A à D) |
| **5. Évaluation** | Métriques adaptées, intervalles de confiance, seuil de décision, calibration, analyse des erreurs, robustesse |
| **6. Déploiement** | Chaîne de traitement, scénario d'utilisation, application Streamlit, conditions d'utilisation |

### Choix techniques principaux

- **`duration` (durée de l'appel) est exclue.** Elle n'est connue qu'*après* l'appel : l'utiliser gonfle artificiellement le score (PR-AUC 0,601 au lieu de 0,434) mais empêche de choisir qui appeler.
- **`pdays = -1`** est remplacé par un indicateur `jamais_contacte` (81,7 % des clients n'ont jamais été contactés).
- **4 variables créées :** `jamais_contacte`, `groupe_age` (relation en U), `nb_prets`, `solde_negatif`.
- **Valeurs aberrantes conservées :** les clients atypiques (Isolation Forest) souscrivent deux fois plus et leur retrait n'améliore pas le score.
- **Toutes les variables gardées (58 colonnes)** : la sélection automatique fait perdre environ 0,04 de PR-AUC.
- **Pas de fuite d'information :** séparation faite avant tout apprentissage, et encodage, standardisation et modèle regroupés dans un `Pipeline` scikit-learn ré-appris dans chaque pli.
- **Déséquilibre :** `class_weight="balanced"` retenu. Même PR-AUC que sans correction (0,434 contre 0,437) mais rappel de 0,509 au lieu de 0,183, sans supprimer, copier ni inventer de données (sous-échantillonnage, sur-échantillonnage et SMOTE ont été comparés).
- **Métrique principale : le PR-AUC**, adapté aux classes déséquilibrées (un modèle au hasard obtient 0,117). L'accuracy est trompeuse : un modèle qui répond toujours « no » a 88,3 %.

---

## 🤖 Modèles et résultats

### Modèles comparés (jeu de test, seuil 0,5)

| Modèle | Précision | Rappel | F1 | AUC | PR-AUC [IC 95 %] |
|---|---|---|---|---|---|
| Régression logistique | 0,284 | 0,635 | 0,392 | 0,777 | 0,412 [0,383 ; 0,446] |
| Random Forest | 0,467 | 0,482 | 0,474 | 0,798 | 0,449 [0,418 ; 0,483] |
| **Gradient Boosting (retenu)** | 0,349 | 0,640 | 0,452 | **0,804** | **0,466** [0,433 ; 0,500] |
| Toujours « no » | 0 | 0 | 0 | 0,500 | 0,117 |

**Modèle retenu : Gradient Boosting**, meilleur PR-AUC en validation croisée, avantage modeste mais visible sur le test (+0,018 sur le Random Forest), et environ 2 s d'entraînement contre 16 s. Réglages : taux d'apprentissage 0,1, profondeur 6, 31 feuilles maximum, 200 itérations, 50 observations minimum par feuille.

> Le gain apporté par le réglage des hyperparamètres est au plus de 0,005 de PR-AUC : **le plafond de performance vient des données, pas des hyperparamètres.**

### Seuil de décision

Le seuil qui maximise le F1 (choisi en validation croisée, sans toucher au test) est **0,633**. Il donne sur le test une précision de 0,467, un rappel de 0,534 et un F1 de 0,498. Le bon seuil dépend toutefois du coût d'un appel et du gain d'un dépôt (hypothèses d'illustration : gain = 10, coût = 1) :

| Point de fonctionnement | Seuil | Clients appelés | Rappel | Précision | Profit par client |
|---|---|---|---|---|---|
| Seuil F1 | 0,633 | 13 % | 53 % | 47 % | 0,491 |
| Seuil par défaut | 0,500 | 21 % | 64 % | 35 % | 0,534 |
| Seuil rentable | 0,450 | 28 % | 70 % | 30 % | 0,544 |
| Cible 70 % des souscripteurs | 0,429 | 31 % | 72 % | 27 % | 0,533 |
| Cible 80 % des souscripteurs | 0,342 | 45 % | 81 % | 21 % | 0,498 |
| Cible 90 % des souscripteurs | 0,252 | 66 % | 90 % | 16 % | 0,393 |

Plus on veut retrouver de souscripteurs, plus chaque souscripteur supplémentaire coûte d'appels (rendements décroissants).

### Scénario d'utilisation

En classant les clients par score décroissant, la banque peut n'appeler que les mieux classés (jeu de test) :

| Clients appelés | Souscripteurs trouvés | Taux de réussite des appels |
|---|---|---|
| 10 % | 44,7 % | 52,3 % (contre 11,7 % sans modèle) |
| 20 % | 63,0 % | 36,9 % |
| 30 % | 71,6 % | 27,9 % |

### Facteurs les plus importants

Importance par permutation : **`month`**, **`poutcome`** (résultat de la campagne précédente) et **`contact`** dominent, suivis de `day`, `nb_prets`, `campaign` et `age`. Les taux de souscription sont de 64,7 % après un succès de la campagne précédente contre 9,2 % sans historique, et la relation avec l'âge est **en U** (24,0 % chez les 18-25 ans, 9,4 % entre 36 et 55 ans, 42,6 % chez les plus de 65 ans).

### Calibration et robustesse

- Les scores bruts **ne sont pas des probabilités** (un score de 0,86 correspond à environ 52 % de souscriptions). Un calibrateur isotonique les convertit en taux estimés (score de Brier de 0,156 à 0,080) ; le classement reste fiable.
- La part de « yes » varie dans le temps (6,7 % puis 31,6 %). Une **variante sans `month` ni `day`** (PR-AUC 0,415, F1 0,426) est proposée pour une campagne future.

---

## 🖥️ Application de démonstration (Streamlit)

L'application permet de :

- explorer les données et les résultats du modèle ;
- scorer **un client** (formulaire) ou **une liste de clients** (fichier CSV) ;
- choisir le modèle (principal ou variante sans calendrier) et régler le seuil (F1, le plus rentable ou manuel) ;
- saisir le **gain d'un dépôt** et le **coût d'un appel** pour voir le profit ;
- consulter les graphiques clés, chacun accompagné d'une courte interprétation.

Elle affiche un **indice de score** pour classer les clients et un **taux de souscription estimé** (score calibré).

Sur les 9 043 clients du jeu de test au seuil de 0,50, elle indique 1 940 clients à appeler, 677 souscripteurs retrouvés, une précision de 34,9 % et un rappel de 64,0 %, ce qui coïncide avec le notebook.

---

## 🚀 Installation et exécution

### 1. Cloner le dépôt et installer les dépendances

```bash
git clone <url-du-depot>
cd <nom-du-depot>
pip install -r requirements.txt
```

> ⚠️ **La version de scikit-learn doit être exactement celle utilisée à l'entraînement (1.6.1).** Le modèle est un fichier `joblib` : une autre version peut le rendre illisible ou fausser les prédictions. Choisissez une version de Python compatible avec scikit-learn 1.6.1.

### 2. Lancer l'application

```bash
streamlit run app.py
```

Les fichiers `modele_bank_marketing.joblib` et les fichiers `.csv` des graphiques doivent se trouver dans le même dossier que `app.py`.

### 3. Rejouer le notebook (optionnel)

Le notebook est conçu pour **Google Colab** : ouvrez-le, chargez `bank-full.csv` quand il le demande et exécutez les cellules dans l'ordre. Les graines aléatoires sont fixées (`RANDOM_STATE = 42`). Il régénère le modèle et les fichiers utilisés par l'application (dossier `sortie_streamlit`).

Les chiffres de ce README correspondent à l'exécution présentée dans le rapport (scikit-learn 1.6.1, pandas 2.2.3) ; avec d'autres versions, de légères différences sont possibles, mais les conclusions ne changent pas.

---

## 📁 Structure du dépôt

> Adaptez les noms de fichiers à ceux de votre dépôt.

```
├── README.md
├── app.py                              # application Streamlit
├── requirements.txt                    # dépendances (scikit-learn en version exacte)
├── modele_bank_marketing.joblib        # modèle entraîné (pipeline + calibrateur + variante)
├── clients_test.csv                    # clients du jeu de test, jamais vus à l'entraînement
├── *.csv                               # données des graphiques de l'application
├── Bank_Marketing_ML_final_propre.ipynb  # notebook complet (phases 1 à 6)
└── Rapport_de_projet_ML.docx           # rapport de projet
```

---

## ⚠️ Limites

1. **Un seul jeu de test** : l'incertitude est d'environ ±0,03 sur le PR-AUC ; des écarts de 0,01 entre modèles ne sont pas fiables.
2. **Performance probablement optimiste pour une campagne future** (la part de « yes » change fortement dans le temps).
3. **47 % des souscripteurs échappent au modèle**, surtout ceux sans historique de contact : les variables disponibles ne suffisent pas à les repérer.
4. **Données anciennes et locales** (Portugal, 2008–2010, période de crise financière).
5. `campaign` compte aussi le contact en cours, ce qui est légèrement avantageux par rapport à une décision prise avant tout appel.
6. Le modèle est un **outil d'aide à la décision** qui sert à prioriser les appels : il ne prédit pas avec certitude.

**Perspectives :** valider sur des campagnes récentes de la banque, tester une validation chronologique et d'autres modèles, et intégrer les coûts réels d'un appel et d'un dépôt.

---

## 📚 Références

- UCI Machine Learning Repository, *Bank Marketing* (ID 222) : <https://archive.ics.uci.edu/dataset/222/bank+marketing>
- Moro, S., Cortez, P., Rita, P. (2014). *A data-driven approach to predict the success of bank telemarketing.* Decision Support Systems, 62, 22-31.
- Chapman, P. et al. (2000). *CRISP-DM 1.0 : Step-by-step data mining guide.*

---

## 🤖 Utilisation de l'intelligence artificielle

Un assistant d'IA (Claude, d'Anthropic) a été utilisé comme aide pour structurer le projet, relire du code et suggérer des pistes d'analyse. Tous les résultats ont été exécutés, vérifiés et compris par les membres du groupe.
