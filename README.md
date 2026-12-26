<h1 align="center">🏦 Bank Marketing Prediction</h1>

<p align="center">
  <b>Prédire quels clients vont souscrire à un dépôt à terme, pour mieux cibler les campagnes d'appels d'une banque</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn 1.6.1">
  <img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/M%C3%A9thode-CRISP--DM-1E3A5F" alt="CRISP-DM">
  <img src="https://img.shields.io/badge/Mod%C3%A8le-Gradient%20Boosting-0F766E" alt="Gradient Boosting">
</p>

<p align="center">
  🎓 Institut Supérieur de Gestion de Bizerte, Université de Carthage · 2026-2027<br>
  👩‍💻 Joudi Shayma · Bejaoui Roua
</p>

---

## 📑 Sommaire

1. [Présentation](#-présentation)
2. [Résultats en un coup d'œil](#-résultats-en-un-coup-dœil)
3. [Données](#-données)
4. [Démarche](#-démarche)
5. [Résultats détaillés](#-résultats-détaillés)
6. [Application Streamlit](#️-application-streamlit)
7. [Installation et lancement](#-installation-et-lancement)
8. [Limites](#️-limites)
9. [Références](#-références)

---

## 🎯 Présentation

Une banque contacte ses clients par téléphone pour leur proposer un **dépôt à terme**, mais seule une petite minorité accepte (**11,7 %**). Chaque appel coûte du temps aux conseillers, et appeler tout le monde est peu rentable.

**Problématique :** à partir des informations disponibles sur un client et sur la campagne de marketing, peut-on prédire s'il souscrira à un dépôt à terme, afin de mieux cibler les campagnes de la banque ?

Il s'agit d'une **classification binaire supervisée** (le client a souscrit ou non).

**Objectifs du projet**

| | Objectif |
|---|---|
| 🔍 | Identifier les facteurs associés à la souscription |
| ⚖️ | Comparer plusieurs algorithmes de classification |
| 📉 | Étudier le déséquilibre des classes et son effet sur les modèles |
| 🎚️ | Étudier le seuil de décision |
| 🖥️ | Proposer un scénario d'utilisation concret, avec une application de démonstration |

---

## 🚀 Résultats en un coup d'œil

| 🏆 Modèle retenu | 📈 PR-AUC (test) | 🎯 Seuil de décision | 📞 Clients appelés | ✅ Souscripteurs trouvés |
|:---:|:---:|:---:|:---:|:---:|
| **Gradient Boosting** | **0,466**<br>(hasard : 0,117) | **0,633** | **13 %** | **53 %** |

- 💡 Avec le modèle, **les 10 % de clients les mieux classés souscrivent à 52,3 %**, contre 11,7 % sans modèle, soit **4,5 fois mieux**.
- 💡 En appelant **30 % des clients**, on retrouve **71,6 % des souscripteurs**.
- ⚠️ Le modèle aide à **prioriser** les appels, il ne prédit pas avec certitude : **47 % des souscripteurs** ne sont pas repérés au seuil retenu.

---

## 📊 Données

| | |
|---|---|
| 📦 **Source** | [UCI Machine Learning Repository, *Bank Marketing* (ID 222)](https://archive.ics.uci.edu/dataset/222/bank+marketing), fichier `bank-full.csv` |
| 🏦 **Contexte** | Campagnes d'appels téléphoniques d'une banque portugaise, 2008-2010 |
| 📏 **Taille** | **45 211 clients** et **17 variables** (7 numériques, 9 catégorielles, 1 cible) |
| 🎯 **Cible** | `y` : le client a souscrit un dépôt à terme (**5 289 oui, 11,7 %** contre 39 922 non, 88,3 %) |
| 🧹 **Qualité** | Aucune valeur manquante, aucun doublon ; les valeurs « unknown » sont gardées comme une modalité à part |

⚠️ **Le fichier de données n'est pas dans ce dépôt** : il faut télécharger `bank-full.csv` depuis le lien UCI.

---

## 🔬 Démarche

Le projet suit les **6 phases de CRISP-DM**, détaillées dans le notebook et dans le rapport.

| Phase | | Contenu |
|---|---|---|
| **1** | 🧭 Compréhension métier | Contexte, problématique, objectifs, type de problème |
| **2** | 🔎 Compréhension des données | Statistiques, qualité des données, analyse exploratoire |
| **3** | 🛠️ Préparation des données | Nettoyage, encodage, standardisation, nouvelles variables, séparation 80 % / 20 % |
| **4** | 🤖 Modélisation | 3 modèles, validation croisée à 5 plis, déséquilibre, hyperparamètres, 4 expériences |
| **5** | 📏 Évaluation | Métriques, intervalles de confiance, seuil, calibration, analyse des erreurs |
| **6** | 🚢 Déploiement | Chaîne de traitement, scénario d'utilisation, application Streamlit |

### 🧠 Les choix techniques importants

| Sujet | Décision | Pourquoi |
|---|---|---|
| ⏱️ **`duration`** (durée de l'appel) | **Exclue** | Elle n'est connue **qu'après l'appel**, donc inutilisable pour choisir qui appeler. La garder ferait passer le PR-AUC de 0,434 à 0,601, un score artificiel |
| 📅 **`pdays = -1`** | Remplacé par l'indicateur `jamais_contacte` | 81,7 % des clients n'ont jamais été contactés ; -1 n'est pas une vraie durée |
| ✨ **Nouvelles variables** | `jamais_contacte`, `groupe_age`, `nb_prets`, `solde_negatif` | Le taux de souscription suit une **courbe en U** selon l'âge (24 % chez les 18-25 ans, 9 % entre 36 et 55 ans, 43 % au-dessus de 65 ans) |
| 🔀 **Valeurs aberrantes** | **Conservées** | Les clients atypiques souscrivent 2 fois plus ; les retirer n'améliore pas le score |
| 🧮 **Sélection de variables** | **Les 58 colonnes gardées** | La sélection automatique fait perdre environ 0,04 de PR-AUC |
| 🔒 **Fuite d'information** | Évitée | Séparation faite **avant** tout apprentissage ; encodage, standardisation et modèle regroupés dans un `Pipeline` réappris dans chaque pli |
| ⚖️ **Déséquilibre** | `class_weight="balanced"` | Même PR-AUC que sans correction (0,434 contre 0,437) mais rappel de **0,509 au lieu de 0,183**, sans supprimer, copier ni inventer de données |
| 📐 **Métrique principale** | **PR-AUC** | Adapté aux classes déséquilibrées. L'accuracy est trompeuse : toujours répondre « no » donne 88,3 % |

---

## 🧪 Résultats détaillés

### 🤖 Comparaison des modèles

Jeu de test : 9 043 clients, seuil de 0,5.

| Modèle | Précision | Rappel | F1 | AUC | PR-AUC [IC 95 %] |
|---|:---:|:---:|:---:|:---:|:---:|
| Régression logistique | 0,284 | 0,635 | 0,392 | 0,777 | 0,412 [0,383 ; 0,446] |
| Random Forest | 0,467 | 0,482 | 0,474 | 0,798 | 0,449 [0,418 ; 0,483] |
| 🏆 **Gradient Boosting** | 0,349 | 0,640 | 0,452 | **0,804** | **0,466** [0,433 ; 0,500] |
| Toujours « no » | 0 | 0 | 0 | 0,500 | 0,117 |

🏆 **Pourquoi le Gradient Boosting ?** Meilleur PR-AUC en validation croisée, avantage modeste mais visible sur le test (**+0,018** sur le Random Forest) et un entraînement **8 fois plus rapide** (2 s contre 16 s).

⚙️ **Réglages retenus :** taux d'apprentissage 0,1 · profondeur 6 · 31 feuilles maximum · 200 itérations · 50 observations minimum par feuille.

💡 Le réglage des hyperparamètres n'apporte que **0,005 de PR-AUC au plus** : la performance est limitée par les données, pas par les réglages.

### 🎚️ Le seuil de décision

Le seuil qui maximise le F1 est **0,633** (choisi en validation croisée, sans utiliser le test). Sur le test : précision **0,467**, rappel **0,534**, F1 **0,498**.

Mais le bon seuil **dépend du coût d'un appel et du gain d'un dépôt**. Voici six façons de décider (gain = 10, coût = 1, valeurs d'illustration) :

| Point de fonctionnement | Seuil | 📞 Clients appelés | ✅ Rappel | 🎯 Précision | 💰 Profit par client |
|---|:---:|:---:|:---:|:---:|:---:|
| Seuil F1 | 0,633 | 13 % | 53 % | 47 % | 0,491 |
| Seuil par défaut | 0,500 | 21 % | 64 % | 35 % | 0,534 |
| 💎 **Seuil rentable** | **0,450** | **28 %** | **70 %** | **30 %** | **0,544** |
| Cible 70 % des souscripteurs | 0,429 | 31 % | 72 % | 27 % | 0,533 |
| Cible 80 % des souscripteurs | 0,342 | 45 % | 81 % | 21 % | 0,498 |
| Cible 90 % des souscripteurs | 0,252 | 66 % | 90 % | 16 % | 0,393 |

📉 **Rendements décroissants :** retrouver 90 % des souscripteurs oblige à appeler 66 % des clients, avec seulement 16 % de réussite.

### 📞 Scénario d'utilisation

La banque classe ses clients par score décroissant et n'appelle que les mieux classés :

| Clients appelés | Souscripteurs trouvés | Taux de réussite des appels |
|:---:|:---:|:---:|
| **10 %** | 44,7 % | **52,3 %** |
| **20 %** | 63,0 % | 36,9 % |
| **30 %** | 71,6 % | 27,9 % |
| 100 % (sans modèle) | 100 % | 11,7 % |

### 🔑 Facteurs les plus importants

1. 📆 **`month`** : le mois du contact
2. 🔁 **`poutcome`** : le résultat de la campagne précédente (64,7 % de souscription après un succès, contre 9,2 % sans historique)
3. ☎️ **`contact`** : le type de contact

Viennent ensuite le jour du mois, le nombre de crédits, le nombre de contacts de la campagne et l'âge.

### 🧭 Calibration et robustesse

- 📊 **Les scores ne sont pas de vraies probabilités** : un score de 0,86 correspond à environ 52 % de souscriptions. Un calibrateur isotonique les convertit en taux estimés (score de Brier de **0,156 à 0,080**) sans changer le classement.
- 🕰️ **La part de « yes » change dans le temps** (6,7 % parmi les 80 % premiers clients, **31,6 %** parmi les 20 % derniers) : les résultats sont probablement optimistes pour une campagne future. Une **variante sans `month` ni `day`** est proposée (PR-AUC 0,415, F1 0,426 sur le test).

---

## 🖥️ Application Streamlit

L'application permet de :

- 📊 **explorer** les données et les résultats du modèle ;
- 👤 **scorer un client** avec un formulaire, ou 📁 **une liste de clients** avec un fichier CSV ;
- 🔀 **choisir le modèle** (principal ou variante sans calendrier) ;
- 🎚️ **régler le seuil** (F1, le plus rentable ou manuel) ;
- 💰 **saisir le gain d'un dépôt et le coût d'un appel** pour voir le profit.

Elle affiche un **indice de score** pour classer les clients et un **taux de souscription estimé** (score calibré).

✅ Sur les 9 043 clients du jeu de test, au seuil de 0,5, elle indique **1 940 clients à appeler** et **677 souscripteurs retrouvés** (précision 34,9 %, rappel 64,0 %), ce qui correspond exactement aux chiffres du notebook.

---

## 🔧 Installation et lancement

**1. Cloner le dépôt et installer les dépendances**

```bash
git clone <url-du-depot>
cd <nom-du-depot>
pip install -r requirements.txt
```

⚠️ **La version de scikit-learn doit être exactement `1.6.1`**, celle utilisée pour entraîner le modèle. Le modèle est un fichier `joblib` : une autre version peut le rendre illisible ou fausser les prédictions. Il faut aussi une version de Python compatible avec scikit-learn 1.6.1.

**2. Lancer l'application**

```bash
streamlit run app.py
```

Le fichier `modele_bank_marketing.joblib` et les fichiers `.csv` utilisés par les graphiques doivent être dans le même dossier que `app.py`.

**3. Rejouer le notebook (facultatif)**

Le notebook est écrit pour **Google Colab** : ouvrez-le, chargez `bank-full.csv` quand il le demande et exécutez les cellules dans l'ordre. Les graines aléatoires sont fixées (`RANDOM_STATE = 42`) et le notebook régénère le modèle et les fichiers de l'application.

Les chiffres de ce README correspondent à l'exécution présentée dans le rapport (scikit-learn 1.6.1 et pandas 2.2.3) ; avec d'autres versions, de légères différences sont possibles, mais les conclusions ne changent pas.

### 📁 Contenu du dépôt

```
README.md
app.py                                  application Streamlit
requirements.txt                        dépendances
modele_bank_marketing.joblib            modèle entraîné
clients_test.csv                        clients du jeu de test (jamais vus à l'entraînement)
*.csv                                   données des graphiques de l'application
Bank_Marketing_ML_final_propre.ipynb    notebook (phases 1 à 6)
Rapport_de_projet_ML.docx               rapport de projet
```

---

## ⚠️ Limites

| | Limite |
|---|---|
| 🎲 | **Un seul jeu de test** : l'incertitude sur le PR-AUC est d'environ ±0,03, donc un écart de 0,01 entre deux modèles n'est pas fiable |
| 🕰️ | **Performances probablement optimistes pour une campagne future**, car la part de « yes » varie beaucoup dans le temps |
| 🙈 | **47 % des souscripteurs échappent au modèle**, surtout ceux sans historique de contact : les variables disponibles ne suffisent pas à les repérer |
| 🌍 | **Données anciennes et locales** (Portugal, 2008-2010, période de crise financière) |
| 🔢 | `campaign` compte aussi le contact en cours, ce qui est un léger avantage par rapport à une décision prise avant tout appel |
| 🧭 | Le modèle est une **aide à la décision** pour prioriser les appels, pas un prédicteur certain |

🔭 **Pistes d'amélioration :** valider le modèle sur des campagnes récentes de la banque, tester une validation chronologique et d'autres algorithmes, et utiliser les vrais coûts d'un appel et d'un dépôt.

---

## 📚 Références

- UCI Machine Learning Repository, *Bank Marketing* (ID 222) : https://archive.ics.uci.edu/dataset/222/bank+marketing
- Moro, S., Cortez, P., Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62, 22-31.
- Chapman, P. et al. (2000). *CRISP-DM 1.0 : Step-by-step data mining guide.*

---

## 🤝 Utilisation de l'IA

Un outil d'intelligence artificielle (Claude, d'Anthropic) a été utilisé comme aide pour structurer le projet et relire le code. Tous les résultats ont été exécutés, vérifiés et compris par les membres du groupe.
