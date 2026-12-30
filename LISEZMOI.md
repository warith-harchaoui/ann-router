# ann-router

<img src="https://raw.githubusercontent.com/warith-harchaoui/ann-router/main/assets/logo.png" alt="logo ann-router" width="180">

[🇫🇷](https://github.com/warith-harchaoui/ann-router/blob/main/LISEZMOI.md)&nbsp;&nbsp;|&nbsp;&nbsp;[🇬🇧](https://github.com/warith-harchaoui/ann-router/blob/main/README.md)

![Licence](https://img.shields.io/badge/licence-BSD--3--Clause-blue)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Local-first](https://img.shields.io/badge/local--first-oui-brightgreen)
[![tests](https://github.com/warith-harchaoui/ann-router/actions/workflows/tests.yml/badge.svg)](https://github.com/warith-harchaoui/ann-router/actions/workflows/tests.yml)

Transformer une photo, une phrase ou un produit en **vecteur** — une liste de nombres placée de telle sorte que deux choses semblables tombent à proximité l'une de l'autre — c'est ainsi que fonctionne la plupart des recherches en intelligence artificielle. Un moteur de recherche, un système de recommandation qui trouve « encore comme ça », un agent conversationnel qui va chercher le bon paragraphe dans un document : tous procèdent ainsi.

Laissez une [⭐️](https://github.com/warith-harchaoui/ann-router) sur GitHub si mon aide le mérite.

La difficulté vient ensuite : retrouver, parmi des millions voire des milliards de vecteurs, ceux qui sont les plus proches d'un vecteur de requête.

Les vérifier un par un ne tient pas la charge. On effectue donc une recherche *approchée*, qui échange une petite part d'exactitude, contrôlée, contre une recherche qui reste rapide quelle que soit la taille de la base.

## La promesse

`ann-router` fait partie de la suite **AI Helpers**. C'est un *routeur* :
vous décrivez votre problème de recherche de plus proches voisins approchés
(_Approximate Nearest Neighbors_ ou ANN) en termes *mesurés* (combien de
vecteurs, combien de dimensions, quelle exactitude est réellement nécessaire),
et il sélectionne, **justifie** et peut **instancier** le bon moteur pour ce
problème précis, au lieu de vous marier à une seule bibliothèque qui convient
au corpus d'aujourd'hui mais pas à celui de demain.

**Tout reste local.** Une décision de routage est une fonction pure des
critères que vous passez, plus une inspection de la machine où vous êtes :
aucun compte, aucune clé d'API, aucune télémétrie, aucun appel réseau. Les
moteurs qu'il construit ensuite tournent dans votre propre processus, sauf si
vous en pointez un délibérément vers un serveur.

**C'est un composant indispensable pour les RAG** (_Retrieval-Augmented
Generation_ : un système qui va chercher le texte pertinent avant de répondre,
plutôt que de s'appuyer seulement sur ce qu'un modèle de langage a mémorisé
pendant son entraînement).

C'est le pendant « recherche vectorielle » de
[`best-engine-ai-helper`](https://github.com/warith-harchaoui/best-engine-ai-helper)
(qui choisit le meilleur LLM local pour une machine).

Même philosophie :
**mesurer les critères → choisir le moteur → renvoyer une justification
discutable.**

Les moteurs entre lesquels il arbitre :

> **naïf, exact (force brute) · turbovec · HNSW (hnswlib) · FAISS (IVF/PQ) ·
> Annoy · Qdrant · pgvector**

(ScaNN a été évalué puis abandonné : aucun wheel Apple Silicon n'existe et le
projet l'a définitivement abandonné comme backend supporté ; voir
[CHANGELOG.md](https://github.com/warith-harchaoui/ann-router/blob/main/CHANGELOG.md).)

Importer le paquet est peu coûteux : aucune dépendance optionnelle de moteur
n'est chargée à l'import, donc `import ann_router` ne coûte que les quatre
dépendances de base déclarées (numpy, click, pyyaml, os-helper) et un backend
dont la dépendance est absente se signale simplement indisponible pendant que
le routeur le contourne. Il s'agit donc de _lazy import_.

## État du projet

Rien de tout cela n'est un script isolé. Chaque changement passe par l'intégration continue (CI, vérifications automatiques déclenchées à chaque push puis pull request) : contrôle du style, ensuite suite de tests complète, définis dans [`.github/workflows/tests.yml`](https://github.com/warith-harchaoui/ann-router/blob/main/.github/workflows/tests.yml), avant qu'un changement n'atteigne `main`.

Chaque publication correspond à une étiquette git versionnée sémantiquement (`MAJOR.MINOR.PATCH`, visible avec `git tag`), publiée sur PyPI sous le nom `ann-router`. Un `pip install ann-router` installe donc toujours une version qui a déjà franchi cette porte.

Le numéro de version reste honnête sur l'état du projet. En `0.3.x`, l'interface publique peut encore bouger d'une publication à l'autre, puis aucun autre paquet publié de la suite AI Helpers ne dépend pour l'instant d'`ann-router`. On le lit donc aujourd'hui comme un outil de routage autonome au cœur testé puis verrouillé par la CI, pas comme une brique au long passif de production ailleurs.

Les planchers de rappel fixés dans `tests/conftest.py` (`RECALL_THRESHOLDS`) sont ce qui se rapproche le plus d'un contrat de production ici : des chiffres versionnés qu'une publication ne peut pas franchir silencieusement vers le bas.

## Documentation

[💻 Documentation](https://deraison.ai/ai-helpers/docs/ann-router-doc/)

[🗺️ Paysage](https://github.com/warith-harchaoui/ann-router/blob/main/PAYSAGE.md)

[📋 Exemples](https://github.com/warith-harchaoui/ann-router/blob/main/EXEMPLES.md)

## Pourquoi router plutôt que choisir FAISS d'office (ou un autre) ?

Parce que le bon moteur est une *fonction du problème* et le problème change :
un corpus de quelques centaines de vecteurs veut un balayage exact (instantané,
rappel 1.0) ; un corpus avec insertions/suppressions constantes veut turbovec
(mutation O(1)) ; un besoin de filtres SQL `WHERE` veut pgvector ; un corpus
figé et contraint en mémoire veut Annoy. Coder en dur une seule bibliothèque en
réussit un cas et rate les autres. Voir
[PAYSAGE.md](https://github.com/warith-harchaoui/ann-router/blob/main/PAYSAGE.md).

## Comment ça marche

![Comment ann-router fonctionne : votre problème de recherche en entrée, le moteur qui lui convient en sortie — raisonnement compris](https://raw.githubusercontent.com/warith-harchaoui/ann-router/main/assets/diagrams/comment-ca-marche.png)

## Installation

### En local (conda)

Un `environment.yaml` minimal épingle Python + pip et délègue toute
dépendance réelle à `requirements.txt` :

```bash
git clone https://github.com/warith-harchaoui/ann-router.git
cd ann-router
conda env create -f environment.yaml
conda activate ann-router
pip install -e '.[all]'        # ou [hnsw]/[faiss]/... pour un seul moteur
```

### En serveur (Docker)

Une seule image construit tous les moteurs installables par pip plus la
porte API HTTP :

```bash
docker build -t ann-router .
docker run --rm -p 8018:8018 ann-router

# Ou via Compose, qui porte le port et une sonde de santé — et, derrière
# --profile backends, les deux dorsales qui exigent un serveur (qdrant, pgvector)
docker compose up --build
docker compose --profile backends up --build
curl -X POST localhost:8018/route -H 'content-type: application/json' \
    -d '{"n_vectors": 500000, "dim": 768, "dynamic": true}'
```

### pip simple

```bash
pip install ann-router
```

Ajoutez les moteurs au besoin (extras par backend) ou tout d'un coup :

```bash
pip install 'ann-router[hnsw]'      # un moteur ; hnswlib n'a pas de roue pour Python 3.13, pip le compile (compilateur C++ requis)
pip install 'ann-router[all]'       # tous les moteurs installables + cli + api
```

Depuis un clone :

```bash
git clone https://github.com/warith-harchaoui/ann-router.git
cd ann-router
pip install .
```

Les instructions complètes et spécifiques à la plateforme, dont la mise en
garde **annoy sur Apple Silicon** et les notes **pgvector**, sont dans
[INSTALL.md](https://github.com/warith-harchaoui/ann-router/blob/main/INSTALL.md).

## Prise en main rapide

Les sorties ci-dessous viennent d'une installation dotée des deux moteurs vers lesquels le bloc route :

```bash
pip install 'ann-router[hnsw,turbovec]'
```

Sur l'installation de base, les deux appels se replient sur `exact`, la force brute. `choice.rationale` nomme alors le moteur qu'il aurait choisi (`Preferred backend 'turbovec' is not installed here`).

```python
import numpy as np
import ann_router as ar

# 1. Décrire le problème en termes mesurés.
criteres = ar.Criteria(
    n_vectors=2_000_000,
    dim=768,
    dynamic=True,  # ajouts/suppressions fréquents
    target_recall=0.85,  # sous HIGH_RECALL=0.9, le plafond calibré de turbovec
    hardware=ar.detect_hardware(),
)

# 2. Demander quel backend et pourquoi.
choix = ar.route(criteres)
print(choix.backend)
# turbovec
print(choix.rationale)  # (le raisonnement est toujours renvoyé en anglais)
# corpus receives frequent updates: turbovec offers O(1) add_with_ids/remove(id)
# with no index rebuild, plus TurboQuant 2-4 bit (~16x) compression — graph
# indexes degrade under deletes, so they are avoided here. target_recall=0.85
# is below HIGH_RECALL=0.9, within turbovec's calibrated range.

# 3. Ou router + construire en un appel, puis chercher.
vecteurs = np.random.default_rng(0).standard_normal((5_000, 768)).astype("float32")
index, choix = ar.auto_index(vecteurs, ar.Criteria(n_vectors=5_000, dim=768))
print(choix.backend)
# hnsw           (5 000 dépasse déjà l'EXACT_MAX_N=1000 calibré)
ids, distances = index.search(vecteurs[:3], k=10)
print(ids.shape)
# (3, 10)
```

Au `target_recall=0.95` par défaut, ce même corpus `dynamic=True` route vers
**hnsw** à la place : la propre calibration de turbovec
([bench/results/calibrated_policy.yaml](https://github.com/warith-harchaoui/ann-router/blob/main/bench/results/calibrated_policy.yaml))
n'atteint systématiquement pas un rappel de 0.9, donc le routeur préfère le
meilleur rappel de HNSW à la mutation O(1) de turbovec dès que la cible dépasse
`HIGH_RECALL=0.9`.

Chaque backend parle la même interface `ANNIndex` :

```python
index.build(vecteurs, ids=None)
index.add(vecteurs)
index.add_with_ids(vecteurs, ids)
index.remove(ids)
ids, distances = index.search(requetes, k)
index.save(chemin)
index.load(chemin)
Backend.capabilities()  # supports_remove / supports_filter / persistent / needs_gpu ...
```

Une opération qu'un backend ne peut réellement pas faire (ex. `Annoy.remove`)
lève un `NotSupported` clair ; un backend dont la dépendance manque lève un
`BackendUnavailable` avec la ligne `pip install` qui corrige.

## Les cinq portes (un cœur, cinq surfaces)

1. **Bibliothèque** : tout ce qui précède (`ann_router`).
2. **CLI** : `ann-router`, construite avec click. Sous-commandes : `route`,
   `build`, `search`, `bench`, `capabilities`.
3. **API HTTP** : `uvicorn ann_router.api:app` (extra `[api]` ou l'image
   Docker ci-dessus) : `POST /route`, `GET /capabilities`, `GET /bench`.
4. **Serveur MCP** : `ann-router-mcp`, c'est-à-dire
   `python -m ann_router.mcp_server` (extra `[mcp]`), les
   mêmes opérations `route`/`capabilities`/`bench` que l'API HTTP, exposées
   automatiquement comme outils MCP via
   [`fastapi-mcp`](https://github.com/tadata-org/fastapi_mcp) sur
   `http://127.0.0.1:8019/mcp` (Streamable HTTP, pas stdio).
5. **Skill** : `skills/ann-router/SKILL.md`, pour qu'un agent sache quand
   dégainer le routeur.

```bash
ann-router route --n-vectors 2000000 --dim 768 --dynamic --markdown
ann-router bench --n 5000 --dim 128 -k 10
ann-router capabilities
```

Chaque commande, sauf `route --markdown`, écrit une enveloppe JSON à trois
clés, `ok`, `data` et `error`. `data` porte la décision ou le rapport. Un
critère refusé met `ok` à faux et nomme l'exception dans `error`, avec une
ligne sur stderr et un code de sortie 1.

## Comment fonctionne la sélection

L'arbre de décision (réglable via `policy.yaml` / `ANN_ROUTER_POLICY`) :

```mermaid
flowchart TD
    Q[["n_vectors, dim, target_recall,<br/>dynamic, persistence, hardware..."]]
    Q --> D1{n < EXACT_MAX_N ?}
    D1 -->|oui| EXACT([exact])
    D1 -->|non| D2{mises à jour<br/>fréquentes ?}
    D2 -->|oui| D2R{target_recall <<br/>HIGH_RECALL ?}
    D2R -->|oui| TURBOVEC([turbovec])
    D2R -->|non| HNSW
    D2 -->|non| D3{n >= FAISS_MIN_N<br/>et GPU/batch ?}
    D3 -->|oui| FAISS([faiss])
    D3 -->|non| D4{persistance ou<br/>filtres de métadonnées ?}
    D4 -->|oui, DB en place| PGVECTOR([pgvector])
    D4 -->|oui, sans DB| QDRANT([qdrant])
    D4 -->|non| D5{mémoire<br/>serrée ?}
    D5 -->|oui| ANNOY([annoy])
    D5 -->|non| HNSW([hnsw · défaut])

    classDef exact fill:#808080,color:#fff,stroke:#808080
    classDef turbovec fill:#AF52DE,color:#fff,stroke:#AF52DE
    classDef faiss fill:#FF9500,color:#fff,stroke:#FF9500
    classDef pgvector fill:#28CD41,color:#fff,stroke:#28CD41
    classDef qdrant fill:#79DBDC,color:#003333,stroke:#79DBDC
    classDef annoy fill:#FFCC00,color:#3d2e00,stroke:#FFCC00
    classDef hnsw fill:#007AFF,color:#fff,stroke:#007AFF
    classDef decision fill:#F8F8F8,color:#000000,stroke:#F8F8F8

    class EXACT exact
    class TURBOVEC turbovec
    class FAISS faiss
    class PGVECTOR pgvector
    class QDRANT qdrant
    class ANNOY annoy
    class HNSW hnsw
    class D1,D2,D2R,D3,D4,D5,Q decision
```

| # | Si les critères disent… | Router vers | Parce que |
| - | ----------------------- | ----------- | --------- |
| 1 | `n < EXACT_MAX_N` | **exact** | un balayage force brute est déjà instantané et exact (rappel 1.0) |
| 2 | mises à jour fréquentes + `target_recall < HIGH_RECALL` | **turbovec** | ajout/suppression O(1), sans reconstruction ; TurboQuant 2-4 bits (~16×) |
| 3 | `n >= FAISS_MIN_N` + GPU/batch | **FAISS** | IVF+PQ passe à l'échelle ; débit GPU par lots |
| 4 | persistance + filtres de métadonnées | **Qdrant / pgvector** | HNSW sur disque + filtrage payload/SQL `WHERE` |
| 5 | lecture seule + mémoire serrée | **Annoy** | figé, mappé en mémoire, très léger |
| 6 | corpus stable en mémoire (défaut) | **HNSW** | meilleur rappel/latence quand l'index change rarement |

Les valeurs livrées sont `EXACT_MAX_N=1000`, `FAISS_MIN_N=20000` et
`HIGH_RECALL=0.9`, chacune accompagnée de sa note de calibrage dans
[`ann_router/policy.yaml`](https://github.com/warith-harchaoui/ann-router/blob/main/ann_router/policy.yaml).

La ligne 1 : `EXACT_MAX_N` s'ajuste selon `Criteria.latency_budget_ms`. Un
balayage force brute a un coût quasi linéaire en n à dim fixe donc un budget
plus large que la référence de 10 ms étend proportionnellement le seuil
exact/ANN et un budget plus serré le réduit ; voir
`ann_router.policy.effective_exact_max_n`.

`EXACT_MAX_N`/`FAISS_MIN_N` sont calibrés à partir de données mesurées de
rappel/latence plutôt que devinés ; voir
[bench/README.md](https://github.com/warith-harchaoui/ann-router/blob/main/bench/README.md)
pour le balayage et
[bench/results/decision_tree.md](https://github.com/warith-harchaoui/ann-router/blob/main/bench/results/decision_tree.md)
pour l'arbre de ce projet avec les seuils mesurés, par dimension d'embedding.
`ann_router/policy.yaml` livre la réduction conservatrice de ces valeurs
par-dimension vers les scalaires uniques utilisés par le tableau ci-dessus
(voir `bench/results/calibrated_policy.yaml` pour toutes les preuves).

Le routeur renvoie non seulement le nom mais les **critères qui l'ont dicté** et
les **alternatives considérées** (y compris un moteur préféré mais non installé
dont il a dû se rabattre), pour que le choix soit auditable et surchargeable.

### À quel point la décision était-elle serrée ?

Les règles reposent sur des seuils : une justification peut donc paraître tout
aussi assurée d'un côté comme de l'autre d'une frontière. `target_recall=0.89`
route vers turbovec ; `target_recall=0.90` route vers hnsw. Un point de
pourcentage — bien dans le bruit de la façon dont on choisit une cible de
rappel — change le moteur, sans que la formulation le laisse deviner.

Chaque décision porte donc aussi `sensitivity` : les petits changements de vos
critères qui changeraient la réponse, du plus proche au plus lointain.

```python
choice = route(Criteria(n_vectors=500_000, dim=768, dynamic=True, target_recall=0.89))
choice.sensitivity
# [{'criterion': 'target_recall', 'from': 0.89, 'to': 0.9,
#   'backend': 'hnsw', 'relative_change': 0.0112}]
```

Une liste vide est le cas rassurant : aucun critère ne fait basculer le verdict
à 25 % près, donc le choix résiste à l'approximation de vos mesures.

C'est une sonde, pas une note rédigée à la main — d'où sa capacité à relever ce
que personne n'aurait songé à mentionner. À `n_vectors=900`, elle signale le
**budget de latence** autant que `n_vectors` : les deux sont près d'une
frontière à cet endroit.

```python
route(Criteria(n_vectors=900, dim=128)).sensitivity
# [{'criterion': 'latency_budget_ms', 'from': 10.0, 'to': 9.0,
#   'backend': 'hnsw', 'relative_change': 0.1},
#  {'criterion': 'n_vectors', 'from': 900, 'to': 1008,
#   'backend': 'hnsw', 'relative_change': 0.12}]
```

## Les critères (la spécification d'entrée)

`n_vectors`, `dim`, `target_recall`, `latency_budget_ms`, `memory_budget_gb`,
`dynamic`, `metadata_filtering`, `hardware` (`cpu`/`gpu`/`apple_silicon`,
auto-détectable), `persistence`, `batch_queries`, `metric`
(`cosine`/`l2`/`ip`). Seuls `n_vectors` et `dim` sont obligatoires.

## Pour aller plus loin

- [EXEMPLES.md](https://github.com/warith-harchaoui/ann-router/blob/main/EXEMPLES.md) : un livre de recettes exécutable.
- [PAYSAGE.md](https://github.com/warith-harchaoui/ann-router/blob/main/PAYSAGE.md) : comment ann-router se compare au choix d'un seul moteur.
- [CODING.md](https://github.com/warith-harchaoui/ann-router/blob/main/CODING.md) : le standard de code que ce dépôt s'impose.
- [bench/README.md](https://github.com/warith-harchaoui/ann-router/blob/main/bench/README.md) : le harnais de calibrage mesuré.
- [CONTRIBUTING.md](https://github.com/warith-harchaoui/ann-router/blob/main/CONTRIBUTING.md) · [CHANGELOG.md](https://github.com/warith-harchaoui/ann-router/blob/main/CHANGELOG.md) · [TRIGGERS.md](https://github.com/warith-harchaoui/ann-router/blob/main/TRIGGERS.md)

## Auteur

[Warith HARCHAOUI](https://deraison.ai), Ph.D.

## Licence

BSD-3-Clause ; voir [LICENSE](https://github.com/warith-harchaoui/ann-router/blob/main/LICENSE).
