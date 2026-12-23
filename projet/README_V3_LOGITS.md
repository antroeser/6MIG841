# V3 expérimentale — moteur Ollama par log-probabilités

**Turtlesim uniquement.** Comme en V3 LAYA, la collision est observable et n'est
pas bloquée par le programme. Ne pas utiliser cette variante sur un robot réel.
Le verrou STOP, la pause, les commandes brutes et le journal V3 restent communs.

## Installation et lancement

Décompresser le correctif à la racine du projet V3. Le fichier
`lab1/code/ihr_config.json` n'est pas remplacé : les réglages locaux de V2/V3
sont conservés. Aucun nouveau paquet Python ni téléchargement de poids n'est
nécessaire si le modèle Ollama du Dev2 est déjà installé. Le serveur Ollama doit
être démarré et accessible à l'adresse `devoir2.llm_host`.

Ollama a introduit `logprobs` et `top_logprobs` dans la version 0.12.11 :
https://github.com/ollama/ollama/releases/tag/v0.12.11
L'API de génération documentée est https://docs.ollama.com/api/generate.
La version réellement installée et la compatibilité du serveur local n'ont pas
été vérifiées ici. Vérifier avec :

```powershell
ollama --version
ollama list
python projet/code/projet_turtle.py --logits-check
```

Le diagnostic teste les cinq ordres simples indépendamment de la caméra, du
micro et de ROS. Il affiche les décisions, les scores et les latences, et le
nombre de bonnes réponses. Une réponse sémantiquement incorrecte reste un
résultat d'expérience, pas une erreur technique (code 0). En cas d'erreur API,
le programme échoue explicitement, sans basculer vers un autre moteur. Une
version du serveur trop ancienne doit être mise à jour depuis
https://ollama.com/download ; le diagnostic est la vérification effective.

Après les deux premiers terminaux habituels :

```powershell
# V2
python projet/code/projet_turtle.py --no-voice
# V3 LAYA (inchangée)
python projet/code/projet_turtle.py --laya --no-voice
# V3 Ollama par scores du premier token
python projet/code/projet_turtle.py --logits --no-voice
# Choisir un autre tag déjà installé dans Ollama
python projet/code/projet_turtle.py --logits --no-voice --logits-model llama3.2:latest
# Confirmer les commandes avant leur publication, comme en V3
python projet/code/projet_turtle.py --logits --confirm-commands
# Inspecter le contexte et les instructions transmis au serveur
python projet/code/projet_turtle.py --logits-check --logits-show-prompt
```

Sans `--logits-model`, le tag est `devoir2.llm_model` (llama3.2:latest dans
l'archive V3), sans téléchargement ni repli automatique demandé par notre
code. Les modèles à raisonnement généré ne sont pas spécifiquement pris en
charge : le protocole suppose une lettre au premier token. Ne pas utiliser les
options `--laya` et `--logits` simultanément. Les options de voix et de
confirmation sont identiques à celles de la V3.

## Méthode et configuration

Le moteur réutilise `JournalLaya.etat()` et le pilote V3. Le contexte ne contient
pas d'historique des poses. Le même journal, les mêmes tolérances et les mêmes
impulsions sont utilisés. Pas de Theta*, d'arbitrage des modalités, ni de
correction anticollision supplémentaire. Les anciennes expériences de prompt
LAYA dans `ihr_config.json` sont préservées : le nouveau fichier
`projet/code/logits_config.json` contient une copie des instructions et des
critères V3 d'origine, le mapping A–E et la consigne de format. Modifier les
instructions de ce fichier pour expérimenter sur ce moteur uniquement.

L'adaptateur appelle `/api/generate` une fois par décision, avec `num_predict=1`
(un seul token par construction) et les log-probabilités des 20 tokens les mieux
classés (limite de l'API Ollama, voir provenance dans le JSON). L'échantillon
textuel n'est jamais exécuté directement : on classe les scores des lettres.
Les filtres d'échantillonnage sont réglés sur leurs valeurs neutres. Le modèle
et le gabarit Ollama restent ceux du tag choisi. Le timeout, le contexte maximal
et le maintien en mémoire sont repris de `devoir2.llm_*`, sans nouvelles valeurs.
Une seule tentative HTTP, puis erreur explicite. La durée de vie de la commande
motrice et l'invalidation des réponses obsolètes restent celles du pilote V3.

L'API publique retourne des log-probabilités, **pas le tenseur complet des logits**.
Le classement des log-probabilités est le classement des logits correspondants
si elles proviennent de la même distribution. Les alternatives tronquées
empêchent d'obtenir tous les scores dans certains cas. Les variantes de token
avec espaces sont comparées par leur score maximal, sans addition de masses.

Logs `[logits]` :

- `logprobs` : meilleurs scores observés par action ; `null` si absent du top.
- `probabilities` : exponentielles de ces log-probabilités (probabilités du
  token retenu, pas une distribution normalisée des cinq actions).
- `scores_manquants` : actions non observées. Aucun zéro fictif.
- `probabilities_conditionnelles` : normalisation des cinq scores observés
  seulement s'ils sont tous présents ; sinon `null`.
- `token_genere` : échantillon Ollama, informatif uniquement.
- `abstain` : `null` car aucune abstention calibrée n'est fournie par ce moteur.

Si au moins une lettre est observée, la mieux classée est choisie, sans
pénalisation de mouvement ni règle de navigation. Si aucune n'est disponible,
ou si le serveur n'expose pas les alternatives, l'inférence échoue et le pilote
s'immobilise, sans moteur de repli. Ce n'est pas une garantie de confiance ni
une mesure de la probabilité de réussite de la trajectoire.

## Validation hors ligne

`python -m pytest -q projet/test/test_pilote_logits.py projet/test/test_pilote_laya.py`
(vérifie l'adaptateur avec réponses HTTP simulées, les cinq choix, le classement
indépendant du token généré, les scores manquants, l'absence de repli, les options
CLI, le contexte V3, STOP et le chevauchement non bloqué).
Le 15 décembre 2026, la suite projet a été exécutée avec `xvfb-run -a python -m
pytest -q projet/test` dans un environnement Linux ; le bilan est 225 tests
réussis, 2 ignorés. Les tests ne démontrent ni la compatibilité du serveur
Ollama réel, ni la qualité du modèle, ni la cadence CUDA sous Windows.
