# V3 expérimentale — LAYA/Vega

Base : V2 validée (archive console clavier + correctifs arrêt d'urgence,
planification manuelle, remplacement commandes/YOLO). Le lancement sans option
`--laya` conserve la V2. Les tests de régression V2 sont exécutés sans LAYA.

**Simulation Turtlesim uniquement.** Le rayon de sécurité est une donnée du
modèle et une mesure de chevauchement, pas une barrière. Aucune action valide
n'est bloquée à cause d'un obstacle. Ne pas utiliser ce mode sur un robot réel.

## Installation et diagnostic (PowerShell)

Après l'activation de l'environnement Conda de la procédure habituelle :

```powershell
python -m pip install --dry-run -r projet/requirements-laya.txt
python -m pip install -r projet/requirements-laya.txt
python -m pip check
python projet/code/projet_turtle.py --laya-check
```

Avant d'installer, examiner les mises à niveau proposées de PyTorch,
Transformers, NumPy et autres dépendances; éviter d'altérer l'environnement V2
si elles sont incompatibles. LAYA 0.5.13 installe VegaML via ses dépendances.
Le modèle Vega-U avec lecteur Qwen3.5-0.8B est téléchargé par le SDK si nécessaire
(dépend d'Internet, du cache et des droits d'accès). Aucun serveur Ollama n'est
requis pour la V3. La disponibilité des poids, le chargement CUDA et la latence
réelle sur Windows n'ont pas été vérifiés ici. L'option de diagnostic n'ouvre ni
caméra, ni ROS, ni microphone et ne déplace rien. Elle affiche la décision du
modèle, sa latence et ses indicateurs de confiance; elle n'est pas une preuve de
capacité à naviguer. Le périphérique est explicite dans le JSON : une erreur
CUDA n'entraîne pas de repli automatique demandé par notre code.

Référence de l'API utilisée :
https://github.com/NandhaKishorM/laya/blob/v0.5.13/laya/vega.py

## Lancement

Les deux premiers terminaux restent identiques à la V2. Dans le troisième :

```powershell
# V3, clavier uniquement, aucune confirmation
python projet/code/projet_turtle.py --laya --no-voice
# V3, microphone et clavier
python projet/code/projet_turtle.py --laya
# V3, confirmation du texte (oui/non), voix et clavier
python projet/code/projet_turtle.py --laya --confirm-commands
# V2 (inchangée)
python projet/code/projet_turtle.py --no-voice
```

En V3, `--no-confirm-commands` est explicite et constitue le défaut. La
validation de la transcription finale par Entrée dans la fenêtre vocale reste
distincte de la confirmation oui/non. STOP est reconnu pendant la transcription
partielle et sans confirmation selon le vocabulaire de sécurité V2. Contrairement
à la V2, les formulations d'arrêt absentes de ce vocabulaire ne passent pas par
Ollama : leur reconnaissance sémantique n'est pas garantie. La paume, le poing,
le verrou, le silence continu de trois secondes et la reprise utilisent la
mécanique V2 (`test_dialogue_brut_stop`, `test_stop_invalide_resultat`,
`test_boucle_v3_et_stop`).

## Décision et réglages

`lab1/code/ihr_config.json`, section `projet.laya` : modèle, lecteur, device,
fréquence cible 5 Hz, impulsion de 0,2 s, vitesse linéaire 0,5 unité/s, vitesse
angulaire 1 rad/s (valeurs validées par le demandeur). Journal borné à 20
événements (choix initial proposé, ajustable). Tolérances d'arrivée, rayon,
perte YOLO et délai maximal d'inférence sont repris de V2/Dev2.

Vega reçoit la pose actuelle, l'obstacle, les limites de Turtlesim et le journal
horodaté des commandes. Les événements visuels sont regroupés, y compris les
retraits; les observations courantes sont distinctes des anciennes commandes.
Les destinations et caps chiffrés simples sont calculés une fois lors de la prise
en compte de la commande (ex. `avance de 5m`, `tourne à gauche de 90 degrés`).
Les autres phrases sont transmises brutes. La grammaire numérique ne couvre pas
encore toutes les formulations, les séquences ou les fautes; dans ces cas la
terminaison automatique sur une destination fixe n'est pas garantie. Les
objectifs fixes atteints sont retirés avec les ordres antérieurs, sans historique
de poses ni état de tâche envoyé au modèle. Les ordres contradictoires restent
visibles avant cette terminaison; aucune priorité de modalité n'est imposée.

Le modèle retourne une seule des cinq actions. Un choix valide reste exécuté
même si Vega signale une abstention ou une route de révision; le log permet
l'analyse. Un résultat invalide ou une erreur d'inférence arrête la V3. Une seule
inférence est en vol, hors boucle caméra. L'impulsion expire via un minuteur,
la prochaine inférence démarre à l'arrêt; 5 Hz est donc un plafond/cible et non
une cadence mesurée. Les changements de contexte et STOP invalident les réponses
obsolètes. Les logs JSON par décision incluent le choix, la latence, les
probabilités, la pose et l'obstacle actuels, et ne sont jamais relus par Vega.
Le compteur de chevauchements mesure les entrées dans le rayon de sécurité,
non une mesure physique de collision.

## Tests

`python -m pytest -q projet/test/test_pilote_laya.py` (moteur et ROS simulés).
Le test `test_chevauchement_non_bloque` vérifie explicitement qu'une action est
publiée dans la zone de sécurité. `test_journal_conflits_et_perte` vérifie le
contexte sans anciennes poses; `test_arrivee_et_pas_exploration` vérifie l'arrivée
sur objectif fixe et l'absence de mouvement sans intention reconnue. Les tests
ne démontrent ni une qualité de pilotage du vrai Vega, ni une performance CUDA.
