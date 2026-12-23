"""Decision experimentale LAYA/Vega, sans planification ni filtrage anticollision."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import cos, sin, radians, hypot, isfinite, atan2
from queue import Queue, Empty
from threading import Thread, Timer
import json
import re

from arbiter import REPRISE, OBJET, GESTE, PREFERENCES, MODES
from commandes_projet import BoiteCommandes
from dialogue_projet import Dialogue, Phrase
from ihr_ros.backends.base import Pose, Twist
from ihr_ros.config import config_path
from ihr_ros.geometry import normalize_angle
from state_machine import Plan, Reponse, action_depuis_config, _normaliser_pour_comparaison

AVANCER, RECULER, GAUCHE, DROITE, ATTENDRE = ACTIONS = (
    "avancer", "reculer", "tourner_gauche", "tourner_droite", "attendre")
QUESTION = "action"


def requis(cfg: dict, cle: str):
    """Purpose: Lire une cle V3 obligatoire. Inputs: cfg (dict), cle (str).
    Outputs: valeur; KeyError nommant le fichier de configuration.
    """
    if cle not in cfg:
        raise KeyError(f"projet.laya.{cle} absent de {config_path()}")
    return cfg[cle]


def nombre(cfg: dict, cle: str) -> float:
    """Purpose: Valider un reglage positif. Inputs: cfg (dict), cle (str).
    Outputs: float positif et fini; ValueError sinon.
    """
    v = float(requis(cfg, cle))
    if not isfinite(v) or v <= 0:
        raise ValueError(f"projet.laya.{cle} invalide dans {config_path()}")
    return v


def charger_modele(cfg: dict):
    """Purpose: Charger explicitement Vega, jamais le moteur classique.
    Inputs: cfg (dict), section LAYA. Outputs: agent; erreur explicite si indisponible.
    """
    try:
        import laya
    except ImportError as exc:
        raise RuntimeError("LAYA absent : installer la version indiquee dans requirements-laya.txt") from exc
    agent = laya.Agent(vegaml=requis(cfg, "modele"), backbone=requis(cfg, "lecteur"),
                       device=requis(cfg, "device"))
    if not isinstance(agent, laya.VegaAgent):
        raise RuntimeError("Le moteur demande n'est pas Vega; aucun repli autorise")
    print(f"[laya] moteur={agent.model_id} device={agent.device}")
    if not str(agent.device).startswith(str(requis(cfg, "device"))):
        raise RuntimeError(f"Vega utilise {agent.device}, device demande {cfg['device']}")
    return agent


class BoiteLaya(BoiteCommandes):
    """Meme verrou V2, canal de textes bruts separe."""

    def __init__(self, cfg: dict):
        """Purpose: Initialiser le canal. Inputs: cfg (dict), projet. Outputs: None."""
        super().__init__(cfg)
        self.textes = deque(maxlen=int(nombre(cfg['laya'], 'journal_max_commandes')))
        self.revision = 0

    def texte(self, source: str, texte: str, instant: float, jeton: int) -> bool:
        """Purpose: Publier un texte valide sans interpreter son mouvement.
        Inputs: source, texte (str), instant (float), jeton (int). Outputs: bool accepte.
        """
        with self.verrou:
            if jeton != self.generation or self.securite(instant) is not None:
                self.signaler_stimulus(instant, jeton)
                return False
            self.textes.append((jeton, source, texte, instant))
            self.revision += 1
            return True

    def relever_textes(self) -> list:
        """Purpose: Transferer uniquement les textes de la generation courante.
        Inputs: None. Outputs: list, textes valides et file videe.
        """
        with self.verrou:
            textes = [t[1:] for t in self.textes if t[0] == self.generation]
            self.textes.clear()
            return textes

    def arreter(self, source: str, instant: float, jeton: int | None = None) -> bool:
        """Purpose: Purger aussi le canal brut sur STOP.
        Inputs: source (str), instant (float), jeton (int | None). Outputs: bool.
        """
        with self.verrou:
            ok = super().arreter(source, instant, jeton)
            if ok:
                self.textes.clear()
                self.revision += 1
            return ok


class DialogueLaya(Dialogue):
    """Reutilise le vocabulaire STOP et les confirmations, sans Ollama."""

    def __init__(self, source: str, cfg: dict, boite: BoiteLaya, confirmer: bool):
        """Purpose: Creer le dialogue brut. Inputs: source (str), cfg (dict),
        boite (BoiteLaya), confirmer (bool). Outputs: None.
        """
        super().__init__(source, cfg, boite)
        self.confirmer = confirmer

    def traiter(self, phrase: Phrase, horloge) -> None:
        """Purpose: Publier texte final; STOP/reprise hors modele.
        Inputs: phrase (Phrase), horloge (Callable). Outputs: None.
        """
        jeton = self.boite.jeton()
        if phrase.jeton != jeton:
            return
        if self.generation != jeton:
            self.reinitialiser(jeton)
        texte = phrase.texte.strip()
        if not texte:
            return
        instant = horloge()
        self.boite.signaler_stimulus(instant, jeton)
        if self.stop_litteral(texte):
            if self.boite.arreter(self.source, instant, jeton) and phrase.on_stop:
                phrase.on_stop()
            return
        if phrase.partielle:
            return
        if self.alias_directives.get(_normaliser_pour_comparaison(texte)) == REPRISE:
            plan = Plan((action_depuis_config(REPRISE, self.cfg['actions'], bornes=self.cfg['bornes']),))
            self.boite.publier(self.source, plan, instant, jeton)
            self.reinitialiser(self.boite.jeton())
            return
        if self.boite.securite(instant) is not None:
            self.reinitialiser(jeton)
            self.afficher(f"[{self.source}] Commande refusee pendant STOP")
            return
        if self.confirmer:
            rep = self.reponse(texte)
            if rep is not Reponse.INDECIS:
                if self.texte is None:
                    return
                ancien = self.texte
                self.texte = None
                if rep is not Reponse.ACCORD:
                    self.afficher(f"[{self.source}] Commande annulee")
                    return
                texte = ancien
            else:
                self.texte = texte
                self.afficher(f"[{self.source}] Confirmer : {texte} (oui/non)")
                return
        if self.boite.texte(self.source, texte, instant, jeton):
            self.afficher(f"[{self.source}] Transmis a LAYA : {texte}")


@dataclass(frozen=True)
class Instruction:
    """Une commande, sans pose de depart ni historique de position du robot."""
    source: str
    texte: str
    instant: float
    but: tuple | None = None
    cap: float | None = None
    directive: bool = False
    direction: tuple | None = None


def objectif_fixe(texte: str, pose: Pose, cfg: dict) -> tuple:
    """Purpose: Convertir une grandeur explicite en objectif fixe, sans choisir un trajet.
    Inputs: texte (str), pose (Pose) courante, cfg (dict). Outputs: (but, cap),
        None pour les formulations hors grammaire; le texte original reste disponible.
    """
    normalise = texte.casefold().replace(',', '.')
    normalise = _normaliser_pour_comparaison(normalise.replace('.', ' point '))
    normalise = normalise.replace(' point ', '.')
    for action, motif in requis(cfg, 'motifs_objectifs').items():
        m = re.fullmatch(motif, normalise.strip())
        if m is None:
            continue
        raw = m.group('valeur')
        mots = requis(cfg, 'nombres_mots')
        try:
            valeur = float(mots[raw] if raw in mots else raw)
        except ValueError:
            return None, None
        if not isfinite(valeur) or valeur < 0:
            return None, None
        if action in (AVANCER, RECULER):
            d = valeur if action == AVANCER else -valeur
            return (pose.x + d*cos(pose.theta), pose.y + d*sin(pose.theta)), None
        if action in (GAUCHE, DROITE):
            a = radians(valeur if action == GAUCHE else -valeur)
            return None, normalize_angle(pose.theta + a)
    return None, None


def atteint(instruction: Instruction, pose: Pose, tolerance: float, angle: float) -> bool:
    """Purpose: Tester l'arrivee sans trajectoire historique. Inputs: instruction
    (Instruction), pose (Pose), tolerance (float), angle (float). Outputs: bool.
    """
    if instruction.but is not None:
        return hypot(pose.x-instruction.but[0], pose.y-instruction.but[1]) <= tolerance
    return instruction.cap is not None and abs(normalize_angle(pose.theta-instruction.cap)) <= angle


class JournalLaya:
    """Journal borne, observations visuelles regroupees et intentions contradictoires."""

    def __init__(self, cfg: dict, projet: dict):
        """Purpose: Construire le contexte. Inputs: cfg, projet (dict). Outputs: None."""
        self.cfg = cfg
        self.projet = projet
        self.entrees = deque(maxlen=int(nombre(cfg, 'journal_max_commandes')))
        self.vision = self.geste = None
        self.ancres = {}
        self.revision = 0
        self.directives = {_normaliser_pour_comparaison(t) for k in (*PREFERENCES, *MODES)
                           for t in projet['commandes_interactives'][k]}
        self.directives.update(_normaliser_pour_comparaison(t) for t in requis(cfg, 'directives_sans_but'))

    def reset(self) -> None:
        """Purpose: Purger les intentions. Inputs: None. Outputs: None."""
        self.entrees.clear()
        self.vision = self.geste = None
        self.ancres.clear()
        self.revision += 1

    def ajouter(self, source: str, texte: str, instant: float, pose: Pose) -> None:
        """Purpose: Enregistrer le texte et sa destination eventuelle.
        Inputs: source, texte (str), instant (float), pose (Pose). Outputs: None.
        """
        but, cap = objectif_fixe(texte, pose, self.cfg)
        self.entrees.append(Instruction(source, texte, instant, but, cap,
            _normaliser_pour_comparaison(texte) in self.directives))
        self.revision += 1

    def observer(self, cible, pouce, instant: float) -> None:
        """Purpose: Regrouper observations repetees; horodater apparition/disparition.
        Inputs: cible, pouce (tuple | None), instant (float). Outputs: None.
        """
        for nom, valeur in ((OBJET, cible), (GESTE, pouce)):
            attr = 'vision' if nom == OBJET else 'geste'
            ancien = getattr(self, attr)
            messages = requis(self.cfg, 'evenements_visuels')[nom]
            if valeur is None:
                if ancien is not None:
                    self.entrees.append(Instruction(nom, messages['absence'], instant, directive=True))
                    self.revision += 1
                    self.ancres.pop(nom, None)
                setattr(self, attr, None)
                continue
            ancre = self.ancres.get(nom)
            if ancre is None:
                change = True
            elif nom == OBJET:
                change = hypot(valeur[0]-ancre[0], valeur[1]-ancre[1]) >= self.projet['deplacement_replanification_cible_unites']
            else:
                change = abs(normalize_angle(atan2(valeur[1], valeur[0])-atan2(ancre[1], ancre[0]))) >= self.projet['heading_tolerance_rad']
            setattr(self, attr, (tuple(valeur), instant if change else ancien[1]))
            if change:
                self.ancres[nom] = tuple(valeur)
                self.entrees.append(Instruction(nom, messages['presence'], instant,
                    but=tuple(valeur) if nom == OBJET else None, directive=True,
                    direction=tuple(valeur) if nom == GESTE else None))
                self.revision += 1

    def terminer(self, pose: Pose) -> None:
        """Purpose: Retirer objectifs atteints et commandes anterieures recouvertes.
        Inputs: pose (Pose). Outputs: None; pas de choix de mouvement.
        """
        termines = [e.instant for e in self.entrees if not e.directive and atteint(e, pose,
            self.projet['tolerance_point_unites'], self.projet['heading_tolerance_rad'])]
        if termines:
            limite = max(termines)
            self.entrees = deque((e for e in self.entrees if e.instant > limite), maxlen=self.entrees.maxlen)
            self.revision += 1
            print('[laya] objectif fixe atteint; anciennes commandes retirees')

    def actif(self, pose: Pose) -> bool:
        """Purpose: Interdire exploration sans intention; Inputs: pose (Pose). Outputs: bool."""
        return any(not e.directive for e in self.entrees) or (self.vision is not None and
            hypot(pose.x-self.vision[0][0], pose.y-self.vision[0][1]) > self.projet['goal_tolerance'])

    def etat(self, pose: Pose, obstacle, rayon: float, dimensions: dict, instant: float) -> dict:
        """Purpose: Construire le seul contexte donne au modele, sans anciennes poses.
        Inputs: pose (Pose), obstacle (tuple), rayon (float), dimensions (dict), instant (float).
        Outputs: dict serialisable, dates monotones et positions actuelles.
        """
        journal = [{'source': e.source, 'texte': e.texte, 'horodatage_s': e.instant,
                    'age_s': instant-e.instant, 'destination': e.but, 'cap_rad': e.cap,
                    'direction': e.direction} for e in self.entrees]
        journal.sort(key=lambda e: e['horodatage_s'])
        return {'robot': {'x': pose.x, 'y': pose.y, 'orientation_rad': pose.theta},
                'obstacle': {'centre': obstacle, 'rayon_minimum': rayon},
                'dimensions': {'largeur': dimensions['canvas_width'], 'hauteur': dimensions['canvas_height']},
                'cible_yolo': self.vision[0] if self.vision else None,
                'pouce': self.geste[0] if self.geste else None,
                'journal': journal[-self.entrees.maxlen:],
                'actions': {'duree_s': self.cfg['duree_action_s'], 'vitesse_lineaire': self.cfg['vitesse_lineaire_unites_s'],
                            'vitesse_angulaire': self.cfg['vitesse_angulaire_rad_s']},
                'tolerance_arrivee': self.projet['goal_tolerance'],
                'tolerance_manuelle': self.projet['tolerance_point_unites'],
                'tolerance_cap_rad': self.projet['heading_tolerance_rad']}


def decider(agent, cfg: dict, etat: dict) -> tuple:
    """Purpose: Demander exactement une action parmi cinq. Inputs: agent, cfg, etat (dict).
    Outputs: (action, details); erreur si reponse hors contrat, aucune substitution.
    """
    criteres = requis(cfg, 'criteres')
    if set(criteres) != set(ACTIONS):
        raise ValueError('Les criteres LAYA doivent contenir exactement les cinq actions')
    questions = {QUESTION: {'type': 'choice', 'instructions': requis(cfg, 'instructions'), 'criteria': criteres}}
    reponse = agent.predict(etat, questions)['answers'][QUESTION]
    choix = reponse['choice']
    if choix not in ACTIONS:
        raise ValueError(f'Action LAYA invalide : {choix!r}')
    return choix, reponse


def vitesse(action: str, cfg: dict) -> Twist:
    """Purpose: Convertir le choix en vitesse, sans verifier l'obstacle.
    Inputs: action (str), cfg (dict). Outputs: Twist; ValueError si action invalide.
    """
    v, w = nombre(cfg, 'vitesse_lineaire_unites_s'), nombre(cfg, 'vitesse_angulaire_rad_s')
    return {AVANCER: Twist(v, 0), RECULER: Twist(-v, 0), GAUCHE: Twist(0, w),
            DROITE: Twist(0, -w), ATTENDRE: Twist()}[action]


class PiloteLaya:
    """Une inference a la fois, une impulsion expiree par minuteur independant."""

    def __init__(self, agent, cfg: dict, projet: dict, boite: BoiteLaya, turtle, timeout: float, moteur: str = "laya"):
        """Purpose: Initialiser le controle sans lancer une inference.
        Inputs: agent, cfg/projet (dict), boite (BoiteLaya), turtle (TurtleClient), timeout (float), moteur (str), nom pour les logs.
        Outputs: None.
        """
        self.agent, self.cfg, self.boite, self.turtle = agent, cfg, boite, turtle
        self.journal = JournalLaya(cfg, projet)
        self.timeout = timeout
        self.moteur = moteur
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("devoir2.llm_timeout_seconds doit etre positif et fini")
        self.periode = 1/nombre(cfg, 'frequence_hz')
        self.duree = nombre(cfg, 'duree_action_s')
        self.generation = boite.jeton()
        self.resultats = Queue()
        self.en_cours = None
        self.prochain = 0.0
        self.fin_action = 0.0
        self.timer = None
        self.ticket = 0
        self.action = ATTENDRE
        self.contexte_action = None
        self.decisions = 0
        self.collisions = 0
        self.chevauche = False
        self.perception_bloquee = False

    def immobiliser(self) -> None:
        """Purpose: Annuler l'impulsion courante et publier zero. Inputs: None. Outputs: None."""
        with self.boite.verrou:
            self.ticket += 1
            if self.timer is not None:
                self.timer.cancel()
                self.timer = None
            self.turtle.stop()
            self.action = ATTENDRE
            self.fin_action = 0.0
            self.contexte_action = None

    def expirer(self, ticket: int) -> None:
        """Purpose: Arreter une impulsion arrivee a terme, meme si camera lente.
        Inputs: ticket (int), identite de l'impulsion. Outputs: None.
        """
        with self.boite.verrou:
            if ticket == self.ticket:
                self.turtle.stop()
                self.action = ATTENDRE
                self.fin_action = 0.0
                self.contexte_action = None

    def _inference(self, etat: dict) -> None:
        """Purpose: Inferer hors boucle camera, sans acces a ROS.
        Inputs: etat (dict), instantane. Outputs: None, resultat dans la queue.
        """
        try:
            self.resultats.put((decider(self.agent, self.cfg, etat), None))
        except Exception as exc:
            self.resultats.put((None, exc))

    def tick(self, pose: Pose, obstacle, rayon: float, dimensions: dict, cible, pouce,
             instant: float, bloque: bool, valide: bool) -> str:
        """Purpose: Observer, soumettre une decision ou appliquer une reponse encore valide.
        Inputs: pose (Pose), obstacle/cible/pouce (tuple | None), rayon (float), dimensions
        (dict), instant (float), bloque/valide (bool). Outputs: str, action courante.
        """
        with self.boite.verrou:
            if self.generation != self.boite.generation:
                self.generation = self.boite.generation
                self.journal.reset()
                self.immobiliser()
            verrouille = self.boite.securite(instant) is not None
            perception_bloquee = bloque or verrouille or not valide
            if perception_bloquee != self.perception_bloquee:
                self.perception_bloquee = perception_bloquee
                self.journal.revision += 1
            if not verrouille and valide:
                textes = self.boite.relever_textes()
                for source, texte, date in textes:
                    self.journal.ajouter(source, texte, date, pose)
                self.journal.observer(cible, pouce, instant)
                self.journal.terminer(pose)
            if obstacle is not None and valide:
                contact = hypot(pose.x-obstacle[0], pose.y-obstacle[1]) < rayon
                if contact and not self.chevauche:
                    self.collisions += 1
                    print(f'[{self.moteur}] CHEVAUCHEMENT rayon de securite (aucune correction)')
                self.chevauche = contact
            contexte = (self.generation, self.boite.revision, self.journal.revision)
            actif = not (bloque or verrouille or not valide) and self.journal.actif(pose)
            if not actif or (self.contexte_action is not None and self.contexte_action != contexte):
                self.immobiliser()
            if self.en_cours is not None:
                debut, origine = self.en_cours
                try:
                    resultat, erreur = self.resultats.get_nowait()
                except Empty:
                    if instant-debut > self.timeout:
                        self.immobiliser()
                        raise RuntimeError(f'Inference {self.moteur} expiree; arret sans repli')
                    return self.action
                self.en_cours = None
                if erreur is not None:
                    self.immobiliser()
                    raise RuntimeError(f'Inference {self.moteur} echouee : {erreur}') from erreur
                if actif and origine == contexte and not self.boite.pause_geste:
                    action, details = resultat
                    twist = vitesse(action, self.cfg)
                    self.immobiliser()
                    self.action = action
                    self.decisions += 1
                    print(f'[{self.moteur}] '+json.dumps({'action': action, 'latence_s': instant-debut,
                           'probabilities': details.get('probabilities'), 'abstain': details.get('abstain'),
                           'route': details.get('route'),
                           **{cle: details[cle] for cle in ('logprobs', 'scores_manquants',
                               'probabilities_conditionnelles', 'token_genere') if cle in details}, 'robot': [pose.x, pose.y, pose.theta],
                           'obstacle': obstacle, 'rayon_minimum': rayon, 'cible_yolo': cible},
                           ensure_ascii=False))
                    if twist != Twist():
                        self.turtle.drive(linear=twist.linear_x, angular=twist.angular_z)
                        self.fin_action = instant + self.duree
                        self.contexte_action = contexte
                        self.timer = Timer(self.duree, self.expirer, args=(self.ticket,))
                        self.timer.daemon = True
                        self.timer.start()
                    self.prochain = max(debut+self.periode, instant)
                    return self.action
            if actif and instant >= self.prochain and instant >= self.fin_action:
                if self.contexte_action is not None:
                    self.immobiliser()
                etat = self.journal.etat(pose, obstacle, rayon, dimensions, instant)
                self.en_cours = (instant, contexte)
                Thread(target=self._inference, args=(etat,), daemon=True).start()
            return self.action
