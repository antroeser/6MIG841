"""Commandes interactives : verrou STOP, plans et execution non bloquante."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import copysign, cos, sin, radians, hypot, isfinite, pi
from threading import RLock

from arbiter import (Arbitrage, MODES, PREFERENCES, PRIORITE_OBJET,
                     REPRISE, SOURCES_MANUELLES, STOP, GESTE)
from ihr_ros.backends.base import Pose, Twist
from ihr_ros.geometry import normalize_angle
from navigation_obstacles import SuiveurChemin, obstacle_entre_depart_et_but, parametre
from navigator import calculer_consigne
from state_machine import Action, Plan


class BoiteCommandes:
    """Canal synchronise; les producteurs ne publient jamais de vitesse."""

    def __init__(self, cfg: dict):
        """Purpose: Initialiser le verrou et la file des plans confirmes.
        Inputs: cfg (dict), section projet du JSON. Outputs: None; configuration obligatoire.
        """
        self.cooldown = parametre(cfg, "stop_cooldown_s")
        if self.cooldown <= 0:
            raise ValueError("projet.stop_cooldown_s doit etre positif dans ihr_config.json")
        self.verrou = RLock()
        self.generation = 0
        self.jusque = None
        self.source_stop = None
        self.silence_en_cours = False
        self.urgence_geste = False
        self.pause_geste = False
        self.plans = deque()

    def jeton(self) -> int:
        """Purpose: Identifier le dialogue courant. Inputs: None. Outputs: int, generation."""
        with self.verrou:
            return self.generation

    def arreter(self, source: str, instant: float, jeton: int | None = None) -> bool:
        """Purpose: Vider les plans, invalider les dialogues et verrouiller les mouvements.
        Inputs: source (str), modalite; instant (float), secondes monotones;
            jeton (int | None), generation attendue pour un resultat asynchrone.
        Outputs: bool, False si le resultat est devenu obsolete.
        """
        with self.verrou:
            if jeton is not None and jeton != self.generation:
                return False
            self.generation += 1
            self.plans.clear()
            self.jusque = instant + self.cooldown
            self.source_stop = source
            self.silence_en_cours = False
            print(f"[securite] STOP ({source}); pile videe, attente de {self.cooldown:g} s sans stimulus")
            return True

    def signaler_stimulus(self, instant: float, jeton: int | None = None) -> None:
        """Purpose: Interrompre le silence et purger les plans pendant un STOP.
        Inputs: instant (float), secondes monotones; jeton (int | None), generation
            de la phrase si applicable. Outputs: None; un resultat obsolete est ignore.
        """
        with self.verrou:
            if self.jusque is None or (jeton is not None and jeton != self.generation):
                return
            if self.silence_en_cours:
                print("[securite] Stimulus detecte : cooldown annule")
            self.silence_en_cours = False
            self.jusque = max(self.jusque, instant + self.cooldown)
            self.plans.clear()

    def observer_geste(self, instant: float, urgence: bool, pause: bool) -> None:
        """Purpose: Verrouiller et purger sur une paume; garder le poing suspensif.
        Details: Une paume maintenue ne relance pas un nouveau dialogue a chaque trame.
            Un poing pendant un STOP ne peut ni remplacer ni lever ce verrou.
        Inputs: instant (float), secondes monotones; urgence, pause (bool), gestes
            reconnus. Outputs: None.
        """
        with self.verrou:
            nouvelle_urgence = urgence and (not self.urgence_geste or self.jusque is None)
            self.urgence_geste, self.pause_geste = urgence, pause
            if nouvelle_urgence:
                self.arreter(GESTE, instant)
            elif urgence or pause:
                self.signaler_stimulus(instant)

    def observer_stimuli(self, instant: float, present: bool) -> None:
        """Purpose: Autoriser la reprise automatique uniquement apres un silence continu.
        Details: Seule une observation complete de la perception peut demarrer ou
            terminer le cooldown. Toute detection brute, meme intermittente, l'annule.
        Inputs: instant (float), secondes monotones; present (bool), stimulus observe
            ou perception indisponible. Outputs: None.
        """
        with self.verrou:
            if self.jusque is None:
                return
            if present or self.urgence_geste or self.pause_geste:
                self.signaler_stimulus(instant)
            elif not self.silence_en_cours:
                self.silence_en_cours = True
                self.jusque = max(self.jusque, instant + self.cooldown)
                print(f"[securite] Aucun stimulus : cooldown de {self.cooldown:g} s demarre")
            elif instant >= self.jusque:
                self._liberer("cooldown sans stimulus expire")

    def _liberer(self, motif: str) -> None:
        """Purpose: Lever le STOP sans restaurer de commande ou confirmation ancienne.
        Inputs: motif (str), raison du deblocage. Outputs: None.
        """
        with self.verrou:
            self.jusque = None
            self.source_stop = None
            self.silence_en_cours = False
            self.generation += 1
            self.plans.clear()
            print(f"[securite] STOP libere : {motif}")

    def securite(self, instant: float) -> Arbitrage | None:
        """Purpose: Lire le verrou sans le liberer avant une observation de perception.
        Inputs: instant (float), secondes monotones. Outputs: Arbitrage nul ou None.
        """
        with self.verrou:
            if self.jusque is None:
                return None
            return Arbitrage(Twist(), self.source_stop, "STOP verrouille")

    def publier(self, source: str, plan: Plan, instant: float, jeton: int) -> bool:
        """Purpose: Publier un plan confirme ou traiter une commande de securite.
        Details: Un STOP dans une sequence annule toute la sequence. Pendant le
            verrou, un autre plan confirme est refuse et relance le cooldown.
        Inputs: source (str), modalite; plan (Plan), etapes Dev2; instant (float),
            secondes monotones; jeton (int), generation du dialogue.
        Outputs: bool, publication acceptee (ou reprise/STOP effectue).
        """
        with self.verrou:
            if jeton != self.generation:
                return False
            noms = tuple(a.nom for a in plan.etapes)
            if STOP in noms:
                return self.arreter(source, instant, jeton)
            if REPRISE in noms:
                if noms != (REPRISE,):
                    print("[securite] Reprise refusee : utiliser une commande seule")
                    return False
                if self.securite(instant) is not None:
                    if self.urgence_geste or self.pause_geste:
                        self.signaler_stimulus(instant)
                        print("[securite] Reprise refusee : geste de securite actif")
                        return False
                    self._liberer(f"reprise demandee ({source})")
                else:
                    print(f"[securite] Reprise ({source}) : aucun STOP actif")
                return True
            if self.securite(instant) is not None:
                self.signaler_stimulus(instant)
                print("[securite] Plan refuse pendant STOP; pile videe")
                return False
            self.plans.append((source, plan))
            return True

    def relever(self) -> tuple[int, list]:
        """Purpose: Transferer les plans au seul fil de commande.
        Inputs: None. Outputs: tuple (generation, liste de plans); file videe.
        """
        with self.verrou:
            plans = list(self.plans)
            self.plans.clear()
            return self.generation, plans


@dataclass
class Mouvement:
    """Primitive Dev2 suivie sur la pose, et non sur le temps d'attente."""
    action: Action
    restant: float
    rotation: bool
    but: tuple | None = None
    suiveur: SuiveurChemin | None = None

    @classmethod
    def creer(cls, action: Action) -> Mouvement:
        """Purpose: Initialiser la grandeur restante d'une primitive.
        Inputs: action (Action), mouvement interprete. Outputs: Mouvement; ValueError si invalide.
        """
        rotation = action.angular != 0
        vitesse = action.angular if rotation else action.linear
        restant = radians(action.angle_deg) if rotation else action.distance_m
        if not all(isfinite(x) for x in (vitesse, restant)) or vitesse == 0 or restant < 0:
            raise ValueError(f"primitive invalide : {action.nom}")
        return cls(action, restant, rotation)

    def mesurer(self, avant: Pose, apres: Pose) -> None:
        """Purpose: Debiter seulement le mouvement effectivement execute.
        Inputs: avant, apres (Pose), observations consecutives. Outputs: None.
        """
        if self.suiveur is not None:
            return  # Une translation planifiee se termine sur son but absolu.
        if self.rotation:
            avance = normalize_angle(apres.theta - avant.theta) * copysign(1, self.action.angular)
        else:
            avance = ((apres.x - avant.x) * cos(avant.theta) +
                      (apres.y - avant.y) * sin(avant.theta)) * copysign(1, self.action.linear)
        self.restant = max(0, self.restant - max(0, avance))

    def consigne(self, cfg: dict, periode: float) -> Twist | None:
        """Purpose: Limiter la vitesse a la grandeur restante et aux bornes du projet.
        Inputs: cfg (dict), projet; periode (float), periode de commande en secondes.
        Outputs: Twist ou None si la tolerance d'arrivee est atteinte.
        """
        if self.rotation:
            if self.restant <= parametre(cfg, "heading_tolerance_rad"):
                return None
            vitesse = min(abs(self.action.angular), parametre(cfg, "vitesse_angulaire_max"),
                          self.restant / periode)
            return Twist(angular_z=copysign(vitesse, self.action.angular))
        if self.restant <= parametre(cfg, "tolerance_point_unites"):
            return None
        vitesse = min(abs(self.action.linear), parametre(cfg, "vitesse_lineaire_max"),
                      self.restant / periode)
        return Twist(linear_x=copysign(vitesse, self.action.linear))


def direction_preference(nom: str, depart: tuple, obstacle: tuple | None) -> tuple | None:
    """Purpose: Convertir une consigne en vecteur equivalent au pouce.
    Inputs: nom (str), preference du catalogue; depart (tuple), position robot;
        obstacle (tuple | None), centre de l'obstacle. Outputs: tuple ou None.
    """
    gauche, droite, haut, bas = PREFERENCES
    if nom == haut:
        return (0, 1)
    if nom == bas:
        return (0, -1)
    if obstacle is None:
        return None
    dx, dy = obstacle[0] - depart[0], obstacle[1] - depart[1]
    if nom == gauche:
        return (-dy, dx)
    if nom == droite:
        return (dy, -dx)
    raise ValueError(f"Preference inconnue : {nom}")


class CommandesProjet:
    """Etat du programme, manipule exclusivement dans la boucle principale."""

    def __init__(self, cfg: dict, turtlesim: dict, obstacle_cfg: dict):
        """Purpose: Initialiser les files par source et la navigation automatique.
        Inputs: cfg, turtlesim, obstacle_cfg (dict), sections JSON. Outputs: None.
        """
        self.cfg = cfg
        self.turtlesim = turtlesim
        self.obstacle_cfg = obstacle_cfg
        self.rayon = (parametre(obstacle_cfg, "rayon", "devoir2.obstacle") +
                      parametre(cfg, "marge_obstacle_unites"))
        self.periode = parametre(cfg, "control_period_seconds")
        if self.periode <= 0:
            raise ValueError("projet.control_period_seconds invalide dans ihr_config.json")
        self.mode = PRIORITE_OBJET
        self.preference = None
        self.generation = 0
        self.files = {source: deque() for source in SOURCES_MANUELLES}
        self.actifs = {}
        self.ancienne_pose = None
        self.derniere_source = None

    def annuler_mouvements(self, motif: str) -> None:
        """Purpose: Oublier les destinations manuelles et toutes leurs etapes restantes.
        Details: Les directives deja appliquees (mode et preference) sont conservees.
        Inputs: motif (str), raison de l'annulation. Outputs: None.
        """
        if self.actifs or any(self.files.values()):
            print(f"[commandes] Plans manuels annules : {motif}")
        for file in self.files.values():
            file.clear()
        self.actifs.clear()
        self.derniere_source = None

    def synchroniser(self, boite: BoiteCommandes) -> None:
        """Purpose: Incorporer les plans; remplacer toute ancienne sequence de mouvement.
        Details: Les directives seules modifient le mode ou le contournement sans
            annuler le but. Si plusieurs plans de mouvement sont recus entre deux
            trames, le dernier publie remplace les autres, sequences comprises.
            STOP et reprise invalident aussi les preferences.
        Inputs: boite (BoiteCommandes), canal partage. Outputs: None.
        """
        generation, plans = boite.relever()
        if generation != self.generation:
            self.generation = generation
            self.annuler_mouvements("changement de generation")
            self.preference = None
        dernier_mouvement = None
        for index, (_, plan) in enumerate(plans):
            if any(a.nom not in MODES and a.nom not in PREFERENCES for a in plan.etapes):
                dernier_mouvement = index
        if dernier_mouvement is not None:
            self.annuler_mouvements("nouveau plan confirme")
        # Les directives seules restent disponibles, meme si leur modalite ne
        # peut pas prendre la main. Conserver leur priorite voix > clavier.
        for source in reversed(SOURCES_MANUELLES):
            for index, (origine, plan) in enumerate(plans):
                if origine != source:
                    continue
                if all(a.nom in MODES or a.nom in PREFERENCES for a in plan.etapes):
                    for action in plan.etapes:
                        self.directive(action.nom)
                elif index == dernier_mouvement:
                    self.files[source].extend(plan.etapes)
            self.directives_en_tete(source)

    def directives_en_tete(self, source: str) -> None:
        """Purpose: Executer les directives avant la prochaine primitive disponible.
        Inputs: source (str), modalite manuelle. Outputs: None; ordre du plan conserve.
        """
        file = self.files[source]
        while source not in self.actifs and file and (file[0].nom in MODES or file[0].nom in PREFERENCES):
            self.directive(file.popleft().nom)

    def directive(self, nom: str) -> None:
        """Purpose: Appliquer un mode ou une preference persistante.
        Inputs: nom (str), action du catalogue. Outputs: None; ValueError si inconnue.
        """
        if nom in MODES:
            self.mode = nom
            print(f"[arbitrage] mode : {nom}")
        elif nom in PREFERENCES:
            self.preference = nom
            print(f"[navigation] preference : {nom}")
        else:
            raise ValueError(f"Directive inconnue : {nom}")

    def direction(self, depart: tuple, cible: tuple | None, obstacle: tuple | None,
                  geste: tuple | None) -> tuple | None:
        """Purpose: Choisir la preference, l'annuler au franchissement ou au nouveau pouce.
        Inputs: depart (tuple), cible, obstacle, geste (tuple | None). Outputs: vecteur ou None.
        """
        if geste is not None:
            self.preference = None
            return geste
        if cible is None or obstacle is None:
            return None
        if not obstacle_entre_depart_et_but(depart, cible, obstacle):
            if self.preference is not None:
                print("[navigation] preference terminee : obstacle hors bande")
            self.preference = None
        return (direction_preference(self.preference, depart, obstacle)
                if self.preference is not None else None)

    def observer_pose(self, pose: Pose) -> None:
        """Purpose: Comptabiliser uniquement la primitive gagnante de la trame precedente.
        Inputs: pose (Pose), observation courante. Outputs: None.
        """
        actif = self.actifs.get(self.derniere_source)
        if actif is not None and self.ancienne_pose is not None:
            actif.mesurer(self.ancienne_pose, pose)
        self.ancienne_pose = pose
        self.derniere_source = None

    def mouvement_libre(self, pose: Pose, twist: Twist, obstacle: tuple | None,
                        periode: float) -> bool:
        """Purpose: Refuser une translation dont le segment previsible touche obstacle ou bord.
        Inputs: pose (Pose), twist (Twist), obstacle (tuple | None), periode (float), secondes.
        Outputs: bool, True si le segment est libre; aucune garantie physique hors simulation.
        """
        if not twist.linear_x:
            return True
        dx = twist.linear_x * periode * cos(pose.theta)
        dy = twist.linear_x * periode * sin(pose.theta)
        return self.segment_libre((pose.x, pose.y), (pose.x + dx, pose.y + dy), obstacle)

    def segment_libre(self, depart: tuple, but: tuple, obstacle: tuple | None) -> bool:
        """Purpose: Verifier le segment exact contre le disque interdit et les bords.
        Inputs: depart, but (tuple), positions absolues; obstacle (tuple | None), centre.
        Outputs: bool, True si libre selon la marge de securite configuree.
        """
        x, y = but
        if not (0 <= x <= parametre(self.turtlesim, "canvas_width", "turtlesim") and
                0 <= y <= parametre(self.turtlesim, "canvas_height", "turtlesim")):
            return False
        if obstacle is None:
            return True
        dx, dy = x - depart[0], y - depart[1]
        ox, oy = obstacle[0] - depart[0], obstacle[1] - depart[1]
        carre = dx*dx + dy*dy
        t = min(1, max(0, (ox*dx + oy*dy)/carre)) if carre else 0
        return hypot(ox - t*dx, oy - t*dy) > self.rayon

    def disponibles(self) -> dict:
        """Purpose: Lister les sources ayant un plan sans le faire avancer.
        Inputs: None. Outputs: dict[str, Arbitrage], marqueurs pour la preselection.
        """
        return {source: Arbitrage(Twist(), source, "plan en attente")
                for source in SOURCES_MANUELLES if source in self.actifs or self.files[source]}

    def translation_planifiee(self, actif: Mouvement, pose: Pose, obstacle: tuple | None,
                              pouce: tuple | None, instant: float) -> tuple[bool, Twist | None]:
        """Purpose: Planifier toute translation manuelle en presence de l'obstacle.
        Details: Le but est fixe au premier pas autorise, a la distance demandee
            dans le cap courant (ou son oppose pour reculer). Sans preference,
            le planificateur utilise les couts neutres; une directive peut les
            modifier en cours de route, sans changer le but. Le substitut sans
            obstacle conserve son execution directe.
        Inputs: actif (Mouvement), primitive; pose (Pose); obstacle, pouce (tuple | None);
            instant (float), secondes monotones. Outputs: (bool, Twist | None), mode
            planifie utilise et commande, None si arrivee ou ValueError si aucun chemin.
        """
        if actif.rotation or obstacle is None:
            return False, None
        depart = (pose.x, pose.y)
        if actif.suiveur is None:
            sens = copysign(1, actif.action.linear)
            but = (pose.x + sens*actif.restant*cos(pose.theta),
                   pose.y + sens*actif.restant*sin(pose.theta))
            cfg = dict(self.cfg)
            cfg["goal_tolerance"] = parametre(cfg, "tolerance_point_unites")
            cfg["linear_speed"] = min(abs(actif.action.linear), parametre(cfg, "vitesse_suivi_max_unites_s"))
            actif.but = but
            actif.suiveur = SuiveurChemin(cfg, self.turtlesim, self.obstacle_cfg)
        direction = self.direction(depart, actif.but, obstacle, pouce)
        route_precedente = actif.suiveur.points
        point = actif.suiveur.prochain_point(depart, actif.but, obstacle, instant, direction)
        if actif.suiveur.erreur is not None:
            raise ValueError(actif.suiveur.erreur)
        if point is None:
            return True, None
        # Theta* peut conserver des centres intermediaires colineaires. Pour
        # une route neutre deja validee, le segment exact libre est optimal
        # dans la geometrie du canevas et respecte la marge du disque interdit.
        if (actif.suiveur.points is not route_precedente and
                actif.suiveur.direction_precedente is None and
                self.segment_libre(depart, actif.but, obstacle)):
            actif.suiveur.points = [actif.but]
            actif.suiveur.index = 0
            point = actif.but
        # Le cap virtuel permet de suivre aussi un chemin en marche arriere.
        # Une rotation explicite conserve son execution Dev2, hors planification.
        recul = actif.action.linear < 0
        pose_suivi = Pose(pose.x, pose.y, normalize_angle(pose.theta + pi)) if recul else pose
        twist = calculer_consigne(pose_suivi, point, actif.suiveur.projet_cfg).twist
        return True, Twist(-twist.linear_x, twist.angular_z) if recul else twist

    def suspendre_routes(self, gagnante: str | None) -> None:
        """Purpose: Invalider le chemin manuel si une autre commande a pris la main.
        Inputs: gagnante (str | None), modalite autorisee a bouger. Outputs: None.
        """
        for source, actif in self.actifs.items():
            if source != gagnante and actif.suiveur is not None:
                actif.suiveur.reset()

    def candidates(self, pose: Pose, obstacle: tuple | None, periode: float,
                   source_retenue: str, pouce: tuple | None, instant: float) -> dict:
        """Purpose: Construire les consignes manuelles sans dormir ni toucher a ROS2.
        Inputs: pose (Pose), obstacle (tuple | None), periode (float), horizon de commande;
            source_retenue (str), seule source autorisee a avancer; pouce (tuple | None),
            preference gestuelle; instant (float), secondes monotones.
        Outputs: dict[str, Arbitrage], au plus une primitive par source.
        """
        decisions = {}
        for source in (source_retenue,):
            if source not in self.files:
                continue
            file = self.files[source]
            while source in self.actifs or file:
                if source not in self.actifs:
                    action = file.popleft()
                    if action.nom in MODES or action.nom in PREFERENCES:
                        self.directive(action.nom)
                        decisions[source] = Arbitrage(Twist(), source, action.nom)
                        break
                    try:
                        self.actifs[source] = Mouvement.creer(action)
                    except ValueError as exc:
                        print(f"[commandes] {exc}; plan annule")
                        file.clear()
                        break
                actif = self.actifs[source]
                try:
                    twist_direct = actif.consigne(self.cfg, periode)
                    if actif.suiveur is None and twist_direct is None:
                        planifiee, twist = False, None
                    else:
                        planifiee, twist = self.translation_planifiee(actif, pose, obstacle, pouce, instant)
                        if not planifiee:
                            twist = twist_direct
                except ValueError as exc:
                    print(f"[securite] {source} : chemin manuel impossible ({exc}); plan annule")
                    file.clear()
                    del self.actifs[source]
                    decisions[source] = Arbitrage(Twist(), source, "chemin manuel impossible")
                    break
                if twist is None:
                    del self.actifs[source]
                    # Une trame nulle separe les primitives.
                    decisions[source] = Arbitrage(Twist(), source, f"{actif.action.nom} termine")
                    break
                horizon = (max(periode, actif.restant / abs(twist.linear_x))
                           if twist.linear_x and not planifiee else periode)
                if not self.mouvement_libre(pose, twist, obstacle, horizon):
                    file.clear()
                    del self.actifs[source]
                    print(f"[securite] {source} : mouvement bloque par obstacle/bord; plan annule")
                    decisions[source] = Arbitrage(Twist(), source, "mouvement manuel bloque")
                    break
                decisions[source] = Arbitrage(twist, source, actif.action.nom + (" (Theta*)" if planifiee else ""))
                break
        return decisions
