"""Planification autour de la seconde tortue; preference gestuelle facultative."""
from __future__ import annotations

from math import hypot, isfinite, sqrt
from ihr_ros.config import config_path
from planif.world import World, load_config
from chemin_sans_nav2 import planifier_chemin

Point = tuple[float, float]


def parametre(cfg: dict, cle: str, section: str = "projet") -> float:
    """Purpose: Lire un reglage de navigation obligatoire.
    Inputs: cfg (dict), section de configuration; cle (str), nom du reglage;
        section (str), chemin de section pour le diagnostic.
    Outputs: float; KeyError nommant le fichier si absent, ValueError si non fini.
    """
    if cle not in cfg:
        raise KeyError(f"{section}.{cle} absent de {config_path()}")
    valeur = float(cfg[cle])
    if not isfinite(valeur):
        raise ValueError(f"{section}.{cle} non fini dans {config_path()}")
    return valeur


def normale_preferee(depart: Point, obstacle: Point, direction: Point | None) -> Point | None:
    """Purpose: Orienter la normale a la droite tortue-obstacle vers le pouce.
    Details: Un pouce parallele a l'axe ou un axe nul ne designe aucun demi-plan.
    Inputs: depart, obstacle (Point), positions absolues; direction (Point | None),
        vecteur du pouce dans Turtlesim ou absence de preference.
    Outputs: normale unitaire (Point) ou None.
    """
    if direction is None:
        return None
    dx, dy = obstacle[0] - depart[0], obstacle[1] - depart[1]
    norme = hypot(dx, dy)
    if norme == 0:
        return None
    nx, ny = -dy / norme, dx / norme
    produit = nx * direction[0] + ny * direction[1]
    if produit == 0:
        return None
    signe = 1 if produit > 0 else -1
    return (signe * nx, signe * ny)


def obstacle_entre_depart_et_but(depart: Point, but: Point, obstacle: Point) -> bool:
    """Purpose: Dire si le centre de l'obstacle est dans la bande tortue-cible.
    Details: Les deux droites perpendiculaires a l'axe passant par depart et but
        delimitent une bande fermee. Un axe nul ne definit aucune bande.
        Le rayon de collision n'intervient pas dans ce test de preference.
    Inputs: depart, but, obstacle (Point), positions absolues Turtlesim.
    Outputs: bool; True sur les limites ou dans la bande si l'axe est non nul.
    """
    dx, dy = but[0] - depart[0], but[1] - depart[1]
    longueur_carree = dx * dx + dy * dy
    projection = (obstacle[0] - depart[0]) * dx + (obstacle[1] - depart[1]) * dy
    return longueur_carree > 0 and 0 <= projection <= longueur_carree


def construire_monde(depart: Point, but: Point, obstacle: Point,
                     turtlesim_cfg: dict, obstacle_cfg: dict, projet_cfg: dict,
                     direction: Point | None = None) -> World:
    """Purpose: Construire la grille avec occupation dure et poids du demi-plan oppose.
    Details: La droite de separation passe par la tortue et le centre de
        l'obstacle. Hors de la bande tortue-cible, tous les poids restent
        unitaires; le disque interdit et sa marge sont conserves.
    Inputs: depart, but, obstacle (Point), positions Turtlesim; turtlesim_cfg,
        obstacle_cfg, projet_cfg (dict), sections de configuration; direction
        (Point | None), pouce dans le repere absolu.
    Outputs: World; erreur explicite pour geometrie ou poids invalide.
    """
    config_lab1 = load_config()
    grille = dict(config_lab1["grille"])
    colonnes = int(grille["largeur_cellules"])
    lignes = int(grille["hauteur_cellules"])
    pas = parametre(turtlesim_cfg, "canvas_width", "turtlesim") / colonnes
    hauteur = parametre(turtlesim_cfg, "canvas_height", "turtlesim")
    if abs(pas - hauteur / lignes) > parametre(projet_cfg, "tolerance_cellule_carree_unites"):
        raise ValueError("La grille doit avoir des cellules carrees.")
    grille.update(taille_cellule=pas, origine_x=0.0, origine_y=0.0)
    monde = World({**config_lab1, "grille": grille, "obstacle_initial": None})
    rayon = parametre(obstacle_cfg, "rayon", "devoir2.obstacle") + parametre(
        projet_cfg, "marge_obstacle_unites")
    poids = parametre(projet_cfg, "poids_demi_plan_oppose_ratio")
    if poids < 1:
        raise ValueError(f"projet.poids_demi_plan_oppose_ratio doit etre >= 1 dans {config_path()}")
    normale = (normale_preferee(depart, obstacle, direction)
               if obstacle_entre_depart_et_but(depart, but, obstacle) else None)
    demi_diagonale = pas * sqrt(2) / 2
    cellules = []
    for colonne in range(colonnes):
        for ligne in range(lignes):
            cellule = (colonne, ligne)
            cx, cy = monde.vers_unites(cellule)
            dx, dy = cx - obstacle[0], cy - obstacle[1]
            if hypot(dx, dy) <= rayon + demi_diagonale:
                cellules.append(cellule)
            if normale is not None and dx * normale[0] + dy * normale[1] < 0:
                monde.definir_poids(cellule, poids)
    monde.definir_occupation(cellules, True)
    return monde


def calculer_trajectoire(depart: Point, but: Point, obstacle: Point,
                        turtlesim_cfg: dict, obstacle_cfg: dict,
                        planificateur: str, projet_cfg: dict,
                        direction: Point | None = None) -> list[Point]:
    """Purpose: Planifier un chemin de points de passage avec la preference du pouce.
    Inputs: depart, but, obstacle (Point); turtlesim_cfg, obstacle_cfg, projet_cfg
        (dict), configuration; planificateur (str), nom; direction (Point | None).
    Outputs: list[Point], centres libres puis but exact; ValueError si inaccessible.
    """
    monde = construire_monde(depart, but, obstacle, turtlesim_cfg, obstacle_cfg,
                             projet_cfg, direction)
    points = planifier_chemin(depart, but, monde, planificateur)
    # Le dernier centre et le but exact sont dans la meme cellule libre.
    if not points or points[-1] != tuple(but):
        points.append(tuple(but))
    return points


class SuiveurChemin:
    """Memoriser le chemin et recalculer lors des changements de comportement."""

    def __init__(self, projet_cfg: dict, turtlesim_cfg: dict, obstacle_cfg: dict):
        """Purpose: Initialiser le suivi et verifier ses reglages.
        Inputs: projet_cfg, turtlesim_cfg, obstacle_cfg (dict), sections JSON.
        Outputs: None; erreur explicite si un reglage manque ou est invalide.
        """
        self.projet_cfg = projet_cfg
        self.turtlesim_cfg = turtlesim_cfg
        self.obstacle_cfg = obstacle_cfg
        for cle in ("marge_obstacle_unites", "poids_demi_plan_oppose_ratio",
                    "deplacement_replanification_cible_unites",
                    "deplacement_replanification_obstacle_unites",
                    "intervalle_replanification_s", "tolerance_point_unites",
                    "vitesse_suivi_max_unites_s", "tolerance_cellule_carree_unites",
                    "goal_tolerance"):
            valeur = parametre(projet_cfg, cle)
            if valeur <= 0 or (cle == "poids_demi_plan_oppose_ratio" and valeur < 1):
                raise ValueError(f"projet.{cle} invalide dans {config_path()}")
        if "planificateur_defaut" not in projet_cfg:
            raise KeyError(f"projet.planificateur_defaut absent de {config_path()}")
        self.reset()

    def reset(self) -> None:
        """Purpose: Invalider le chemin. Inputs: self (SuiveurChemin).
        Outputs: None; le prochain appel replanifie depuis la pose courante.
        """
        self.points = []
        self.index = 0
        self.but_precedent = None
        self.obstacle_precedent = None
        self.depart_precedent = None
        self.direction_precedente = None
        self.dernier_calcul = float("-inf")
        self.erreur = None

    def prochain_point(self, depart: Point, but: Point, obstacle: Point,
                       maintenant: float, direction: Point | None = None) -> Point | None:
        """Purpose: Replanifier si necessaire et rendre le prochain point non atteint.
        Details: Apparition, disparition ou inversion du demi-plan: sans temporisation.
            La preference est aussi retiree ou retablie immediatement a la sortie
            ou a l'entree du centre de l'obstacle dans la bande tortue-cible.
            Recalcul periodique si la tortue avance avec une preference active, ou si
            la cible bouge; changement d'obstacle significatif: immediat.
        Inputs: depart, but, obstacle (Point), poses absolues; maintenant (float),
            horloge monotone injectee en secondes; direction (Point | None), pouce.
        Outputs: Point ou None si arrivee/echec; self.erreur explique un echec.
        """
        # Comparer la consigne effective, pas le geste brut : un pouce hors bande
        # ne doit ni maintenir un chemin pondere ni provoquer des recalculs inutiles.
        if not obstacle_entre_depart_et_but(depart, but, obstacle):
            direction = None
        premier = self.but_precedent is None
        preference_changee = (direction is None) != (self.direction_precedente is None)
        if not premier and direction is not None and self.direction_precedente is not None:
            # Comparer les deux gestes sur l'axe tortue-obstacle de la derniere planification.
            preference_changee = (
                normale_preferee(self.depart_precedent, self.obstacle_precedent, direction)
                != normale_preferee(self.depart_precedent, self.obstacle_precedent,
                                    self.direction_precedente)
            )
        seuil_cible = parametre(self.projet_cfg, "deplacement_replanification_cible_unites")
        seuil_obstacle = parametre(self.projet_cfg, "deplacement_replanification_obstacle_unites")
        periode = parametre(self.projet_cfg, "intervalle_replanification_s")
        obstacle_bouge = not premier and hypot(
            obstacle[0] - self.obstacle_precedent[0],
            obstacle[1] - self.obstacle_precedent[1]) > seuil_obstacle
        cible_bouge = not premier and hypot(
            but[0] - self.but_precedent[0], but[1] - self.but_precedent[1]) > seuil_cible
        depart_bouge = not premier and direction is not None and hypot(
            depart[0] - self.depart_precedent[0], depart[1] - self.depart_precedent[1]) > seuil_cible
        if (premier or preference_changee or obstacle_bouge or
                ((cible_bouge or depart_bouge or self.erreur is not None) and
                 maintenant - self.dernier_calcul >= periode)):
            self.but_precedent = tuple(but)
            self.obstacle_precedent = tuple(obstacle)
            self.depart_precedent = tuple(depart)
            self.direction_precedente = direction
            self.dernier_calcul = maintenant
            self.index = 0
            self.erreur = None
            try:
                self.points = calculer_trajectoire(
                    depart, but, obstacle, self.turtlesim_cfg, self.obstacle_cfg,
                    str(self.projet_cfg["planificateur_defaut"]), self.projet_cfg, direction)
            except ValueError as exc:
                self.points = []
                self.erreur = str(exc)
        while self.index < len(self.points):
            final = self.index == len(self.points) - 1
            tolerance = parametre(self.projet_cfg, "goal_tolerance" if final else
                                  "tolerance_point_unites")
            point = self.points[self.index]
            if hypot(depart[0] - point[0], depart[1] - point[1]) >= tolerance:
                return point
            self.index += 1
        return None
