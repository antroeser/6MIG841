"""Navigation autour des obstacles de Turtlesim avec le Lab1."""

from __future__ import annotations

from math import hypot, sqrt

from planif.world import World, load_config
from chemin_sans_nav2 import planifier_chemin


def calculer_trajectoire(
    depart,
    but,
    obstacle,
    turtlesim_cfg,
    obstacle_cfg,
    planificateur,
):
    """Construire la carte et calculer les points du chemin."""

    # Reprendre les dimensions de grille du Lab1.
    config_lab1 = load_config()
    grille = dict(config_lab1["grille"])

    colonnes = int(grille["largeur_cellules"])
    lignes = int(grille["hauteur_cellules"])

    largeur = float(turtlesim_cfg["canvas_width"])
    hauteur = float(turtlesim_cfg["canvas_height"])

    # Adapter les cellules aux unites reelles de Turtlesim.
    pas = largeur / colonnes

    if abs(pas - hauteur / lignes) > 1e-9:
        raise ValueError(
            "La grille doit avoir des cellules carrees."
        )

    grille.update(
        taille_cellule=pas,
        origine_x=0.0,
        origine_y=0.0,
    )

    # Enlever l'obstacle de demonstration du Lab1.
    configuration = {
        **config_lab1,
        "grille": grille,
        "obstacle_initial": None,
    }

    monde = World(configuration)

    # Rayon de l'obstacle + marge de securite.
    rayon = float(obstacle_cfg["rayon"]) + 0.30

    # Tenir compte de la taille des cellules.
    demi_diagonale = pas * sqrt(2) / 2

    cellules = []

    for colonne in range(colonnes):
        for ligne in range(lignes):
            cx, cy = monde.vers_unites((colonne, ligne))

            distance = hypot(
                cx - obstacle[0],
                cy - obstacle[1],
            )

            if distance <= rayon + demi_diagonale:
                cellules.append((colonne, ligne))

    monde.definir_occupation(cellules, True)

    # Appel au planificateur du Lab1.
    return planifier_chemin(
        depart,
        but,
        monde,
        planificateur,
    )


class SuiveurChemin:
    """Memoriser le chemin et fournir son prochain point."""

    def __init__(self, projet_cfg, turtlesim_cfg, obstacle_cfg):
        self.projet_cfg = projet_cfg
        self.turtlesim_cfg = turtlesim_cfg
        self.obstacle_cfg = obstacle_cfg
        self.reset()

    def reset(self):
        self.points = []
        self.index = 0
        self.but_precedent = None
        self.obstacle_precedent = None
        self.dernier_calcul = float("-inf")
        self.erreur = None

    def prochain_point(self, depart, but, obstacle, maintenant):
        """Retourner le prochain point a atteindre, ou None."""

        premier = self.but_precedent is None

        changement = not premier and (
            hypot(
                but[0] - self.but_precedent[0],
                but[1] - self.but_precedent[1],
            ) > 0.50
            or hypot(
                obstacle[0] - self.obstacle_precedent[0],
                obstacle[1] - self.obstacle_precedent[1],
            ) > 0.15
        )

        # Ne pas refaire Theta* a chaque image de YOLO.
        if premier or (
            changement
            and maintenant - self.dernier_calcul >= 1.0
        ):
            self.but_precedent = tuple(but)
            self.obstacle_precedent = tuple(obstacle)
            self.dernier_calcul = maintenant

            self.index = 0
            self.erreur = None

            try:
                self.points = calculer_trajectoire(
                    depart,
                    but,
                    obstacle,
                    self.turtlesim_cfg,
                    self.obstacle_cfg,
                    str(self.projet_cfg["planificateur_defaut"]),
                )

                # Terminer au point exact, pas seulement
                # au centre de la cellule du Lab1.
                self.points.append(tuple(but))

            except (ValueError, KeyError) as exc:
                self.points = []
                self.erreur = str(exc)

        # Passer les points deja atteints.
        while self.index < len(self.points):
            final = self.index == len(self.points) - 1

            tolerance = (
                float(self.projet_cfg["goal_tolerance"])
                if final else 0.12
            )

            point = self.points[self.index]

            distance = hypot(
                depart[0] - point[0],
                depart[1] - point[1],
            )

            if distance >= tolerance:
                return point

            self.index += 1

        return None