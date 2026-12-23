"""Preuves du cout pondere et de l'orchestration, sans ROS, camera ni YOLO."""
import pytest
from ihr_ros.config import section
from ihr_ros.backends.base import Twist
from planif.world import World
from planif import astar, thetastar
from navigation_obstacles import (SuiveurChemin, construire_monde, normale_preferee,
                                  calculer_trajectoire, obstacle_entre_depart_et_but)
from projet_turtle import appliquer_securite
from arbiter import Arbitrage
from gesture_commands import Geste, PAUSE, ARRET, PREFERENCE

DEPART, BUT, OBSTACLE = (2, 5), (9, 5), (5.5, 5)
HAUT, BAS = (0, 1), (0, -1)


def test_cout_integre_toutes_les_cellules():
    """Purpose: Prouver que le cout d'un segment inclut les cellules intermediaires.
    Inputs: None. Outputs: None; assertions sur cout et symetrie.
    """
    monde = World({"grille": {"largeur_cellules": 5, "hauteur_cellules": 5,
                              "taille_cellule": 1}, "obstacle_initial": None})
    monde.definir_poids((2, 1), 3)
    assert monde.cout_deplacement((0, 1), (4, 1)) == pytest.approx(6)
    assert monde.cout_deplacement((4, 1), (0, 1)) == pytest.approx(6)
    assert monde.cout_deplacement((1, 1), (2, 1)) == pytest.approx(2)
    assert monde.distance_euclidienne((0, 1), (4, 1)) == 4
    monde.definir_poids((2, 1), 1)
    assert monde.cout_deplacement((0, 1), (4, 1)) == 4
    with pytest.raises(ValueError):
        monde.definir_poids((2, 1), .5)


@pytest.mark.parametrize("planificateur", [astar, thetastar])
def test_planificateur_evite_raccourci_cher(planificateur):
    """Purpose: Verifier qu'une bande chere est contournee meme en ligne de vue.
    Inputs: planificateur (module), A* ou Theta*. Outputs: None; assertions.
    """
    monde = World({"grille": {"largeur_cellules": 9, "hauteur_cellules": 9,
                              "taille_cellule": 1}, "obstacle_initial": None})
    for x in range(2, 7):
        monde.definir_poids((x, 4), 10)
    chemin = planificateur.planifier(monde, (0, 4), (8, 4)).chemin
    assert any(y != 4 for x, y in chemin)
    assert sum(monde.cout_deplacement(a, b) for a, b in zip(chemin, chemin[1:])) < 53


def test_normale_demi_plan():
    """Purpose: Verifier le produit scalaire lateral pour axes horizontaux/verticaux.
    Inputs: None. Outputs: None; assertions.
    """
    assert normale_preferee(DEPART, BUT, HAUT) == HAUT
    assert normale_preferee(DEPART, BUT, BAS) == BAS
    assert normale_preferee(DEPART, BUT, (1, 0)) is None
    assert normale_preferee(DEPART, DEPART, HAUT) is None
    assert normale_preferee((0, 0), (0, 5), (1, 0)) == (1, 0)


@pytest.mark.parametrize("direction,signe", [(HAUT, 1), (BAS, -1)])
def test_contournement_et_obstacle(direction, signe, projet_cfg, turtlesim_cfg):
    """Purpose: Verifier le cote choisi et l'occupation infranchissable.
    Inputs: direction (tuple), signe (int), projet_cfg/turtlesim_cfg (dict).
    Outputs: None; assertions de geometrie et de collision sur la grille.
    """
    obstacle_cfg = section("devoir2")["obstacle"]
    monde = construire_monde(DEPART, BUT, OBSTACLE, turtlesim_cfg, obstacle_cfg,
                             projet_cfg, direction)
    assert monde.est_occupee(monde.vers_cellule(OBSTACLE))
    chemin = thetastar.planifier(monde, monde.vers_cellule(DEPART), monde.vers_cellule(BUT)).chemin
    assert any(signe * (monde.vers_unites(c)[1] - OBSTACLE[1]) > .8 for c in chemin)
    assert all(not monde.est_occupee(c) for c in chemin)
    assert all(monde.ligne_de_vue_libre(a,b) for a,b in zip(chemin,chemin[1:]))


def test_disparition_et_inversion_immediates(projet_cfg, turtlesim_cfg):
    """Purpose: Verifier la replanification sans attente au changement de geste.
    Inputs: projet_cfg, turtlesim_cfg (dict), fixtures. Outputs: None; assertions.
    """
    obstacle_cfg = section("devoir2")["obstacle"]
    s = SuiveurChemin(projet_cfg, turtlesim_cfg, obstacle_cfg)
    s.prochain_point(DEPART, BUT, OBSTACLE, 0, HAUT)
    haut = s.points.copy()
    s.prochain_point(DEPART, BUT, OBSTACLE, .01, BAS)
    assert s.points != haut and s.dernier_calcul == .01
    s.prochain_point(DEPART, BUT, OBSTACLE, .02, None)
    assert s.dernier_calcul == .02
    assert s.points == calculer_trajectoire(DEPART, BUT, OBSTACLE, turtlesim_cfg,
        obstacle_cfg, projet_cfg["planificateur_defaut"], projet_cfg)
    s.reset()
    assert s.points == [] and s.but_precedent is None


@pytest.mark.parametrize("depart,but,obstacle,attendu", [
    ((2, 5), (9, 5), (5.5, 5), True),
    ((2, 5), (9, 5), (5.5, 10), True),  # bande infinie lateralement
    ((2, 5), (9, 5), (2, 8), True),     # limite cote tortue
    ((2, 5), (9, 5), (9, 8), True),     # limite cote cible
    ((2, 5), (9, 5), (1.9, 5), False),
    ((2, 5), (9, 5), (9.1, 5), False),
    ((9, 5), (2, 5), (5.5, 5), True),  # axe inverse
    ((9, 5), (2, 5), (9.1, 5), False),
    ((5, 2), (5, 9), (8, 5), True),    # axe vertical
    ((5, 2), (5, 9), (8, 1), False),
    ((2, 2), (6, 6), (1, 5), True),    # axe oblique
    ((2, 2), (6, 6), (1, 3), True),    # limite oblique depart
    ((2, 2), (6, 6), (5, 7), True),    # limite oblique but
    ((2, 2), (6, 6), (1, 2), False),
    ((2, 2), (6, 6), (7, 6), False),
    ((2, 2), (2, 2), (2, 2), False),   # axe nul
])
def test_bande_perpendiculaire(depart, but, obstacle, attendu):
    """Purpose: Verifier les projections pour les axes et limites de la bande.
    Inputs: depart, but, obstacle (tuple), positions; attendu (bool), appartenance.
    Outputs: None; assertion geometrique.
    """
    assert obstacle_entre_depart_et_but(depart, but, obstacle) is attendu


@pytest.mark.parametrize("depart,but,obstacle", [
    ((5.6, 7), (9, 7), OBSTACLE),       # deja franchi
    ((2, 7), (5.4, 7), OBSTACLE),       # au-dela de la cible
    ((5.6, 7), (5.6, 7), OBSTACLE),     # depart confondu avec cible
])
def test_hors_bande_poids_unitaires_et_obstacle_conserve(
        depart, but, obstacle, projet_cfg, turtlesim_cfg):
    """Purpose: Verifier tous les poids neutres et l'occupation inchangee hors bande.
    Inputs: depart, but, obstacle (tuple), positions; projet_cfg, turtlesim_cfg
        (dict), fixtures. Outputs: None; assertions sur les couts et l'occupation.
    """
    obstacle_cfg = section("devoir2")["obstacle"]
    args = (depart, but, obstacle, turtlesim_cfg, obstacle_cfg, projet_cfg)
    monde = construire_monde(*args, HAUT)
    neutre = construire_monde(*args)
    assert monde.est_occupee(monde.vers_cellule(obstacle))
    for x in range(monde.largeur_cellules):
        for y in range(monde.hauteur_cellules):
            a = (x, y)
            assert monde.est_occupee(a) == neutre.est_occupee(a)
            for b in monde.voisins_potentiels(a):
                assert monde.cout_deplacement(a, b) == monde.distance_euclidienne(a, b)


@pytest.mark.parametrize("avant,apres", [
    (((5.4, 7), (9, 7), OBSTACLE), ((5.6, 7), (9, 7), OBSTACLE)),
    (((2, 7), (5.6, 7), OBSTACLE), ((2, 7), (5.4, 7), OBSTACLE)),
    (((2, 7), (9, 7), (2.05, 5)), ((2, 7), (9, 7), (1.95, 5))),
])
def test_sortie_et_retour_bande_immediats(avant, apres, projet_cfg, turtlesim_cfg):
    """Purpose: Prouver la replanification sans delai malgre un pouce maintenu.
    Details: Chaque mouvement est inferieur au seuil normal de replanification.
    Inputs: avant, apres (tuple), poses de depart, but et obstacle de part et d'autre
        d'une limite; projet_cfg, turtlesim_cfg (dict), fixtures.
    Outputs: None; assertions sur la date, la preference et le chemin neutre.
    """
    obstacle_cfg = section("devoir2")["obstacle"]
    s = SuiveurChemin(projet_cfg, turtlesim_cfg, obstacle_cfg)
    s.prochain_point(*avant, 0, HAUT)
    assert s.erreur is None and s.direction_precedente == HAUT
    s.prochain_point(*apres, .01, HAUT)
    assert s.dernier_calcul == .01 and s.direction_precedente is None
    assert s.erreur is None
    assert s.points == calculer_trajectoire(*apres, turtlesim_cfg, obstacle_cfg,
        projet_cfg["planificateur_defaut"], projet_cfg)
    s.prochain_point(*apres, .02, BAS)
    s.prochain_point(*apres, .03, None)
    assert s.dernier_calcul == .01  # gestes ignores hors bande
    s.prochain_point(*avant, .04, HAUT)
    assert s.dernier_calcul == .04 and s.direction_precedente == HAUT
    assert s.erreur is None
    assert s.points == calculer_trajectoire(*avant, turtlesim_cfg, obstacle_cfg,
        projet_cfg["planificateur_defaut"], projet_cfg, HAUT)


def test_poids_un_neutralise_preference(projet_cfg, turtlesim_cfg):
    """Purpose: Prouver la neutralisation par le poids configure a un.
    Inputs: projet_cfg, turtlesim_cfg (dict), fixtures. Outputs: None; assertions.
    """
    projet_cfg["poids_demi_plan_oppose_ratio"] = 1
    args = (DEPART, BUT, OBSTACLE, turtlesim_cfg, section("devoir2")["obstacle"],
            projet_cfg["planificateur_defaut"], projet_cfg)
    assert calculer_trajectoire(*args, HAUT) == calculer_trajectoire(*args, None)


def test_cle_manquante(projet_cfg, turtlesim_cfg):
    """Purpose: Verifier le diagnostic de configuration obligatoire.
    Inputs: projet_cfg, turtlesim_cfg (dict), fixtures. Outputs: None; assertions.
    """
    del projet_cfg["poids_demi_plan_oppose_ratio"]
    with pytest.raises(KeyError, match=r"poids_demi_plan_oppose_ratio.*ihr_config.json"):
        SuiveurChemin(projet_cfg, turtlesim_cfg, section("devoir2")["obstacle"])


@pytest.mark.parametrize("modalite", ["objet", "voix", "clavier"])
def test_securite_et_voix(modalite):
    """Purpose: Verifier arret automatique sans cible, mouvements manuels et priorite aux gestes.
    Inputs: modalite (str), source de mouvement. Outputs: None; assertions.
    """
    mouvement = Arbitrage(Twist(1, .2), modalite, "test")
    assert appliquer_securite(mouvement, False).twist == (Twist() if modalite == "objet" else mouvement.twist)
    assert appliquer_securite(mouvement, True) == mouvement
    assert appliquer_securite(mouvement, True, Geste(PREFERENCE, Twist(), direction=HAUT)) == mouvement
    for geste in (Geste(PAUSE, Twist()), Geste(ARRET, Twist(), urgence=True)):
        assert appliquer_securite(mouvement, True, geste).twist == Twist()


@pytest.mark.parametrize("urgence_clavier", [False, True])
def test_boucle_projet_reagit_aux_trames(monkeypatch, urgence_clavier):
    """Purpose: Executer la vraie boucle avec camera, mains, YOLO et ROS simules.
    Inputs: monkeypatch (fixture pytest), remplacements temporaires;
        urgence_clavier (bool), source du STOP (clavier ou paume).
    Outputs: None; assertions sur les vitesses et le silence continu avant reprise.
    """
    from argparse import Namespace
    from types import SimpleNamespace
    from unittest.mock import Mock
    import cv2
    import fabrique_mains as fm
    import projet_turtle as projet
    from ihr_ros.backends.base import Pose

    frame = SimpleNamespace(shape=(480, 480, 3))
    camera = Mock()
    camera.isOpened.return_value = True
    camera.read.return_value = (True, frame)
    monkeypatch.setattr(cv2, "VideoCapture", lambda source: camera)
    # Horloge injectee : une seconde par trame, sans attente reelle.
    monkeypatch.setattr(projet, "time", SimpleNamespace(monotonic=lambda: float(camera.read.call_count)))
    mains = Mock()
    mains.process.side_effect = [
        [SimpleNamespace(landmarks=fm.main_pouce_leve())], [], [],
        [SimpleNamespace(landmarks=fm.main_poing_ferme())],
        [] if urgence_clavier else [SimpleNamespace(landmarks=fm.main_ouverte())],
        [SimpleNamespace(landmarks=fm.main_poing_ferme())], [], [], [],
        [SimpleNamespace(landmarks=fm.main_pouce_leve())], [], [], [], [], [],
    ]
    monkeypatch.setattr(projet, "HandTracker", lambda **kw: mains)
    monkeypatch.setattr(projet, "hand_connections", lambda: [])
    detection = SimpleNamespace(centre_turtlesim=BUT, classe="test")
    objets = Mock()
    objets.suivre.side_effect = [detection, detection, None, detection, detection, None,
                                 detection, None, detection, None, None, None, None, None,
                                 detection]
    monkeypatch.setattr(projet, "ObjectTracker", lambda *a, **kw: objets)
    turtle = Mock()
    turtle.is_real_ros2 = True
    turtle.pose.return_value = Pose(*DEPART, 0)
    turtle.backend.pose_received.return_value = True
    turtle.backend.obstacle_pose.return_value = OBSTACLE
    monkeypatch.setattr(projet, "open_turtle", lambda *a, **kw: turtle)
    class EntreesFactices:
        """Canal de STOP clavier pour la variante sans paume."""
        def __init__(self, mode, phrases, cfg, boite, clavier_terminal=False):
            """Purpose: Conserver le canal. Inputs: mode, phrases, cfg, boite, clavier_terminal,
            arguments de EntreesProjet. Outputs: None.
            """
            self.boite = boite
            self.erreurs, self.fils = [], {}

        def pump(self):
            """Purpose: Injecter un STOP avant la cinquieme image. Inputs: None. Outputs: None."""
            if camera.read.call_count == 4:
                self.boite.arreter(projet.SOURCES_MANUELLES[1], projet.time.monotonic())

        def fermer(self):
            """Purpose: Terminer la simulation. Inputs: None. Outputs: None."""

    monkeypatch.setattr(projet, "EntreesProjet", EntreesFactices)
    args = Namespace(source="video-factice", camera_index=None, classes=None,
                     toutes_classes=False, backend="ros2", no_window=True,
                     no_voice=urgence_clavier, no_input=not urgence_clavier, keyboard_terminal=False,
                     input=None, phrases=None, headless=True, max_frames=15)
    resume = projet.run(args)
    commandes = [Twist(c.kwargs["linear"], c.kwargs["angular"])
                 for c in turtle.drive.call_args_list]
    assert resume["trames"] == len(commandes) == 15
    assert commandes[0].angular_z > 0  # pouce haut
    assert commandes[1].angular_z < 0  # preference retiree, chemin neutre
    assert commandes[2].angular_z < 0  # perte breve, cible memorisee
    assert commandes[3:14] == [Twist()] * 11  # pause, STOP, jitter, pouce puis silence
    assert commandes[14] != Twist()  # nouvelle cible apres silence complet
