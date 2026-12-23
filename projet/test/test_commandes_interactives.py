"""Contrats de la nouvelle orchestration; aucune inference ni ROS2 reel."""
from argparse import Namespace
from math import cos, sin, hypot
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from arbiter import (Arbitrage, OBJET, VOIX, CLAVIER, GESTE, AUCUNE,
                     PRIORITE_OBJET, PRIORITE_VOIX, PREFERENCES, STOP, REPRISE,
                     arbitrer_projet)
from commandes_projet import BoiteCommandes, CommandesProjet, direction_preference
from dialogue_projet import Dialogue, FilDialogue, Phrase, reglages_interpreteur
from ihr_ros.backends.base import Pose, Twist
from ihr_ros.config import section
from state_machine import Plan, action_depuis_config
from llm_interpreter import Interpretation, LlmInterpreter


@pytest.fixture
def catalogue(projet_cfg):
    """Purpose: Charger le catalogue de test. Inputs: projet_cfg (dict).
    Outputs: dict, configuration interpreteur isolee.
    """
    return reglages_interpreteur(section("devoir2"), projet_cfg)


def plan(cfg, *noms):
    """Purpose: Fabriquer un plan Dev2 sans LLM. Inputs: cfg (dict), noms (str).
    Outputs: Plan, actions par defaut du catalogue.
    """
    return Plan(tuple(action_depuis_config(n, cfg["actions"], bornes=cfg["bornes"]) for n in noms))


@pytest.fixture
def etat(projet_cfg, turtlesim_cfg):
    """Purpose: Construire canal et controleur. Inputs: fixtures JSON.
    Outputs: tuple de BoiteCommandes et CommandesProjet.
    """
    return (BoiteCommandes(projet_cfg), CommandesProjet(projet_cfg, turtlesim_cfg, section("devoir2")["obstacle"]))


@pytest.mark.parametrize("mode,objet,voix,clavier,pouce,attendu", [
    (PRIORITE_OBJET, True, True, True, False, OBJET),
    (PRIORITE_VOIX, True, True, True, False, VOIX),
    (PRIORITE_VOIX, True, False, True, False, CLAVIER),
    (PRIORITE_OBJET, False, True, True, False, VOIX),
    (PRIORITE_OBJET, False, False, True, False, CLAVIER),
    (PRIORITE_VOIX, True, True, True, True, VOIX),
    (PRIORITE_VOIX, True, False, True, True, CLAVIER),
    (PRIORITE_VOIX, True, False, False, True, GESTE),
    (PRIORITE_OBJET, True, True, True, True, GESTE),
    (PRIORITE_VOIX, False, True, False, True, VOIX),
    (PRIORITE_VOIX, False, False, False, False, AUCUNE),
])
def test_arbitrage_modes_et_securite(mode, objet, voix, clavier, pouce, attendu):
    """Purpose: Prouver les deux ordres et le verrou prioritaire. Inputs: modes,
    disponibilites, geste, source attendue (fixture parametree). Outputs: None.
    """
    o = Arbitrage(Twist(1), OBJET, "objet") if objet else None
    m = {s: Arbitrage(Twist(2), s, s) for s, actif in ((VOIX, voix), (CLAVIER, clavier)) if actif}
    assert arbitrer_projet(mode, o, m, pouce, None).modalite == attendu
    for source in (GESTE, VOIX, CLAVIER):
        decision = arbitrer_projet(mode, o, m, pouce, Arbitrage(Twist(1), source, "securite"))
        assert decision.twist == Twist() and decision.modalite == source


def test_stop_vide_pile_et_invalide_dialogues(etat, catalogue):
    """Purpose: Verifier la purge de toutes les sources, y compris un resultat ancien.
    Inputs: etat, catalogue (fixtures). Outputs: None.
    """
    boite, c = etat
    ancien = boite.jeton()
    boite.publier(VOIX, plan(catalogue, "avancer", "tourner"), 0, ancien)
    c.synchroniser(boite)
    c.candidates(Pose(2, 2, 0), (8, 8), .1, VOIX, None, 0)
    # Une publication encore en transit doit aussi etre purgee par STOP.
    boite.publier(CLAVIER, plan(catalogue, "reculer"), .1, ancien)
    assert c.actifs and c.files[VOIX] and boite.plans
    assert boite.arreter(CLAVIER, 1)
    assert not boite.publier(VOIX, plan(catalogue, "avancer"), 1.1, ancien)
    c.synchroniser(boite)
    assert not c.actifs and not any(c.files.values()) and not c.disponibles()
    for t in (1, 1.1, 2.999, 3.999):
        boite.observer_stimuli(t, False)
        assert boite.securite(t).twist == Twist()
    boite.observer_stimuli(4, False)
    assert boite.securite(4) is None
    assert not c.disponibles()


def test_cooldown_rearme_par_yolo_intermittent_et_commandes(etat, catalogue):
    """Purpose: Exiger un silence continu malgre le jitter et les nouvelles commandes.
    Inputs: etat, catalogue (fixtures). Outputs: None.
    """
    boite, c = etat
    boite.arreter(VOIX, 10)
    for i in range(100):
        t = 10 + i / 10
        objet = Arbitrage(Twist(1), OBJET, "yolo") if i % 2 else None
        boite.observer_stimuli(t, objet is not None)
        assert arbitrer_projet(c.mode, objet, {}, False, boite.securite(t)).twist == Twist()
    boite.observer_stimuli(20, False)
    assert boite.jusque == 23
    assert not boite.publier(CLAVIER, plan(catalogue, "avancer"), 22, boite.jeton())
    boite.observer_stimuli(22.1, False)
    assert boite.jusque == pytest.approx(25.1)
    boite.observer_stimuli(25, False)
    assert boite.securite(25) is not None
    boite.observer_stimuli(25.2, False)
    assert boite.securite(25.2) is None
    assert not boite.relever()[1]


@pytest.mark.parametrize("source", [VOIX, CLAVIER])
def test_pile_et_confirmations_purgees_pendant_pause_apres_urgence(source, etat, catalogue):
    """Purpose: Interdire les plans et preferences apres paume puis poing ferme.
    Inputs: source, etat, catalogue (fixtures). Outputs: None.
    """
    boite, c = etat
    ancien = boite.jeton()
    boite.publier(VOIX, plan(catalogue, "avancer", "tourner"), 0, ancien)
    boite.publier(CLAVIER, plan(catalogue, "reculer"), 0, ancien)
    c.synchroniser(boite)
    c.candidates(Pose(2, 2, 0), (8, 8), .1, VOIX, None, 0)
    c.directive(PREFERENCES[0])
    boite.observer_geste(1, True, False)
    c.synchroniser(boite)
    assert boite.jeton() != ancien and not c.disponibles() and c.preference is None
    boite.observer_geste(2, False, True)
    dialogue = Dialogue(source, catalogue, boite)
    for texte in ("prends à gauche", "oui", "oui"):
        dialogue.traiter(Phrase(texte, boite.jeton()), lambda: 3)
        assert dialogue.plan is None
    assert not boite.publier(source, plan(catalogue, "avancer"), 4, boite.jeton())
    assert not boite.publier(source, plan(catalogue, REPRISE), 5, boite.jeton())
    boite.observer_stimuli(10, False)
    c.synchroniser(boite)
    assert boite.securite(10) is not None and not c.disponibles() and c.preference is None
    bloque = boite.jeton()
    boite.observer_geste(11, False, False)
    boite.observer_stimuli(11, False)
    boite.observer_stimuli(14, False)
    assert boite.securite(14) is None
    assert not boite.publier(source, plan(catalogue, "avancer"), 14, bloque)
    c.synchroniser(boite)
    assert not c.disponibles() and c.preference is None


def test_cooldown_ne_se_libere_pas_avant_observation_et_camera_invalide(etat):
    """Purpose: Ne pas liberer sur une consultation ou une absence de trame.
    Inputs: etat (fixture). Outputs: None.
    """
    boite, _ = etat
    boite.arreter(CLAVIER, 0)
    assert boite.securite(10) is not None
    boite.observer_stimuli(10, False)
    boite.signaler_stimulus(12)  # trame invalide
    boite.observer_stimuli(20, False)
    assert boite.securite(22.9) is not None
    boite.observer_stimuli(23, False)
    assert boite.securite(23) is None


def test_texte_non_confirme_interrompt_le_silence(etat, catalogue):
    """Purpose: Relancer le silence des la saisie et refuser les confirmations de mouvement.
    Inputs: etat, catalogue (fixtures). Outputs: None.
    """
    boite, _ = etat
    boite.arreter(CLAVIER, 0)
    boite.observer_stimuli(1, False)
    dialogue = Dialogue(CLAVIER, catalogue, boite)
    dialogue.traiter(Phrase("prends à gauche", boite.jeton()), lambda: 3)
    assert dialogue.plan is None and not boite.silence_en_cours
    boite.observer_stimuli(4, False)
    boite.observer_stimuli(6, False)
    assert boite.securite(6) is not None
    boite.observer_stimuli(7, False)
    assert boite.securite(7) is None


def test_detection_a_echeance_prioritaire_sur_deblocage(etat, catalogue):
    """Purpose: Refuser la reprise automatique si le telephone revient a l'echeance.
    Inputs: etat, catalogue (fixtures). Outputs: None; reprise explicite encore possible.
    """
    boite, c = etat
    boite.arreter(CLAVIER, 0)
    boite.observer_stimuli(1, False)
    boite.observer_stimuli(4, True)
    assert boite.securite(4) is not None
    assert boite.publier(VOIX, plan(catalogue, REPRISE), 4, boite.jeton())
    c.synchroniser(boite)
    assert boite.securite(4) is None and not c.disponibles()


def test_reprise_anticipee_et_pas_de_rejeu(etat, catalogue):
    """Purpose: Liberer le verrou sans restaurer le plan annule.
    Inputs: etat, catalogue (fixtures). Outputs: None.
    """
    boite, c = etat
    boite.publier(VOIX, plan(catalogue, "avancer"), 0, boite.jeton())
    boite.arreter(VOIX, 1)
    assert boite.publier(CLAVIER, plan(catalogue, REPRISE), 1.2, boite.jeton())
    assert boite.securite(1.2) is None
    c.synchroniser(boite)
    assert not c.disponibles()


@pytest.mark.parametrize("source", [VOIX, CLAVIER])
def test_meme_dialogue_et_deux_confirmations(source, etat, catalogue):
    """Purpose: Verifier les deux confirmations et les directives normalisees.
    Inputs: source (str), etat, catalogue (fixtures). Outputs: None.
    """
    boite, c = etat
    d = Dialogue(source, catalogue, boite)
    d.traiter(Phrase("Donne la priorité à l'objet !", boite.jeton(), True), lambda: 0)
    assert not boite.relever()[1]
    for texte in ("Donne la priorité à voix !", "oui", "oui"):
        d.traiter(Phrase(texte, boite.jeton()), lambda: 0)
    c.synchroniser(boite)
    assert c.mode == PRIORITE_VOIX
    d.traiter(Phrase("Prends à gauche", boite.jeton()), lambda: 1)
    d.traiter(Phrase("non", boite.jeton()), lambda: 1)
    assert not boite.relever()[1]


def test_stop_partiel_et_stop_interprete_sans_confirmation(etat, catalogue):
    """Purpose: Arreter sur transcription progressive et interpretation semantique.
    Inputs: etat, catalogue (fixtures). Outputs: None.
    """
    boite, _ = etat
    modele = Mock()
    modele.interpreter.return_value = Interpretation(plan(catalogue, "avancer", STOP), "", 1)
    d = Dialogue(VOIX, catalogue, boite, fabrique=lambda cfg: modele)
    auto = Mock()
    d.traiter(Phrase("STOP !", boite.jeton(), True, auto), lambda: 1)
    auto.assert_called_once()
    assert boite.securite(1).twist == Twist() and not modele.interpreter.called
    boite.observer_stimuli(1, False)
    boite.observer_stimuli(4, False)
    assert boite.securite(4) is None
    d.traiter(Phrase("cesse tout mouvement", boite.jeton(), True, auto), lambda: 5)
    assert modele.interpreter.called and boite.securite(5).twist == Twist()
    assert auto.call_count == 2
    assert not boite.relever()[1]


def test_stop_litteral_pendant_appel_llm(etat, catalogue):
    """Purpose: Prouver que la lecture STOP ne depend pas de la fin d'une inference.
    Inputs: etat, catalogue (fixtures). Outputs: None; travailleur synchronise.
    """
    boite, _ = etat
    commence, liberer = Event(), Event()
    def interpreter(texte, historique=""):
        """Purpose: Simuler une inference lente. Inputs: texte, historique (str).
        Outputs: Interpretation; timeout de test seulement.
        """
        commence.set()
        assert liberer.wait(2)
        return Interpretation(plan(catalogue, "avancer"), "", 1)
    faux = SimpleNamespace(interpreter=interpreter)
    fil = FilDialogue(Dialogue(CLAVIER, catalogue, boite, fabrique=lambda cfg: faux))
    fil.start()
    try:
        ancien = boite.jeton()
        fil.envoyer(Phrase("avance de deux metres", ancien))
        assert commence.wait(2)
        fil.envoyer(Phrase("stop", ancien))
        assert boite.jeton() != ancien and boite.jusque is not None
        liberer.set()
    finally:
        liberer.set()
        fil.fermer()
        fil.join(2)
    assert not fil.is_alive() and not boite.relever()[1]


def test_catalogue_etendu_compatible_schema_dev2(catalogue):
    """Purpose: Verifier la vraie construction de schema du Dev2 sans serveur Ollama.
    Inputs: catalogue (dict), fixture. Outputs: None.
    """
    llm = LlmInterpreter(catalogue, client=Mock())
    noms = llm.schema["properties"]["action"]["enum"]
    assert all(n in noms for n in (*PREFERENCES, PRIORITE_OBJET, PRIORITE_VOIX, STOP, REPRISE, "sequence"))
    assert "contourner_gauche" not in section("devoir2")["actions"]


def test_preferences_et_franchissement(etat, catalogue):
    """Purpose: Prouver la conversion dans les reperes absolu/relatif et la fin.
    Inputs: etat, catalogue (fixtures). Outputs: None.
    """
    boite, c = etat
    gauche, droite, haut, bas = PREFERENCES
    assert direction_preference(gauche, (2, 2), (4, 2)) == (0, 2)
    assert direction_preference(droite, (2, 2), (2, 4)) == (2, 0)
    assert direction_preference(haut, (2, 2), (2, 4)) == (0, 1)
    assert direction_preference(bas, (2, 2), (2, 4)) == (0, -1)
    boite.publier(VOIX, plan(catalogue, gauche), 0, boite.jeton())
    c.synchroniser(boite)
    assert c.direction((2, 2), (9, 2), (5, 2), None) == (0, 3)
    assert c.direction((6, 2), (9, 2), (5, 2), None) is None and c.preference is None
    c.directive(gauche)
    assert c.direction((2, 2), (9, 2), (5, 2), (0, -1)) == (0, -1)
    assert c.direction((2, 2), (9, 2), (5, 2), None) is None


def test_sequence_mesuree_et_suspendue(etat, catalogue):
    """Purpose: Conserver le but absolu pendant une suspension, puis tourner a l'arrivee.
    Inputs: etat, catalogue (fixtures). Outputs: None.
    """
    boite, c = etat
    boite.publier(VOIX, plan(catalogue, PRIORITE_VOIX, "avancer", "tourner"), 0, boite.jeton())
    c.synchroniser(boite)
    assert c.mode == PRIORITE_VOIX
    pose = Pose(2, 2, 0)
    c.observer_pose(pose)
    assert c.candidates(pose, (9, 9), .1, VOIX, None, 0)[VOIX].twist.linear_x > 0
    actif = c.actifs[VOIX]
    assert actif.but == (4, 2)
    c.suspendre_routes(None)
    pose = Pose(5, 2, 0)  # Pose modifiee pendant une suspension sans nouvel objectif.
    c.observer_pose(pose)
    decision = c.candidates(pose, (9, 9), .1, VOIX, None, 1)[VOIX]
    assert c.actifs[VOIX].but == (4, 2)
    assert decision.twist.linear_x == 0 and decision.twist.angular_z != 0
    assert c.candidates(Pose(4, 2, 0), (9, 9), .1, VOIX, None, 2)[VOIX].twist == Twist()
    assert c.candidates(Pose(4, 2, 0), (9, 9), .1, VOIX, None, 2.1)[VOIX].twist.angular_z > 0


@pytest.mark.parametrize("source", [VOIX, CLAVIER])
@pytest.mark.parametrize("nom", ["avancer", "reculer"])
def test_translation_contourne_sans_preference(etat, catalogue, source, nom):
    """Purpose: Atteindre le but d'une translation bloquee en suivant Theta* neutre.
    Inputs: etat, catalogue (fixtures), source et nom (str). Outputs: None.
    """
    boite, c = etat
    pose = Pose(2 if nom == "avancer" else 5, 5, 0)
    obstacle = (3.5, 5)
    but = (5, 5) if nom == "avancer" else (2, 5)
    action = action_depuis_config(nom, catalogue["actions"], {"distance_m": 3}, catalogue["bornes"])
    boite.publier(source, Plan((action,)), 0, boite.jeton())
    c.synchroniser(boite)
    distance = 0
    periode = .1
    for i in range(1500):
        decision = c.candidates(pose, obstacle, periode, source, None, i * periode)[source]
        if not c.disponibles():
            assert decision.twist == Twist()
            break
        assert c.actifs[source].but == pytest.approx(but)
        assert c.actifs[source].suiveur.direction_precedente is None
        twist = decision.twist
        assert twist.linear_x >= 0 if nom == "avancer" else twist.linear_x <= 0
        pas = twist.linear_x * periode
        pose = Pose(pose.x + pas*cos(pose.theta), pose.y + pas*sin(pose.theta),
                    pose.theta + twist.angular_z*periode)
        assert hypot(pose.x-obstacle[0], pose.y-obstacle[1]) > c.rayon
        distance += abs(pas)
    else:
        pytest.fail("Le but manuel n'a pas ete atteint dans la simulation bornee")
    assert hypot(pose.x-but[0], pose.y-but[1]) < c.cfg["tolerance_point_unites"]
    assert distance > action.distance_m


@pytest.mark.parametrize("nom,signe", [("avancer", 1), ("reculer", -1)])
def test_translation_directe_libre(etat, catalogue, nom, signe):
    """Purpose: Ne pas introduire un crochet vers le centre de cellule si le segment est libre.
    Inputs: etat, catalogue (fixtures), nom (str), signe (int). Outputs: None.
    """
    boite, c = etat
    pose = Pose(5, 5, 0)
    action = action_depuis_config(nom, catalogue["actions"], {"distance_m": 3}, catalogue["bornes"])
    boite.publier(CLAVIER, Plan((action,)), 0, boite.jeton())
    c.synchroniser(boite)
    decision = c.candidates(pose, (9, 9), .1, CLAVIER, None, 0)[CLAVIER]
    actif = c.actifs[CLAVIER]
    assert actif.but == (5 + signe*3, 5)
    assert actif.suiveur.points == [actif.but]
    assert signe * decision.twist.linear_x > 0
    assert decision.twist.angular_z == pytest.approx(0)


@pytest.mark.parametrize("obstacle,pose", [((5, 5), Pose(2, 5, 0)),
                                          ((3.5, 5), Pose(10, 5, 0))])
def test_translation_but_inaccessible(etat, catalogue, obstacle, pose):
    """Purpose: Refuser le but occupe ou hors grille et annuler la sequence.
    Inputs: etat, catalogue (fixtures), obstacle (tuple), pose (Pose). Outputs: None.
    """
    boite, c = etat
    action = action_depuis_config("avancer", catalogue["actions"], {"distance_m": 3}, catalogue["bornes"])
    boite.publier(CLAVIER, Plan((action, *plan(catalogue, "tourner").etapes)), 0, boite.jeton())
    c.synchroniser(boite)
    decision = c.candidates(pose, obstacle, .1, CLAVIER, None, 0)[CLAVIER]
    assert decision.twist == Twist() and not c.disponibles()
    assert "impossible" in decision.motif


def test_translation_preferences_dynamiques(etat, catalogue):
    """Purpose: Replanifier un meme but selon une directive vocale puis le pouce.
    Inputs: etat, catalogue (fixtures). Outputs: None.
    """
    boite, c = etat
    pose, obstacle = Pose(2, 5, 0), (4.5, 5)
    action = action_depuis_config("avancer", catalogue["actions"], {"distance_m": 5}, catalogue["bornes"])
    boite.publier(CLAVIER, Plan((action,)), 0, boite.jeton())
    c.synchroniser(boite)
    c.candidates(pose, obstacle, .1, CLAVIER, None, 0)
    actif = c.actifs[CLAVIER]
    but = actif.but
    boite.publier(VOIX, plan(catalogue, PREFERENCES[2]), .1, boite.jeton())
    c.synchroniser(boite)
    assert c.candidates(pose, obstacle, .1, CLAVIER, None, .1)[CLAVIER].twist.angular_z > 0
    assert actif.suiveur.direction_precedente == (0, 1)
    assert actif.suiveur.dernier_calcul == .1
    assert c.candidates(pose, obstacle, .1, CLAVIER, (0, -1), .2)[CLAVIER].twist.angular_z < 0
    assert actif.suiveur.direction_precedente == (0, -1)
    assert actif.suiveur.dernier_calcul == .2
    c.candidates(pose, obstacle, .1, CLAVIER, None, .3)
    assert actif.suiveur.direction_precedente is None
    assert actif.but == but == (7, 5)
    c.candidates(Pose(6, 5, 0), obstacle, .1, CLAVIER, (0, 1), .4)
    assert actif.suiveur.direction_precedente is None  # obstacle franchi
    assert actif.but == but


def test_boucle_complete_modes_stop_et_gestes(monkeypatch, catalogue):
    """Purpose: Executer la vraie boucle sur des poses/trames fictives et plans confirmes.
    Inputs: monkeypatch, catalogue (fixtures). Outputs: None; vitesses observees.
    """
    import cv2
    import fabrique_mains as fm
    import projet_turtle as projet
    frame = SimpleNamespace(shape=(480, 480, 3))
    camera = Mock()
    camera.isOpened.return_value = True
    camera.read.return_value = (True, frame)
    monkeypatch.setattr(cv2, "VideoCapture", lambda source: camera)
    mains = Mock()
    mains.process.side_effect = [[], [], [], [SimpleNamespace(landmarks=fm.main_poing_ferme())],
                                 [], [], [], [], [], [SimpleNamespace(landmarks=fm.main_pouce_leve())]]
    monkeypatch.setattr(projet, "HandTracker", lambda **kw: mains)
    monkeypatch.setattr(projet, "hand_connections", lambda: [])
    detection = SimpleNamespace(centre_turtlesim=(9, 5), classe="test")
    objets = Mock()
    objets.suivre.side_effect = [detection, detection, None, detection, detection, None,
                                 detection, detection, detection, detection]
    monkeypatch.setattr(projet, "ObjectTracker", lambda *a, **kw: objets)
    turtle = Mock()
    turtle.is_real_ros2 = True
    turtle.pose.return_value = Pose(2, 5, 0)
    turtle.backend.pose_received.return_value = True
    turtle.backend.obstacle_pose.return_value = (5.5, 5)
    monkeypatch.setattr(projet, "open_turtle", lambda *a, **kw: turtle)
    class EntreesFactices:
        """Source de plans deja confirmes pour tester la boucle de decision."""
        def __init__(self, mode, phrases, cfg, boite, clavier_terminal=False):
            """Purpose: Initialiser la simulation. Inputs: mode, phrases, cfg, boite.
            Outputs: None.
            """
            self.boite, self.i = boite, 0
            self.erreurs, self.fils = [], {}
            boite.publier(VOIX, plan(catalogue, "avancer", "tourner"), 0, boite.jeton())
        def pump(self):
            """Purpose: Deposer les actions aux trames voulues. Inputs: None. Outputs: None."""
            import time
            t = time.monotonic()
            if self.i == 1:
                self.boite.publier(CLAVIER, plan(catalogue, PRIORITE_VOIX, "avancer", "tourner"), t, self.boite.jeton())
            elif self.i == 4:
                self.boite.arreter(CLAVIER, t)
            elif self.i == 7:
                self.boite.publier(VOIX, plan(catalogue, REPRISE), t, self.boite.jeton())
            elif self.i == 8:
                action = action_depuis_config("avancer", catalogue["actions"],
                                              {"distance_m": 5}, catalogue["bornes"])
                self.boite.publier(CLAVIER, Plan((action,)), t, self.boite.jeton())
            self.i += 1
        def fermer(self):
            """Purpose: Simuler la fermeture. Inputs: None. Outputs: None."""
    monkeypatch.setattr(projet, "EntreesProjet", EntreesFactices)
    args = Namespace(source="video-factice", camera_index=None, classes=None, toutes_classes=False,
                     backend="ros2", no_window=True, no_voice=False, no_input=False, keyboard_terminal=False, input=None, phrases=None,
                     headless=True, max_frames=10)
    resume = projet.run(args)
    vitesses = [Twist(c.kwargs["linear"], c.kwargs["angular"]) for c in turtle.drive.call_args_list]
    assert len(vitesses) == 10 and resume["mode_priorite"] == PRIORITE_VOIX
    assert vitesses[0].angular_z < 0  # YOLO prioritaire au debut
    assert vitesses[1].linear_x > 0 and vitesses[2].linear_x > 0
    assert vitesses[3:7] == [Twist()] * 4  # pause, puis STOP verrouille malgre jitter
    assert vitesses[7].angular_z < 0  # reprise, aucune ancienne action rejouee
    assert vitesses[8] != Twist()  # le but manuel est au-dela de l'obstacle
    assert vitesses[9].angular_z > 0  # le pouce guide ce but, sans redirection vers YOLO
    assert resume["commandes_manuelles"][-1] == (CLAVIER, "avancer (Theta*)")


def test_oui_avec_nouvelle_instruction_stop_ne_confirme_pas(etat, catalogue):
    """Purpose: Verifier que la presence du mot oui ne masque pas un ordre de securite.
    Inputs: etat, catalogue (fixtures). Outputs: None.
    """
    boite, _ = etat
    modele = Mock()
    modele.interpreter.return_value = Interpretation(plan(catalogue, STOP), "", 1)
    dialogue = Dialogue(CLAVIER, catalogue, boite, fabrique=lambda cfg: modele)
    dialogue.traiter(Phrase("prends à gauche", boite.jeton()), lambda: 0)
    dialogue.traiter(Phrase("oui c'est correct", boite.jeton()), lambda: 0)
    dialogue.traiter(Phrase("oui, cesse tout mouvement", boite.jeton()), lambda: 1)
    assert boite.securite(1) is not None and not boite.relever()[1]


@pytest.mark.parametrize("ancienne,nouvelle", [(VOIX, VOIX), (CLAVIER, CLAVIER),
                                                 (VOIX, CLAVIER), (CLAVIER, VOIX)])
def test_nouveau_plan_remplace_mouvement_et_sequence(etat, catalogue, ancienne, nouvelle):
    """Purpose: Prouver le remplacement entre sources sans perdre les etapes du nouveau plan.
    Inputs: etat, catalogue, ancienne, nouvelle (fixtures). Outputs: None.
    """
    boite, c = etat
    pose = Pose(2, 2, 0)
    obstacle = (8, 8)
    boite.publier(ancienne, plan(catalogue, "avancer", "tourner"), 0, boite.jeton())
    c.synchroniser(boite)
    c.candidates(pose, obstacle, .1, ancienne, None, 0)
    ancien = c.actifs[ancienne]
    assert c.files[ancienne]
    boite.publier(nouvelle, plan(catalogue, "tourner", "avancer"), .1, boite.jeton())
    c.synchroniser(boite)
    assert not c.actifs and set(c.disponibles()) == {nouvelle}
    assert [a.nom for a in c.files[nouvelle]] == ["tourner", "avancer"]
    assert c.candidates(pose, obstacle, .1, nouvelle, None, .1)[nouvelle].twist.angular_z != 0
    assert c.actifs[nouvelle] is not ancien


def test_plusieurs_plans_entre_trames_dernier_mouvement_gagne(etat, catalogue):
    """Purpose: Ne pas empiler des publications en attente de la prochaine trame.
    Inputs: etat, catalogue (fixtures). Outputs: None.
    """
    boite, c = etat
    boite.publier(VOIX, plan(catalogue, "avancer", "tourner"), 0, boite.jeton())
    boite.publier(CLAVIER, plan(catalogue, "reculer"), .1, boite.jeton())
    boite.publier(VOIX, plan(catalogue, PREFERENCES[2]), .2, boite.jeton())
    c.synchroniser(boite)
    assert set(c.disponibles()) == {CLAVIER}
    assert [a.nom for a in c.files[CLAVIER]] == ["reculer"]
    assert c.preference == PREFERENCES[2]


@pytest.mark.parametrize("ros2", [False, True])
@pytest.mark.parametrize("source", [VOIX, CLAVIER])
def test_yolo_remplace_plan_manuel_et_tolere_pertes_breves(monkeypatch, catalogue, ros2, source):
    """Purpose: Reproduire le telephone qui interrompt avance 5m puis disparait.
    Inputs: monkeypatch, catalogue, ros2, source (fixtures). Outputs: None; vitesses et journal.
    """
    import cv2
    import projet_turtle as projet
    camera = Mock()
    camera.isOpened.return_value = True
    camera.read.return_value = (True, SimpleNamespace(shape=(480, 480, 3)))
    monkeypatch.setattr(cv2, "VideoCapture", lambda source: camera)
    instants = [0, .1, .25, .4, .6, .8, 1.0, 1.7, 2.6, 2.7]
    monkeypatch.setattr(projet, "time", SimpleNamespace(
        monotonic=lambda: instants[max(0, camera.read.call_count - 1)]))
    mains = Mock()
    mains.process.return_value = []
    monkeypatch.setattr(projet, "HandTracker", lambda **kw: mains)
    monkeypatch.setattr(projet, "hand_connections", lambda: [])
    detection = SimpleNamespace(centre_turtlesim=(2, 9), classe="test")
    objets = Mock()
    objets.suivre.side_effect = [None, detection, None, detection, None, detection,
                                 None, None, None, None]
    monkeypatch.setattr(projet, "ObjectTracker", lambda *a, **kw: objets)
    turtle = Mock()
    turtle.is_real_ros2 = ros2
    turtle.pose.return_value = Pose(2, 5, 0)
    turtle.backend.pose_received.return_value = True
    turtle.backend.obstacle_pose.return_value = (8, 8)
    monkeypatch.setattr(projet, "open_turtle", lambda *a, **kw: turtle)

    class EntreesFactices:
        """Injecter un plan initial puis une nouvelle commande apres expiration YOLO."""
        def __init__(self, mode, phrases, cfg, boite, clavier_terminal=False):
            """Purpose: Initialiser le canal. Inputs: arguments EntreesProjet. Outputs: None."""
            self.boite = boite
            self.erreurs, self.fils = [], {}
            action = action_depuis_config("avancer", catalogue["actions"],
                                          {"distance_m": 5}, catalogue["bornes"])
            boite.publier(source, Plan((action, *plan(catalogue, "tourner").etapes)), 0, boite.jeton())

        def pump(self):
            """Purpose: Publier un nouveau plan a la derniere trame. Inputs: None. Outputs: None."""
            if camera.read.call_count == len(instants) - 1:
                self.boite.publier(source, plan(catalogue, "avancer"), instants[-1], self.boite.jeton())

        def fermer(self):
            """Purpose: Terminer la simulation. Inputs: None. Outputs: None."""

    monkeypatch.setattr(projet, "EntreesProjet", EntreesFactices)
    args = Namespace(source="video-factice", camera_index=None, classes=None,
                     toutes_classes=False, backend="ros2" if ros2 else "sim", no_window=True,
                     no_voice=True, no_input=False, keyboard_terminal=False, input=None,
                     phrases=None, headless=True, max_frames=len(instants))
    resume = projet.run(args)
    vitesses = [Twist(c.kwargs["linear"], c.kwargs["angular"])
                for c in turtle.drive.call_args_list]
    assert len(vitesses) == len(instants)
    assert vitesses[0].linear_x > 0
    assert all(v.angular_z > 0 for v in vitesses[1:8])
    assert vitesses[8] == Twist()  # perte durable : ni ancien avance 5m ni rotation en attente
    assert vitesses[9].linear_x > 0  # seule une commande neuve relance le robot
    assert [m for _, m, _ in resume["journal_arbitrage"]] == [source, OBJET, AUCUNE, source]
