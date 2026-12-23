"""Tests de contrat V3, moteur simule; pas de preuve de qualite du vrai Vega."""
from math import pi
from unittest.mock import Mock

import pytest

import pilote_laya as laya
from arbiter import CLAVIER, VOIX, OBJET, GESTE
from dialogue_projet import Phrase, reglages_interpreteur
from ihr_ros.backends.base import Pose, Twist


@pytest.mark.parametrize('texte, but, cap', [
    ('avance de 3m', (5, 2), None), ('avance de 2,5 mètres', (4.5, 2), None),
    ('avance de cinq mètres', (7, 2), None), ('recule de 3m', (-1, 2), None),
    ('tourne à gauche de 90 degrés', None, pi/2), ('tourne a droite de 90 degres', None, -pi/2),
    ('passe plutôt en haut', None, None),
])
def test_objectif_fixe(projet_cfg, texte, but, cap):
    """Purpose: Verifier les destinations explicites. Inputs: fixtures. Outputs: None."""
    b, c = laya.objectif_fixe(texte, Pose(2, 2, 0), projet_cfg['laya'])
    assert b == but
    assert c == pytest.approx(cap) if cap is not None else c is None


def test_journal_conflits_et_perte(projet_cfg, turtlesim_cfg):
    """Purpose: Conserver commandes contradictoires et retraits sans poses passees.
    Inputs: configurations de test. Outputs: None.
    """
    j = laya.JournalLaya(projet_cfg['laya'], projet_cfg)
    pose = Pose(2, 2, 0)
    j.ajouter(CLAVIER, 'avance de 5m', 1, pose)
    j.ajouter(VOIX, 'recule de 3m', 2, pose)
    j.observer((8, 8), (0, 1), 3)
    j.observer((8.01, 8), (0, 1), 4)
    assert len(j.entrees) == 4
    j.observer(None, None, 5)
    etat = j.etat(Pose(3, 4, 1), (5, 5), .8, turtlesim_cfg, 6)
    assert etat['robot'] == {'x': 3, 'y': 4, 'orientation_rad': 1}
    assert etat['cible_yolo'] is None and etat['pouce'] is None
    assert [e['source'] for e in etat['journal']] == [CLAVIER, VOIX, OBJET, GESTE, OBJET, GESTE]
    assert etat['journal'][0]['destination'] == (7, 2)
    assert not any('pose' in e for e in etat['journal'])
    assert etat['journal'][-1]['age_s'] == 1


def test_arrivee_et_pas_exploration(projet_cfg):
    """Purpose: Arreter une fois proche et retirer les commandes recouvertes.
    Inputs: projet_cfg (dict). Outputs: None.
    """
    j = laya.JournalLaya(projet_cfg['laya'], projet_cfg)
    pose = Pose(2, 2, 0)
    j.ajouter(VOIX, 'recule de 1m', 1, pose)
    j.ajouter(CLAVIER, 'avance de 3m', 2, pose)
    j.ajouter(VOIX, 'passe plutôt en haut', 3, pose)
    j.terminer(Pose(4.95, 2, 0))
    assert len(j.entrees) == 1 and not j.actif(Pose(4.95, 2, 0))
    j.observer((8, 8), None, 4)
    assert j.actif(pose)
    j.observer(None, None, 5)
    assert not j.actif(pose)


@pytest.mark.parametrize('source', [VOIX, CLAVIER])
@pytest.mark.parametrize('confirmer', [True, False])
def test_dialogue_brut_stop(projet_cfg, devoir2_cfg, source, confirmer):
    """Purpose: Publier sans Ollama, avec option confirmation; STOP purge sans validation.
    Inputs: configurations et modalite. Outputs: None.
    """
    boite = laya.BoiteLaya(projet_cfg)
    d = laya.DialogueLaya(source, reglages_interpreteur(devoir2_cfg, projet_cfg), boite, confirmer)
    d.traiter(Phrase('avance de 5m', boite.jeton(), True), lambda: 0)
    assert not boite.textes
    d.traiter(Phrase('avance de 5m', boite.jeton()), lambda: 1)
    if confirmer:
        assert not boite.textes
        d.traiter(Phrase('oui', boite.jeton()), lambda: 2)
    assert len(boite.textes) == 1 and d.interprete is None
    d.traiter(Phrase('stop', boite.jeton(), True), lambda: 3)
    assert not boite.textes and boite.securite(3) is not None
    d.traiter(Phrase('avance de 3m', boite.jeton()), lambda: 4)
    assert not boite.textes
    d.traiter(Phrase('reprends', boite.jeton()), lambda: 5)
    assert boite.securite(5) is None


@pytest.mark.parametrize('action', laya.ACTIONS)
def test_choix_modele(projet_cfg, action):
    """Purpose: Respecter les cinq choix documentes. Inputs: config, action. Outputs: None."""
    agent = Mock()
    agent.predict.return_value = {'answers': {'action': {'choice': action, 'abstain': True}}}
    assert laya.decider(agent, projet_cfg['laya'], {'test': True})[0] == action
    questions = agent.predict.call_args.args[1]
    assert set(questions['action']['criteria']) == set(laya.ACTIONS)


class FilImmediat:
    """Double synchrone de thread pour tests temporels reproductibles."""
    def __init__(self, target, args, daemon):
        """Purpose: Stocker appel. Inputs: target, args, daemon. Outputs: None."""
        self.target, self.args = target, args

    def start(self):
        """Purpose: Executer le travail. Inputs: None. Outputs: None."""
        self.target(*self.args)


@pytest.fixture
def pilote(monkeypatch, projet_cfg, turtlesim_cfg):
    """Purpose: Creer le pilote avec moteur et ROS simules. Inputs: fixtures.
    Outputs: tuple, pilote/canal/tortue/moteur/dimensions.
    """
    monkeypatch.setattr(laya, 'Thread', FilImmediat)
    monkeypatch.setattr(laya, 'Timer', Mock())
    b, turtle, agent = laya.BoiteLaya(projet_cfg), Mock(), Mock()
    agent.predict.return_value = {'answers': {'action': {'choice': laya.AVANCER}}}
    p = laya.PiloteLaya(agent, projet_cfg['laya'], projet_cfg, b, turtle, 30)
    return p, b, turtle, agent, turtlesim_cfg


def test_chevauchement_non_bloque(pilote):
    """Purpose: Ne pas bloquer l'action dangereuse en simulation. Inputs: pilote. Outputs: None."""
    p, b, turtle, agent, dimensions = pilote
    b.texte(CLAVIER, 'avance de 5m', 0, b.jeton())
    p.tick(Pose(2, 2, 0), (2.4, 2), .8, dimensions, None, None, 0, False, True)
    p.tick(Pose(2, 2, 0), (2.4, 2), .8, dimensions, None, None, .1, False, True)
    turtle.drive.assert_called_once_with(linear=.5, angular=0)
    assert p.collisions == 1
    p.expirer(p.ticket)
    assert p.action == laya.ATTENDRE
    turtle.stop.assert_called()


def test_stop_invalide_resultat(pilote):
    """Purpose: Ne jamais executer une inference anterieure au STOP. Inputs: pilote. Outputs: None."""
    p, b, turtle, agent, dimensions = pilote
    b.texte(CLAVIER, 'avance de 5m', 0, b.jeton())
    p.tick(Pose(2, 2, 0), (5, 5), .8, dimensions, None, None, 0, False, True)
    b.arreter(CLAVIER, .05)
    p.tick(Pose(2, 2, 0), (5, 5), .8, dimensions, (8, 8), None, .1, False, True)
    turtle.drive.assert_not_called()
    assert not p.journal.entrees
    for t in range(1, 10):
        b.observer_stimuli(t, t % 2 == 0)
        assert b.securite(t) is not None


def test_pause_invalide_resultat(pilote):
    """Purpose: Invalider une inference pendant une pause. Inputs: pilote. Outputs: None."""
    p, b, turtle, agent, dimensions = pilote
    b.texte(CLAVIER, 'avance de 5m', 0, b.jeton())
    p.tick(Pose(2, 2, 0), (5, 5), .8, dimensions, None, None, 0, False, True)
    b.observer_geste(.05, False, True)
    p.tick(Pose(2, 2, 0), (5, 5), .8, dimensions, None, None, .1, True, True)
    turtle.drive.assert_not_called()
    assert p.journal.entrees


def test_nouvelle_commande_invalide_reponse(pilote):
    """Purpose: Ne pas publier un choix calcule avant une nouvelle instruction.
    Inputs: pilote. Outputs: None.
    """
    p, b, turtle, agent, dimensions = pilote
    b.texte(CLAVIER, 'avance de 5m', 0, b.jeton())
    p.tick(Pose(2, 2, 0), (5, 5), .8, dimensions, None, None, 0, False, True)
    b.texte(VOIX, 'recule de 3m', .05, b.jeton())
    p.tick(Pose(2, 2, 0), (5, 5), .8, dimensions, None, None, .1, False, True)
    turtle.drive.assert_not_called()
    assert len(p.journal.entrees) == 2


def test_reponse_invalide(projet_cfg):
    """Purpose: Refuser une action inconnue, sans repli. Inputs: config. Outputs: None."""
    agent = Mock()
    agent.predict.return_value = {'answers': {'action': {'choice': 'teleporter'}}}
    with pytest.raises(ValueError):
        laya.decider(agent, projet_cfg['laya'], {})


def test_boucle_v3_et_stop(monkeypatch):
    """Purpose: Tester la vraie boucle V3 avec dependances simulees.
    Inputs: monkeypatch (fixture). Outputs: None.
    """
    from argparse import Namespace
    from types import SimpleNamespace
    import cv2
    import projet_turtle
    import projet_laya
    import fabrique_mains as fm
    camera = Mock()
    camera.isOpened.return_value = True
    camera.read.return_value = (True, SimpleNamespace(shape=(480, 480, 3)))
    monkeypatch.setattr(cv2, 'VideoCapture', lambda source: camera)
    monkeypatch.setattr(projet_laya, 'time', SimpleNamespace(monotonic=lambda: float(camera.read.call_count)))
    monkeypatch.setattr(laya, 'Thread', FilImmediat)
    monkeypatch.setattr(laya, 'Timer', Mock())
    mains = Mock()
    mains.process.side_effect = [[], [], [SimpleNamespace(landmarks=fm.main_ouverte())], [], [], [], [], []]
    monkeypatch.setattr(projet_laya, 'HandTracker', lambda **kw: mains)
    monkeypatch.setattr(projet_laya, 'hand_connections', lambda: [])
    objets = Mock()
    detection = SimpleNamespace(centre_turtlesim=(8, 8))
    objets.suivre.side_effect = [detection, detection, detection, None, detection, None, detection, None]
    monkeypatch.setattr(projet_laya, 'ObjectTracker', lambda *a, **kw: objets)
    turtle = Mock()
    turtle.is_real_ros2 = True
    turtle.pose.return_value = Pose(2, 2, 0)
    turtle.backend.pose_received.return_value = True
    turtle.backend.obstacle_pose.return_value = (5, 5)
    monkeypatch.setattr(projet_laya, 'open_turtle', lambda *a, **kw: turtle)
    agent = Mock()
    agent.predict.return_value = {'answers': {'action': {'choice': laya.AVANCER}}}
    monkeypatch.setattr(projet_laya, 'charger_modele', lambda cfg: agent)
    args = Namespace(laya=True, source='video-factice', camera_index=None, classes=None,
        toutes_classes=False, backend='ros2', no_window=True, no_voice=False, no_input=True,
        keyboard_terminal=False, input=None, phrases=None, headless=True, max_frames=8,
        confirm_commands=False)
    resultat = projet_turtle.run(args)
    assert resultat['version'] == 'V3 LAYA' and resultat['trames'] == 8
    assert resultat['decisions'] == 1
    turtle.drive.assert_called_once_with(linear=.5, angular=0)
    turtle.close.assert_called_once()
