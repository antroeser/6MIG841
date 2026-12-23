"""Tests hors ligne de l'adaptateur Ollama et du contrat de decision V3."""
from argparse import Namespace
from io import BytesIO
import json
from math import exp, log
from unittest.mock import Mock

import pytest

import pilote_logits as logits
import pilote_laya as laya
from arbiter import CLAVIER
from ihr_ros.backends.base import Pose
from test_pilote_laya import FilImmediat


@pytest.fixture
def agent(devoir2_cfg):
    """Purpose: Configurer le client sans serveur. Inputs: devoir2_cfg. Outputs: AgentLogits."""
    return logits.AgentLogits(devoir2_cfg, logits.charger_reglages())


def reponse_scores(lettres, choisi='A'):
    """Purpose: Fabriquer un top-logprobs deterministe dont le texte genere differe.
    Inputs: lettres (iterable str), choisi (str), meilleur score. Outputs: dict API.
    """
    tokens = [{'token': lettre, 'logprob': log(.6 if lettre == choisi else .05)}
              for lettre in lettres]
    return {'done': True, 'response': 'B', 'logprobs': [
        {'token': 'B', 'logprob': log(.05), 'top_logprobs': tokens}]}


@pytest.mark.parametrize('choisi,action', zip('ABCDE', laya.ACTIONS))
def test_scores_choix(agent, choisi, action):
    """Purpose: Comparer les scores, pas le texte echantillonne. Inputs: agent/choisi/action.
    Outputs: None; les cinq actions restent possibles.
    """
    details = logits.classer_tokens(reponse_scores('ABCDE', choisi), agent.lettres)
    assert details['choice'] == action
    assert details['probabilities'][action] == pytest.approx(.6)
    assert sum(details['probabilities_conditionnelles'].values()) == pytest.approx(1)
    assert details['abstain'] is None


def test_scores_censures_et_variantes(agent):
    """Purpose: Garder les scores absents inconnus et comparer les variantes avec espace.
    Inputs: agent. Outputs: None.
    """
    rep = reponse_scores([' A', 'C'], ' A')
    rep['logprobs'][0]['top_logprobs'].append({'token': 'A', 'logprob': log(.1)})
    d = logits.classer_tokens(rep, agent.lettres)
    assert d['choice'] == laya.AVANCER
    assert d['probabilities'][laya.AVANCER] == pytest.approx(.6)
    assert d['logprobs'][laya.ATTENDRE] is None
    assert d['probabilities_conditionnelles'] is None
    assert laya.ATTENDRE in d['scores_manquants']


@pytest.mark.parametrize('rep', [{}, {'logprobs': []}, {'logprobs': [{'token':'A','logprob':-.5}]},
    {'logprobs': [{'token':'foo','logprob':-.1,'top_logprobs':[{'token':'bar','logprob':-.3}]}]},
    {'logprobs': [{'token':'A','logprob':float('nan'),'top_logprobs':[{'token':'B','logprob':-.3}]}]}])
def test_erreur_sans_repli(agent, rep):
    """Purpose: Refuser le contrat API absent ou inutilisable. Inputs: agent, rep. Outputs: None."""
    with pytest.raises(RuntimeError):
        logits.classer_tokens(rep, agent.lettres)


def test_http_et_contexte(agent, projet_cfg, monkeypatch):
    """Purpose: Verifier le corps HTTP, l'unique tentative, le delai et le contrat decider.
    Inputs: agent, projet_cfg, monkeypatch. Outputs: None.
    """
    cfg = logits.configuration_commune(projet_cfg['laya'], logits.charger_reglages())
    etat = {'robot': {'x': 1, 'y': 2}, 'journal': [{'texte': 'Avance'}]}
    appel = Mock(return_value=BytesIO(json.dumps(reponse_scores('ABCDE')).encode()))
    monkeypatch.setattr(logits, 'urlopen', appel)
    action, details = laya.decider(agent, cfg, etat)
    assert action == laya.AVANCER
    appel.assert_called_once()
    req = appel.call_args.args[0]
    payload = json.loads(req.data)
    assert appel.call_args.kwargs['timeout'] == agent.timeout
    assert payload['model'] == agent.model_id
    assert payload['options']['num_predict'] == 1
    assert payload['logprobs'] and not payload['stream']
    assert json.loads(payload['prompt']) == etat
    assert cfg['instructions'] in payload['system']
    assert details['token_genere'] == 'B'


def test_configuration_independante(projet_cfg):
    """Purpose: Ne pas ecraser les essais de prompt LAYA. Inputs: projet_cfg. Outputs: None."""
    cfg = projet_cfg['laya']
    cfg['instructions'] = 'always choose avancer'
    copie = logits.configuration_commune(cfg, logits.charger_reglages())
    assert copie['instructions'] != cfg['instructions']
    assert cfg['instructions'] == 'always choose avancer'
    assert copie['duree_action_s'] == cfg['duree_action_s']


def test_cli(monkeypatch, capsys):
    """Purpose: Selectionner le moteur et le tag, refuser les modes incompatibles.
    Inputs: monkeypatch, capsys. Outputs: None.
    """
    import projet_turtle
    import projet_laya
    controle = Mock(return_value={'corrects': 5})
    monkeypatch.setattr(projet_laya, 'verifier_logits', controle)
    assert projet_turtle.main(['--logits-check', '--logits-model', 'modele:test']) == 0
    assert controle.call_args.args[0].logits_model == 'modele:test'
    assert 'corrects' in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        projet_turtle.main(['--laya', '--logits'])
    assert exc.value.code == 2
    run = Mock(return_value={'trames': 0, 'ips': 0, 'derniere_modalite': 'logits', 'journal_arbitrage': []})
    monkeypatch.setattr(projet_turtle, 'run', run)
    assert projet_turtle.main(['--logits', '--no-voice']) == 0
    assert run.call_args.args[0].logits


@pytest.mark.parametrize('stop', [False, True])
def test_pilotage_logits(agent, projet_cfg, turtlesim_cfg, monkeypatch, stop):
    """Purpose: Executer le vrai adaptateur simule en zone de collision ou l'annuler par STOP.
    Inputs: agent, configurations, monkeypatch, stop. Outputs: None.
    """
    monkeypatch.setattr(laya, 'Thread', FilImmediat)
    monkeypatch.setattr(laya, 'Timer', Mock())
    monkeypatch.setattr(logits, 'urlopen', Mock(return_value=BytesIO(json.dumps(reponse_scores('ABCDE')).encode())))
    cfg = logits.configuration_commune(projet_cfg['laya'], logits.charger_reglages())
    boite, turtle = laya.BoiteLaya(projet_cfg), Mock()
    p = laya.PiloteLaya(agent, cfg, projet_cfg, boite, turtle, agent.timeout, moteur=logits.MOTEUR_LOGITS)
    boite.texte(CLAVIER, 'avance de 5m', 0, boite.jeton())
    pose = Pose(2, 2, 0)
    p.tick(pose, (2.4, 2), .8, turtlesim_cfg, None, None, 0, False, True)
    if stop:
        boite.arreter(CLAVIER, .05)
    p.tick(pose, (2.4, 2), .8, turtlesim_cfg, None, None, .1, False, True)
    if stop:
        turtle.drive.assert_not_called()
        assert not p.journal.entrees
    else:
        turtle.drive.assert_called_once_with(linear=cfg['vitesse_lineaire_unites_s'], angular=0)
        assert p.collisions == 1


def test_diagnostic_sans_camera(agent, monkeypatch, projet_cfg):
    """Purpose: Executer les cinq cas du diagnostic avec le contrat V3.
    Inputs: agent, monkeypatch, projet_cfg. Outputs: None.
    """
    import projet_laya
    reg = logits.charger_reglages()
    cfg = logits.configuration_commune(projet_cfg['laya'], reg)
    monkeypatch.setattr(projet_laya, 'preparer_logits', lambda *args: (agent, cfg, reg))
    appel = Mock(side_effect=[BytesIO(json.dumps(reponse_scores('ABCDE', lettre)).encode())
                             for lettre in agent.lettres.values()])
    monkeypatch.setattr(logits, 'urlopen', appel)
    resultat = projet_laya.verifier_logits(Namespace())
    assert resultat['corrects'] == resultat['total'] == len(laya.ACTIONS)
    assert appel.call_count == len(laya.ACTIONS)
