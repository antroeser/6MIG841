"""Adaptateur Ollama: classement des tokens d'une seule position, pour Turtlesim.
API /api/generate : https://docs.ollama.com/api/generate (logprobs/top_logprobs).
Aucune generation de phrase, aucun filtrage geometrique, aucun moteur de repli.
"""
from __future__ import annotations

import json
from math import exp, isfinite
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ihr_ros.config import config_path
from pilote_laya import ACTIONS, QUESTION

CONFIG_LOGITS = Path(__file__).with_name('logits_config.json')
MOTEUR_LOGITS = 'logits'


def charger_reglages() -> dict:
    """Purpose: Lire la configuration du moteur, independante de celle de Vega.
    Inputs: None. Outputs: dict; erreur explicite si fichier absent ou invalide.
    """
    with CONFIG_LOGITS.open(encoding='utf-8') as fichier:
        return json.load(fichier)


def obligatoire(cfg: dict, cle: str, fichier: Path):
    """Purpose: Lire un reglage sans valeur de remplacement.
    Inputs: cfg (dict), cle (str), fichier (Path). Outputs: valeur; KeyError si absente.
    """
    if cle not in cfg:
        raise KeyError(f'{cle} absent de {fichier}')
    return cfg[cle]


def configuration_commune(cfg: dict, reglages: dict) -> dict:
    """Purpose: Conserver les parametres V3 et isoler les consignes Llama de Vega.
    Inputs: cfg (dict) section projet.laya, reglages (dict) logits_config.json.
    Outputs: dict, copie non destructive des parametres de decision.
    """
    return {**cfg, **{cle: obligatoire(reglages, cle, CONFIG_LOGITS)
                       for cle in ('instructions', 'criteres')}}


def classer_tokens(reponse: dict, lettres: dict) -> dict:
    """Purpose: Choisir le meilleur token d'action observe a la premiere position.
    Details: Ollama ne donne que le top-k. Les lettres manquantes restent null;
        les scores ne sont pas calibres. Les variantes espace/lettre sont comparees
        par leur maximum, pas additionnees. Aucun choix si aucun token n'est exploitable.
    Inputs: reponse (dict) API generate, lettres (dict) action -> lettre.
    Outputs: dict, choix et scores; RuntimeError si contrat API non satisfait.
    """
    positions = reponse.get('logprobs')
    if not isinstance(positions, list) or len(positions) != 1:
        raise RuntimeError('Ollama doit fournir les logprobs du token unique; verifier la version du serveur.')
    position = positions[0]
    alternatives = position.get('top_logprobs')
    if not isinstance(alternatives, list) or not alternatives:
        raise RuntimeError('Ollama ne fournit pas top_logprobs; aucun choix de repli.')
    inverse = {lettre: action for action, lettre in lettres.items()}
    scores = dict.fromkeys(lettres)
    for token in [position, *alternatives]:
        action = inverse.get(token['token'].strip())
        if action is None:
            continue
        score = float(token['logprob'])
        if not isfinite(score) or score > 0:
            raise RuntimeError(f'Logprob Ollama invalide pour {action}: {score}')
        if scores[action] is None or score > scores[action]:
            scores[action] = score
    observes = {action: score for action, score in scores.items() if score is not None}
    if not observes:
        raise RuntimeError('Aucune lettre autorisee dans top_logprobs; aucun mouvement de repli.')
    choix = max(observes, key=observes.__getitem__)
    manquants = [action for action in scores if action not in observes]
    probabilites = {action: exp(score) if score is not None else None for action, score in scores.items()}
    # Une normalisation n'est interpretable que si les cinq scores sont presents.
    conditionnelles = None
    if not manquants:
        maximum = observes[choix]
        poids = {action: exp(score-maximum) for action, score in observes.items()}
        somme = sum(poids.values())
        conditionnelles = {action: poids[action]/somme for action in poids}
    return {'choice': choix, 'logprobs': scores, 'probabilities': probabilites,
            'probabilities_conditionnelles': conditionnelles, 'scores_manquants': manquants,
            'token_genere': position['token'], 'abstain': None, 'route': MOTEUR_LOGITS}


class AgentLogits:
    """Expose le contrat predict() deja consomme par le pilote V3."""

    def __init__(self, dev2: dict, reglages: dict, modele: str | None = None,
                 afficher_prompt: bool = False):
        """Purpose: Configurer le client local sans charger LAYA ni contacter Ollama.
        Inputs: dev2 (dict), reglages (dict), modele (str | None) surcharge CLI,
            afficher_prompt (bool) affichage de la requete. Outputs: None.
        """
        self.model_id = modele if modele is not None else obligatoire(dev2, 'llm_model', config_path())
        self.url = obligatoire(dev2, 'llm_host', config_path()).rstrip('/') + '/api/generate'
        self.timeout = float(obligatoire(dev2, 'llm_timeout_seconds', config_path()))
        self.num_ctx = obligatoire(dev2, 'llm_num_ctx', config_path())
        self.keep_alive = obligatoire(dev2, 'llm_keep_alive', config_path())
        self.lettres = obligatoire(reglages, 'lettres', CONFIG_LOGITS)
        self.top = obligatoire(reglages, 'top_logprobs_tokens', CONFIG_LOGITS)
        self.format = obligatoire(reglages, 'format_instruction', CONFIG_LOGITS)
        self.afficher_prompt = afficher_prompt
        if (set(self.lettres) != set(ACTIONS) or len(set(self.lettres.values())) != len(ACTIONS)
                or any(not isinstance(v, str) or len(v) != 1 or not v.isascii() or not v.isupper()
                       for v in self.lettres.values())):
            raise ValueError(f'Lettres invalides dans {CONFIG_LOGITS}: une lettre ASCII majuscule distincte par action.')
        if not isinstance(self.top, int) or not len(ACTIONS) <= self.top <= 20:
            raise ValueError(f'top_logprobs_tokens invalide dans {CONFIG_LOGITS} (limite API Ollama: 20).')
        if not isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError(f'devoir2.llm_timeout_seconds invalide dans {config_path()}')

    def requete(self, etat: dict, question: dict) -> dict:
        """Purpose: Construire l'entree de l'API avec le contexte V3 intact.
        Inputs: etat (dict), question (dict) instructions/criteres. Outputs: dict, corps HTTP.
        """
        choix = '\n'.join(f'{lettre}: {action} — {question["criteria"][action]}'
                           for action, lettre in self.lettres.items())
        return {'model': self.model_id, 'stream': False, 'logprobs': True,
                'top_logprobs': self.top, 'keep_alive': self.keep_alive,
                'system': question['instructions'] + '\n' + self.format.format(choix=choix),
                'prompt': json.dumps(etat, ensure_ascii=False),
                # Un token par construction; neutralite des filtres d'echantillonnage.
                'options': {'num_predict': 1, 'num_ctx': self.num_ctx, 'temperature': 1,
                            'top_k': 0, 'top_p': 1, 'min_p': 0, 'repeat_penalty': 1,
                            'frequency_penalty': 0, 'presence_penalty': 0}}

    def predict(self, etat: dict, questions: dict) -> dict:
        """Purpose: Comparer les logprobs retournees par Ollama, sans utiliser son texte.
        Inputs: etat (dict), questions (dict) contrat V3. Outputs: dict answers;
        RuntimeError si API indisponible ou scores manquants pour tous les choix.
        """
        corps = self.requete(etat, questions[QUESTION])
        if self.afficher_prompt:
            print('[logits] REQUETE ' + json.dumps(corps, ensure_ascii=False))
        req = Request(self.url, data=json.dumps(corps, ensure_ascii=False).encode('utf-8'),
                      headers={'Content-Type': 'application/json'}, method='POST')
        # Une seule tentative, timeout de devoir2.llm_timeout_seconds (R10).
        try:
            with urlopen(req, timeout=self.timeout) as flux:
                reponse = json.load(flux)
        except HTTPError as exc:
            raise RuntimeError(f'Ollama HTTP {exc.code}: {exc.read().decode("utf-8", errors="replace")}') from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f'Ollama indisponible sur {self.url}: {exc}') from exc
        if reponse.get('error'):
            raise RuntimeError(f'Ollama: {reponse["error"]}')
        if reponse.get('done') is not True:
            raise RuntimeError('Reponse Ollama incomplete; aucun mouvement de repli.')
        return {'answers': {QUESTION: classer_tokens(reponse, self.lettres)}}
