"""Deux entrees independantes, un meme protocole Dev2; aucun acces a la tortue."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from threading import Condition, Event, Lock, Thread
from typing import Callable
import time

from arbiter import CLAVIER, MODES, PREFERENCES, REPRISE, STOP, VOIX
from commandes_projet import BoiteCommandes
from clavier_window import ClavierWindow
from ihr_ros.config import config_path
from llm_interpreter import LlmInterpreter
from state_machine import (Plan, Reponse, action_depuis_config,
                           interpreter_reponse, _normaliser_pour_comparaison)
from voice import MicrophoneInput, ScriptedInput
from voice_window import VoiceWindow


def reglages_interpreteur(dev2: dict, projet: dict) -> dict:
    """Purpose: Etendre le catalogue Dev2 seulement pour le Projet.
    Inputs: dev2, projet (dict), sections JSON. Outputs: dict; erreur si cle absente.
    """
    try:
        ajouts = projet["commandes_interactives"]
        actions = {nom: dict(a) for nom, a in dev2["actions"].items()}
        actions[STOP]["exemples"] = [*actions[STOP]["exemples"], *ajouts[STOP]]
        for nom in (*MODES, *PREFERENCES, REPRISE):
            # Action sans vitesse, magnitude ni effet cinematique : seule son
            # enumeration est utilisee. Les champs requis viennent du Dev2.
            actions[nom] = {**actions[STOP], "exemples": ajouts[nom]}
        return {**dev2, "actions": actions,
                "instructions_projet": projet["instructions_interpretation"],
                "confirmation_mots_liaison": projet["confirmation_mots_liaison"]}
    except KeyError as exc:
        raise KeyError(f"Catalogue projet.commandes_interactives/devoir2.actions : "
                       f"{exc} absent de {config_path()}") from exc


@dataclass(frozen=True)
class Phrase:
    """Texte horodate logiquement par la generation et la session d'ecoute."""
    texte: str
    jeton: int
    partielle: bool = False
    on_stop: Callable[[], None] | None = None


class Dialogue:
    """Protocole commun aux deux sources, testable sans audio, Ollama ou fils."""

    def __init__(self, source: str, cfg: dict, boite: BoiteCommandes,
                 fabrique: Callable = LlmInterpreter, afficher: Callable[[str], None] = print):
        """Purpose: Construire un dialogue a deux confirmations avec STOP hors dialogue.
        Inputs: source (str), modalite; cfg (dict), catalogue etendu; boite
            (BoiteCommandes), canal; fabrique (Callable), constructeur LLM injectable;
            afficher (Callable), sortie des messages de dialogue.
        Outputs: None; le modele est instancie a la premiere phrase non litterale.
        """
        self.source, self.cfg, self.boite = source, cfg, boite
        self.fabrique = fabrique
        self.afficher = afficher
        self.interprete = None
        self.generation = boite.jeton()
        self.plan = None
        self.texte = None
        self.confirme_texte = False
        self.cache = None
        self.alias_stop = tuple(_normaliser_pour_comparaison(x) for x in
                                cfg["actions"][STOP]["exemples"])
        self.alias_directives = {
            _normaliser_pour_comparaison(x): nom
            for nom in (*MODES, *PREFERENCES, REPRISE)
            for x in cfg["actions"][nom]["exemples"]
        }

    def stop_litteral(self, texte: str) -> bool:
        """Purpose: Reconnaitre les mots de securite sans LLM ni confirmation.
        Inputs: texte (str), transcription ou clavier. Outputs: bool; faux positifs admis.
        """
        normalise = _normaliser_pour_comparaison(texte)
        return any(mot.strip() and mot in normalise for mot in self.alias_stop)

    def reinitialiser(self, jeton: int) -> None:
        """Purpose: Oublier les confirmations et resultats devenus obsoletes.
        Inputs: jeton (int), generation courante. Outputs: None.
        """
        self.generation = jeton
        self.plan = self.texte = self.cache = None
        self.confirme_texte = False

    def reponse(self, texte: str) -> Reponse:
        """Purpose: Reutiliser les classes de confirmation Dev2.
        Inputs: texte (str), reponse. Outputs: Reponse.
        """
        # Une phrase qui contient « oui » ET une nouvelle instruction ne doit
        # jamais confirmer un ancien mouvement par inadvertance.
        vocabulaire = set()
        for groupe in ("affirmative_words", "negative_words", "quit_words", "confirmation_mots_liaison"):
            for expression in self.cfg[groupe]:
                vocabulaire.update(_normaliser_pour_comparaison(expression).split())
        if not set(_normaliser_pour_comparaison(texte).split()) <= vocabulaire:
            return Reponse.INDECIS
        return interpreter_reponse(texte, self.cfg["affirmative_words"],
                                    self.cfg["negative_words"], self.cfg["quit_words"])

    def interpreter(self, texte: str) -> Plan | None:
        """Purpose: Interpretrer les directives exactes et les phrases libres Dev2.
        Inputs: texte (str), phrase libre. Outputs: Plan ou None avec erreur explicite.
        """
        nom = self.alias_directives.get(_normaliser_pour_comparaison(texte))
        if nom is not None:
            return Plan((action_depuis_config(nom, self.cfg["actions"],
                                              bornes=self.cfg["bornes"]),))
        if self.interprete is None:
            self.interprete = self.fabrique(self.cfg)
        defauts = "; ".join(f"{nom}: distance_m={a['distance_m']}, angle_deg={a['angle_deg']}"
                             for nom, a in self.cfg["actions"].items())
        resultat = self.interprete.interpreter(texte, historique=(
            self.cfg["instructions_projet"] + "\nValeurs par defaut : " + defauts))
        if not resultat.ok:
            self.afficher(f"[{self.source}] Interpretation refusee : {resultat.erreur}")
            return None
        # Le catalogue controle les effets des directives, pas les grandeurs
        # arbitraires que le LLM peut associer a une action non cinematique.
        return Plan(tuple(action_depuis_config(a.nom, self.cfg["actions"], bornes=self.cfg["bornes"])
                          if a.nom in (*MODES, *PREFERENCES, REPRISE, STOP) else a
                          for a in resultat.plan.etapes))

    def traiter(self, phrase: Phrase, horloge: Callable[[], float]) -> None:
        """Purpose: Interpreter avant confirmation pour que tout STOP soit immediat.
        Details: Une transcription partielle ne publie jamais de mouvement; elle
            sert seulement a anticiper un STOP. Les autres plans attendent Enter
            (micro), puis confirmation du texte et du plan, sur la meme source.
        Inputs: phrase (Phrase), texte et generation; horloge (Callable), temps monotone.
        Outputs: None; publications via la boite, et invitations en console.
        """
        jeton = self.boite.jeton()
        if phrase.jeton != jeton:
            return
        if self.generation != jeton:
            self.reinitialiser(jeton)
        texte = phrase.texte.strip()
        if not texte:
            return
        self.boite.signaler_stimulus(horloge(), jeton)
        if self.stop_litteral(texte):
            if self.boite.arreter(self.source, horloge(), jeton):
                self.afficher(f"[{self.source}] STOP accepte : pile videe")
                if phrase.on_stop:
                    phrase.on_stop()
            return
        rep = self.reponse(texte)
        if rep is not Reponse.INDECIS:
            if phrase.partielle:
                return
            if self.plan is None:
                self.afficher(f"[{self.source}] Aucune confirmation en attente")
                return
            if rep is not Reponse.ACCORD:
                self.reinitialiser(jeton)
                self.afficher(f"[{self.source}] Commande annulee")
                return
            if not self.confirme_texte:
                self.confirme_texte = True
                self.afficher(f"[{self.source}] Plan : {self.plan.decrire_pour_la_voix()} ; confirmer oui/non")
                return
            plan = self.plan
            self.reinitialiser(jeton)
            if self.boite.publier(self.source, plan, horloge(), jeton):
                self.afficher(f"[{self.source}] Plan publie : {plan.decrire_pour_la_voix()}")
            else:
                self.afficher(f"[{self.source}] Plan refuse ou invalide (STOP ou nouvelle generation)")
            return
        # Meme pendant une confirmation, une autre phrase peut etre un STOP.
        if self.cache is not None and self.cache[0] == texte:
            plan = self.cache[1]
        else:
            if not phrase.partielle:
                self.afficher(f"[{self.source}] Interpretation en cours...")
            plan = self.interpreter(texte)
            self.cache = (texte, plan) if plan is not None else None
        if self.boite.jeton() != jeton:
            return
        if plan is None:
            return
        if any(a.nom == STOP for a in plan.etapes):
            if self.boite.arreter(self.source, horloge(), jeton):
                self.afficher(f"[{self.source}] STOP accepte : pile videe")
                if phrase.on_stop:
                    phrase.on_stop()
            return
        if phrase.partielle:
            return
        # Un plan non securitaire ne doit pas attendre une confirmation pendant
        # un STOP, ni survivre au deblocage (qui change aussi la generation).
        with self.boite.verrou:
            if self.boite.jeton() != jeton:
                return
            if (self.boite.securite(horloge()) is not None and
                    tuple(a.nom for a in plan.etapes) != (REPRISE,)):
                self.boite.signaler_stimulus(horloge(), jeton)
                self.reinitialiser(jeton)
                self.afficher(f"[{self.source}] Commande refusee pendant STOP : pile videe")
                return
            self.plan, self.texte, self.confirme_texte = plan, texte, False
        self.afficher(f"[{self.source}] Texte : « {texte} » ; confirmer oui/non")


class FilDialogue(Thread):
    """Interpreteur en fond; les confirmations finales precedent le dernier partiel."""

    def __init__(self, dialogue: Dialogue):
        """Purpose: Initialiser le travailleur et ses files bornees pour les partiels.
        Inputs: dialogue (Dialogue), protocole commun. Outputs: None.
        """
        super().__init__(name=f"dialogue-{dialogue.source}", daemon=True)
        self.dialogue = dialogue
        self.condition = Condition()
        self.finales = deque()
        self.partielle = None
        self.fini = False
        self.erreur = ""

    def envoyer(self, phrase: Phrase) -> None:
        """Purpose: Traiter STOP litteral au depot, sinon transmettre au travailleur.
        Inputs: phrase (Phrase), texte final ou partiel. Outputs: None.
        """
        if not phrase.texte.strip():
            return
        self.dialogue.boite.signaler_stimulus(time.monotonic(), phrase.jeton)
        if self.dialogue.stop_litteral(phrase.texte):
            if self.dialogue.boite.arreter(self.dialogue.source, time.monotonic(), phrase.jeton):
                self.dialogue.afficher(f"[{self.dialogue.source}] STOP accepte : pile videe")
                if phrase.on_stop:
                    phrase.on_stop()
                with self.condition:
                    # Un autre producteur peut deja avoir soumis une commande
                    # de la nouvelle generation : ne supprimer que les anciennes.
                    self.finales = deque(p for p in self.finales if p.jeton != phrase.jeton)
                    if self.partielle is not None and self.partielle.jeton == phrase.jeton:
                        self.partielle = None
            return
        with self.condition:
            if self.fini:
                return
            if phrase.partielle:
                self.partielle = phrase
            else:
                self.partielle = None
                self.finales.append(phrase)
            self.condition.notify()

    def run(self) -> None:
        """Purpose: Executer les dialogues sans bloquer la perception.
        Inputs: None. Outputs: None; erreur LLM signalee, prochaine commande possible.
        """
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.fini or self.finales or self.partielle)
                if self.fini:
                    return
                if self.finales:
                    phrase = self.finales.popleft()
                else:
                    phrase, self.partielle = self.partielle, None
            try:
                self.dialogue.traiter(phrase, time.monotonic)
            except Exception as exc:
                self.erreur = f"{type(exc).__name__}: {exc}"
                self.dialogue.afficher(f"[{self.dialogue.source}][ERREUR] {self.erreur}")
                self.dialogue.reinitialiser(self.dialogue.boite.jeton())

    def fermer(self) -> None:
        """Purpose: Arreter les futures interpretations. Inputs: None. Outputs: None."""
        with self.condition:
            self.fini = True
            self.finales.clear()
            self.partielle = None
            self.condition.notify_all()


class EntreesProjet:
    """Cycle de vie du clavier, du micro et de la fenetre Dev2."""

    def __init__(self, mode: str, phrases: list | None, cfg: dict, boite: BoiteCommandes,
                 clavier_terminal: bool = False, fabrique_dialogue: Callable = Dialogue):
        """Purpose: Demarrer les entrees independantes; en auto, les deux sont actives.
        Inputs: mode (str), mode CLI; phrases (list | None), script de test; cfg (dict),
            catalogue etendu; boite (BoiteCommandes), canal; clavier_terminal
            (bool), utiliser stdin plutot que la console isolee; fabrique_dialogue (Callable),
            constructeur du dialogue. Outputs: None.
        """
        self.cfg, self.boite = cfg, boite
        self.fabrique_dialogue = fabrique_dialogue
        self.arret = Event()
        self.fenetre = None
        self.fenetre_clavier = None
        self.fils = {}
        self.erreurs = []
        self.session_verrou = Lock()
        self.session = None
        self.jeton_session = None
        self.session_envoyee = False
        if mode in ("auto", "clavier", "script"):
            fil = self.creer_dialogue(CLAVIER)
            if mode == "script" or clavier_terminal:
                entree = ScriptedInput(phrases or []) if mode == "script" else None
                Thread(target=self.lire_clavier, args=(fil, entree), daemon=True).start()
            else:
                try:
                    self.fenetre_clavier = ClavierWindow(
                        cfg["fenetre_voix"],
                        lambda texte: fil.envoyer(Phrase(texte, self.boite.jeton())))
                    fil.dialogue.afficher = self.afficher_clavier
                except Exception as exc:
                    fil.fermer()
                    self.fils.pop(CLAVIER)
                    self.signaler(CLAVIER, exc)
                    raise RuntimeError("Console clavier indisponible; utiliser --keyboard-terminal "
                                       "pour choisir explicitement stdin") from exc
        if mode in ("auto", "micro"):
            try:
                self.fenetre = VoiceWindow(cfg["fenetre_voix"])
                fil = self.creer_dialogue(VOIX)
                Thread(target=self.lire_micro, args=(fil,), daemon=True).start()
            except Exception as exc:
                self.signaler(VOIX, exc)

    def afficher_clavier(self, message: str) -> None:
        """Purpose: Repliquer uniquement les messages du dialogue clavier dans sa console.
        Inputs: message (str), reponse du dialogue. Outputs: None.
        """
        print(message)
        if self.fenetre_clavier is not None:
            self.fenetre_clavier.afficher(message)

    def creer_dialogue(self, source: str) -> FilDialogue:
        """Purpose: Instancier un dialogue identique par source.
        Inputs: source (str), modalite. Outputs: FilDialogue demarre.
        """
        fil = FilDialogue(self.fabrique_dialogue(source, self.cfg, self.boite))
        self.fils[source] = fil
        fil.start()
        return fil

    def signaler(self, source: str, exc: Exception) -> None:
        """Purpose: Signaler une entree indisponible sans faire taire l'autre.
        Inputs: source (str), modalite; exc (Exception), cause. Outputs: None.
        """
        erreur = f"{source} : {type(exc).__name__}: {exc}"
        self.erreurs.append(erreur)
        print(f"[entrees][ERREUR] {erreur}")

    def lire_clavier(self, fil: FilDialogue, entree: ScriptedInput | None) -> None:
        """Purpose: Lire stdin independamment du LLM; STOP reste disponible en attente.
        Inputs: fil (FilDialogue), destinataire; entree (ScriptedInput | None), script ou terminal.
        Outputs: None; EOF ou script epuise termine seulement cette entree.
        """
        try:
            while not self.arret.is_set():
                if isinstance(entree, ScriptedInput) and not entree.restantes:
                    return
                if isinstance(entree, ScriptedInput):
                    texte = entree.ecouter("clavier")
                else:
                    try:
                        texte = input("clavier > ").strip()
                    except EOFError:
                        return
                if texte:
                    fil.envoyer(Phrase(texte, self.boite.jeton()))
        except Exception as exc:
            self.signaler(CLAVIER, exc)

    def terminer_session(self, session: object) -> None:
        """Purpose: Envoyer automatiquement une ecoute apres STOP, sans appel Tk.
        Inputs: session (object), identite de la capture. Outputs: None.
        """
        with self.session_verrou:
            if self.session is session and not self.session_envoyee and self.fenetre is not None:
                self.session_envoyee = True
                self.fenetre.envoyer_automatiquement()

    def lire_micro(self, fil: FilDialogue) -> None:
        """Purpose: Reutiliser la capture progressive Faster-Whisper du Dev2.
        Inputs: fil (FilDialogue), destinataire. Outputs: None; erreur explicite.
        """
        try:
            entree = MicrophoneInput(self.cfg, device_index=self.cfg["microphone_device_index"],
                                     affichage=self.fenetre)
            while not self.arret.is_set() and not self.fenetre.fermee:
                session = object()
                jeton = self.boite.jeton()
                with self.session_verrou:
                    self.session, self.jeton_session = session, jeton
                    self.session_envoyee = False
                def envoyer_partiel(texte, session=session, jeton=jeton):
                    """Purpose: Soumettre un partiel. Inputs: texte (str), session (object),
                    jeton (int), identites de capture. Outputs: None.
                    """
                    fil.envoyer(Phrase(texte, jeton, True, lambda: self.terminer_session(session)))
                texte = entree.ecouter(on_transcription=envoyer_partiel,
                                      annuler_si=lambda: self.arret.is_set() or jeton != self.boite.jeton())
                with self.session_verrou:
                    self.session = self.jeton_session = None
                if not self.arret.is_set() and not self.fenetre.fermee and jeton == self.boite.jeton():
                    fil.envoyer(Phrase(texte, jeton))
        except Exception as exc:
            self.signaler(VOIX, exc)

    def pump(self) -> None:
        """Purpose: Pomper Tk depuis le fil principal et abandonner une capture obsolete.
        Inputs: None. Outputs: None.
        """
        if self.fenetre_clavier is not None:
            self.fenetre_clavier.pump()
        if self.fenetre is not None:
            with self.session_verrou:
                obsolete = self.session if self.jeton_session != self.boite.jeton() else None
            if obsolete is not None:
                self.terminer_session(obsolete)
            self.fenetre.pump()

    def fermer(self) -> None:
        """Purpose: Fermer les dialogues et Tk depuis le fil principal.
        Inputs: None. Outputs: None; stdin daemon ne retient pas la sortie.
        """
        self.arret.set()
        for fil in self.fils.values():
            fil.fermer()
        if self.fenetre_clavier is not None:
            self.fenetre_clavier.close()
        if self.fenetre is not None:
            self.fenetre.close()
