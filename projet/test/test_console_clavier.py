"""Modes de lancement et console clavier; pas de micro, camera ni LLM reel."""
from argparse import Namespace
from threading import Thread, Event
from unittest.mock import Mock

import pytest

import dialogue_projet as dialogue
from arbiter import CLAVIER
from clavier_window import ClavierWindow
from commandes_projet import BoiteCommandes
from ihr_ros.config import section
from projet_turtle import choisir_mode_entree, main


@pytest.mark.parametrize("options,attendu", [
    ({}, "auto"),
    ({"no_voice": True}, "clavier"),
    ({"no_voice": True, "input": "auto"}, "clavier"),
    ({"no_voice": True, "input": "script"}, "script"),
    ({"input": "clavier"}, "clavier"),
    ({"input": "micro"}, "micro"),
    ({"no_input": True}, None),
    ({"no_voice": True, "input": "micro"}, ValueError),
    ({"no_input": True, "input": "clavier"}, ValueError),
    ({"input": "micro", "keyboard_terminal": True}, ValueError),
    ({"input": "clavier", "keyboard_terminal": True}, "clavier"),
])
def test_options_entree(options, attendu):
    """Purpose: Valider les combinaisons CLI. Inputs: options (dict), attendu
    (str | None | type), mode ou erreur. Outputs: None.
    """
    args = Namespace(**{"no_voice": False, "no_input": False,
                        "keyboard_terminal": False, "input": None, **options})
    if attendu is ValueError:
        with pytest.raises(ValueError):
            choisir_mode_entree(args, "auto")
    else:
        assert choisir_mode_entree(args, "auto") == attendu


def test_cli_incompatible_avant_camera():
    """Purpose: Refuser une combinaison contradictoire via le vrai parseur.
    Inputs: None. Outputs: None.
    """
    with pytest.raises(SystemExit) as exc:
        main(["--no-voice", "--input", "micro"])
    assert exc.value.code == 2


def test_clavier_seul_sans_micro_ni_stdin(monkeypatch, projet_cfg):
    """Purpose: Prouver que la console isolee envoie aussi les STOP, sans micro.
    Inputs: monkeypatch, projet_cfg (fixtures). Outputs: None.
    """
    cfg = dialogue.reglages_interpreteur(section("devoir2"), projet_cfg)
    boite = BoiteCommandes(projet_cfg)
    micro, voix, stdin = Mock(), Mock(), Mock()
    monkeypatch.setattr(dialogue, "MicrophoneInput", micro)
    monkeypatch.setattr(dialogue, "VoiceWindow", voix)
    monkeypatch.setattr("builtins.input", stdin)
    fenetre = Mock()
    fabrique = Mock(return_value=fenetre)
    monkeypatch.setattr(dialogue, "ClavierWindow", fabrique)
    entrees = dialogue.EntreesProjet("clavier", None, cfg, boite)
    try:
        assert set(entrees.fils) == {CLAVIER}
        micro.assert_not_called()
        voix.assert_not_called()
        stdin.assert_not_called()
        envoyer = fabrique.call_args.args[1]
        envoyer("STOP")
        assert boite.jusque is not None
        assert "STOP accepte" in fenetre.afficher.call_args.args[0]
        entrees.pump()
        fenetre.pump.assert_called_once()
    finally:
        entrees.fermer()
        entrees.fils[CLAVIER].join(2)
    fenetre.close.assert_called_once()


def test_console_tk_historique_et_saisie_independants(capsys):
    """Purpose: Tester les vrais widgets Tk sous affichage disponible.
    Inputs: capsys (fixture pytest). Outputs: None; ignore si sans affichage.
    """
    tk = pytest.importorskip("tkinter")
    try:
        racine = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Affichage Tk indisponible : {exc}")
    racine.destroy()
    envoyer = Mock()
    fenetre = ClavierWindow(section("devoir2")["fenetre_voix"], envoyer)
    try:
        fenetre.pump()
        assert fenetre._saisie.winfo_ismapped()
        fenetre._saisie.insert(0, "prends à gauche")
        print("[arbitrage] bruit technique")
        fil = Thread(target=fenetre.afficher, args=("Confirmer oui/non",))
        fil.start()
        fil.join(2)
        assert not fil.is_alive()
        fenetre.pump()
        assert fenetre._saisie.get() == "prends à gauche"
        texte = fenetre._historique.get("1.0", "end")
        assert "Confirmer oui/non" in texte
        assert "bruit technique" not in texte
        assert "bruit technique" in capsys.readouterr().out
        fenetre._saisie.focus_force()
        fenetre.pump()
        fenetre._saisie.event_generate("<Return>")
        fenetre.pump()
        envoyer.assert_called_once_with("prends à gauche")
        assert fenetre._saisie.get() == ""
    finally:
        fenetre.close()
        fenetre.close()


def test_dialogue_complet_depuis_console_tk(projet_cfg):
    """Purpose: Envoyer un plan avec confirmations puis STOP depuis le vrai clavier.
    Inputs: projet_cfg (fixture). Outputs: None; affichage requis, LLM non utilise.
    """
    tk = pytest.importorskip("tkinter")
    try:
        racine = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Affichage Tk indisponible : {exc}")
    racine.destroy()
    cfg = dialogue.reglages_interpreteur(section("devoir2"), projet_cfg)
    boite = BoiteCommandes(projet_cfg)
    entrees = dialogue.EntreesProjet("clavier", None, cfg, boite)
    fil = entrees.fils[CLAVIER]
    fenetre = entrees.fenetre_clavier
    messages = []
    recu = Event()
    afficher = fil.dialogue.afficher

    def observer(message):
        """Purpose: Synchroniser le test sur une reponse du travailleur.
        Inputs: message (str), reponse. Outputs: None.
        """
        afficher(message)
        messages.append(message)
        if not message.endswith("en cours..."):
            recu.set()

    fil.dialogue.afficher = observer
    try:
        entrees.pump()
        for saisie, reponse in (("Prends à gauche", "Texte :"),
                                ("oui", "Plan :"), ("oui", "Plan publie"),
                                ("STOP", "STOP accepte")):
            recu.clear()
            fenetre._saisie.insert(0, saisie)
            fenetre._saisie.focus_force()
            entrees.pump()
            fenetre._saisie.event_generate("<Return>")
            assert recu.wait(2)
            entrees.pump()
            assert reponse in messages[-1]
            assert reponse in fenetre._historique.get("1.0", "end")
        assert boite.jusque is not None and not boite.relever()[1]
    finally:
        entrees.fermer()
        fil.join(2)


def test_deux_fenetres_tk_coexistent():
    """Purpose: Verifier le pompage simultane des consoles voix et clavier.
    Inputs: None. Outputs: None; affichage requis, aucun micro reel.
    """
    tk = pytest.importorskip("tkinter")
    try:
        racine = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Affichage Tk indisponible : {exc}")
    racine.destroy()
    cfg = section("devoir2")["fenetre_voix"]
    clavier = ClavierWindow(cfg, Mock())
    voix = dialogue.VoiceWindow(cfg)
    try:
        voix.afficher_texte("avance")
        clavier.pump()
        voix.pump()
        clavier._saisie.insert(0, "STOP")
        voix.afficher_texte("avance de deux metres")
        voix.pump()
        clavier.pump()
        assert clavier._saisie.get() == "STOP"
        assert voix._label_texte.cget("text") == "avance de deux metres"
        voix.close()
        clavier.pump()
        assert clavier._saisie.get() == "STOP"
    finally:
        voix.close()
        clavier.close()
