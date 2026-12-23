"""Console de commandes clavier isolee des sorties stdout/stderr du projet."""
from __future__ import annotations

from queue import Empty, SimpleQueue
from typing import Callable

from ihr_ros.config import config_path


class ClavierWindow:
    """Les travailleurs deposent des messages; seul le fil principal utilise Tk."""

    def __init__(self, settings: dict, envoyer: Callable[[str], None]):
        """Purpose: Ouvrir une console de dialogue sans journaux techniques.
        Inputs: settings (dict), devoir2.fenetre_voix (dimensions et police
            partagees); envoyer (Callable), destinataire du texte saisi.
        Outputs: None; erreur explicite si configuration ou affichage absent.
        """
        import tkinter as tk
        from tkinter.scrolledtext import ScrolledText

        try:
            largeur = int(settings["largeur_pixels"])
            hauteur = int(settings["hauteur_pixels"])
            police = (str(settings["police_nom"]), int(settings["police_taille"]))
        except KeyError as exc:
            raise KeyError(f"devoir2.fenetre_voix.{exc} absent de {config_path()}") from exc
        self._messages = SimpleQueue()
        self._envoyer = envoyer
        self.fermee = False
        try:
            self._root = tk.Tk()
        except tk.TclError as exc:
            raise RuntimeError(f"Console clavier Tk indisponible : {exc}") from exc
        self._root.title("Projet - Console de commandes clavier")
        self._root.geometry(f"{largeur}x{hauteur}")
        self._historique = ScrolledText(self._root, font=police, wrap="word", state="disabled")
        self._ligne = tk.Frame(self._root)
        self._ligne.pack(side="bottom", fill="x")
        self._historique.pack(fill="both", expand=True)
        self._saisie = tk.Entry(self._ligne, font=police)
        self._saisie.pack(side="left", fill="x", expand=True)
        tk.Button(self._ligne, text="Envoyer", command=self._soumettre).pack(side="right")
        self._saisie.bind("<Return>", self._soumettre)
        self._root.protocol("WM_DELETE_WINDOW", self.close)
        self._saisie.focus_set()
        self.afficher("Saisissez une commande puis Entree. STOP ne demande aucune confirmation.")

    def afficher(self, message: str) -> None:
        """Purpose: Mettre un message de dialogue en attente sans acceder a Tk.
        Inputs: message (str), texte a afficher. Outputs: None; tout fil autorise.
        """
        if not self.fermee:
            self._messages.put(message)

    def _soumettre(self, event=None) -> None:
        """Purpose: Transmettre la saisie sans attendre l'interpretation LLM.
        Inputs: event (Event | None), evenement Tk facultatif. Outputs: None.
        """
        if self.fermee:
            return
        texte = self._saisie.get().strip()
        if not texte:
            return
        self._saisie.delete(0, "end")
        self.afficher(f"clavier > {texte}")
        self._envoyer(texte)

    def pump(self) -> None:
        """Purpose: Afficher les reponses sans modifier la saisie en cours.
        Inputs: None. Outputs: None; a appeler uniquement du fil principal.
        """
        if self.fermee:
            return
        while True:
            try:
                message = self._messages.get_nowait()
            except Empty:
                break
            self._historique.configure(state="normal")
            self._historique.insert("end", message + "\n")
            self._historique.configure(state="disabled")
            self._historique.see("end")
        self._root.update_idletasks()
        self._root.update()

    def close(self) -> None:
        """Purpose: Fermer uniquement la console clavier, de facon idempotente.
        Inputs: None. Outputs: None; a appeler uniquement du fil principal.
        """
        if not self.fermee:
            self.fermee = True
            self._root.destroy()
