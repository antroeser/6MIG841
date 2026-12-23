"""Orchestration YOLO (cible), pouce (cout du chemin), securite et voix.

Lancement inchange : python projet/code/projet_turtle.py.
Code de sortie : 0 succes, 2 arguments invalides, autre valeur erreur.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_ICI = Path(__file__).resolve().parent
_RACINE = _ICI.parent.parent
sys.path.insert(0, str(_ICI))
sys.path.insert(0, str(_RACINE / "lab1" / "code"))
sys.path.insert(0, str(_RACINE / "dev1" / "code"))
sys.path.insert(0, str(_RACINE / "dev2" / "code"))

from ihr_ros import config  # noqa: E402
from ihr_ros.backends.base import Twist  # noqa: E402
from ihr_ros.hands import HandTracker, hand_connections  # noqa: E402
from ihr_ros.overlay import AMBER, CYAN, GREEN, RED, WHITE, draw_box, draw_hand, draw_lines, put_text  # noqa: E402
from ihr_ros.turtle_io import open_turtle  # noqa: E402

import gesture_commands  # noqa: E402
from arbiter import (Arbitrage, JournalArbitrage, arbitrer_projet, OBJET, GESTE,
                     SOURCES_MANUELLES, AUCUNE)  # noqa: E402
from commandes_projet import BoiteCommandes, CommandesProjet  # noqa: E402
from dialogue_projet import EntreesProjet, reglages_interpreteur  # noqa: E402
from navigator import CibleTemporisee, LisseurCible, calculer_consigne  # noqa: E402
from navigation_obstacles import SuiveurChemin, parametre
from object_tracker import ObjectTracker  # noqa: E402


def configure_streams() -> None:
    """Forcer utf-8 sur stdout et stderr, sans jamais lever (console cp1252)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            try:
                reconfigure(errors="replace")
            except (ValueError, OSError):
                pass


def construire_lignes(arbitrage, geste, detection, consigne, fps: float,
                      pose) -> list[tuple[str, tuple[int, int, int]]]:
    """
    --------------------------------------------------------------------------
    Purpose:
        Composer l'affichage tete haute. La modalite retenue ET les modalites
        ecartees y figurent : c'est ce que le rendu Projet2 ne montrait pas, et
        c'est ce qui rend l'arbitrage comprehensible pendant la demonstration.

    Inputs:
        arbitrage (Arbitrage): decision de l'arbitre
        geste (Geste | None): geste reconnu sur la trame
        detection (Detection | None): objet suivi sur la trame
        consigne (Consigne | None): consigne de navigation
        fps (float): cadence mesuree
        pose (Pose): pose courante de la tortue

    Outputs:
        lignes (list): couples (texte, couleur BGR)
    --------------------------------------------------------------------------
    """
    couleur = RED if arbitrage.modalite == "aucune" else GREEN
    if geste is not None and geste.urgence:
        couleur = RED

    lignes = [
        (f"arbitrage : {arbitrage.describe()}", couleur),
        (f"tortue    : x={pose.x:5.2f} y={pose.y:5.2f} th={pose.theta:+6.3f}   "
         f"{fps:4.1f} ips", WHITE),
    ]
    lignes.append((f"geste     : {geste.describe() if geste else 'aucun'}",
                   CYAN if geste else WHITE))
    lignes.append((f"objet     : {detection.describe() if detection else 'aucun'}",
                   AMBER if detection else WHITE))
    if consigne is not None:
        lignes.append((f"navigation: {consigne.describe()}", WHITE))
    return lignes


def appliquer_securite(arbitrage: Arbitrage, cible_presente: bool,
                       geste: gesture_commands.Geste | None = None) -> Arbitrage:
    """Purpose: Interdire le mouvement pendant un geste de securite ou un suivi sans cible.
    Inputs: arbitrage (Arbitrage), commande candidate; cible_presente (bool);
        geste (Geste | None), observation de la trame courante.
    Outputs: Arbitrage, commande intacte si autorisee ou deja immobile, sinon arret.
    """
    if geste is not None and (geste.urgence or geste.nom == gesture_commands.PAUSE):
        return Arbitrage(Twist(), "geste", geste.describe(),
                         arbitrage.candidates, arbitrage.perimees)
    if not cible_presente and arbitrage.modalite in (OBJET, GESTE) and arbitrage.twist != Twist():
        return Arbitrage(Twist(), "aucune", "cible YOLO absente",
                         arbitrage.candidates, arbitrage.perimees)
    return arbitrage


def choisir_mode_entree(args: argparse.Namespace, mode_config: str) -> str | None:
    """Purpose: Resoudre les options d'entree sans ouvrir de camera ni de micro.
    Inputs: args (Namespace), options CLI; mode_config (str), devoir2.input_mode.
    Outputs: str | None, mode actif; ValueError pour des options incompatibles.
    """
    if args.no_input:
        if args.no_voice or args.input is not None or args.keyboard_terminal:
            raise ValueError("--no-input ne peut pas etre combine avec une option d'entree")
        return None
    if args.no_voice:
        if args.input == "micro":
            raise ValueError("--no-voice est incompatible avec --input micro")
        mode = "script" if args.input == "script" else "clavier"
    else:
        mode = args.input or mode_config
    if mode not in ("auto", "micro", "clavier", "script"):
        raise ValueError(f"Mode d'entree inconnu : {mode}")
    if args.keyboard_terminal and mode not in ("auto", "clavier"):
        raise ValueError("--keyboard-terminal necessite --input auto ou clavier")
    return mode


def run(args: argparse.Namespace) -> dict[str, Any]:
    """
    --------------------------------------------------------------------------
    Purpose:
        Boucle principale : fusionner cible YOLO et preference du pouce dans le
        chemin, arbitrer la voix et les arrets, commander et afficher.

    Inputs:
        args (Namespace): arguments de la ligne de commande

    Outputs:
        resume (dict): trames, cadence, journal d'arbitrage, modalites vues
    --------------------------------------------------------------------------
    """
    if getattr(args, "laya", False) or getattr(args, "logits", False):
        from projet_laya import run_laya
        return run_laya(args, choisir_mode_entree)

    import cv2

    devoir1_cfg = config.section("devoir1")
    devoir2_cfg = config.section("devoir2")
    projet_cfg = config.section("projet")
    camera_cfg = config.section("camera")
    mode_entree = choisir_mode_entree(args, devoir2_cfg["input_mode"])

    # --- perception ------------------------------------------------------------
    source: str | int = args.source if args.source else int(
        args.camera_index if args.camera_index is not None else camera_cfg["index"]
    )
    capture = cv2.VideoCapture(source)
    if isinstance(source, int):
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(camera_cfg["frame_width"]))
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(camera_cfg["frame_height"]))
    if not capture.isOpened():
        raise SystemExit(
            f"ERREUR : source '{source}' impossible a ouvrir. "
            "Verifier avec : python Lab1/code/check_env.py --camera"
        )

    if args.classes:
        classes = [str(c) for c in args.classes]
    elif args.toutes_classes:
        classes = [str(projet_cfg["target_class"])] + [
            str(c) for c in projet_cfg["fallback_classes"]
        ]
    else:
        classes = [str(projet_cfg["target_class"])]

    tracker_mains = HandTracker(
        max_hands=int(devoir1_cfg["max_num_hands"]),
        min_detection_confidence=float(devoir1_cfg["min_detection_confidence"]),
        min_tracking_confidence=float(devoir1_cfg["min_tracking_confidence"]),
    )
    tracker_objets = ObjectTracker(projet_cfg, classes=classes)
    connexions = hand_connections()

    # --- decision --------------------------------------------------------------
    boite = BoiteCommandes(projet_cfg)
    commandes = CommandesProjet(projet_cfg, config.section("turtlesim"), devoir2_cfg["obstacle"])
    journal = JournalArbitrage()
    suivi_cible = CibleTemporisee(
        LisseurCible(projet_cfg),
        parametre(projet_cfg.get("modalites", {}).get(OBJET, {}),
                  "peremption_s", f"projet.modalites.{OBJET}"))
    suiveur = SuiveurChemin(
        projet_cfg,
        config.section("turtlesim"),
        devoir2_cfg["obstacle"],
    )

    turtle = open_turtle(args.backend, node_name="projet_turtle",
                         with_window=not args.no_window)

    entrees = None
    if mode_entree is not None:
        try:
            entrees = EntreesProjet(mode_entree, args.phrases,
                                    reglages_interpreteur(devoir2_cfg, projet_cfg), boite,
                                    clavier_terminal=args.keyboard_terminal)
        except Exception:
            turtle.stop()
            tracker_mains.close()
            capture.release()
            turtle.close()
            raise

    print(f"Projet - classes suivies : {', '.join(classes)}")
    print(f"[arbitrage] mode initial : {commandes.mode}")
    print(f"Mode d'entree : {mode_entree or 'desactive'}")

    quit_keys = {int(code) for code in devoir1_cfg["quit_key_codes"]}
    frames = 0
    started = time.monotonic()
    fps = 0.0
    dernier_arbitrage = None
    derniere_pose_a = None
    commandes_emises = []

    try:
        while True:
            if entrees is not None:
                entrees.pump()
            if boite.securite(time.monotonic()) is not None:
                turtle.stop()
            ok, frame = capture.read()
            if not ok or frame is None:
                boite.signaler_stimulus(time.monotonic())
                turtle.stop()
                suiveur.reset()
                suivi_cible.reset()
                commandes.derniere_source = None
                commandes.suspendre_routes(None)
                if args.source:
                    break
                continue
            if bool(camera_cfg["flip_horizontal"]) and not args.source:
                frame = cv2.flip(frame, 1)

            maintenant = time.monotonic()
            height, width = frame.shape[:2]

            # --- modalite GESTE ------------------------------------------------
            mains = tracker_mains.process(frame)
            geste = gesture_commands.reconnaitre(
                [m.landmarks for m in mains], width, height, devoir1_cfg, projet_cfg
            )
            pouce = geste.direction if geste is not None else None
            geste_securite = geste is not None and (geste.urgence or geste.nom == gesture_commands.PAUSE)
            boite.observer_geste(time.monotonic(),
                                 geste is not None and geste.urgence,
                                 geste is not None and geste.nom == gesture_commands.PAUSE)
            if geste_securite:
                turtle.stop()

            # --- perception et candidats ------------------------------------
            detection = tracker_objets.suivre(frame)
            turtle.spin_once(0.0)
            pose = turtle.pose()
            depart = (pose.x, pose.y)
            maintenant = time.monotonic()
            periode = max(commandes.periode, maintenant - derniere_pose_a) if derniere_pose_a is not None else commandes.periode
            derniere_pose_a = maintenant
            poses_valides = (not turtle.is_real_ros2 or
                (turtle.backend.pose_received() and turtle.backend.obstacle_pose() is not None))
            # Utiliser la detection brute, pas la consigne retenue ni la cible lissee.
            boite.observer_stimuli(maintenant, detection is not None or geste is not None
                                   or not poses_valides)
            generation_precedente = commandes.generation
            commandes.synchroniser(boite)
            commandes.observer_pose(pose)
            obstacle = turtle.backend.obstacle_pose() if turtle.is_real_ros2 else None
            securite = boite.securite(maintenant)
            if securite is not None or not poses_valides or commandes.generation != generation_precedente:
                suivi_cible.reset()
                suiveur.reset()
            # La memoire de suivi ne constitue jamais un stimulus de securite.
            # Aucun objectif anterieur au STOP ne doit etre reactive par elle.
            cible = (suivi_cible.mettre_a_jour(
                detection.centre_turtlesim if detection is not None else None, maintenant)
                if securite is None and poses_valides else None)
            if cible is None:
                suiveur.reset()
            consigne = None
            if pouce is not None and securite is None:
                commandes.direction(depart, None, None, pouce)  # remplace une preference persistante
            if geste_securite and securite is None:
                securite = Arbitrage(Twist(), GESTE, geste.describe())
            elif not poses_valides and securite is None:
                securite = Arbitrage(Twist(), AUCUNE, "attente des poses ROS 2 (tortue/obstacle)")

            objet = (Arbitrage(Twist(), OBJET, "cible YOLO presente") if cible is not None else None)
            manuelles = commandes.disponibles()
            selection_mode = commandes.mode
            selection = arbitrer_projet(selection_mode, objet, manuelles, pouce is not None, securite)

            # --- calcul de la seule trajectoire retenue -----------------------
            if securite is None and selection.modalite in (OBJET, GESTE) and cible is not None:
                # Un objectif visuel retenu remplace les plans manuels, il ne les
                # suspend pas. Une pause seule ne les annule pas.
                commandes.annuler_mouvements("objectif YOLO prioritaire")
                manuelles = commandes.disponibles()
                direction = commandes.direction(depart, cible, obstacle, pouce)
                if not turtle.is_real_ros2:
                    consigne = calculer_consigne(pose, cible, projet_cfg)
                    twist = consigne.twist
                    motif = f"{detection.classe if detection is not None else 'derniere cible YOLO'} -> {consigne.phase}"
                else:
                    point = suiveur.prochain_point(depart, cible, obstacle, maintenant,
                                                   direction=direction)
                    if point is None:
                        twist = Twist()
                        motif = f"navigation arretee : {suiveur.erreur or 'cible atteinte'}"
                    else:
                        reglage_point = dict(projet_cfg)
                        reglage_point["goal_tolerance"] = (
                            float(projet_cfg["goal_tolerance"])
                            if suiveur.index == len(suiveur.points) - 1
                            else parametre(projet_cfg, "tolerance_point_unites"))
                        reglage_point["linear_speed"] = min(
                            float(projet_cfg["linear_speed"]),
                            parametre(projet_cfg, "vitesse_suivi_max_unites_s"))
                        consigne = calculer_consigne(pose, point, reglage_point)
                        twist = consigne.twist
                        motif = f"Theta* point {suiveur.index + 1}/{len(suiveur.points)}"
                objet = Arbitrage(twist, OBJET, motif)
            elif securite is None and selection.modalite in SOURCES_MANUELLES:
                # Une cible visuelle evincee ne doit pas reapparaitre depuis
                # sa seule memoire a la fin du mouvement manuel.
                suivi_cible.reset()
                # Seul le plan manuel retenu avance.
                manuelles.update(commandes.candidates(pose, obstacle, periode, selection.modalite, pouce, maintenant))

            # --- arbitrage final et unique publication ------------------------
            # Le verrou protege la verification finale contre un STOP arrive
            # pendant YOLO, Theta* ou l'interpretation d'une autre source.
            instant_decision = time.monotonic()
            with boite.verrou:
                verrou = boite.securite(instant_decision)
                if verrou is not None:
                    securite = verrou
                elif boite.generation != commandes.generation:
                    securite = Arbitrage(Twist(), AUCUNE, "commandes invalidees; resynchronisation")
                # La selection initiale reste valable pour cette trame, meme
                # si une directive de mode est executee en tete d'une sequence.
                arbitrage = arbitrer_projet(
                    selection_mode, objet, manuelles, pouce is not None, securite)
                if securite is not None or arbitrage.modalite not in (OBJET, GESTE):
                    suiveur.reset()
                commandes.suspendre_routes(arbitrage.modalite if securite is None else None)
                dernier_arbitrage = arbitrage
                if journal.observer(instant_decision, arbitrage):
                    print(f"[arbitrage] {arbitrage.describe()}")
                turtle.drive(linear=arbitrage.twist.linear_x, angular=arbitrage.twist.angular_z)
                if securite is None and arbitrage.modalite in SOURCES_MANUELLES:
                    commandes.derniere_source = arbitrage.modalite
                    if arbitrage.twist != Twist():
                        if not commandes_emises or commandes_emises[-1] != (arbitrage.modalite, arbitrage.motif):
                            commandes_emises.append((arbitrage.modalite, arbitrage.motif))
            turtle.spin_once(0.0)

            frames += 1
            ecoule = time.monotonic() - started
            if ecoule > 0:
                fps = frames / ecoule

            if not args.headless:
                for main in mains:
                    draw_hand(frame, main.landmarks, connexions)
                if detection is not None:
                    x1, y1, x2, y2 = detection.boite
                    draw_box(frame, x1, y1, x2, y2,
                             f"{detection.classe} {detection.confiance:.2f}")
                lignes = construire_lignes(arbitrage, geste, detection, consigne, fps, turtle.pose())
                if (detection is None and cible is not None and securite is None
                        and arbitrage.modalite in (OBJET, GESTE)):
                    lignes.append(("YOLO : derniere cible memorisee", AMBER))
                lignes.append((f"mode : {commandes.mode} | preference : {commandes.preference or 'aucune'}", WHITE))
                draw_lines(frame, lignes)
                put_text(frame, "q / Echap : quitter", (12, height - 14), WHITE, 0.45, 1)
                cv2.imshow("Projet - objet, geste et voix", frame)
                if (cv2.waitKey(1) & 0xFF) in quit_keys:
                    break

            if args.max_frames and frames >= args.max_frames:
                break
    finally:
        turtle.stop()
        if entrees is not None:
            entrees.fermer()
        tracker_mains.close()
        capture.release()
        if not args.headless:
            cv2.destroyAllWindows()
        turtle.close()

    return {
        "trames": frames,
        "ips": round(fps, 2),
        "classes_suivies": classes,
        "modalites_declarees": [GESTE, OBJET, *SOURCES_MANUELLES],
        "mode_priorite": commandes.mode,
        "derniere_modalite": dernier_arbitrage.modalite if dernier_arbitrage else AUCUNE,
        "journal_arbitrage": [(round(t - started, 2), m, r) for t, m, r in journal.entrees],
        "commandes_vocales": [motif for source, motif in commandes_emises if source == SOURCES_MANUELLES[0]],
        "commandes_manuelles": commandes_emises,
        "erreur_fil_vocal": "; ".join(entrees.erreurs + [fil.erreur for fil in entrees.fils.values() if fil.erreur]) if entrees else "",
    }


def main(argv: list[str] | None = None) -> int:
    configure_streams()
    parser = argparse.ArgumentParser(
        description="Projet - commander la tortue par objet, geste et voix."
    )
    parser.add_argument("--camera-index", type=int, default=None)
    parser.add_argument("--source", default=None, help="fichier video au lieu de la camera")
    parser.add_argument("--classes", nargs="*", default=None,
                        help="classes YOLO suivies (defaut : projet.target_class)")
    parser.add_argument("--toutes-classes", action="store_true",
                        help="suivre aussi les classes de repli de la configuration")
    parser.add_argument("--backend", default=None, choices=["ros2", "sim", "auto"])
    parser.add_argument("--no-window", action="store_true",
                        help="ne pas ouvrir la fenetre du substitut de tortue")
    parser.add_argument("--no-voice", action="store_true",
                        help="desactiver le micro, conserver le clavier")
    parser.add_argument("--no-input", action="store_true",
                        help="desactiver le micro et le clavier")
    parser.add_argument("--keyboard-terminal", action="store_true",
                        help="saisir dans le terminal principal au lieu de la console clavier isolee")
    parser.add_argument("--input", default=None,
                        choices=["micro", "clavier", "script", "auto"],
                        help="auto : micro et clavier simultanes; ou source unique")
    parser.add_argument("--phrases", nargs="*", default=None,
                        help="phrases du mode script de la modalite vocale")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--json", action="store_true")
    moteurs = parser.add_mutually_exclusive_group()
    moteurs.add_argument("--laya", action="store_true", help="V3 experimentale Vega (Turtlesim uniquement)")
    moteurs.add_argument("--laya-check", action="store_true", help="charger et tester Vega sans deplacement")
    moteurs.add_argument("--logits", action="store_true", help="V3 experimentale Ollama par logprobs (Turtlesim uniquement)")
    moteurs.add_argument("--logits-check", action="store_true", help="tester les cinq commandes sans deplacement")
    parser.add_argument("--logits-model", default=None, help="tag Ollama; defaut : devoir2.llm_model")
    parser.add_argument("--logits-show-prompt", action="store_true", help="afficher les requetes Ollama completes")
    parser.add_argument("--confirm-commands", action=argparse.BooleanOptionalAction, default=False,
                        help="V3 : confirmation du texte vocal et clavier; sans effet en V2")
    args = parser.parse_args(argv)

    if (args.logits_model is not None or args.logits_show_prompt) and not (args.logits or args.logits_check):
        parser.error("--logits-model et --logits-show-prompt exigent --logits ou --logits-check")
    if args.logits_check:
        from projet_laya import verifier_logits
        print(json.dumps(verifier_logits(args), indent=2, ensure_ascii=False))
        return 0
    if args.laya_check:
        from projet_laya import verifier_laya
        print(json.dumps(verifier_laya(), indent=2, ensure_ascii=False))
        return 0

    try:
        choisir_mode_entree(args, config.section("devoir2")["input_mode"])
    except ValueError as exc:
        parser.error(str(exc))
    resume = run(args)

    if args.json:
        print(json.dumps(resume, indent=2, ensure_ascii=False))
    else:
        print(f"\n{resume['trames']} trames, {resume['ips']} ips, "
              f"derniere modalite : {resume['derniere_modalite']}")
        if args.laya or args.logits:
            print(json.dumps(resume, ensure_ascii=False))
        for instant, modalite, motif in resume["journal_arbitrage"]:
            print(f"  {instant:6.2f}s  {modalite:8s} {motif}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
