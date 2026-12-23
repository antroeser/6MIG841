"""Boucle V3 experimentale pour les deux tortues Turtlesim, jamais un robot physique."""
from __future__ import annotations

import time
from typing import Any

from ihr_ros import config
from ihr_ros.hands import HandTracker, hand_connections
from ihr_ros.overlay import WHITE, RED, GREEN, draw_box, draw_hand, draw_lines
from ihr_ros.turtle_io import open_turtle
import gesture_commands
from arbiter import OBJET, CLAVIER
from dialogue_projet import EntreesProjet, reglages_interpreteur
from navigator import CibleTemporisee, LisseurCible
from object_tracker import ObjectTracker
from pilote_laya import (BoiteLaya, DialogueLaya, PiloteLaya, JournalLaya,
                        charger_modele, requis, decider)
from navigation_obstacles import parametre
from pilote_logits import (AgentLogits, MOTEUR_LOGITS, charger_reglages, configuration_commune,
                           obligatoire, CONFIG_LOGITS)


def verifier_laya() -> dict:
    """Purpose: Charger Vega et tester le contrat de decision sans camera ni ROS.
    Inputs: None; configuration du projet. Outputs: dict, moteur et reponse de test.
    """
    from ihr_ros.backends.base import Pose
    from obstacle_config import obstacle_depuis_config
    projet = config.section('projet')
    cfg = requis(projet, 'laya')
    dimensions = config.section('turtlesim')
    obstacle = obstacle_depuis_config(config.section('devoir2'))
    if obstacle is None:
        raise RuntimeError('devoir2.obstacle absent; test LAYA impossible')
    pose = Pose(dimensions['start_x'], dimensions['start_y'], dimensions['start_theta'])
    journal = JournalLaya(cfg, projet)
    etat = journal.etat(pose, (obstacle.x, obstacle.y),
        obstacle.rayon + projet['marge_obstacle_unites'], dimensions, 0)
    agent = charger_modele(cfg)
    avant = time.monotonic()
    action, details = decider(agent, cfg, etat)
    return {'version': 'V3 LAYA', 'modele': agent.model_id, 'device': str(agent.device),
            'action_test': action, 'latence_s': time.monotonic()-avant,
            'abstain': details.get('abstain'), 'route': details.get('route'),
            'probabilities': details.get('probabilities')}


def preparer_logits(args, projet: dict, dev2: dict) -> tuple:
    """Purpose: Configurer l'adaptateur Ollama sans toucher aux reglages Vega.
    Inputs: args (Namespace), projet/dev2 (dict). Outputs: (agent, cfg V3, reglages logits).
    """
    reglages = charger_reglages()
    cfg = configuration_commune(requis(projet, 'laya'), reglages)
    agent = AgentLogits(dev2, reglages, args.logits_model, args.logits_show_prompt)
    return agent, cfg, reglages


def verifier_logits(args) -> dict:
    """Purpose: Evaluer les cinq consignes simples sans camera, micro ni ROS.
    Inputs: args (Namespace), options de modele. Outputs: dict, resultats et latences.
    """
    from ihr_ros.backends.base import Pose
    from obstacle_config import obstacle_depuis_config
    projet, dev2 = config.section('projet'), config.section('devoir2')
    dimensions = config.section('turtlesim')
    obstacle = obstacle_depuis_config(dev2)
    if obstacle is None:
        raise RuntimeError('devoir2.obstacle absent; diagnostic impossible')
    pose = Pose(dimensions['start_x'], dimensions['start_y'], dimensions['start_theta'])
    agent, cfg, reglages = preparer_logits(args, projet, dev2)
    essais = []
    for attendu, texte in obligatoire(reglages, 'diagnostics', CONFIG_LOGITS).items():
        journal = JournalLaya(cfg, projet)
        journal.ajouter(CLAVIER, texte, 0, pose)
        etat = journal.etat(pose, (obstacle.x, obstacle.y),
            obstacle.rayon + projet['marge_obstacle_unites'], dimensions, 0)
        avant = time.monotonic()
        action, details = decider(agent, cfg, etat)
        essais.append({'commande': texte, 'attendu': attendu, 'correct': action == attendu,
                       'latence_s': time.monotonic()-avant, **details})
    return {'version': 'V3 LOGITS', 'modele': agent.model_id,
            'corrects': sum(e['correct'] for e in essais), 'total': len(essais), 'essais': essais}


def run_laya(args, choisir_mode_entree) -> dict[str, Any]:
    """Purpose: Piloter Turtlesim par Vega, en conservant le verrou d'urgence V2.
    Inputs: args (Namespace), options projet; choisir_mode_entree (Callable),
        resolveur CLI V2. Outputs: dict, compteurs; erreur explicite si echec.
    """
    import cv2
    projet = config.section('projet')
    cfg = requis(projet, 'laya')
    dev1, dev2 = config.section('devoir1'), config.section('devoir2')
    camera, dimensions = config.section('camera'), config.section('turtlesim')
    mode = choisir_mode_entree(args, dev2['input_mode'])
    if args.backend not in (None, 'ros2', 'auto'):
        raise ValueError('V3 exige ROS2 Turtlesim avec la seconde tortue obstacle')
    moteur = MOTEUR_LOGITS if getattr(args, 'logits', False) else 'laya'
    if moteur == MOTEUR_LOGITS:
        agent, cfg, _ = preparer_logits(args, projet, dev2)
    else:
        agent = charger_modele(cfg)
    version = f'V3 {moteur.upper()}'
    boite = BoiteLaya(projet)
    suivi = CibleTemporisee(LisseurCible(projet), projet['modalites'][OBJET]['peremption_s'])
    rayon = parametre(dev2['obstacle'], 'rayon', 'devoir2.obstacle') + parametre(projet, 'marge_obstacle_unites')
    classes = (list(args.classes) if args.classes else
               [projet['target_class'], *projet['fallback_classes']] if args.toutes_classes else [projet['target_class']])
    source = args.source if args.source else int(args.camera_index if args.camera_index is not None else camera['index'])
    capture = cv2.VideoCapture(source)
    mains_tracker = entrees = turtle = pilote = None
    frames = 0
    started = time.monotonic()
    try:
        if isinstance(source, int):
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(camera['frame_width']))
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(camera['frame_height']))
        if not capture.isOpened():
            raise RuntimeError(f'Camera indisponible : {source}')
        mains_tracker = HandTracker(max_hands=int(dev1['max_num_hands']),
            min_detection_confidence=float(dev1['min_detection_confidence']),
            min_tracking_confidence=float(dev1['min_tracking_confidence']))
        objets = ObjectTracker(projet, classes=classes)
        connexions = hand_connections()
        turtle = open_turtle('ros2', node_name='projet_turtle', with_window=not args.no_window)
        if not turtle.is_real_ros2:
            raise RuntimeError('V3 requiert Turtlesim ROS2; aucun repli')
        pilote = PiloteLaya(agent, cfg, projet, boite, turtle, float(dev2['llm_timeout_seconds']), moteur=moteur)
        if mode is not None:
            def fabrique(source, cfg_dialogue, canal):
                """Purpose: Creer dialogue brut. Inputs: source (str), cfg_dialogue (dict),
                canal (BoiteLaya). Outputs: DialogueLaya.
                """
                return DialogueLaya(source, cfg_dialogue, canal, args.confirm_commands)
            entrees = EntreesProjet(mode, args.phrases, reglages_interpreteur(dev2, projet), boite,
                clavier_terminal=args.keyboard_terminal, fabrique_dialogue=fabrique)
        print(f'[{moteur}] {version} experimentale : anticollision NON appliquee; Turtlesim uniquement')
        print(f'[{moteur}] entrees={mode} confirmation={args.confirm_commands}')
        quit_keys = {int(k) for k in dev1['quit_key_codes']}
        while True:
            if entrees is not None:
                entrees.pump()
            if boite.securite(time.monotonic()) is not None:
                pilote.immobiliser()
            ok, frame = capture.read()
            if not ok or frame is None:
                boite.signaler_stimulus(time.monotonic())
                pilote.immobiliser()
                suivi.reset()
                # Pas d'inference reutilisable apres une rupture de perception.
                pilote.journal.reset()
                if args.source:
                    break
                continue
            if camera['flip_horizontal'] and not args.source:
                frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            mains = mains_tracker.process(frame)
            geste = gesture_commands.reconnaitre([m.landmarks for m in mains], width, height, dev1, projet)
            urgence = geste is not None and geste.urgence
            pause = geste is not None and geste.nom == gesture_commands.PAUSE
            boite.observer_geste(time.monotonic(), urgence, pause)
            if urgence or pause:
                pilote.immobiliser()
            detection = objets.suivre(frame)
            turtle.spin_once(0.0)
            pose = turtle.pose()
            obstacle = turtle.backend.obstacle_pose()
            valide = turtle.backend.pose_received() and obstacle is not None
            instant = time.monotonic()
            boite.observer_stimuli(instant, detection is not None or geste is not None or not valide)
            verrou = boite.securite(instant) is not None
            if verrou or not valide or pilote.generation != boite.jeton():
                suivi.reset()
            cible = suivi.mettre_a_jour(detection.centre_turtlesim if detection else None, instant) if not verrou and valide else None
            action = pilote.tick(pose, obstacle, rayon, dimensions, cible,
                geste.direction if geste else None, instant, urgence or pause, valide)
            frames += 1
            if not args.headless:
                for main in mains:
                    draw_hand(frame, main.landmarks, connexions)
                if detection is not None:
                    draw_box(frame, *detection.boite, f'{detection.classe} {detection.confiance:.2f}')
                draw_lines(frame, [(f'{version} : {action}', GREEN),
                    (f'STOP : {verrou} | pause : {pause}', RED if verrou or pause else WHITE),
                    (f'Chevauchements : {pilote.collisions} (non bloques)', RED if pilote.chevauche else WHITE)])
                cv2.imshow(f'Projet {version}', frame)
                if (cv2.waitKey(1) & 0xFF) in quit_keys:
                    break
            if args.max_frames and frames >= args.max_frames:
                break
    finally:
        if pilote is not None:
            pilote.immobiliser()
        elif turtle is not None:
            turtle.stop()
        if entrees is not None:
            entrees.fermer()
        if mains_tracker is not None:
            mains_tracker.close()
        capture.release()
        if not args.headless:
            cv2.destroyAllWindows()
        if turtle is not None:
            turtle.close()
    ecoule = time.monotonic()-started
    return {'version': version, 'trames': frames, 'ips': round(frames/ecoule, 2) if ecoule else 0,
            'derniere_modalite': moteur, 'journal_arbitrage': [], 'decisions': pilote.decisions,
            'chevauchements': pilote.collisions}
