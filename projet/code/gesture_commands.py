"""Gestes de securite et preference de contournement, sans commande de mouvement."""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dev1" / "code"))

from ihr_ros.backends.base import Twist
from ihr_ros.config import config_path
from thumb_detector import THUMB_IP, THUMB_TIP, FINGERS, analyse_hand, to_pixels

ARRET = "arret_urgence"
PAUSE = "pause"
PREFERENCE = "pouce_contournement"


@dataclass(frozen=True)
class Geste:
    """Un geste de securite ou une direction unitaire dans le repere Turtlesim."""

    nom: str
    twist: Twist
    urgence: bool = False
    detail: str = ""
    direction: tuple[float, float] | None = None

    def describe(self) -> str:
        """Purpose: Afficher le geste. Inputs: self (Geste). Outputs: str, description."""
        marque = "URGENCE " if self.urgence else ""
        return f"{marque}{self.nom}{' - ' + self.detail if self.detail else ''}"


def reconnaitre(hands_landmarks: Sequence[Sequence[Any]], image_width: int,
                image_height: int, devoir1_cfg: dict[str, Any],
                projet_cfg: dict[str, Any]) -> Geste | None:
    """Purpose: Reconnaitre un arret, une pause ou la direction du pouce tendu.
    Details: Priorite globale a la paume puis au poing; premiere main directionnelle
        valide sinon. La phalange IP->TIP est inversee en y, jamais selon le cap robot.
    Inputs: hands_landmarks (Sequence), mains MediaPipe; image_width et image_height
        (int), pixels; devoir1_cfg et projet_cfg (dict), sections de ihr_config.json.
    Outputs: Geste ou None. Aucune vitesse non nulle; configuration absente: KeyError.
    """
    for section, cfg, keys in (
        ("devoir1", devoir1_cfg, ("min_hand_scale_px", "min_vector_norm",
                                 "thumb_vertical_angle_deg", "required_folded_fingers")),
        ("projet", projet_cfg, ("gesture_open_hand_fingers",)),
    ):
        for key in keys:
            if key not in cfg:
                raise KeyError(f"{section}.{key} absent de {config_path()}")
    verdicts = [(hand, analyse_hand(hand, image_width, image_height, devoir1_cfg))
                for hand in hands_landmarks]
    valides = [(hand, v) for hand, v in verdicts
               if v.hand_scale_px >= float(devoir1_cfg["min_hand_scale_px"])]
    for _, v in valides:
        if v.folded_fingers == int(projet_cfg["gesture_open_hand_fingers"]):
            return Geste(ARRET, Twist(), urgence=True, detail="paume ouverte")
    for _, v in valides:
        if v.folded_fingers == len(FINGERS) and not v.thumb_extended:
            return Geste(PAUSE, Twist(), detail="poing ferme")
    for hand, v in valides:
        if not v.thumb_extended:
            continue
        points = to_pixels(hand, image_width, image_height)
        ip, tip = points[THUMB_IP], points[THUMB_TIP]
        dx, dy = tip[0] - ip[0], ip[1] - tip[1]
        norme = math.hypot(dx, dy)
        if norme <= float(devoir1_cfg["min_vector_norm"]):
            continue
        angle = math.degrees(math.atan2(dy, dx))
        return Geste(PREFERENCE, Twist(), detail=f"angle absolu {angle:+.1f} deg",
                     direction=(dx / norme, dy / norme))
    return None
