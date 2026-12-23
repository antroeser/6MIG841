"""Gestes de securite et pouce absolu, sur mains synthetiques du Devoir 1."""
import math
import pytest
import fabrique_mains as fm
import gesture_commands as gc
from ihr_ros.backends.base import Twist
from thumb_detector import THUMB_IP, THUMB_TIP

IMG_W = IMG_H = 480


def test_paume_prioritaire(devoir1_cfg, projet_cfg):
    """Purpose: Verifier la priorite de la paume sur poing et pouce.
    Inputs: devoir1_cfg, projet_cfg (dict), fixtures. Outputs: None; assertions.
    """
    geste = gc.reconnaitre([fm.main_pouce_leve(), fm.main_poing_ferme(), fm.main_ouverte()],
                           IMG_W, IMG_H, devoir1_cfg, projet_cfg)
    assert geste.nom == gc.ARRET and geste.urgence and geste.twist == Twist()
    assert geste.direction is None


def test_poing_pause(devoir1_cfg, projet_cfg):
    """Purpose: Verifier le poing prioritaire sur le pouce.
    Inputs: devoir1_cfg, projet_cfg (dict), fixtures. Outputs: None; assertions.
    """
    geste = gc.reconnaitre([fm.main_pouce_leve(), fm.main_poing_ferme()], IMG_W, IMG_H,
                           devoir1_cfg, projet_cfg)
    assert geste.nom == gc.PAUSE and not geste.urgence and geste.twist == Twist()
    assert geste.direction is None


@pytest.mark.parametrize("fabrique,attendu", [(fm.main_pouce_leve, (0, 1)),
    (fm.main_pouce_horizontal, (1, 0)), (fm.main_pouce_vers_le_bas, (0, -1))])
def test_pouce_absolu(fabrique, attendu, devoir1_cfg, projet_cfg):
    """Purpose: Verifier les axes absolus et le twist nul du pouce.
    Inputs: fabrique (callable), main; attendu (tuple), direction; devoir1_cfg,
        projet_cfg (dict), fixtures. Outputs: None; assertions.
    """
    geste = gc.reconnaitre([fabrique()], IMG_W, IMG_H, devoir1_cfg, projet_cfg)
    assert geste.nom == gc.PREFERENCE and geste.direction == pytest.approx(attendu)
    assert geste.twist == Twist()


def test_pouce_gauche_image_non_carree(devoir1_cfg, projet_cfg):
    """Purpose: Verifier le repere horizontal et la correction du ratio image.
    Inputs: devoir1_cfg, projet_cfg (dict), fixtures. Outputs: None; assertions.
    """
    main = [(1 - x, y) for x, y in fm.main_pouce_horizontal()]
    geste = gc.reconnaitre([main], 640, 480, devoir1_cfg, projet_cfg)
    assert geste.direction == pytest.approx((-1, 0))
    assert math.hypot(*geste.direction) == pytest.approx(1)


def test_deux_mains_ne_commandent_plus_avance(devoir1_cfg, projet_cfg):
    """Purpose: Verifier la suppression de l'avance a deux mains.
    Inputs: devoir1_cfg, projet_cfg (dict), fixtures. Outputs: None; assertions.
    """
    geste = gc.reconnaitre([fm.main_pouce_leve(), fm.main_pouce_horizontal()],
                           IMG_W, IMG_H, devoir1_cfg, projet_cfg)
    assert geste.direction == pytest.approx((0, 1)) and geste.twist == Twist()


def test_absence_de_geste(devoir1_cfg, projet_cfg):
    """Purpose: Verifier l'absence de preference sans main.
    Inputs: devoir1_cfg, projet_cfg (dict), fixtures. Outputs: None; assertions.
    """
    assert gc.reconnaitre([], IMG_W, IMG_H, devoir1_cfg, projet_cfg) is None


def test_pouce_replie_pas_de_preference(devoir1_cfg, projet_cfg):
    """Purpose: Refuser un pouce en crochet ou degenere comme direction.
    Inputs: devoir1_cfg, projet_cfg (dict), fixtures. Outputs: None; assertions.
    """
    main = fm.main_pouce_leve()
    main[THUMB_TIP] = main[THUMB_IP]
    for points in (main, fm.main_pouce_en_crochet()):
        geste = gc.reconnaitre([points], IMG_W, IMG_H, devoir1_cfg, projet_cfg)
        assert geste is None or geste.direction is None
