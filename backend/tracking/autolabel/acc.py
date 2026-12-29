"""Visual checks for the Harvard–Duke broadcast only.

Both teams wear sleeveless jerseys (white with blue trim or black with red
trim). Staff wear solid pullovers. The floor is pale wood with blue paint.
These are cues for this camera, not defaults for a new game.
"""

import cv2
import numpy as np

GROUP = "g006-a"
POLICY = "harvard-duke-uniforms-and-ball-v1"


def crop(image, box):
    height, width = image.shape[:2]
    x, y, right, bottom = np.clip(np.rint(box[:4]).astype(int), 0, [width, height] * 2)
    return image[y:bottom, x:right]


def ball_visible(image, row):
    """Require orange leather in the centre, allowing for seams, blur and fingers."""
    patch = crop(image, row)
    h, w = patch.shape[:2]
    if min(w, h) < 4:
        return False
    core = patch[h // 5 : h - h // 5, w // 5 : w - w // 5]
    hue, saturation, value = cv2.split(cv2.cvtColor(core, cv2.COLOR_BGR2HSV))
    blue, green, red = cv2.split(core.astype(np.int16))
    # Pale graphics, heads and shaded brown objects can sustain a track too.
    # A weak detection needs stronger colour separation from skin and wood.
    orange = (
        ((hue < 16) | (hue > 174))
        & (saturation > 100)
        & (value >= 70)
        & (red - green >= (48 if row[4] < 0.5 else 38))
        & (red - blue >= 40)
    )
    return orange.mean() >= 0.35


def stripes(person):
    """Contrast of a repeating light/dark pattern on the upper body.

    Look across the shirt at several spacings. The weakest white bar must
    beat both dark separators, even across colour channels. Vertical averaging
    favours stripes over horizontal writing. A second, stricter score requires
    both outside black bars too, for changing a player's suggested role.
    """
    shirt = person[15:90, 7:89]
    smooth = cv2.blur(shirt, (1, 5)).astype(np.float32)
    light, dark = smooth.min(2), smooth.max(2)
    partial = full = 0.0
    for step in range(2, 11):
        n = light.shape[1] - 6 * step
        # Keep the middle stripe near the torso, away from adjacent bodies.
        margin = max(0, n // 2 - 21)
        white = np.minimum.reduce([light[:, k * step : k * step + n] for k in (1, 3, 5)])
        black = np.maximum(dark[:, 2 * step : 2 * step + n], dark[:, 4 * step : 4 * step + n])
        outer = np.maximum(dark[:, :n], dark[:, -n:])
        for complete, bars in ((False, black), (True, np.maximum(black, outer))):
            contrast = np.maximum(white - bars, 0)[:, margin : n - margin].max(axis=1)
            score = float(cv2.blur(contrast, (1, 16)).max())
            if complete:
                full = max(full, score)
            else:
                partial = max(partial, score)
    return partial, full


def jersey(person, close_up):
    """Check trim or markings in the fabric, including below the chest on close-ups."""
    torso = person[35:125, 16:80]
    hue, sat, value = cv2.split(cv2.cvtColor(torso, cv2.COLOR_BGR2HSV))
    dark = (value < 77) & (sat < 170)
    white = (value > 128) & (sat < 74)
    red = ((hue > 157) | (hue < 5)) & (sat > 70) & (value > 50)
    blue = (hue >= 100) & (hue <= 130) & (sat > 100) & (value > 64)

    def marked(fabric, lettering):
        local = cv2.blur(fabric.astype(np.float32), (15, 15))
        return ((local > 0.41) & lettering).mean()

    # Require contrasting detail surrounded by team colours. Solid jackets
    # against pale wood and jerseys against blue paint can have similar means.
    crimson = marked(dark, red)
    light = marked(dark, (sat < 100) & (value > 92))
    trim = marked(white, blue | dark)
    if close_up:
        harvard = dark.mean() >= 0.18 and (crimson >= 0.008 or light >= 0.03)
        duke = 0.18 <= white.mean() <= 0.8 and trim >= 0.018 and blue.mean() <= 0.30
        return harvard or duke
    harvard = dark.mean() >= 0.08 and (crimson >= 0.003 or light >= 0.01)
    duke = white.mean() >= 0.15 and trim >= 0.012
    return harvard or duke


class Court:
    """Use contiguous floor regions in this shot, never a fixed court polygon."""

    def __init__(self, image):
        self.image = image
        small = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
        h, s, v = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
        wood = (h >= 8) & (h <= 27) & (s >= 20) & (s <= 111) & (v > 162)
        paint = (h >= 106) & (h <= 128) & (s > 145) & (v > 78) & (v < 200)
        # Blue is also the colour of the stands and warmups. Require hardwood
        # in the shot or a large patch of blue court before checking the feet.
        kernel = np.ones((9, 9), np.uint8)
        wood = cv2.morphologyEx(wood.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        paint = cv2.morphologyEx(paint.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        self.has_floor = wood.mean() >= 0.055 or paint.mean() >= 0.28
        self.floor = wood | paint

    def on_court(self, box, *, crowded=False):
        if not self.has_floor:
            return False
        height, width = self.image.shape[:2]
        x, y, right, bottom = np.array(box) / [width, height, width, height]
        # On wide shots the bench can occupy the bottom edge. Do not infer a
        # substitute's position from the court visible behind their shoulders.
        if bottom > 0.99 and y > 0.55:
            return False
        # Look around the feet, including either side of a player in a crowd.
        # The picture may cut off the legs entirely during a close-up.
        pad = max((right - x) * 0.8, 0.075 if crowded else 0.04)
        below = 0.6 if crowded else 0.35
        zone = crop(
            self.floor,
            [(x - pad) * 320, (bottom - 0.4 * (bottom - y)) * 180,
             (right + pad) * 320, (bottom + below * (bottom - y)) * 180],
        )
        return bool(zone.size and zone.mean() > 0.035)

    def role(self, box, prior, votes):
        """Return a supported role or a reason to leave the person for manual review."""
        patch = crop(self.image, box)
        if not patch.size:
            return None, "empty_crop"
        person = cv2.resize(patch, (96, 160))
        shirt = person[27:80, 22:74]
        hue, sat, value = cv2.split(cv2.cvtColor(shirt, cv2.COLOR_BGR2HSV))
        dark = ((value < 80) & (sat < 170)).mean()
        white = ((value > 132) & (sat < 72)).mean()
        blue = ((hue >= 100) & (hue <= 130) & (sat > 100) & (value > 64)).mean()
        red = (((hue >= 160) | (hue <= 6)) & (sat > 75) & (value > 58)).mean()
        player, referee = votes.mean(axis=0)
        partial, full = stripes(person)
        # Officials routinely stand beyond the line. A high person confidence
        # or a black long-sleeve shirt alone must never turn a coach into one.
        if blue < 0.4 and red < 0.2 and dark >= 0.12:
            clear = full >= 65 and dark >= 0.36 and 0.05 <= white < 0.40
            likely = prior == 1 or referee > player or (referee >= 0.1 and player < 0.45 and dark > 0.3)
            side_view = referee >= 0.5 and partial >= 5 and white < 0.4
            if clear or (likely and partial >= 22) or (referee > player and (partial >= 10 or side_view)):
                return 1, "striped_shirt"
        if prior == 1 and (player < 0.5 or player <= referee):
            return None, "no_striped_shirt"
        if box[1] < 2 and patch.shape[0] < self.image.shape[0] * 0.35:
            return None, "cropped_torso"
        close_up = patch.shape[0] > self.image.shape[0] * 0.45
        if not self.on_court(box, crowded=not close_up and player >= 0.4):
            return None, "off_court"
        if player < 0.25 or player <= referee:
            return None, "weak_player_role"
        if red > 0.28 or (blue > 0.32 and player < 0.6):
            return None, "no_team_jersey"
        # At broadcast distance the jersey markings can be just a few pixels.
        # Use chest contrast as additional evidence on these small bodies.
        contrast = (dark >= 0.1 and (white >= 0.015 or red >= 0.008)) or (
            white >= 0.15 and (dark >= 0.035 or blue >= 0.012)
        )
        if not (contrast and not close_up) and not jersey(person, close_up):
            return None, "no_team_jersey"
        return 0, "team_jersey"
