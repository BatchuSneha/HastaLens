"""Hand-shape features and a plain-English description of a hand, from MediaPipe world landmarks.

hand_features: 229 numbers (210 pairwise distances, 15 joint bends, 4 finger-spread angles). Only distances and
angles, so they don't change when the hand is moved, rotated, scaled or mirrored (left vs right hand). Ported
unchanged from the earlier Natya_Analysis recognizer, so the trained weights carry over.

describe_hand: which fingers are straight/bent and which fingertips touch the thumb. Used in the reasoning shown
to the user ("index straight, thumb tip touching the ring fingertip -> Mayura").
"""
import numpy as np

CHAINS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]]
FINGERS = ["thumb", "index", "middle", "ring", "little"]
PAIRS = [(i, j) for i in range(21) for j in range(i + 1, 21)]
N_FEATURES = len(PAIRS) + 15 + 4


def _cos(u, v):
    return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))


def _normalise(world):
    p = np.asarray(world, dtype=np.float64)
    p = p - p[0]
    scale = np.mean([np.linalg.norm(p[k]) for k in (5, 9, 13, 17)]) + 1e-9  # wrist to knuckles
    return p / scale


def hand_features(world):
    """world: (21, 3) MediaPipe world landmarks -> (N_FEATURES,) float32 vector."""
    p = _normalise(world)
    f = [float(np.linalg.norm(p[i] - p[j])) for i, j in PAIRS]
    for c in CHAINS:  # bend at each of the three joints along every finger
        for a, b, d in zip(c, c[1:], c[2:]):
            f.append(_cos(p[a] - p[b], p[d] - p[b]))
    dirs = [p[c[-1]] - p[c[1]] for c in CHAINS]  # base-to-tip direction of each finger
    for u, v in zip(dirs, dirs[1:]):
        f.append(_cos(u, v))
    return np.array(f, dtype=np.float32)


def finger_states(world):
    """-> dict finger -> 'straight' | 'curved' | 'bent', plus 'touching': fingers whose tip meets the thumb tip,
    'spread': whether the four fingers are spread apart."""
    p = _normalise(world)
    states = {}
    for name, c in zip(FINGERS, CHAINS):
        # straightness: tip distance from the finger base relative to the finger's own length
        base = 1 if name == "thumb" else 1
        seg = sum(np.linalg.norm(p[a] - p[b]) for a, b in zip(c[base:], c[base + 1:]))
        reach = np.linalg.norm(p[c[-1]] - p[c[base]]) / (seg + 1e-9)
        if name == "thumb":
            # thumb: compare tip distance from the index knuckle (folded thumbs lie against the palm)
            away = np.linalg.norm(p[4] - p[5])
            states[name] = "stretched out" if away > 0.75 and reach > 0.85 else "raised" if reach > 0.9 else "bent"
        else:
            states[name] = "straight" if reach > 0.9 else "curved" if reach > 0.7 else "bent"
    tips = {"index": 8, "middle": 12, "ring": 16, "little": 20}
    touching = [f for f, t in tips.items() if np.linalg.norm(p[4] - p[t]) < 0.5]  # Hamsasya ~0.37, Pataka ~0.8
    gaps = [np.linalg.norm(p[a] - p[b]) for a, b in ((8, 12), (12, 16), (16, 20))]
    states["touching"] = touching
    states["spread"] = bool(np.mean(gaps) > 0.45)
    return states


def describe_hand(world):
    s = finger_states(world)
    groups = {}
    for f in FINGERS[1:]:
        groups.setdefault(s[f], []).append(f)
    parts = [f"{' and '.join(fs)} {state}" for state, fs in groups.items()]
    parts.append(f"thumb {s['thumb']}")
    if s["touching"]:
        parts.append(f"thumb tip touching the {' and '.join(s['touching'])} fingertip" + ("s" if len(s["touching"]) > 1 else ""))
    parts.append("fingers spread apart" if s["spread"] else "fingers held close together")
    return "; ".join(parts)
