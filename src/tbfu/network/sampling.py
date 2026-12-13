import random
from tbfu.config import seed


def order(plan, s):
    return tuple(
        (tuple(random.Random(seed("h06.priority", s, t)).sample(row, len(row))) for t, row in enumerate(plan))
    )
