"""Section 8: connected path counts vs. restricted Gram inversion."""
from functools import lru_cache

from chains import series_C


@lru_cache(None)
def steps(p):
    # Deleted endpoints retain their labels, so consecutive means in the
    # order of the surviving points. The leftmost innermost pair works.
    e = min((a, b) for a, b in p if not any(a < c < b for c, d in p))
    a, b = e
    moves = []
    for c, d in p:
        if (c, d) == e:
            continue
        for x, y in ((c, d), (d, c)):
            t = [edge for edge in p if edge not in (e, (c, d))]
            t.extend([tuple(sorted((a, x))), tuple(sorted((b, y)))])
            if all(not (i < r < j < s) for i, j in t for r, s in t):
                moves.append(tuple(sorted(t)))
    return e, moves


def join(labels, pairs):
    # Minimum original vertex number in each connected component.
    for i, j in pairs:
        a, b = labels[i], labels[j]
        labels = tuple(min(a, b) if z == max(a, b) else z for z in labels)
    return labels


@lru_cache(None)
def count(p, q, labels, degree):
    if not p:
        return int(len(set(labels)) == 1 and degree == 0)
    e, moves = steps(p)
    n = 0
    if e in q:
        n = count(tuple(i for i in p if i != e), tuple(i for i in q if i != e),
                  labels, degree)
    if degree:
        for t in moves:
            n += count(t, q, join(labels, t), degree - 1)
    return n


if __name__ == "__main__":
    for m in range(1, 6):
        P, _, C = series_C(m, 2 * m)
        for i, p in enumerate(P):
            for j, q in enumerate(P):
                labels = join(tuple(range(2 * m)), p + q)
                for degree in range(2 * m + 1):
                    h = count(tuple(sorted(p)), tuple(sorted(q)), labels, degree)
                    if C[degree, i, j] != (-1) ** degree * h:
                        raise AssertionError((m, i, j, degree))
        print("m=%d: %d coefficients matched" % (m, len(P) ** 2 * (2 * m + 1)))
        count.cache_clear()
