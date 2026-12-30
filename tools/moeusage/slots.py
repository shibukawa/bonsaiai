"""slots.py TRACE... [--slots 16,32,48,64,96,128] [--warm N]: how often a generated token's experts
are already in a bank of slots a layer (the Hexagon slots of docs/design/qualcomm-hexagon.md, AMD's
expert places), on traces of the experts a model ran (BONSAIAI_DEV=moe.trace=FILE: a line
"LAYER ROWS E E E E" a row).

Only the rows of one (generated tokens) are counted; a prompt's rows fill the slots before them
(each row in order, as a slot bank would run a prompt's rows with its experts copied in). Two ways
of choosing the slot to write over, both never one the token already chose in that layer:

  lru    the slot used longest ago
  score  AMD's places (internal/llm/iron/pool.go victim): +1 a use, x0.995 a token, the lowest

For each: the share of the token's expert runs that missed, and the misses a token (over all
layers), its mean and 90th percentile. The first --warm tokens (default 0) are not counted.
"""
import argparse
import collections


def read(path):
    """[(rows, layer, experts)] in order, a row a line."""
    out = []
    for line in open(path):
        f = line.split()
        if len(f) < 3 or not f[0].isdigit():
            continue
        out.append((int(f[1]), int(f[0]), [int(e) for e in f[2:]]))
    return out


def tokens(lines):
    """The lines grouped by token: a token is the run of rows of one from layer 0 (or the first
    layer seen) on; a prompt's rows are one group each call."""
    groups, cur, first = [], [], None
    for rows, layer, es in lines:
        if first is None:
            first = layer
        # a call's rows of a layer come together: a new call starts at the first layer again
        if layer == first and cur and cur[-1][1] != first:
            groups.append(cur)
            cur = []
        cur.append((rows, layer, es))
    if cur:
        groups.append(cur)
    return groups


class Bank:
    def __init__(self, n, way):
        self.n, self.way = n, way
        self.slots = {}  # layer -> {expert: last use (lru) or score}
        self.t = 0

    def tick(self):
        self.t += 1
        if self.way == 'score':
            for s in self.slots.values():
                for e in s:
                    s[e] *= 0.995

    def run(self, layer, chosen):
        """Runs a row's experts; returns the misses."""
        s = self.slots.setdefault(layer, {})
        miss = 0
        for e in chosen:
            if e not in s:
                miss += 1
                if len(s) >= self.n:
                    cand = [x for x in s if x not in chosen]
                    v = min(cand, key=lambda x: s[x])
                    del s[v]
                s[e] = 0.0 if self.way == 'score' else self.t
            if self.way == 'score':
                s[e] += 1
            else:
                s[e] = self.t
        return miss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace', nargs='+')
    ap.add_argument('--slots', default='16,32,48,64,96,128')
    ap.add_argument('--warm', type=int, default=0)
    a = ap.parse_args()
    sizes = [int(x) for x in a.slots.split(',')]
    for path in a.trace:
        groups = tokens(read(path))
        gen = sum(1 for g in groups if g[0][0] == 1)
        layers = len({l for g in groups for _, l, _ in g})
        print(f'{path}: {gen} generated tokens, {len(groups) - gen} prompt calls, {layers} layers')
        for way in ('lru', 'score'):
            for n in sizes:
                b = Bank(n, way)
                runs = misses = 0
                per_tok = []
                i = 0
                for g in groups:
                    b.tick()
                    m = 0
                    for rows, layer, es in g:
                        m += b.run(layer, es)
                        if rows == 1:
                            runs += len(es)
                    if g[0][0] == 1:
                        i += 1
                        if i > a.warm:
                            misses += m
                            per_tok.append(m)
                        else:
                            runs -= sum(len(es) for _, _, es in g)
                if not per_tok:
                    continue
                per_tok.sort()
                print(f'  {way:5} {n:4} slots: {100 * misses / max(runs, 1):5.1f}% of runs missed, '
                      f'{sum(per_tok) / len(per_tok):5.1f} misses a token (p90 {per_tok[len(per_tok) * 9 // 10]})')


if __name__ == '__main__':
    main()
