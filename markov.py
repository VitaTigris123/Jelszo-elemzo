"""1. modell: karakter-szintű n-gram (Markov) nyelvi modell.

Azt becsüli, mennyire "jósolható" egy jelszó egy valódi jelszólistán tanítva.
Kimenet: bit/karakter (kisebb = könnyebben kitalálható).
"""
import math
from collections import Counter


class CharMarkov:
    def __init__(self, n: int = 3, k: float = 0.1):
        self.n = n
        self.k = k
        self.counts = {}
        self.totals = {}
        self.vocab = set()

    def fit(self, passwords):
        pad = "^" * (self.n - 1)
        for pw in passwords:
            s = pad + pw + "$"
            for i in range(self.n - 1, len(s)):
                ctx = s[i - self.n + 1:i]
                self.counts.setdefault(ctx, Counter())[s[i]] += 1
                self.totals[ctx] = self.totals.get(ctx, 0) + 1
                self.vocab.add(s[i])
        return self

    def bits_per_char(self, pw: str) -> float:
        v = len(self.vocab) + 1
        s = "^" * (self.n - 1) + pw + "$"
        total = 0.0
        for i in range(self.n - 1, len(s)):
            ctx = s[i - self.n + 1:i]
            c = self.counts.get(ctx)
            num = (c[s[i]] if c else 0) + self.k
            den = self.totals.get(ctx, 0) + self.k * v
            total += -math.log2(num / den)
        return total / (len(pw) + 1)
