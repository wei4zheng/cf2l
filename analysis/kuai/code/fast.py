import sys
if __name__ == '__main__':
    print('Usage: python analysis/kuai/code/fast.py Library module. Use run.py in this directory.')
    sys.exit(0)
"""Single-output quadratic RidgeCV for the frozen learners."""
from collections import OrderedDict
import hashlib
import numpy as np
import psutil
from scipy.linalg import eigh
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from cf2l import learners

original = learners.predict
alphas = np.logspace(-3, 4, 15)
cache = OrderedDict()
last_alpha = None


def blocks(z):
    for i in range(0, len(z), 8000):
        yield slice(i, i + 8000)


class Design:
    def expand(self, z):
        return self.poly.transform(self.first.transform(z))

    def transform(self, z):
        return self.second.transform(self.expand(z), copy=False)

    def __init__(self, z, p):
        self.first = StandardScaler().fit(z)
        self.poly = PolynomialFeatures(2, include_bias=False).fit(z[:1])
        self.second = StandardScaler()
        for s in blocks(z):
            self.second.partial_fit(self.expand(z[s]))
        gram = np.zeros((p, p))
        for s in blocks(z):
            x = self.transform(z[s])
            gram += x.T @ x
            del x
        vals, self.v = eigh(gram, driver='evd')
        self.inv = 1 / (vals[:, None] + alphas)
        self.h = np.empty((len(z), len(alphas)))
        for s in blocks(z):
            q = self.transform(z[s]) @ self.v
            np.square(q, out=q)
            self.h[s] = 1 / len(z) + q @ self.inv
            del q

    def fit(self, z, y):
        mean = y.mean()
        yc = y - mean
        xy = np.zeros(len(self.v))
        for s in blocks(z):
            xy += self.transform(z[s]).T @ yc[s]
        beta = self.v @ ((self.v.T @ xy)[:, None] * self.inv)
        fitted = np.empty_like(self.h)
        for s in blocks(z):
            fitted[s] = self.transform(z[s]) @ beta
        mse = np.mean(((yc[:, None] - fitted) / (1 - self.h))**2, axis=0)
        j = mse.argmin()
        return beta[:, j], mean, fitted[:, j] + mean, alphas[j]


def predict(name, z, y, test):
    global last_alpha
    last_alpha = None
    k = z.shape[1]
    p = k * (k + 3) // 2
    if not name.startswith('quadratic') or len(z) <= p:
        return original(name, z, y, test)
    key = (z.shape, z.dtype.str, hashlib.sha256(np.ascontiguousarray(z)).digest())
    design = cache.pop(key, None)
    if design is None:
        design = Design(z, p)
    limit = min(768_000_000, psutil.virtual_memory().available // 4)
    cache[key] = design
    while sum(d.v.nbytes + d.h.nbytes + d.inv.nbytes for d in cache.values()) > limit:
        cache.popitem(last=False)
    beta, mean, fitted, last_alpha = design.fit(z, y)
    result = np.empty(len(test))
    for s in blocks(test):
        result[s] = design.transform(test[s]) @ beta + mean
    if name == 'quadratic+shallow':
        result += original('shallow', z, y - fitted, test)
    return result


learners.predict = predict
