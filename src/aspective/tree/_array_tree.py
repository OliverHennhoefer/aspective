"""A small array-based binary tree with linear splits and cost-complexity pruning.

Shared by the trees whose splits scikit-learn's tree builder cannot make:
oblique splits ``w . x <= t``, as in oblique random forests. An
axis-parallel split is the oblique split with ``w`` a unit vector.
"""

import numpy as np


class ArrayTree:
    """Nodes in preorder; node 0 is the root.

    ``weights[i]`` is the split direction of node ``i`` (None for a leaf),
    ``thresholds[i]`` its threshold, ``value[i]`` the node's prediction
    (class counts or a mean), ``risk[i]`` its resubstitution risk as a leaf.
    """

    def __init__(self):
        self.weights, self.thresholds = [], []
        self.left, self.right, self.parent, self.depth = [], [], [], []
        self.value, self.risk, self.n = [], [], []

    def add(self, parent, value, risk, n):
        self.weights.append(None)
        self.thresholds.append(0.0)
        self.left.append(-1)
        self.right.append(-1)
        self.parent.append(parent)
        self.depth.append(0 if parent < 0 else self.depth[parent] + 1)
        self.value.append(value)
        self.risk.append(risk)
        self.n.append(n)
        return len(self.value) - 1

    def finalize(self):
        self.left = np.asarray(self.left, dtype=np.intp)
        self.right = np.asarray(self.right, dtype=np.intp)
        self.parent = np.asarray(self.parent, dtype=np.intp)
        self.depth = np.asarray(self.depth, dtype=np.intp)
        self.value = np.asarray(self.value, dtype=float)
        self.risk = np.asarray(self.risk, dtype=float)
        self.n = np.asarray(self.n, dtype=float)
        self.thresholds = np.asarray(self.thresholds, dtype=float)
        self.is_leaf = self.left < 0
        return self

    @property
    def node_count(self):
        return len(self.left)

    def paths(self, X):
        """Node visited at each depth by each row, -1 after its leaf."""
        n = len(X)
        max_depth = int(self.depth.max()) + 1
        P = np.full((n, max_depth), -1, dtype=np.intp)
        node = np.zeros(n, dtype=np.intp)
        active = np.arange(n)
        for d in range(max_depth):
            P[active, d] = node[active]
            internal = ~self.is_leaf[node[active]]
            active = active[internal]
            if not len(active):
                break
            cur = node[active]
            go_left = np.empty(len(active), dtype=bool)
            for u in np.unique(cur):
                rows = cur == u
                go_left[rows] = X[active[rows]] @ self.weights[u] <= self.thresholds[u]
            node[active] = np.where(go_left, self.left[cur], self.right[cur])
        return P

    def apply(self, X, leaf_mask=None):
        """Leaf reached by each row, with ``leaf_mask`` marking pruned nodes as leaves."""
        mask = self.is_leaf if leaf_mask is None else leaf_mask
        node = np.zeros(len(X), dtype=np.intp)
        active = np.flatnonzero(~mask[node])
        while len(active):
            cur = node[active]
            go_left = np.empty(len(active), dtype=bool)
            for u in np.unique(cur):
                rows = cur == u
                go_left[rows] = X[active[rows]] @ self.weights[u] <= self.thresholds[u]
            node[active] = np.where(go_left, self.left[cur], self.right[cur])
            active = active[~mask[node[active]]]
        return node


def _first_leaf(P, leaf_mask):
    is_leaf = np.where(P >= 0, leaf_mask[np.maximum(P, 0)], True)
    col = np.argmax(is_leaf, axis=1)
    return P[np.arange(len(P)), col]


def pruning_sequence(tree):
    """Cost-complexity (weakest-link) pruning sequence of Breiman et al. (1984).

    Returns a list of ``(alpha, leaf_mask)`` from the full tree (alpha 0)
    down to the root alone, where ``leaf_mask`` marks the nodes that are
    leaves of that subtree.
    """
    m = tree.node_count
    leaf = tree.is_leaf.copy()
    removed = np.zeros(m, dtype=bool)  # nodes below a pruned node
    seq = [(0.0, leaf.copy())]
    while not leaf[0]:
        sub_risk, sub_leaves = _accumulate(tree, leaf, removed)
        internal = ~leaf & ~removed
        g = np.full(m, np.inf)
        g[internal] = (tree.risk[internal] - sub_risk[internal]) / np.maximum(
            sub_leaves[internal] - 1, 1e-12
        )
        alpha = g.min()
        prune = internal & (g <= alpha + 1e-12 * max(abs(alpha), 1.0))
        for i in np.flatnonzero(prune):
            leaf[i] = True
        removed = _below(tree, leaf)
        seq.append((max(alpha, 0.0), leaf & ~removed))
    return seq


def _accumulate(tree, leaf, removed):
    """Risk and leaf count of the current subtree below every node."""
    alive_leaf = leaf & ~removed
    sub_risk = np.where(alive_leaf, tree.risk, 0.0)
    sub_leaves = alive_leaf.astype(float)
    # Add each node's totals to its parent, deepest level first; pruned
    # nodes' descendants are removed and contribute nothing.
    max_depth = int(tree.depth.max())
    for d in range(max_depth, 0, -1):
        nodes = np.flatnonzero((tree.depth == d) & ~removed)
        if not len(nodes):
            continue
        parents = tree.parent[nodes]
        np.add.at(sub_risk, parents, sub_risk[nodes])
        np.add.at(sub_leaves, parents, sub_leaves[nodes])
    return sub_risk, sub_leaves


def _below(tree, leaf):
    """Nodes that have a leaf (pruned or not) as a proper ancestor."""
    m = tree.node_count
    below = np.zeros(m, dtype=bool)
    for d in range(1, int(tree.depth.max()) + 1):
        nodes = np.flatnonzero(tree.depth == d)
        parents = tree.parent[nodes]
        below[nodes] = below[parents] | leaf[parents]
    return below


def best_threshold_split(u, Y):
    """Best split of a 1-d projection by weighted Gini impurity.

    ``Y`` holds one-hot (or weighted) class indicators. Returns
    ``(impurity, threshold)`` with impurity ``n_L gini_L + n_R gini_R``, or
    ``(inf, None)`` when ``u`` is constant.
    """
    order = np.argsort(u, kind="stable")
    us = u[order]
    cum = np.cumsum(Y[order], axis=0)
    total = cum[-1]
    valid = np.flatnonzero(us[1:] > us[:-1])
    if not len(valid):
        return np.inf, None
    left = cum[valid]
    right = total - left
    n_l = left.sum(axis=1)
    n_r = right.sum(axis=1)
    imp = n_l - (left**2).sum(axis=1) / n_l + n_r - (right**2).sum(axis=1) / n_r
    k = int(np.argmin(imp))
    i = valid[k]
    return float(imp[k]), 0.5 * (us[i] + us[i + 1])


def gini_risk(counts):
    n = counts.sum()
    return n - (counts**2).sum() / n if n > 0 else 0.0


def grow(X, target, split_fn, node_stats, min_samples_split=2, max_depth=None):
    """Grow an ``ArrayTree`` depth-first.

    ``split_fn(rows)`` returns ``(w, t)`` for the split ``X[rows] @ w <= t``
    or None to make a leaf; ``node_stats(rows)`` returns ``(value, risk)``.
    A node also becomes a leaf when its risk is 0, it has fewer than
    ``min_samples_split`` rows, or it is at ``max_depth``.
    """
    tree = ArrayTree()
    stack = [(np.arange(len(X)), -1, None)]
    while stack:
        rows, parent, side = stack.pop()
        value, risk = node_stats(rows)
        node = tree.add(parent, value, risk, len(rows))
        if parent >= 0:
            (tree.left if side == 0 else tree.right)[parent] = node
        depth = tree.depth[node]
        if (
            risk <= 1e-12
            or len(rows) < min_samples_split
            or (max_depth is not None and depth >= max_depth)
        ):
            continue
        split = split_fn(rows)
        if split is None:
            continue
        w, t = split
        go_left = X[rows] @ w <= t
        if go_left.all() or not go_left.any():
            continue
        tree.weights[node] = w
        tree.thresholds[node] = t
        # Right pushed first so the left child is built next (preorder).
        stack.append((rows[~go_left], node, 1))
        stack.append((rows[go_left], node, 0))
    return tree.finalize()


def classification_stats(Y):
    """Node statistics for one-hot targets: class counts and misclassification count."""

    def stats(rows):
        counts = Y[rows].sum(axis=0)
        return counts, float(counts.sum() - counts.max())

    return stats


def select_by_holdout(tree, X_hold, y_hold, loss):
    """Subtree of the pruning sequence with the smallest holdout loss (ties: smaller)."""
    seq = pruning_sequence(tree)
    P = tree.paths(X_hold)
    best, best_mask = np.inf, seq[-1][1]
    for _, mask in reversed(seq):  # smallest subtree first, so ties keep it
        leaves = _first_leaf(P, mask)
        value = loss(tree.value[leaves], y_hold)
        if value < best - 1e-12:
            best, best_mask = value, mask
    return best_mask


def _reachable_leaves(tree):
    """Number of leaves still reachable from the root after pruning."""
    below = np.zeros(tree.node_count, dtype=bool)
    for d in range(1, int(tree.depth.max()) + 1):
        nodes = np.flatnonzero(tree.depth == d)
        parents = tree.parent[nodes]
        below[nodes] = below[parents] | tree.is_leaf[parents]
    return (tree.is_leaf & ~below).sum()
