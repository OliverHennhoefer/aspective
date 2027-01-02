"""Array-based isolation trees with oblique splits, used by Extended Isolation Forest."""

import numpy as np

EULER_GAMMA = 0.5772156649015329


def average_path_length(n):
    """c(n): average path length of an unsuccessful search in a binary search tree."""
    n = np.asarray(n, dtype=float)
    out = np.zeros_like(n)
    big = n > 2
    out[big] = 2 * (np.log(n[big] - 1) + EULER_GAMMA) - 2 * (n[big] - 1) / n[big]
    out[n == 2] = 1.0
    return out


class ObliqueIsolationTree:
    """One isolation tree whose nodes split on ``X @ normal <= offset``.

    ``choose_split(X, rng)`` returns ``(normal, offset)`` for the rows of a
    node, or None when the node cannot be split.
    """

    def __init__(self, X, choose_split, height_limit, rng):
        # A binary tree where every split produces two non-empty children has at most 2*n - 1 nodes.
        max_nodes = 2 * len(X) - 1
        d = X.shape[1]
        normals = np.zeros((max_nodes, d))
        offsets = np.zeros(max_nodes)
        left = np.full(max_nodes, -1, dtype=np.intp)
        right = np.full(max_nodes, -1, dtype=np.intp)
        depths = np.zeros(max_nodes, dtype=float)
        sizes = np.zeros(max_nodes)
        sizes[0] = len(X)
        n_nodes = 1

        stack = [(np.arange(len(X)), 0)]
        while stack:
            rows, node = stack.pop()
            depth = depths[node]
            if depth >= height_limit or len(rows) <= 1:
                continue
            Xn = X[rows]
            split = choose_split(Xn, rng)
            if split is None:
                continue
            normal, offset = split
            go_left = Xn @ normal <= offset
            if go_left.all() or not go_left.any():
                continue
            normals[node] = normal
            offsets[node] = offset
            lnode, rnode = n_nodes, n_nodes + 1
            n_nodes += 2
            left[node], right[node] = lnode, rnode
            depths[lnode] = depths[rnode] = depth + 1
            lrows, rrows = rows[go_left], rows[~go_left]
            sizes[lnode], sizes[rnode] = len(lrows), len(rrows)
            stack.append((lrows, lnode))
            stack.append((rrows, rnode))

        self.normal = normals[:n_nodes]
        self.offset = offsets[:n_nodes]
        self.left = left[:n_nodes]
        self.right = right[:n_nodes]
        self.depth = depths[:n_nodes]
        self.leaf_correction = average_path_length(sizes[:n_nodes])

    def path_length(self, X):
        length = np.empty(len(X), dtype=float)
        left, right, offset = self.left.tolist(), self.right.tolist(), self.offset.tolist()
        leaf_depth = (self.depth + self.leaf_correction).tolist()
        normals = list(self.normal)
        if left[0] == -1:
            length.fill(leaf_depth[0])
            return length
        # Split the root directly to avoid copying X before the first projection.
        go_left = X @ normals[0] <= offset[0]
        stack = [(left[0], np.flatnonzero(go_left)), (right[0], np.flatnonzero(~go_left))]
        while stack:
            node, rows = stack.pop()
            if not len(rows):
                continue
            ln = left[node]
            if ln == -1:
                length[rows] = leaf_depth[node]
                continue
            go_left = X[rows] @ normals[node] <= offset[node]
            if go_left.all():
                stack.append((ln, rows))
            elif not go_left.any():
                stack.append((right[node], rows))
            else:
                stack.append((ln, rows[go_left]))
                stack.append((right[node], rows[~go_left]))
        return length
