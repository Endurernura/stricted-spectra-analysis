"""Build outer tests and training-only validation sets from the ordered sample matrix."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits


def cells(xy, km=100):
    grid = (np.asarray(xy, dtype=float) // (1000 * km)).astype(np.int64)
    return np.unique(grid, axis=0, return_inverse=True)[1].ravel()


def partitions(xy, scheme):
    xy = np.asarray(xy, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Expected finite EPSG:3035 coordinate pairs")
    if scheme == "random5":
        groups = np.empty(len(xy), dtype=int)
        for k, (_, test) in enumerate(KFold(5, shuffle=True, random_state=42).split(xy)):
            groups[test] = k
        return groups
    if scheme != "spatial5":
        raise ValueError("Choose random5 or spatial5")
    k, starts = 5, 10
    if np.any(xy.std(0) == 0):
        raise ValueError("Both coordinate axes must vary")
    with threadpool_limits(limits=1):
        model = KMeans(n_clusters=k, random_state=42, n_init=starts)
        return model.fit_predict((xy - xy.mean(0)) / xy.std(0))


def indices(folds, blocks, k, random=False):
    train = np.flatnonzero(folds != k)
    test = np.flatnonzero(folds == k)
    rng = np.random.default_rng(10000 + k)
    target = round(0.1 * train.size)
    if random:
        stop = np.sort(rng.permutation(train)[:target])
    else:
        unique, count = np.unique(blocks[train], return_counts=True)
        order = rng.permutation(len(unique))
        end = np.argmin(abs(count[order].cumsum() - target)) + 1
        stop = train[np.isin(blocks[train], unique[order[:end]])]
    inner = np.setdiff1d(train, stop)
    if min(map(len, (inner, stop, test))) == 0:
        raise ValueError("Check sample size, fold assignment and spatial coverage")
    return inner, stop, train, test


def split_indices(xy, scheme):
    """Yield inner fit, stopping, refit and test row indices for each outer fold."""
    folds = partitions(xy, scheme)
    blocks = cells(xy)
    for k in range(5):
        yield indices(folds, blocks, k, random=(scheme == "random5"))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate five outer splits from projected coordinates.")
    parser.add_argument("coordinates", help="N by 2 NumPy array in EPSG:3035 metres")
    parser.add_argument("scheme", choices=("random5", "spatial5"))
    parser.add_argument("output", help="Output .npz archive")
    args = parser.parse_args()
    xy = np.load(args.coordinates, allow_pickle=False)
    arrays = {}
    for k, split in enumerate(split_indices(xy, args.scheme)):
        for role, rows in zip(("inner", "stop", "train", "test"), split):
            arrays[f"{role}_{k}"] = rows
    with open(args.output, "xb") as stream:
        np.savez_compressed(stream, **arrays)
