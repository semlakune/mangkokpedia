"""Dataset_Curator splitter — produces train / val / test index lists
over a sequence of :class:`LabelsManifestRow` objects without leaking
groups across splits.

Algorithm
---------
The splitter uses two passes of
:class:`sklearn.model_selection.StratifiedGroupKFold`:

1. **Test pass.** A ``StratifiedGroupKFold(n_splits=n_splits)`` is fit
   over the full row set with ``groups = source_url or filename`` and
   ``y = row.style``. The first fold's *test* indices become the test
   split. With the default ``n_splits=5`` and ``test_ratio=0.2`` this
   yields ~20% of rows in test.

2. **Val pass.** A second ``StratifiedGroupKFold`` is fit over the
   *remaining* rows (i.e., rows not in test) with the same ``groups``
   and ``y``. Its ``n_splits`` is computed from ``val_ratio`` so that
   the first fold's *test* indices yield approximately ``val_ratio``
   of the original row set; the rest become train.

Why ``StratifiedGroupKFold`` rather than a manual stratified split?
Because Requirement 9-style attribution metadata pins many images to
the same ``source_url`` (e.g., a single Instagram post or warung
shoot), and naively splitting by row would let a near-duplicate of a
training photo land in test. Grouping by ``source_url`` makes
group-level leakage impossible by construction; stratifying by
``style`` keeps each split's class distribution close to the original.
``filename`` is used as the group only when ``source_url`` is empty,
which is the case for the ``personal`` source where each capture is
already its own group.

After both passes the splitter verifies that every canonical
:data:`mangkokpedia.data.codec.CANONICAL_STYLES` class has at least
one row in the test split (Requirement 10.1). If any class is absent
from test, the splitter raises ``ValueError`` naming the missing
class instead of silently returning a useless split.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from mangkokpedia.data.codec import CANONICAL_STYLES
from mangkokpedia.data.manifest import LabelsManifestRow

__all__ = ("split_indices",)


def _group_for(row: LabelsManifestRow) -> str:
    """Return the grouping key for a row.

    Prefer ``source_url`` so two photos from the same external source
    cannot straddle splits. Fall back to ``filename`` (which is
    unique per dataset row by Requirement 9.1) when ``source_url`` is
    empty, which is the case for ``source == "personal"`` rows.
    """

    return row.source_url if row.source_url != "" else row.filename


def split_indices(
    rows: Sequence[LabelsManifestRow],
    *,
    n_splits: int = 5,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 0,
) -> tuple[list[int], list[int], list[int]]:
    """Split ``rows`` into train / val / test index lists.

    Parameters
    ----------
    rows:
        The full Labels_Manifest contents, in source order. Index
        positions in the returned lists refer to this sequence.
    n_splits:
        Number of folds for the *test pass*. With the default of 5,
        the test split contains ~1/5 of rows. Should normally equal
        ``round(1 / test_ratio)``; supplying both lets callers tune
        the test-pass fold count independently.
    val_ratio:
        Target fraction of the *original* row set placed in the val
        split. The val pass's fold count is computed from this so the
        first val fold yields approximately ``val_ratio`` of the
        whole.
    test_ratio:
        Target fraction of rows placed in the test split. Used for
        diagnostics and for computing the val fold count; the actual
        test count is dictated by ``n_splits``.
    seed:
        Forwarded to ``StratifiedGroupKFold(random_state=...)`` for
        deterministic splits across runs.

    Returns
    -------
    ``(train_indices, val_indices, test_indices)`` as lists of ``int``,
    each pointing into ``rows``. Indices are sorted ascending within
    each list.

    Raises
    ------
    ValueError
        If ``rows`` is empty, if any ratio is outside ``(0, 1)``, or
        if any canonical style is absent from the resulting test
        split.
    """

    if not rows:
        raise ValueError("cannot split an empty rows sequence")
    if not (0.0 < test_ratio < 1.0):
        raise ValueError(
            f"test_ratio must be in (0, 1), got {test_ratio!r}"
        )
    if not (0.0 < val_ratio < 1.0 - test_ratio):
        raise ValueError(
            f"val_ratio must be in (0, 1 - test_ratio), got {val_ratio!r}"
        )
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits!r}")

    y = np.asarray([row.style for row in rows])
    groups = np.asarray([_group_for(row) for row in rows])
    # ``StratifiedGroupKFold`` ignores the values of ``X`` and only
    # uses its length, so a placeholder array of zeros is sufficient.
    x = np.zeros(len(rows), dtype=np.int8)

    # --- Test pass --------------------------------------------------------
    test_kfold = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )
    rest_idx, test_idx = next(test_kfold.split(x, y, groups))

    # --- Val pass ---------------------------------------------------------
    # Number of folds chosen so that the first fold's test partition is
    # ~``val_ratio`` of the *original* rows. The remainder after the test
    # pass holds ``1 - test_ratio`` of rows, so we want
    # ``val_ratio / (1 - test_ratio)`` of that remainder; the matching
    # fold count is its reciprocal, rounded.
    val_n_splits = max(2, round((1.0 - test_ratio) / val_ratio))
    val_kfold = StratifiedGroupKFold(
        n_splits=val_n_splits, shuffle=True, random_state=seed
    )
    rest_y = y[rest_idx]
    rest_groups = groups[rest_idx]
    rest_x = x[rest_idx]
    train_in_rest, val_in_rest = next(
        val_kfold.split(rest_x, rest_y, rest_groups)
    )

    train_idx = rest_idx[train_in_rest]
    val_idx = rest_idx[val_in_rest]

    # --- Per-class test coverage (Requirement 10.1) -----------------------
    test_classes = set(y[test_idx].tolist())
    missing = [s for s in CANONICAL_STYLES if s not in test_classes]
    if missing:
        raise ValueError(
            "test split is missing at least one canonical class; "
            f"missing classes: {missing}"
        )

    return (
        sorted(int(i) for i in train_idx),
        sorted(int(i) for i in val_idx),
        sorted(int(i) for i in test_idx),
    )
