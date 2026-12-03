import numpy as np
import scipy.sparse as sp

import scflora


def test_virtual_knockout_returns_rate_score_and_legacy_score(toy):
    model, index = toy
    model.float()
    names = index.gene_ids[0]
    X = sp.csr_matrix(np.array([
        [3, 2, 0, 1, 0, 0, 0, 0],
        [1, 0, 4, 0, 2, 0, 0, 0],
        [2, 1, 1, 0, 0, 3, 0, 0],
    ], dtype=np.int64))
    r = scflora.virtual_knockout(
        model, X, names[: X.shape[1]], targets=[names[0]],
        candidates=[names[1], names[2]], batch_size=2, chunk=16, num_workers=0,
    )
    assert r["n_cells"] == X.shape[0]
    assert r["score"].shape == (2,)
    assert np.array_equal(r["score"], r["rate_score"])
    assert r["allocation_score"].shape == (2,)
    assert r["log2_response"].shape[0] == len(r["genes"])
