import numpy as np
from core import MODES, run_layer

from spektral import layers
from spektral.utils import normalized_adjacency
from spektral.utils.sparse import sp_matrix_to_sp_tensor

config = {
    "layer": layers.TAGConv,
    "modes": [MODES["SINGLE"], MODES["MIXED"]],
    "kwargs": {"channels": 7, "K": 3},
    "dense": False,
    "sparse": True,
    "edges": False,
}


def test_layer():
    run_layer(config)


def test_k_hop_propagation():
    path = np.diag(np.ones(3), 1)
    a = normalized_adjacency(path + path.T)
    x = np.eye(4)
    inputs = [x, sp_matrix_to_sp_tensor(a)]
    layer = layers.TAGConv(channels=12, K=2, use_bias=False)
    layer(inputs)
    layer.linear.set_weights([np.eye(12)])

    expected = np.concatenate([x, a @ x, a @ a @ x], axis=-1)
    np.testing.assert_allclose(layer(inputs), expected)
