#!/usr/bin/env python
# -*- coding: utf-8 -*-

import copy

# Import modules
import numpy as np
import pytest

# Import from pyswarms
from pyswarms.backend.topology import VonNeumann
from .abc_test_topology import ABCTestTopology

np.random.seed(4135157)


class TestVonNeumannTopology(ABCTestTopology):
    @pytest.fixture
    def topology(self):
        return VonNeumann

    @pytest.fixture
    def options(self):
        return {"p": 1, "r": 1}

    @pytest.mark.parametrize("r", [0, 1])
    @pytest.mark.parametrize("p", [1, 2])
    def test_update_gbest_neighborhood(self, swarm, topology, p, r):
        """Test if update_gbest_neighborhood gives the expected return values"""
        topo = topology()
        pos, cost = topo.compute_gbest(swarm, p=p, r=r)
        expected_pos = np.array(
            [9.90438476e-01, 2.50379538e-03, 1.87405987e-05]
        )
        expected_pos_2 = np.array(
            [9.98033031e-01, 4.97392619e-03, 3.07726256e-03]
        )
        expected_cost = 1.0002528364353296
        assert cost == pytest.approx(expected_cost)
        assert (pos[np.argmin(cost)] == pytest.approx(expected_pos)) or (
            pos[np.argmin(cost)] == pytest.approx(expected_pos_2)
        )

    @pytest.mark.parametrize("m", [i for i in range(3)])
    @pytest.mark.parametrize("n", [i for i in range(3)])
    def test_delannoy_numbers(self, m, n):
        expected_values = np.array([1, 3, 5, 7, 9, 11, 13, 15, 17])
        assert VonNeumann.delannoy(m, n) in expected_values


@pytest.mark.parametrize("p", [1, 2])
def test_neighborhood_larger_than_swarm(swarm, p):
    # D(3, 2) = 25, but only ten particles can be returned by the tree.
    topo = VonNeumann()
    for costs in (swarm.pbest_cost, -swarm.pbest_cost):
        current = copy.copy(swarm)
        current.pbest_cost = costs
        pos, cost = topo.compute_gbest(current, p=p, r=2)
        best = current.pbest_pos[np.argmin(costs)]
        np.testing.assert_array_equal(pos, np.tile(best, (10, 1)))
        assert cost == costs.min()
        np.testing.assert_array_equal(
            np.sort(topo.neighbor_idx, axis=1), np.tile(np.arange(10), (10, 1))
        )


def test_high_dimensional_neighborhood(swarm):
    current = copy.copy(swarm)
    current.position = np.zeros((10, 2000))
    current.dimensions = 2000
    current.pbest_pos = np.eye(10, 2000)
    pos, cost = VonNeumann().compute_gbest(current, p=2, r=1)
    assert cost == current.pbest_cost.min()
    assert pos.shape == current.position.shape
    assert VonNeumann.delannoy(2000, 1) == 4001


def test_local_neighborhood_matches_direct_search(swarm):
    topo = VonNeumann()
    pos, cost = topo.compute_gbest(swarm, p=1, r=1)
    distance = np.abs(swarm.position[:, None] - swarm.position).sum(axis=2)
    neighbors = distance.argsort(axis=1)[:, :7]
    best = [row[swarm.pbest_cost[row].argmin()] for row in neighbors]
    np.testing.assert_array_equal(pos, swarm.pbest_pos[best])
    assert cost == swarm.pbest_cost[best].min()


def test_delannoy_matches_grid_recurrence():
    counts = np.ones((7, 7), dtype=int)
    for i in range(1, 7):
        for j in range(1, 7):
            counts[i, j] = (
                counts[i - 1, j] + counts[i, j - 1] + counts[i - 1, j - 1]
            )
            assert VonNeumann.delannoy(i, j) == counts[i, j]


def test_exact_fit_retains_nearest_first_ties(swarm):
    # D(1, 1) == 3. Each particle is its own nearest neighbor.
    current = copy.copy(swarm)
    current.position = np.array([[0.0], [3.0], [8.0]])
    current.n_particles, current.dimensions = current.position.shape
    current.pbest_pos = current.position.copy()
    current.pbest_cost = np.ones(3)
    topo = VonNeumann()
    pos, _ = topo.compute_gbest(current, p=2, r=1)
    np.testing.assert_array_equal(pos, current.position)
    pos, _ = topo.compute_gbest(current, p=2, r=2)
    np.testing.assert_array_equal(pos, np.zeros((3, 1)))


def test_negative_range():
    with pytest.raises(ValueError):
        VonNeumann.delannoy(2, -1)
