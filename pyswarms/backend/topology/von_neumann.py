# -*- coding: utf-8 -*-

"""
A Von Neumann Network Topology

This class implements a Von Neumann topology.
"""

# Import standard library
import logging
from operator import index

import numpy as np

from ...utils.reporter import Reporter
from .ring import Ring


class VonNeumann(Ring):
    def __init__(self, static=None):
        # static = None is just an artifact to make the API consistent
        # Setting it will not change swarm behavior
        super(VonNeumann, self).__init__(static=True)
        self.rep = Reporter(logger=logging.getLogger(__name__))

    def compute_gbest(self, swarm, p, r, **kwargs):
        """Updates the global best using a neighborhood approach

        The Von Neumann topology inherits from the Ring topology and uses
        the same approach to calculate the global best. The number of
        neighbors is determined by the dimension and the range. This
        topology is always a :code:`static` topology. If the neighborhood
        exceeds the swarm size, every particle sees the whole swarm.
        In that case equal costs are resolved by particle index.

        Parameters
        ----------
        swarm : pyswarms.backend.swarms.Swarm
            a Swarm instance
        r : int
            range of the Von Neumann topology
        p: int {1,2}
            the Minkowski p-norm to use. 1 is the
            sum-of-absolute values (or L1 distance) while 2 is
            the Euclidean (or L2) distance.

        Returns
        -------
        numpy.ndarray
            Best positions of shape :code:`(n_particles, dimensions)`
        float
            Best cost
        """
        n = swarm.n_particles
        k = self._delannoy(swarm.dimensions, r, n)
        if k > n:
            # A larger query would return out-of-bounds sentinel indices.
            # All particles share one neighborhood, but costs can change
            # on every iteration. Avoid materializing n copies of the row.
            self.neighbor_idx = np.broadcast_to(np.arange(n), (n, n))
            best = np.argmin(swarm.pbest_cost)
            positions = np.repeat(swarm.pbest_pos[[best]], n, axis=0)
            return positions, swarm.pbest_cost[best]

        return super(VonNeumann, self).compute_gbest(swarm, p, k)

    @staticmethod
    def delannoy(d, r):
        """Static helper method to compute Delannoy numbers

        This method computes the number of neighbours of a Von Neumann
        topology, i.e. a Delannoy number, dependent on the range and the
        dimension of the search space. The sum uses min(d, r) terms after the
        initial 1.

        Parameters
        ----------
        d : int
            dimension of the search space
        r : int
            range of the Von Neumann topology

        Returns
        -------
        int
            Delannoy number"""
        return VonNeumann._delannoy(d, r)

    @staticmethod
    def _delannoy(d, r, limit=None):
        """Sum 2**i * C(d, i) * C(r, i), stopping once above limit."""
        d, r = index(d), index(r)
        if d < 0 or r < 0:
            raise ValueError("Dimension and range must be non-negative")
        total = term = 1
        for i in range(1, min(d, r) + 1):
            # Ratio of successive terms, with exact integer division.
            term = term * 2 * (d - i + 1) * (r - i + 1) // (i * i)
            total += term
            if limit is not None and total > limit:
                break
        return total
