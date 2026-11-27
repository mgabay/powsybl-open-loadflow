/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow;

import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Branch;
import com.powsybl.iidm.network.Bus;
import com.powsybl.iidm.network.Network;
import com.powsybl.loadflow.LoadFlow;
import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.loadflow.LoadFlowResult;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.test.CountingMatrixFactory;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Successive load flows with the network cache, with reactive power demands changing so that generators switch to PQ
 * and back to PV (which changes the structure of the Jacobian matrix of the cached context, and brings it back to the
 * structure of the first load flow): the matrix and LU decomposition of the first structure are reused instead of a new
 * full decomposition. Results must be the ones of a load flow without cache on a network in the same state.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class LoadFlowWithCachingJacobianReuseTest {

    /**
     * Newton-Raphson and slack distribution are converged to 1e-8 p.u. (instead of 1e-4), to limit the differences
     * between the cached load flow, which starts from the previous solution, and the fresh load flow, which starts from
     * a flat start.
     */
    private static final double CONVERGENCE_EPSILON = 1e-8;

    /**
     * Tolerance on active and reactive powers (MW, MVar): the first load flow is identical with and without cache, the
     * next ones differ by up to 1.3e-4 MW (their outer loops, slack distribution and reactive limits, stop on criteria
     * looser than the Newton-Raphson one, from a different starting point). 1e-3 is the tolerance of the tests of OLF.
     */
    private static final double DELTA_POWER = 1e-3;

    /**
     * Tolerance on voltages (kV): 1e-2 kV is the tolerance of the tests of OLF, the differences between the cached and the
     * fresh load flows being a small fraction of it (1e-8 p.u. on 135 kV is 1.4e-6 kV before amplification by the conditioning).
     */
    private static final double DELTA_V = 1e-2;

    /**
     * Tolerance on angles (degrees): 1e-8 rad times a conditioning factor of 1e2 is 6e-5 degrees, 1e-3 is kept.
     */
    private static final double DELTA_ANGLE = 1e-3;

    /**
     * Reactive demand factors of successive load flows: nominal, unchanged (nothing to do), then higher and lower demands
     * making the generators of buses 2, 3 and 8 reach their limits and leave them.
     */
    private static final double[] DEMAND_FACTORS = {1, 1, 1.5, 0.5, 1, 3, 1, 0.1, 1};

    @BeforeEach
    void setUp() {
        NetworkCache.AC_LF_INSTANCE.clear();
    }

    private static MatrixFactory createMatrixFactory(String name) {
        return "sparse".equals(name) ? new SparseMatrixFactory() : new DenseMatrixFactory();
    }

    private static LoadFlowParameters createParameters(boolean networkCacheEnabled) {
        LoadFlowParameters parameters = new LoadFlowParameters();
        OpenLoadFlowParameters.create(parameters)
                .setNetworkCacheEnabled(networkCacheEnabled)
                .setSlackBusPMaxMismatch(CONVERGENCE_EPSILON)
                .setNewtonRaphsonConvEpsPerEq(CONVERGENCE_EPSILON);
        return parameters;
    }

    /**
     * IEEE 14 with tight reactive limits on the generators of buses 2, 3 and 8 and a reactive demand of the loads of
     * buses 4 and 9 depending on the factor.
     */
    private static Network createNetwork(double demandFactor) {
        Network network = IeeeCdfNetworkFactory.create14();
        network.getGenerator("B2-G").newMinMaxReactiveLimits().setMinQ(-40).setMaxQ(44).add();
        network.getGenerator("B3-G").newMinMaxReactiveLimits().setMinQ(0).setMaxQ(25).add();
        network.getGenerator("B8-G").newMinMaxReactiveLimits().setMinQ(-6).setMaxQ(18).add();
        setDemand(network, demandFactor);
        return network;
    }

    private static void setDemand(Network network, double demandFactor) {
        network.getLoad("B9-L").setQ0(16.6 * demandFactor);
        network.getLoad("B4-L").setQ0(-3.9 + 30 * demandFactor);
    }

    private static void assertSameResults(Network expected, Network actual) {
        for (Branch<?> expectedBranch : expected.getBranches()) {
            Branch<?> actualBranch = actual.getBranch(expectedBranch.getId());
            assertEquals(expectedBranch.getTerminal1().getP(), actualBranch.getTerminal1().getP(), DELTA_POWER, expectedBranch.getId());
            assertEquals(expectedBranch.getTerminal1().getQ(), actualBranch.getTerminal1().getQ(), DELTA_POWER, expectedBranch.getId());
            assertEquals(expectedBranch.getTerminal2().getP(), actualBranch.getTerminal2().getP(), DELTA_POWER, expectedBranch.getId());
            assertEquals(expectedBranch.getTerminal2().getQ(), actualBranch.getTerminal2().getQ(), DELTA_POWER, expectedBranch.getId());
        }
        for (Bus expectedBus : expected.getBusView().getBuses()) {
            Bus actualBus = actual.getBusView().getBus(expectedBus.getId());
            assertEquals(expectedBus.getV(), actualBus.getV(), DELTA_V, expectedBus.getId());
            assertEquals(expectedBus.getAngle(), actualBus.getAngle(), DELTA_ANGLE, expectedBus.getId());
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"dense", "sparse"})
    void testGeneratorsSwitchingToPqAndBackToPv(String factoryName) {
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(createMatrixFactory(factoryName));
        LoadFlow.Runner runner = new LoadFlow.Runner(new OpenLoadFlowProvider(matrixFactory));
        Network network = createNetwork(DEMAND_FACTORS[0]);
        int reuses = 0;
        for (double demandFactor : DEMAND_FACTORS) {
            setDemand(network, demandFactor);
            int updatesBefore = matrixFactory.getUpdatesWithoutPivotReuse();
            LoadFlowResult result = runner.run(network, createParameters(true));
            assertTrue(result.isFullyConverged(), "demand factor " + demandFactor);
            assertEquals(1, NetworkCache.AC_LF_INSTANCE.getEntryCount());
            reuses += matrixFactory.getUpdatesWithoutPivotReuse() - updatesBefore;

            // load flow without cache on a network in the same state
            Network fresh = createNetwork(demandFactor);
            LoadFlowResult freshResult = new LoadFlow.Runner(new OpenLoadFlowProvider(new DenseMatrixFactory())).run(fresh, createParameters(false));
            assertTrue(freshResult.isFullyConverged());
            assertSameResults(fresh, network);
        }
        // the first structure, left by the reactive limits, is recovered and reused by the load flows after the first one
        assertTrue(reuses > 0);
        // the cache keeps its context, with the reference LU decomposition: all LU decompositions are released with it
        NetworkCache.AC_LF_INSTANCE.clear();
        assertEquals(matrixFactory.getDecompositions(), matrixFactory.getCloses());
    }
}
