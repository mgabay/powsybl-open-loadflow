/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow;

import com.powsybl.commons.report.ReportNode;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Network;
import com.powsybl.iidm.network.test.EurostagTutorialExample1Factory;
import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.ac.VoltageMagnitudeInitializer;
import com.powsybl.openloadflow.dc.DcLoadFlowContext;
import com.powsybl.openloadflow.dc.DcLoadFlowEngine;
import com.powsybl.openloadflow.dc.DcLoadFlowParameters;
import com.powsybl.openloadflow.equations.JacobianLayoutInvariants;
import com.powsybl.openloadflow.graph.EvenShiloachGraphDecrementalConnectivityFactory;
import com.powsybl.openloadflow.network.FirstSlackBusSelector;
import com.powsybl.openloadflow.network.LfBus;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.LfNetworkParameters;
import com.powsybl.openloadflow.network.SlackBusSelectionMode;
import com.powsybl.openloadflow.network.impl.LfNetworkLoaderImpl;
import com.powsybl.openloadflow.network.impl.Networks;
import com.powsybl.openloadflow.test.networks.EurostagFactory;
import com.powsybl.openloadflow.test.networks.PhaseControlFactory;
import com.powsybl.openloadflow.test.networks.ZeroImpedanceNetworkFactory;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * DC load flow (spec A5: no built-in rule, structural pairing only, identity layouts cost nothing) and the
 * {@link VoltageMagnitudeInitializer} equation system (a custom {@code EquationSystem} of the code base, solved with
 * a {@code JacobianMatrix}), with dense and sparse matrices.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class PairingDcAndInitializerTest {

    private record NamedNetwork(String name, Supplier<Network> supplier) {
        @Override
        public String toString() {
            return name;
        }
    }

    static Stream<NamedNetwork> networks() {
        return Stream.of(new NamedNetwork("IEEE14", IeeeCdfNetworkFactory::create14),
                new NamedNetwork("IEEE30", IeeeCdfNetworkFactory::create30),
                new NamedNetwork("IEEE57", IeeeCdfNetworkFactory::create57),
                new NamedNetwork("IEEE118", IeeeCdfNetworkFactory::create118),
                new NamedNetwork("IEEE300", IeeeCdfNetworkFactory::create300),
                new NamedNetwork("Eurostag", () -> EurostagFactory.fix(EurostagTutorialExample1Factory.create())),
                new NamedNetwork("zeroImpedance", ZeroImpedanceNetworkFactory::createWith3BusesNonImpedantSubNetwork),
                new NamedNetwork("phaseShifter", PhaseControlFactory::createNetworkWithT2wt));
    }

    private static double[] solveDc(Network network, MatrixFactory matrixFactory, boolean[] hasLayout) {
        LoadFlowParameters parameters = new LoadFlowParameters().setDc(true).setDistributedSlack(false);
        // pairing enabled for every system and matrix factory (AUTO would leave DC systems and the dense LU unpaired)
        OpenLoadFlowParameters parametersExt = OpenLoadFlowParameters.create(parameters).setSlackBusSelectionMode(SlackBusSelectionMode.MOST_MESHED)
                .setJacobianNaturalPairing(OpenLoadFlowParameters.JacobianNaturalPairingMode.ENABLED);
        DcLoadFlowParameters dcParameters = OpenLoadFlowParameters.createDcParameters(parameters, parametersExt, matrixFactory,
                new EvenShiloachGraphDecrementalConnectivityFactory<>(), false);
        LfNetwork lfNetwork = Networks.load(network, dcParameters.getNetworkParameters()).get(0);
        try (DcLoadFlowContext context = new DcLoadFlowContext(lfNetwork, dcParameters)) {
            new DcLoadFlowEngine(context).run();
            // the Jacobian of the DC system of every network: layout invariants and solves (no AC stress involved)
            JacobianLayoutInvariants.check(context.getJacobianMatrix(), 1e-10);
            hasLayout[0] = JacobianLayoutInvariants.hasSolverLayout(context.getJacobianMatrix());
            return lfNetwork.getBuses().stream().mapToDouble(LfBus::getAngle).toArray();
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("networks")
    void testDcLoadFlow(NamedNetwork network) {
        boolean[] denseLayout = new boolean[1];
        boolean[] sparseLayout = new boolean[1];
        double[] dense = solveDc(network.supplier().get(), new DenseMatrixFactory(), denseLayout);
        double[] sparse = solveDc(network.supplier().get(), new SparseMatrixFactory(), sparseLayout);
        assertEquals(dense.length, sparse.length);
        for (int i = 0; i < dense.length; i++) {
            // dense and sparse LU of the same well conditioned system: round-off only
            assertEquals(dense[i], sparse[i], 1e-9, "angle of bus " + i);
        }
        // the DC system of networks without zero impedance branch is already paired by the model numbering (P with phi
        // of the same bus, same order): the layout is the identity and the LU gets the model matrix itself
        assertEquals(denseLayout[0], sparseLayout[0]);
        // (the zero impedance DC system has dummy and zero angle equations that the structural rules do move)
        assertEquals("zeroImpedance".equals(network.name()), denseLayout[0], "layout of " + network);
    }

    /**
     * Initial voltage magnitudes, with the natural pairing (which is only applied to this system when enabled).
     */
    private static double[] magnitudes(Network network, MatrixFactory matrixFactory) {
        LfNetwork lfNetwork = LfNetwork.load(network, new LfNetworkLoaderImpl(), new LfNetworkParameters().setSlackBusSelector(new FirstSlackBusSelector())).get(0);
        VoltageMagnitudeInitializer initializer = new VoltageMagnitudeInitializer(false, matrixFactory, LfNetworkParameters.LOW_IMPEDANCE_THRESHOLD_DEFAULT_VALUE, true);
        initializer.prepare(lfNetwork, ReportNode.NO_OP);
        return lfNetwork.getBuses().stream().mapToDouble(initializer::getMagnitude).toArray();
    }

    /**
     * Initial voltage magnitudes (custom system: the structural rules S1 and S2 are the only pairing): KLU and dense
     * give the same values on every network.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("networks")
    void testVoltageMagnitudeInitializer(NamedNetwork network) {
        double[] dense = magnitudes(network.supplier().get(), new DenseMatrixFactory());
        double[] sparse = magnitudes(network.supplier().get(), new SparseMatrixFactory());
        assertEquals(dense.length, sparse.length);
        // the zero impedance network is ill conditioned: dense and KLU differ by 2e-7 there, identically on origin/main
        double tolerance = "zeroImpedance".equals(network.name()) ? 1e-6 : 1e-9;
        for (int i = 0; i < dense.length; i++) {
            assertEquals(dense[i], sparse[i], tolerance, "magnitude of bus " + i);
            assertTrue(dense[i] > 0.5 && dense[i] < 1.5, "magnitude " + dense[i]);
        }
    }

    /**
     * Values computed on origin/main (cb386b517, before the pairing) for the ill conditioned zero impedance network,
     * with the dense LU and with KLU: the pairing must not change them (reference independent of this branch).
     */
    @Test
    void testVoltageMagnitudeInitializerZeroImpedanceUnchanged() {
        double[] dense = magnitudes(ZeroImpedanceNetworkFactory.createWith3BusesNonImpedantSubNetwork(), new DenseMatrixFactory());
        double[] sparse = magnitudes(ZeroImpedanceNetworkFactory.createWith3BusesNonImpedantSubNetwork(), new SparseMatrixFactory());
        assertEquals(1.0000009159611905, dense[0], 1e-10);
        assertEquals(1.0000007210315320, sparse[0], 1e-8); // ill conditioned: leave room for another KLU build
        assertEquals(1.0, dense[5], 1e-10);
        assertEquals(1.0, sparse[5], 1e-10);
    }

    /**
     * Published values of VoltageMagnitudeInitializerTest.testEsgTuto1, with KLU.
     */
    @Test
    void testVoltageMagnitudeInitializerPublishedValues() {
        Network network = EurostagFactory.fix(EurostagTutorialExample1Factory.create());
        LfNetwork lfNetwork = LfNetwork.load(network, new LfNetworkLoaderImpl(), new LfNetworkParameters().setSlackBusSelector(new FirstSlackBusSelector())).get(0);
        VoltageMagnitudeInitializer initializer = new VoltageMagnitudeInitializer(false, new SparseMatrixFactory(), LfNetworkParameters.LOW_IMPEDANCE_THRESHOLD_DEFAULT_VALUE, true);
        initializer.prepare(lfNetwork, ReportNode.NO_OP);
        assertEquals(1.020833, initializer.getMagnitude(lfNetwork.getBusById("VLGEN_0")), 1e-6);
        assertEquals(1.074561, initializer.getMagnitude(lfNetwork.getBusById("VLHV1_0")), 1e-6);
        assertEquals(1.074561, initializer.getMagnitude(lfNetwork.getBusById("VLHV2_0")), 1e-6);
        assertEquals(1.075994, initializer.getMagnitude(lfNetwork.getBusById("VLLOAD_0")), 1e-6);
    }
}
