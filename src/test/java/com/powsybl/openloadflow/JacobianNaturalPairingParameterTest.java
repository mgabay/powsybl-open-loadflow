/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow;

import com.powsybl.computation.local.LocalComputationManager;
import com.powsybl.contingency.Contingency;
import com.powsybl.contingency.violations.LimitViolationFilter;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Network;
import com.powsybl.loadflow.LoadFlow;
import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.OpenLoadFlowParameters.JacobianNaturalPairingMode;
import com.powsybl.openloadflow.ac.AcLoadFlowContext;
import com.powsybl.openloadflow.ac.AcLoadFlowParameters;
import com.powsybl.openloadflow.ac.AcloadFlowEngine;
import com.powsybl.openloadflow.ac.VoltageMagnitudeInitializer;
import com.powsybl.openloadflow.ac.solver.NewtonKrylovFactory;
import com.powsybl.openloadflow.ac.solver.NewtonRaphsonFactory;
import com.powsybl.openloadflow.dc.DcLoadFlowContext;
import com.powsybl.openloadflow.dc.DcLoadFlowEngine;
import com.powsybl.openloadflow.dc.DcLoadFlowParameters;
import com.powsybl.openloadflow.dc.DcValueVoltageInitializer;
import com.powsybl.openloadflow.dc.equations.DcApproximationType;
import com.powsybl.openloadflow.equations.JacobianLayoutInvariants;
import com.powsybl.openloadflow.equations.PairingTestHook;
import com.powsybl.openloadflow.graph.EvenShiloachGraphDecrementalConnectivityFactory;
import com.powsybl.openloadflow.network.LfBus;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.LfNetworkParameters;
import com.powsybl.openloadflow.network.impl.Networks;
import com.powsybl.openloadflow.sa.OpenSecurityAnalysisProvider;
import com.powsybl.openloadflow.test.networks.ZeroImpedanceNetworkFactory;
import com.powsybl.security.SecurityAnalysisParameters;
import com.powsybl.security.SecurityAnalysisRunParameters;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;
import java.util.stream.DoubleStream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * The {@code jacobianNaturalPairing} parameter: AUTO by default (AC load flow systems with a sparse LU, not with the
 * Newton-Krylov solver), it can be enabled everywhere (AC and DC load flows, voltage initializers) or disabled, in which
 * case the LU decomposition gets the Jacobian in model numbering, with the same results up to round-off. Objects created
 * without the parameter do not pair.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class JacobianNaturalPairingParameterTest {

    @Test
    void testModes() {
        SparseMatrixFactory sparse = new SparseMatrixFactory();
        DenseMatrixFactory dense = new DenseMatrixFactory();
        // AUTO: AC load flow systems with a sparse LU only
        assertTrue(JacobianNaturalPairingMode.AUTO.isEnabled(true, sparse));
        assertFalse(JacobianNaturalPairingMode.AUTO.isEnabled(false, sparse));
        assertFalse(JacobianNaturalPairingMode.AUTO.isEnabled(true, dense));
        assertFalse(JacobianNaturalPairingMode.AUTO.isEnabled(false, dense));
        for (boolean acLoadFlowSystem : new boolean[] {false, true}) {
            for (MatrixFactory matrixFactory : List.of(sparse, dense)) {
                assertTrue(JacobianNaturalPairingMode.ENABLED.isEnabled(acLoadFlowSystem, matrixFactory));
                assertFalse(JacobianNaturalPairingMode.DISABLED.isEnabled(acLoadFlowSystem, matrixFactory));
            }
        }
    }

    @Test
    void testParameter() {
        OpenLoadFlowParameters parametersExt = new OpenLoadFlowParameters();
        assertSame(JacobianNaturalPairingMode.AUTO, parametersExt.getJacobianNaturalPairing());
        assertEquals(JacobianNaturalPairingMode.AUTO, parametersExt.toMap().get(OpenLoadFlowParameters.JACOBIAN_NATURAL_PAIRING_PARAM_NAME));
        parametersExt.update(Map.of(OpenLoadFlowParameters.JACOBIAN_NATURAL_PAIRING_PARAM_NAME, "DISABLED"));
        assertSame(JacobianNaturalPairingMode.DISABLED, parametersExt.getJacobianNaturalPairing());
        assertThrows(NullPointerException.class, () -> parametersExt.setJacobianNaturalPairing(null));

        // resolution for the AC and DC load flow parameters
        LoadFlowParameters parameters = new LoadFlowParameters();
        SparseMatrixFactory sparse = new SparseMatrixFactory();
        parametersExt.setJacobianNaturalPairing(JacobianNaturalPairingMode.AUTO);
        assertTrue(OpenLoadFlowParameters.createAcParameters(parameters, parametersExt, sparse,
                new EvenShiloachGraphDecrementalConnectivityFactory<>(), false, false).isJacobianNaturalPairing());
        assertFalse(OpenLoadFlowParameters.createAcParameters(parameters, parametersExt, new DenseMatrixFactory(),
                new EvenShiloachGraphDecrementalConnectivityFactory<>(), false, false).isJacobianNaturalPairing());
        assertFalse(OpenLoadFlowParameters.createDcParameters(parameters, parametersExt, sparse,
                new EvenShiloachGraphDecrementalConnectivityFactory<>(), false).isJacobianNaturalPairing());
        parametersExt.setJacobianNaturalPairing(JacobianNaturalPairingMode.ENABLED);
        assertTrue(OpenLoadFlowParameters.createDcParameters(parameters, parametersExt, sparse,
                new EvenShiloachGraphDecrementalConnectivityFactory<>(), false).isJacobianNaturalPairing());
        parametersExt.setJacobianNaturalPairing(JacobianNaturalPairingMode.DISABLED);
        assertFalse(OpenLoadFlowParameters.createAcParameters(parameters, parametersExt, sparse,
                new EvenShiloachGraphDecrementalConnectivityFactory<>(), false, false).isJacobianNaturalPairing());

        // Newton-Krylov factorizes the model matrix itself: not paired in AUTO mode, paired if ENABLED
        parametersExt.setAcSolverType(NewtonKrylovFactory.NAME);
        parametersExt.setJacobianNaturalPairing(JacobianNaturalPairingMode.AUTO);
        assertFalse(OpenLoadFlowParameters.createAcParameters(parameters, parametersExt, sparse,
                new EvenShiloachGraphDecrementalConnectivityFactory<>(), false, false).isJacobianNaturalPairing());
        parametersExt.setJacobianNaturalPairing(JacobianNaturalPairingMode.ENABLED);
        assertTrue(OpenLoadFlowParameters.createAcParameters(parameters, parametersExt, sparse,
                new EvenShiloachGraphDecrementalConnectivityFactory<>(), false, false).isJacobianNaturalPairing());
        parametersExt.setAcSolverType(NewtonRaphsonFactory.NAME);

        // the voltage initializers solve their own linear systems with a Jacobian matrix: paired only if ENABLED
        LfNetworkParameters networkParameters = new LfNetworkParameters();
        parametersExt.setJacobianNaturalPairing(JacobianNaturalPairingMode.AUTO);
        parametersExt.setVoltageInitModeOverride(OpenLoadFlowParameters.VoltageInitModeOverride.VOLTAGE_MAGNITUDE);
        assertFalse(((VoltageMagnitudeInitializer) OpenLoadFlowParameters.getExtendedVoltageInitializer(parameters, parametersExt,
                networkParameters, sparse)).isJacobianNaturalPairing());
        parametersExt.setJacobianNaturalPairing(JacobianNaturalPairingMode.ENABLED);
        assertTrue(((VoltageMagnitudeInitializer) OpenLoadFlowParameters.getExtendedVoltageInitializer(parameters, parametersExt,
                networkParameters, sparse)).isJacobianNaturalPairing());
        parametersExt.setVoltageInitModeOverride(OpenLoadFlowParameters.VoltageInitModeOverride.NONE);
        parameters.setVoltageInitMode(LoadFlowParameters.VoltageInitMode.DC_VALUES);
        parametersExt.setJacobianNaturalPairing(JacobianNaturalPairingMode.AUTO);
        assertFalse(((DcValueVoltageInitializer) OpenLoadFlowParameters.getExtendedVoltageInitializer(parameters, parametersExt,
                networkParameters, sparse)).isJacobianNaturalPairing());
        parametersExt.setJacobianNaturalPairing(JacobianNaturalPairingMode.ENABLED);
        assertTrue(((DcValueVoltageInitializer) OpenLoadFlowParameters.getExtendedVoltageInitializer(parameters, parametersExt,
                networkParameters, sparse)).isJacobianNaturalPairing());
    }

    @Test
    void testLegacyDefaults() {
        // parameters and objects created without the parameter: no natural pairing, as before it existed
        assertFalse(new AcLoadFlowParameters().isJacobianNaturalPairing());
        assertFalse(new DcLoadFlowParameters().isJacobianNaturalPairing());
        assertFalse(new VoltageMagnitudeInitializer(false, new SparseMatrixFactory(), LfNetworkParameters.LOW_IMPEDANCE_THRESHOLD_DEFAULT_VALUE)
                .isJacobianNaturalPairing());
        assertFalse(new DcValueVoltageInitializer(new LfNetworkParameters(), false, LoadFlowParameters.BalanceType.PROPORTIONAL_TO_GENERATION_P_MAX,
                true, DcApproximationType.IGNORE_R, new SparseMatrixFactory(), 20).isJacobianNaturalPairing());
    }

    @Test
    void testAcParametersCopyKeepsThePairingFlag() {
        // the AC security analysis works on a copy of the AC load flow parameters
        assertTrue(new AcLoadFlowParameters(new AcLoadFlowParameters().setJacobianNaturalPairing(true)).isJacobianNaturalPairing());
        assertFalse(new AcLoadFlowParameters(new AcLoadFlowParameters().setJacobianNaturalPairing(false)).isJacobianNaturalPairing());
    }

    private static LoadFlowParameters loadFlowParameters(JacobianNaturalPairingMode mode) {
        LoadFlowParameters parameters = new LoadFlowParameters().setDistributedSlack(false);
        OpenLoadFlowParameters.create(parameters).setJacobianNaturalPairing(mode);
        return parameters;
    }

    /**
     * @return the number of computations of the AC model pairing during a load flow
     */
    private static int countLoadFlowPairings(LoadFlowParameters parameters, MatrixFactory matrixFactory) {
        Network network = IeeeCdfNetworkFactory.create14();
        PairingTestHook.with(PairingTestHook.Mode.RECORD, () ->
                assertTrue(new LoadFlow.Runner(new OpenLoadFlowProvider(matrixFactory)).run(network, parameters).isFullyConverged()));
        return PairingTestHook.getComputations().size();
    }

    /**
     * @return the number of computations of the AC model pairing during a security analysis
     */
    private static int countSecurityAnalysisPairings(JacobianNaturalPairingMode mode, MatrixFactory matrixFactory) {
        Network network = IeeeCdfNetworkFactory.create14();
        List<Contingency> contingencies = List.of(Contingency.branch("L1-2-1"), Contingency.branch("L7-8-1"));
        SecurityAnalysisParameters saParameters = new SecurityAnalysisParameters().setLoadFlowParameters(loadFlowParameters(mode));
        SecurityAnalysisRunParameters runParameters = new SecurityAnalysisRunParameters()
                .setFilter(new LimitViolationFilter())
                .setComputationManager(LocalComputationManager.getDefault())
                .setSecurityAnalysisParameters(saParameters);
        PairingTestHook.with(PairingTestHook.Mode.RECORD, () ->
                new OpenSecurityAnalysisProvider(matrixFactory, new EvenShiloachGraphDecrementalConnectivityFactory<>())
                        .run(network, network.getVariantManager().getWorkingVariantId(), n -> contingencies, runParameters)
                        .join());
        return PairingTestHook.getComputations().size();
    }

    @Test
    void testPairingComputations() {
        SparseMatrixFactory sparse = new SparseMatrixFactory();
        DenseMatrixFactory dense = new DenseMatrixFactory();
        // load flow
        assertTrue(countLoadFlowPairings(loadFlowParameters(JacobianNaturalPairingMode.AUTO), sparse) > 0);
        assertEquals(0, countLoadFlowPairings(loadFlowParameters(JacobianNaturalPairingMode.DISABLED), sparse));
        assertEquals(0, countLoadFlowPairings(loadFlowParameters(JacobianNaturalPairingMode.AUTO), dense));
        LoadFlowParameters newtonKrylovParameters = loadFlowParameters(JacobianNaturalPairingMode.AUTO);
        OpenLoadFlowParameters.get(newtonKrylovParameters).setAcSolverType(NewtonKrylovFactory.NAME);
        assertEquals(0, countLoadFlowPairings(newtonKrylovParameters, sparse));
        // security analysis (on a copy of the AC load flow parameters)
        assertTrue(countSecurityAnalysisPairings(JacobianNaturalPairingMode.AUTO, sparse) > 0);
        assertEquals(0, countSecurityAnalysisPairings(JacobianNaturalPairingMode.DISABLED, sparse));
        assertEquals(0, countSecurityAnalysisPairings(JacobianNaturalPairingMode.AUTO, dense));
        assertTrue(countSecurityAnalysisPairings(JacobianNaturalPairingMode.ENABLED, dense) > 0);
    }

    private static double[] runAc(Network network, JacobianNaturalPairingMode mode, boolean[] hasLayout) {
        LoadFlowParameters parameters = new LoadFlowParameters();
        OpenLoadFlowParameters parametersExt = OpenLoadFlowParameters.create(parameters).setJacobianNaturalPairing(mode);
        AcLoadFlowParameters acParameters = OpenLoadFlowParameters.createAcParameters(network, parameters, parametersExt, new SparseMatrixFactory(),
                new EvenShiloachGraphDecrementalConnectivityFactory<>());
        LfNetwork lfNetwork = Networks.load(network, acParameters.getNetworkParameters()).get(0);
        try (AcLoadFlowContext context = new AcLoadFlowContext(lfNetwork, acParameters)) {
            assertTrue(new AcloadFlowEngine(context).run().isSuccess());
            hasLayout[0] = JacobianLayoutInvariants.hasSolverLayout(context.getJacobianMatrix());
            return lfNetwork.getBuses().stream().flatMapToDouble(bus -> DoubleStream.of(bus.getV(), bus.getAngle())).toArray();
        }
    }

    @Test
    void testAcLoadFlow() {
        boolean[] pairedLayout = new boolean[1];
        boolean[] unpairedLayout = new boolean[1];
        // KLU: AUTO pairs the AC system
        double[] paired = runAc(IeeeCdfNetworkFactory.create118(), JacobianNaturalPairingMode.AUTO, pairedLayout);
        double[] unpaired = runAc(IeeeCdfNetworkFactory.create118(), JacobianNaturalPairingMode.DISABLED, unpairedLayout);
        assertTrue(pairedLayout[0]);
        assertFalse(unpairedLayout[0]);
        // same Newton-Raphson iterates up to the round-off of two LU decompositions of a well conditioned Jacobian
        assertArrayEquals(paired, unpaired, 1e-9);
    }

    private static double[] runDc(Network network, JacobianNaturalPairingMode mode, boolean[] hasLayout) {
        LoadFlowParameters parameters = new LoadFlowParameters().setDc(true).setDistributedSlack(false);
        OpenLoadFlowParameters parametersExt = OpenLoadFlowParameters.create(parameters).setJacobianNaturalPairing(mode);
        DcLoadFlowParameters dcParameters = OpenLoadFlowParameters.createDcParameters(parameters, parametersExt, new SparseMatrixFactory(),
                new EvenShiloachGraphDecrementalConnectivityFactory<>(), false);
        LfNetwork lfNetwork = Networks.load(network, dcParameters.getNetworkParameters()).get(0);
        try (DcLoadFlowContext context = new DcLoadFlowContext(lfNetwork, dcParameters)) {
            new DcLoadFlowEngine(context).run();
            hasLayout[0] = JacobianLayoutInvariants.hasSolverLayout(context.getJacobianMatrix());
            return lfNetwork.getBuses().stream().mapToDouble(LfBus::getAngle).toArray();
        }
    }

    @Test
    void testDcLoadFlow() {
        // the DC system of this network has zero impedance branches: the enabled natural pairing gives it a solver layout,
        // AUTO does not pair DC systems
        boolean[] pairedLayout = new boolean[1];
        boolean[] unpairedLayout = new boolean[1];
        double[] paired = runDc(ZeroImpedanceNetworkFactory.createWith3BusesNonImpedantSubNetwork(), JacobianNaturalPairingMode.ENABLED, pairedLayout);
        double[] unpaired = runDc(ZeroImpedanceNetworkFactory.createWith3BusesNonImpedantSubNetwork(), JacobianNaturalPairingMode.AUTO, unpairedLayout);
        assertTrue(pairedLayout[0]);
        assertFalse(unpairedLayout[0]);
        // ill conditioned system (zero impedance branches): KLU with and without the layout agree to 1e-6 (as dense and
        // KLU do, see PairingDcAndInitializerTest)
        assertArrayEquals(paired, unpaired, 1e-6);
    }
}
