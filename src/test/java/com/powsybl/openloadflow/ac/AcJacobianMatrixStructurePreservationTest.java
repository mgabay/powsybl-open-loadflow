/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.ac;

import com.powsybl.commons.parameters.Parameter;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Bus;
import com.powsybl.iidm.network.Network;
import com.powsybl.loadflow.LoadFlow;
import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.loadflow.LoadFlowResult;
import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.OpenLoadFlowParameters;
import com.powsybl.openloadflow.OpenLoadFlowProvider;
import com.powsybl.openloadflow.ac.equations.AcEquationSystemCreator;
import com.powsybl.openloadflow.ac.equations.AcEquationType;
import com.powsybl.openloadflow.ac.equations.AcStateVectorUtil;
import com.powsybl.openloadflow.ac.equations.AcVariableType;
import com.powsybl.openloadflow.ac.equations.vector.AcVectorizedEquationSystemCreator;
import com.powsybl.openloadflow.ac.solver.AcSolverStatus;
import com.powsybl.openloadflow.ac.solver.NewtonKrylovFactory;
import com.powsybl.openloadflow.ac.solver.NewtonRaphsonFactory;
import com.powsybl.openloadflow.equations.EquationSystem;
import com.powsybl.openloadflow.graph.EvenShiloachGraphDecrementalConnectivityFactory;
import com.powsybl.openloadflow.network.FirstSlackBusSelector;
import com.powsybl.openloadflow.network.LfBus;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.impl.Networks;
import com.powsybl.openloadflow.network.util.UniformValueVoltageInitializer;
import com.powsybl.openloadflow.test.CountingMatrixFactory;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Preservation of the Jacobian matrix structure in AC load flow: a technical parameter, used by the Newton-Raphson solver
 * only, with the voltage angle and magnitude of a lost bus paired with its active and reactive power balances.
 * Security and sensitivity analyses are tested in their own packages.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class AcJacobianMatrixStructurePreservationTest {

    @Test
    void testParameter() {
        AcLoadFlowParameters parameters = new AcLoadFlowParameters();
        assertTrue(parameters.isPreserveJacobianStructure());
        assertSame(parameters, parameters.setPreserveJacobianStructure(false));
        assertFalse(parameters.isPreserveJacobianStructure());
        assertFalse(new AcLoadFlowParameters(parameters).isPreserveJacobianStructure());
        assertTrue(parameters.toString().contains("preserveJacobianStructure=false"));
    }

    /**
     * The load flow parameter, on by default, is passed to the AC load flow parameters of load flows and analyses.
     */
    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void testOpenLoadFlowParameter(boolean preserveJacobianStructure) {
        assertTrue(new OpenLoadFlowParameters().isPreserveJacobianStructure());
        LoadFlowParameters parameters = new LoadFlowParameters();
        OpenLoadFlowParameters parametersExt = OpenLoadFlowParameters.create(parameters);
        assertSame(parametersExt, parametersExt.setPreserveJacobianStructure(preserveJacobianStructure));
        AcLoadFlowParameters acParameters = OpenLoadFlowParameters.createAcParameters(IeeeCdfNetworkFactory.create14(), parameters, parametersExt,
                new DenseMatrixFactory(), new EvenShiloachGraphDecrementalConnectivityFactory<>());
        assertEquals(preserveJacobianStructure, acParameters.isPreserveJacobianStructure());
    }

    /**
     * The structure is preserved by default: the specific parameter declares it, and with default load flow parameters
     * the loss of the IEEE 14 bus 12 is solved without a new full LU decomposition.
     */
    @Test
    void testPreservedByDefault() {
        Parameter parameter = OpenLoadFlowParameters.SPECIFIC_PARAMETERS.stream()
                .filter(p -> OpenLoadFlowParameters.PRESERVE_JACOBIAN_STRUCTURE_PARAM_NAME.equals(p.getName()))
                .findFirst()
                .orElseThrow();
        assertEquals(true, parameter.getDefaultValue());

        Network network = IeeeCdfNetworkFactory.create14();
        LfNetwork lfNetwork = Networks.load(network, new FirstSlackBusSelector()).getFirst();
        LoadFlowParameters parameters = new LoadFlowParameters();
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(new SparseMatrixFactory());
        AcLoadFlowParameters acParameters = OpenLoadFlowParameters.createAcParameters(network, parameters, OpenLoadFlowParameters.create(parameters),
                matrixFactory, new EvenShiloachGraphDecrementalConnectivityFactory<>());
        try (AcLoadFlowContext context = new AcLoadFlowContext(lfNetwork, acParameters)) {
            assertEquals(AcSolverStatus.CONVERGED, new AcloadFlowEngine(context).run().getSolverStatus());
            int decompositions = matrixFactory.getDecompositions();
            setBus12Lost(lfNetwork, true);
            assertEquals(AcSolverStatus.CONVERGED, new AcloadFlowEngine(context).run().getSolverStatus());
            assertEquals(decompositions, matrixFactory.getDecompositions());
        }
    }

    private static void setBus12Lost(LfNetwork network, boolean lost) {
        LfBus bus12 = network.getBusById("VL12_0");
        if (lost) {
            network.getBranchById("L6-12-1").setDisabled(true);
            network.getBranchById("L12-13-1").setDisabled(true);
            bus12.setDisabled(true);
        } else {
            bus12.setDisabled(false);
            network.getBranchById("L6-12-1").setDisabled(false);
            network.getBranchById("L12-13-1").setDisabled(false);
        }
    }

    private static Stream<Arguments> solversAndPreservation() {
        return Stream.of(
                Arguments.of(NewtonRaphsonFactory.NAME, false),
                Arguments.of(NewtonRaphsonFactory.NAME, true),
                Arguments.of(NewtonKrylovFactory.NAME, false),
                Arguments.of(NewtonKrylovFactory.NAME, true));
    }

    /**
     * The structure is preserved with the Newton-Raphson solver only: the Newton-Krylov solver uses the matrix itself,
     * which is not available when the structure of a lost bus is mapped onto the base case one.
     */
    @ParameterizedTest(name = "{0} preserveJacobianStructure={1}")
    @MethodSource("solversAndPreservation")
    void testNewtonRaphsonOnly(String solverName, boolean preserveJacobianStructure) {
        Network network = IeeeCdfNetworkFactory.create14();
        LfNetwork lfNetwork = Networks.load(network, new FirstSlackBusSelector()).getFirst();
        LoadFlowParameters parameters = new LoadFlowParameters();
        OpenLoadFlowParameters parametersExt = OpenLoadFlowParameters.create(parameters)
                .setAcSolverType(solverName)
                .setPreserveJacobianStructure(preserveJacobianStructure);
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(new SparseMatrixFactory());
        AcLoadFlowParameters acParameters = OpenLoadFlowParameters.createAcParameters(network, parameters, parametersExt, matrixFactory,
                new EvenShiloachGraphDecrementalConnectivityFactory<>());
        boolean preserved = preserveJacobianStructure && NewtonRaphsonFactory.NAME.equals(solverName);

        try (AcLoadFlowContext context = new AcLoadFlowContext(lfNetwork, acParameters)) {
            assertEquals(AcSolverStatus.CONVERGED, new AcloadFlowEngine(context).run().getSolverStatus());
            int decompositions = matrixFactory.getDecompositions();
            setBus12Lost(lfNetwork, true);
            assertEquals(AcSolverStatus.CONVERGED, new AcloadFlowEngine(context).run().getSolverStatus());
            if (preserved) {
                assertThrows(IllegalStateException.class, () -> context.getJacobianMatrix().getMatrix());
                assertEquals(decompositions, matrixFactory.getDecompositions());
            } else {
                assertNotNull(context.getJacobianMatrix().getMatrix());
            }
        }
    }

    /**
     * Loss of the PQ bus 12: its active power balance is paired with its voltage angle, its reactive power balance with
     * its voltage magnitude (unit pivots of the physical matrix), vectorized or not.
     */
    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void testNaturalPairs(boolean vectorized) {
        LfNetwork network = Networks.load(IeeeCdfNetworkFactory.create14(), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = vectorized
                ? new AcVectorizedEquationSystemCreator(network).create()
                : new AcEquationSystemCreator(network).create();
        AcStateVectorUtil.initStateVector(network, equationSystem, new UniformValueVoltageInitializer());
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(new DenseMatrixFactory());
        int bus12 = network.getBusById("VL12_0").getNum();

        try (AcJacobianMatrix j = new AcJacobianMatrix(equationSystem, matrixFactory, network, false, true)) {
            j.solve(new double[equationSystem.getIndex().getColumnCount()]);
            int pColumn = equationSystem.getEquation(bus12, AcEquationType.BUS_TARGET_P).orElseThrow().getColumn();
            int qColumn = equationSystem.getEquation(bus12, AcEquationType.BUS_TARGET_Q).orElseThrow().getColumn();
            int vRow = equationSystem.getVariable(bus12, AcVariableType.BUS_V).getRow();
            int phiRow = equationSystem.getVariable(bus12, AcVariableType.BUS_PHI).getRow();

            setBus12Lost(network, true);
            j.solve(new double[equationSystem.getIndex().getColumnCount()]);
            matrixFactory.assertCounts(1, 1, 0);
            DenseMatrix physical = matrixFactory.getMatrices().getFirst().toDense();
            for (int[] pair : List.of(new int[] {phiRow, pColumn}, new int[] {vRow, qColumn})) {
                int row = pair[0];
                int column = pair[1];
                assertEquals(1, physical.get(row, column), 0);
                for (int i = 0; i < physical.getRowCount(); i++) {
                    assertEquals(i == row ? 1 : 0, physical.get(i, column), 0);
                    assertEquals(i == column ? 1 : 0, physical.get(row, i), 0);
                }
            }
        }
    }

    /**
     * Slot variables of the AC equations (C3): the reactive power distribution takes the slot of the voltage as the
     * reactive power balance and the voltage target do, the slack distribution the slot of the angle as the active
     * power balance does; the paired variable types used by the structure preservation itself are unchanged.
     */
    @Test
    void testSlotVariableTypes() {
        LfNetwork network = Networks.load(IeeeCdfNetworkFactory.create14(), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = new AcEquationSystemCreator(network).create();
        try (AcJacobianMatrix j = new AcJacobianMatrix(equationSystem, new DenseMatrixFactory(), network)) {
            assertEquals(AcVariableType.BUS_V, j.getSlotVariableType(AcEquationType.DISTR_Q));
            assertEquals(AcVariableType.BUS_V, j.getSlotVariableType(AcEquationType.BUS_TARGET_Q));
            assertEquals(AcVariableType.BUS_V, j.getSlotVariableType(AcEquationType.BUS_TARGET_V));
            assertEquals(AcVariableType.BUS_PHI, j.getSlotVariableType(AcEquationType.BUS_DISTR_SLACK_P));
            assertEquals(AcVariableType.BUS_PHI, j.getSlotVariableType(AcEquationType.BUS_TARGET_P));
            assertNull(j.getSlotVariableType(AcEquationType.BRANCH_TARGET_P1));
            assertNull(j.getPairedVariableType(AcEquationType.DISTR_Q));
            assertNull(j.getPairedVariableType(AcEquationType.BUS_DISTR_SLACK_P));
        }
    }

    /**
     * The constructor without the preservation flag, kept for API compatibility, does not preserve the structure: the
     * loss of bus 12 gives a new matrix, of the reduced size, and a new full decomposition.
     */
    @Test
    void testConstructorWithoutPreservation() {
        LfNetwork network = Networks.load(IeeeCdfNetworkFactory.create14(), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = new AcEquationSystemCreator(network).create();
        AcStateVectorUtil.initStateVector(network, equationSystem, new UniformValueVoltageInitializer());
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(new DenseMatrixFactory());

        try (AcJacobianMatrix j = new AcJacobianMatrix(equationSystem, matrixFactory, network)) {
            j.solve(new double[equationSystem.getIndex().getColumnCount()]);
            int columnCount = equationSystem.getIndex().getColumnCount();
            assertEquals(columnCount, j.getMatrix().getColumnCount());

            setBus12Lost(network, true);
            j.solve(new double[equationSystem.getIndex().getColumnCount()]);
            matrixFactory.assertCounts(2, 0, 0);
            assertEquals(columnCount - 2, j.getMatrix().getColumnCount());
        }
    }

    /**
     * IEEE 118 with reactive limits: PV/PQ switching adds equations (not mapped, new matrix as without preservation)
     * and gives back the first structure (the reference one, identical): exactly the same load flow as without
     * preservation.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", "sparse"})
    void testLoadFlowWithReactiveLimits(String factoryName) {
        List<Network> networks = new ArrayList<>();
        List<LoadFlowResult> results = new ArrayList<>();
        List<CountingMatrixFactory> matrixFactories = new ArrayList<>();
        for (boolean preserveJacobianStructure : new boolean[] {false, true}) {
            Network network = IeeeCdfNetworkFactory.create118();
            CountingMatrixFactory matrixFactory = new CountingMatrixFactory("dense".equals(factoryName) ? new DenseMatrixFactory() : new SparseMatrixFactory());
            LoadFlowParameters parameters = new LoadFlowParameters().setUseReactiveLimits(true);
            OpenLoadFlowParameters.create(parameters).setPreserveJacobianStructure(preserveJacobianStructure);
            results.add(new LoadFlow.Runner(new OpenLoadFlowProvider(matrixFactory)).run(network, parameters));
            networks.add(network);
            matrixFactories.add(matrixFactory);
        }
        LoadFlowResult.ComponentResult expected = results.get(0).getComponentResults().getFirst();
        LoadFlowResult.ComponentResult actual = results.get(1).getComponentResults().getFirst();
        assertEquals(LoadFlowResult.ComponentResult.Status.CONVERGED, actual.getStatus());
        assertEquals(expected.getIterationCount(), actual.getIterationCount());
        assertTrue(matrixFactories.get(0).getDecompositions() > 1); // PV/PQ switching
        matrixFactories.get(1).assertCounts(matrixFactories.get(0).getDecompositions(), matrixFactories.get(0).getUpdatesWithoutPivotReuse(),
                matrixFactories.get(0).getUpdatesWithPivotReuse());
        for (Bus expectedBus : networks.get(0).getBusView().getBuses()) {
            Bus actualBus = networks.get(1).getBusView().getBus(expectedBus.getId());
            assertEquals(expectedBus.getV(), actualBus.getV(), 0);
            assertEquals(expectedBus.getAngle(), actualBus.getAngle(), 0);
        }
    }
}
