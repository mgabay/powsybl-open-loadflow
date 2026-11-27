/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.ac;

import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Network;
import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.OpenLoadFlowParameters;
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

import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Preservation of the Jacobian matrix structure in AC load flow: an internal parameter, used by the Newton-Raphson solver
 * only, with the voltage angle and magnitude of a lost bus paired with its active and reactive power balances.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class AcJacobianMatrixStructurePreservationTest {

    @Test
    void testParameter() {
        AcLoadFlowParameters parameters = new AcLoadFlowParameters();
        assertFalse(parameters.isPreserveJacobianStructure());
        assertSame(parameters, parameters.setPreserveJacobianStructure(true));
        assertTrue(parameters.isPreserveJacobianStructure());
        assertTrue(new AcLoadFlowParameters(parameters).isPreserveJacobianStructure());
        assertTrue(parameters.toString().contains("preserveJacobianStructure=true"));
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
        OpenLoadFlowParameters parametersExt = OpenLoadFlowParameters.create(parameters).setAcSolverType(solverName);
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(new SparseMatrixFactory());
        AcLoadFlowParameters acParameters = OpenLoadFlowParameters.createAcParameters(network, parameters, parametersExt, matrixFactory,
                new EvenShiloachGraphDecrementalConnectivityFactory<>());
        acParameters.setPreserveJacobianStructure(preserveJacobianStructure);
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

        try (AcJacobianMatrix j = new AcJacobianMatrix(equationSystem, matrixFactory, network, true)) {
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
}
