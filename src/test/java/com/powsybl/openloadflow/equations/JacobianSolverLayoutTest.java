/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.equations;

import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.LUDecomposition;
import com.powsybl.math.matrix.MatrixException;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrix;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.ac.equations.AcEquationSystemCreator;
import com.powsybl.openloadflow.ac.equations.AcEquationType;
import com.powsybl.openloadflow.ac.equations.AcStateVectorUtil;
import com.powsybl.openloadflow.ac.equations.AcVariableType;
import com.powsybl.openloadflow.network.FirstSlackBusSelector;
import com.powsybl.openloadflow.network.LfBus;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.impl.Networks;
import com.powsybl.openloadflow.network.util.UniformValueVoltageInitializer;
import com.powsybl.openloadflow.util.lu.BlockLuMatrix;
import com.powsybl.openloadflow.util.lu.BlockLuMatrixFactory;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.Arrays;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests of the solver layout built by {@link JacobianMatrix} from the equation/variable pairing: structure of the
 * solver matrix, and solutions equal to those of the model matrix.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class JacobianSolverLayoutTest {

    /**
     * Relative tolerance on solutions compared to a dense LU (Jama, partial pivoting) of the model matrix: the IEEE 14
     * Jacobian at flat start is well conditioned (condition number of a few thousands), so both solutions agree to a
     * few thousand ulps; the layout itself is an exact permutation and adds no error.
     */
    private static final double TOLERANCE = 1e-11;

    private LfNetwork network;

    private EquationSystem<AcVariableType, AcEquationType> equationSystem;

    @BeforeEach
    void setUp() {
        network = Networks.load(IeeeCdfNetworkFactory.create14(), new FirstSlackBusSelector()).get(0);
        equationSystem = new AcEquationSystemCreator(network).create();
        AcStateVectorUtil.initStateVector(network, equationSystem, new UniformValueVoltageInitializer());
    }

    /**
     * The natural pairing of a load flow without zero impedance branch nor remote control: P with phi, Q with V of
     * the same bus (voltage and angle targets are paired by the structural rule S1).
     */
    private void setBusPairing() {
        equationSystem.setVariablePairing(context -> {
            for (LfBus bus : network.getBuses()) {
                context.pair(AcEquationType.BUS_TARGET_P, bus.getNum(), AcVariableType.BUS_PHI, bus.getNum());
                context.pair(AcEquationType.BUS_TARGET_Q, bus.getNum(), AcVariableType.BUS_V, bus.getNum());
            }
        });
    }

    static Stream<Arguments> matrixFactories() {
        return Stream.of(Arguments.of(new DenseMatrixFactory()), Arguments.of(new SparseMatrixFactory()), Arguments.of(new BlockLuMatrixFactory()));
    }

    private static double[] randomVector(int n, long seed) {
        Random random = new Random(seed);
        double[] b = new double[n];
        for (int i = 0; i < n; i++) {
            b[i] = random.nextDouble() - 0.5;
        }
        return b;
    }

    private static DenseMatrix randomMatrix(int n, int k, long seed) {
        DenseMatrix b = new DenseMatrix(n, k);
        Random random = new Random(seed);
        for (int j = 0; j < k; j++) {
            for (int i = 0; i < n; i++) {
                b.set(i, j, random.nextDouble() - 0.5);
            }
        }
        return b;
    }

    private static void assertVectorEquals(double[] expected, double[] actual) {
        double scale = 0;
        for (double value : expected) {
            scale = Math.max(scale, Math.abs(value));
        }
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], actual[i], TOLERANCE * scale, "index " + i);
        }
    }

    private static double[] column(DenseMatrix m, int j) {
        double[] values = new double[m.getRowCount()];
        for (int i = 0; i < values.length; i++) {
            values[i] = m.get(i, j);
        }
        return values;
    }

    /**
     * Check every solve of the Jacobian matrix against a dense LU of its model matrix.
     */
    private static void assertSolvesMatchModelMatrix(JacobianMatrix<AcVariableType, AcEquationType> j) {
        DenseMatrix a = j.getMatrix().toDense();
        int n = a.getRowCount();
        try (LUDecomposition reference = a.decomposeLU()) {
            for (boolean transposed : new boolean[] {false, true}) {
                double[] expected = randomVector(n, 7);
                double[] actual = expected.clone();
                if (transposed) {
                    reference.solveTransposed(expected);
                    j.solveTransposed(actual);
                } else {
                    reference.solve(expected);
                    j.solve(actual);
                }
                assertVectorEquals(expected, actual);

                DenseMatrix expectedMatrix = randomMatrix(n, 3, 11);
                DenseMatrix actualMatrix = randomMatrix(n, 3, 11);
                if (transposed) {
                    reference.solveTransposed(expectedMatrix);
                    j.solveTransposed(actualMatrix);
                } else {
                    reference.solve(expectedMatrix);
                    j.solve(actualMatrix);
                }
                for (int k = 0; k < 3; k++) {
                    assertVectorEquals(column(expectedMatrix, k), column(actualMatrix, k));
                }
            }
        }
    }

    /**
     * Check that the solver matrix is the model matrix permuted by the layout, exactly.
     */
    private static void assertSolverMatrixIsPermutedModelMatrix(JacobianMatrix<AcVariableType, AcEquationType> j) {
        DenseMatrix a = j.getMatrix().toDense();
        JacobianSolverLayout layout = j.getSolverLayout();
        DenseMatrix s = layout.getSolverMatrix().toDense();
        int[] columnPositions = layout.getColumnPositions();
        int[] rowPositions = layout.getRowPositions();
        for (int c = 0; c < a.getColumnCount(); c++) {
            for (int i = 0; i < a.getRowCount(); i++) {
                assertEquals(a.get(i, c), s.get(rowPositions[i], columnPositions[c]), 0);
            }
        }
    }

    /**
     * Rows strictly increasing in each column, and a structural diagonal entry on each paired position.
     */
    private static void assertSparseSolverMatrixStructure(JacobianSolverLayout layout) {
        SparseMatrix s = (SparseMatrix) layout.getSolverMatrix();
        int[] columnStart = s.getColumnStart();
        int[] rowIndices = s.getRowIndices();
        for (int column = 0; column < s.getColumnCount(); column++) {
            boolean hasDiagonal = false;
            for (int i = columnStart[column]; i < columnStart[column + 1]; i++) {
                if (i > columnStart[column]) {
                    assertTrue(rowIndices[i] > rowIndices[i - 1], "rows not sorted in column " + column);
                }
                hasDiagonal |= rowIndices[i] == column;
            }
            if (column < layout.getPairCount()) {
                assertTrue(hasDiagonal, "no diagonal entry at paired position " + column);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("matrixFactories")
    void testFullPairing(MatrixFactory matrixFactory) {
        setBusPairing();
        try (var j = new JacobianMatrix<>(equationSystem, matrixFactory, true, true)) {
            JacobianSolverLayout layout = j.getSolverLayout();
            assertNotNull(layout);
            int n = equationSystem.getIndex().getColumnCount();
            assertEquals(n, layout.getPairCount());
            // full pairing: rows keep their order, columns take the position of their paired variable
            for (int row = 0; row < n; row++) {
                assertEquals(row, layout.getRowPositions()[row]);
            }
            for (var bus : network.getBuses()) {
                int phiRow = equationSystem.getVariable(bus.getNum(), AcVariableType.BUS_PHI).getRow();
                int vRow = equationSystem.getVariable(bus.getNum(), AcVariableType.BUS_V).getRow();
                AcEquationType phiEquationType = bus.isSlack() ? AcEquationType.BUS_TARGET_PHI : AcEquationType.BUS_TARGET_P;
                AcEquationType vEquationType = bus.isGeneratorVoltageControlled() ? AcEquationType.BUS_TARGET_V : AcEquationType.BUS_TARGET_Q;
                assertEquals(phiRow, layout.getColumnPositions()[equationSystem.getEquation(bus.getNum(), phiEquationType).orElseThrow().getColumn()]);
                assertEquals(vRow, layout.getColumnPositions()[equationSystem.getEquation(bus.getNum(), vEquationType).orElseThrow().getColumn()]);
            }
            if (matrixFactory instanceof SparseMatrixFactory) {
                assertSparseSolverMatrixStructure(layout);
            }
            assertSolverMatrixIsPermutedModelMatrix(j);
            assertSolvesMatchModelMatrix(j);
        }
    }

    @ParameterizedTest
    @MethodSource("matrixFactories")
    void testStructuralPairingOnly(MatrixFactory matrixFactory) {
        equationSystem.setVariablePairing(null);
        try (var j = new JacobianMatrix<>(equationSystem, matrixFactory, true, true)) {
            JacobianSolverLayout layout = j.getSolverLayout();
            assertNotNull(layout);
            // S1 pairs the single variable equations: the angle reference and the voltage targets; P and Q equations
            // have two own variables (V and phi), S2 leaves them unpaired, and the structural completion pairs them
            int n = equationSystem.getIndex().getColumnCount();
            long voltageControlledBusCount = network.getBuses().stream().filter(LfBus::isGeneratorVoltageControlled).count();
            assertEquals(n, layout.getPairCount());
            assertEquals(n - 1 - voltageControlledBusCount, layout.getCompletedColumns().length);
            for (var bus : network.getBuses()) {
                int vRow = equationSystem.getVariable(bus.getNum(), AcVariableType.BUS_V).getRow();
                if (bus.isGeneratorVoltageControlled()) {
                    int column = equationSystem.getEquation(bus.getNum(), AcEquationType.BUS_TARGET_V).orElseThrow().getColumn();
                    assertEquals(layout.getColumnPositions()[column], layout.getRowPositions()[vRow]);
                    assertFalse(Arrays.stream(layout.getCompletedColumns()).anyMatch(c -> c == column));
                }
            }
            if (matrixFactory instanceof SparseMatrixFactory) {
                assertSparseSolverMatrixStructure(layout);
            }
            assertSolverMatrixIsPermutedModelMatrix(j);
            assertSolvesMatchModelMatrix(j);
        }
    }

    @Test
    void testPairWithoutStructuralEntryIsRejected() {
        LfBus bus1 = network.getBus(1);
        LfBus bus13 = network.getBus(13);
        equationSystem.setVariablePairing(context -> {
            // bus 13 is not connected to bus 1: no derivative of Q at bus 1 with respect to V at bus 13
            int column = context.getColumn(AcEquationType.BUS_TARGET_Q, bus13.getNum());
            int row = context.getRow(AcVariableType.BUS_V, bus1.getNum());
            assertFalse(context.hasDerivative(column, row));
            assertFalse(context.pair(column, row));
        });
        try (var j = new JacobianMatrix<>(equationSystem, new SparseMatrixFactory(), true, true)) {
            assertSolvesMatchModelMatrix(j);
        }
    }

    @Test
    void testValuesAndStructureUpdates() {
        setBusPairing();
        try (var j = new JacobianMatrix<>(equationSystem, new SparseMatrixFactory(), true, true)) {
            assertSolvesMatchModelMatrix(j);

            // new state: values only, the layout is kept and its solver matrix updated
            JacobianSolverLayout layout = j.getSolverLayout();
            double[] state = equationSystem.getStateVector().get().clone();
            for (var bus : network.getBuses()) {
                state[equationSystem.getVariable(bus.getNum(), AcVariableType.BUS_PHI).getRow()] = -0.01 * bus.getNum();
                state[equationSystem.getVariable(bus.getNum(), AcVariableType.BUS_V).getRow()] = 1 + 0.002 * bus.getNum();
            }
            equationSystem.getStateVector().set(state);
            assertSame(layout, j.getSolverLayout());
            assertSolverMatrixIsPermutedModelMatrix(j);
            assertSolvesMatchModelMatrix(j);

            // PV to PQ switch: structure change, the layout is recomputed and Q pairs with V
            LfBus pvBus = network.getBuses().stream().filter(b -> b.isGeneratorVoltageControlled() && !b.isSlack()).findFirst().orElseThrow();
            equationSystem.getEquation(pvBus.getNum(), AcEquationType.BUS_TARGET_V).orElseThrow().setActive(false);
            equationSystem.getEquation(pvBus.getNum(), AcEquationType.BUS_TARGET_Q).orElseThrow().setActive(true);
            JacobianSolverLayout newLayout = j.getSolverLayout();
            assertNotSame(layout, newLayout);
            int qColumn = equationSystem.getEquation(pvBus.getNum(), AcEquationType.BUS_TARGET_Q).orElseThrow().getColumn();
            int vRow = equationSystem.getVariable(pvBus.getNum(), AcVariableType.BUS_V).getRow();
            assertEquals(newLayout.getRowPositions()[vRow], newLayout.getColumnPositions()[qColumn]);
            assertSolverMatrixIsPermutedModelMatrix(j);
            assertSolvesMatchModelMatrix(j);
        }
    }

    @Test
    void testEntryWithOnlyInactiveTermsIsNotStructural() {
        // P0 = phi0 + 0.5 V0 and Q0 = 0.2 phi0 + V0, plus V1 = target as long as it is active
        EquationSystem<AcVariableType, AcEquationType> system = new EquationSystem<>(AcEquationType.class, network);
        EquationTerm<AcVariableType, AcEquationType> diagonalTerm = system.getVariable(0, AcVariableType.BUS_PHI).createTerm();
        system.createEquation(0, AcEquationType.BUS_TARGET_P)
                .addTerm(diagonalTerm)
                .addTerm(system.getVariable(0, AcVariableType.BUS_V).<AcEquationType>createTerm().multiply(0.5));
        system.createEquation(0, AcEquationType.BUS_TARGET_Q)
                .addTerm(system.getVariable(0, AcVariableType.BUS_PHI).<AcEquationType>createTerm().multiply(0.2))
                .addTerm(system.getVariable(0, AcVariableType.BUS_V).createTerm());
        Equation<AcVariableType, AcEquationType> v1Equation = system.createEquation(1, AcEquationType.BUS_TARGET_V)
                .addTerm(system.getVariable(1, AcVariableType.BUS_V).createTerm());
        boolean[] pDiagonalIsStructural = new boolean[1];
        system.setVariablePairing(context -> {
            int pColumn = context.getColumn(AcEquationType.BUS_TARGET_P, 0);
            int phiRow = context.getRow(AcVariableType.BUS_PHI, 0);
            pDiagonalIsStructural[0] = context.hasDerivative(pColumn, phiRow);
            context.pair(pColumn, phiRow);
            context.pair(AcEquationType.BUS_TARGET_Q, 0, AcVariableType.BUS_V, 0);
        });
        try (var j = new JacobianMatrix<>(system, new DenseMatrixFactory(), true, true)) {
            JacobianSolverLayout layout = j.getSolverLayout();
            assertTrue(pDiagonalIsStructural[0]);
            assertEquals(3, layout.getPairCount());

            // term deactivation: values only, the pairing is kept although its entry is now zero (left to the solver)
            diagonalTerm.setActive(false);
            assertSame(layout, j.getSolverLayout());

            // structure change: the entry P0 / phi0 only has an inactive term, it is no longer structural and the pair
            // is rejected (P0 then has a single structural entry, V0, taken by Q0 in the model pairing): the structural
            // completion gives V0 to P0 and phi0 to Q0
            v1Equation.setActive(false);
            layout = j.getSolverLayout();
            assertFalse(pDiagonalIsStructural[0]);
            int pColumn = system.getEquation(0, AcEquationType.BUS_TARGET_P).orElseThrow().getColumn();
            int qColumn = system.getEquation(0, AcEquationType.BUS_TARGET_Q).orElseThrow().getColumn();
            int phiRow = system.getVariable(0, AcVariableType.BUS_PHI).getRow();
            int vRow = system.getVariable(0, AcVariableType.BUS_V).getRow();
            // a null layout is the identity
            int[] columnPositions = layout != null ? layout.getColumnPositions() : new int[] {0, 1};
            int[] rowPositions = layout != null ? layout.getRowPositions() : new int[] {0, 1};
            assertEquals(columnPositions[pColumn], rowPositions[vRow]);
            assertEquals(columnPositions[qColumn], rowPositions[phiRow]);
            if (layout != null) {
                assertSolverMatrixIsPermutedModelMatrix(j);
            }
        }
    }

    @Test
    void testUnsortedAndDuplicatedEntries() {
        // 2 x 2 system (as equation arrays with additional terms may emit): column 0 has unsorted rows and two entries
        // at row 1, which add up
        EquationSystem<AcVariableType, AcEquationType> system = new EquationSystem<>(AcEquationType.class, network);
        system.createEquation(0, AcEquationType.BUS_TARGET_P).addTerm(system.getVariable(0, AcVariableType.BUS_PHI).createTerm());
        system.createEquation(0, AcEquationType.BUS_TARGET_Q).addTerm(system.getVariable(0, AcVariableType.BUS_V).createTerm());
        assertEquals(2, system.getIndex().getColumnCount());
        JacobianEntries entries = new JacobianEntries(2, 4);
        entries.add(1, 0, 0.5, true);
        entries.add(0, 0, 1, true);
        entries.add(1, 0, 0.25, true);
        entries.add(0, 1, 0.2, true);
        entries.add(1, 1, 3, true);
        assertFalse(entries.hasSortedRows());
        // cross pairing: column 0 with row 1, column 1 with row 0
        system.setVariablePairing(context -> {
            assertTrue(context.pair(0, 1));
            assertTrue(context.pair(1, 0));
        });
        for (MatrixFactory matrixFactory : new MatrixFactory[] {new DenseMatrixFactory(), new SparseMatrixFactory(), new BlockLuMatrixFactory()}) {
            JacobianSolverLayout layout = JacobianSolverLayout.create(system, entries, matrixFactory);
            assertEquals(2, layout.getPairCount());
            DenseMatrix s = layout.getSolverMatrix().toDense();
            int[] rowPositions = layout.getRowPositions();
            int[] columnPositions = layout.getColumnPositions();
            double[][] expected = {{1, 0.2}, {0.75, 3}}; // [row][column]
            for (int row = 0; row < 2; row++) {
                for (int column = 0; column < 2; column++) {
                    assertEquals(expected[row][column], s.get(rowPositions[row], columnPositions[column]), 0);
                }
            }
            // the pairs are on the diagonal
            assertEquals(rowPositions[1], columnPositions[0]);
            assertEquals(rowPositions[0], columnPositions[1]);
        }
    }

    @Test
    void testNoLayout() {
        // a single variable equation: paired by S1, but the layout is the identity on an already sorted matrix
        EquationSystem<AcVariableType, AcEquationType> singleEquationSystem = new EquationSystem<>(AcEquationType.class, network);
        singleEquationSystem.createEquation(0, AcEquationType.BUS_TARGET_V)
                .addTerm(singleEquationSystem.getVariable(0, AcVariableType.BUS_V).createTerm());
        try (var j = new JacobianMatrix<>(singleEquationSystem, new SparseMatrixFactory(), true, true)) {
            assertNull(j.getSolverLayout());
            double[] b = {0.5};
            j.solveTransposed(b);
            assertEquals(0.5, b[0], 0);
        }
        // except for the block LU solver, which gets the block structure through the layout, even an identity one
        try (var j = new JacobianMatrix<>(singleEquationSystem, new BlockLuMatrixFactory(), true, true)) {
            JacobianSolverLayout layout = j.getSolverLayout();
            assertNotNull(layout);
            assertEquals(0, layout.getColumnPositions()[0]);
            assertNotNull(((BlockLuMatrix) layout.getSolverMatrix()).getBlockStructure());
            double[] b = {0.5};
            j.solveTransposed(b);
            assertEquals(0.5, b[0], 0);
        }

        // no equation
        EquationSystem<AcVariableType, AcEquationType> emptySystem = new EquationSystem<>(AcEquationType.class, network);
        try (var j = new JacobianMatrix<>(emptySystem, new DenseMatrixFactory(), true, true)) {
            assertNull(j.getSolverLayout());
        }
    }

    @Test
    void testWrongRightHandSideSize() {
        setBusPairing();
        try (var j = new JacobianMatrix<>(equationSystem, new SparseMatrixFactory(), true, true)) {
            assertNotNull(j.getSolverLayout());
            double[] b = new double[3];
            assertThrows(MatrixException.class, () -> j.solve(b));
            assertThrows(MatrixException.class, () -> j.solveTransposed(b));
            DenseMatrix bMatrix = new DenseMatrix(3, 2);
            assertThrows(MatrixException.class, () -> j.solve(bMatrix));
            assertThrows(MatrixException.class, () -> j.solveTransposed(bMatrix));
        }
    }
}
