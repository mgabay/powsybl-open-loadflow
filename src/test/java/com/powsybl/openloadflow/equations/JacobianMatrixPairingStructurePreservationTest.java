/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.equations;

import com.powsybl.commons.report.ReportNode;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Network;
import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.Matrix;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrix;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.ac.equations.AcEquationSystemCreator;
import com.powsybl.openloadflow.ac.equations.AcEquationType;
import com.powsybl.openloadflow.ac.equations.AcStateVectorUtil;
import com.powsybl.openloadflow.ac.equations.AcVariableType;
import com.powsybl.openloadflow.ac.equations.vector.AcVectorizedEquationSystemCreator;
import com.powsybl.openloadflow.network.FirstSlackBusSelector;
import com.powsybl.openloadflow.network.LfBranch;
import com.powsybl.openloadflow.network.LfBus;
import com.powsybl.openloadflow.network.LfDcBus;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.MostMeshedSlackBusSelector;
import com.powsybl.openloadflow.network.impl.Networks;
import com.powsybl.openloadflow.network.util.UniformValueVoltageInitializer;
import com.powsybl.openloadflow.network.util.VoltageInitializer;
import com.powsybl.openloadflow.test.CountingMatrixFactory;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Composition of the structure preservation with the natural pairing in {@link JacobianMatrix}: the reference structure
 * is the solver matrix of its pairing layout (the matrix given to the LU decomposition), a structure made of a subset of
 * its equations and variables is mapped onto that solver matrix, keeping on the diagonal the pairs of the reference
 * structure whose equation and variable are left and pairing the removed equations and variables on the diagonal, and a
 * structure identical to the reference one reuses its layout and LU decomposition.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class JacobianMatrixPairingStructurePreservationTest {

    /**
     * Relative tolerance on solutions compared with the ones of a full decomposition of the model matrix: same systems
     * solved with other pivot sequences, on small well conditioned matrices (differences of the order of 1e-14, a mapping
     * error giving differences of the order of the solution).
     */
    private static final double SOLUTION_TOLERANCE = 1e-10;

    /**
     * Componentwise backward error bound of KLU solves with the natural pairing (natural pairing spec acceptance).
     */
    private static final double MAX_BACKWARD_ERROR = 1e-12;

    private static Stream<Arguments> factoriesAndVectorization() {
        return Stream.of(
                Arguments.of("dense", false),
                Arguments.of("dense", true),
                Arguments.of("sparse", false),
                Arguments.of("sparse", true));
    }

    private static Supplier<MatrixFactory> factory(String name) {
        return "dense".equals(name) ? DenseMatrixFactory::new : SparseMatrixFactory::new;
    }

    private static double[] createRhs(int size) {
        double[] b = new double[size];
        for (int i = 0; i < size; i++) {
            b[i] = 1.0 + (i % 7) * 0.25 - (i % 3) * 0.5;
        }
        return b;
    }

    private static DenseMatrix createRhsMatrix(int size, int columnCount) {
        DenseMatrix b = new DenseMatrix(size, columnCount);
        for (int j = 0; j < columnCount; j++) {
            for (int i = 0; i < size; i++) {
                b.set(i, j, 1.0 + ((i + j) % 7) * 0.25 - ((i + 2 * j) % 3) * 0.5);
            }
        }
        return b;
    }

    private static void assertClose(double expected, double actual, String what) {
        assertEquals(expected, actual, SOLUTION_TOLERANCE * Math.max(1, Math.abs(expected)), what);
    }

    /**
     * Solves with the Jacobian matrix under test and with an oracle (full decomposition of the model matrix, without
     * pairing nor preservation), with vector and matrix right-hand sides in both directions.
     */
    private static void assertSameAsFullDecomposition(JacobianMatrix<AcVariableType, AcEquationType> j,
                                                      EquationSystem<AcVariableType, AcEquationType> equationSystem) {
        int n = equationSystem.getIndex().getColumnCount();
        double[] expected = createRhs(n);
        double[] expectedTransposed = createRhs(n);
        DenseMatrix expectedMatrix = createRhsMatrix(n, 5);
        DenseMatrix expectedMatrixTransposed = createRhsMatrix(n, 5);
        try (JacobianMatrix<AcVariableType, AcEquationType> oracle = new OracleJacobianMatrix<>(equationSystem, new DenseMatrixFactory())) {
            oracle.solve(expected);
            oracle.solveTransposed(expectedTransposed);
            oracle.solve(expectedMatrix);
            oracle.solveTransposed(expectedMatrixTransposed);
        }
        double[] actual = createRhs(n);
        double[] actualTransposed = createRhs(n);
        DenseMatrix actualMatrix = createRhsMatrix(n, 5);
        DenseMatrix actualMatrixTransposed = createRhsMatrix(n, 5);
        j.solve(actual);
        j.solveTransposed(actualTransposed);
        j.solve(actualMatrix);
        j.solveTransposed(actualMatrixTransposed);
        for (int i = 0; i < n; i++) {
            assertClose(expected[i], actual[i], "solve");
            assertClose(expectedTransposed[i], actualTransposed[i], "solveTransposed");
            for (int k = 0; k < 5; k++) {
                assertClose(expectedMatrix.get(i, k), actualMatrix.get(i, k), "solve matrix");
                assertClose(expectedMatrixTransposed.get(i, k), actualMatrixTransposed.get(i, k), "solveTransposed matrix");
            }
        }
    }

    private static EquationSystem<AcVariableType, AcEquationType> createEquationSystem(LfNetwork network, boolean vectorized) {
        EquationSystem<AcVariableType, AcEquationType> equationSystem = vectorized
                ? new AcVectorizedEquationSystemCreator(network).create()
                : new AcEquationSystemCreator(network).create();
        AcStateVectorUtil.initStateVector(network, equationSystem, new UniformValueVoltageInitializer());
        return equationSystem;
    }

    private static void setDisabled(List<LfBranch> branches, List<LfBus> buses, boolean disabled) {
        // branches disabled before their buses and enabled after them
        if (disabled) {
            branches.forEach(branch -> branch.setDisabled(true));
            buses.forEach(bus -> bus.setDisabled(true));
        } else {
            buses.forEach(bus -> bus.setDisabled(false));
            branches.forEach(branch -> branch.setDisabled(false));
        }
    }

    private static String equationKey(Equation<AcVariableType, AcEquationType> equation) {
        return equation.getType() + "-" + equation.getElementNum();
    }

    /**
     * Solver positions of the equations and variables of the reference structure, recorded from its solver layout and
     * identified by their type and element, independently of the implementation under test.
     */
    private record SolverPositions(Map<String, Integer> columns, Map<Variable<AcVariableType>, Integer> rows, int pairCount) {

        private static SolverPositions of(EquationSystem<AcVariableType, AcEquationType> equationSystem, JacobianSolverLayout layout) {
            int[] columnPositions = layout.getColumnPositions();
            int[] rowPositions = layout.getRowPositions();
            Map<String, Integer> columns = new HashMap<>();
            for (int column = 0; column < equationSystem.getIndex().getColumnCount(); column++) {
                columns.put(equationKey(equationSystem.getIndex().getEquationAtColumn(column)), columnPositions[column]);
            }
            Map<Variable<AcVariableType>, Integer> rows = new HashMap<>();
            for (Variable<AcVariableType> variable : equationSystem.getIndex().getSortedVariablesToFind()) {
                rows.put(variable, rowPositions[variable.getRow()]);
            }
            return new SolverPositions(columns, rows, layout.getPairCount());
        }

        private int[] columnMap(EquationSystem<AcVariableType, AcEquationType> equationSystem) {
            int[] map = new int[equationSystem.getIndex().getColumnCount()];
            for (int column = 0; column < map.length; column++) {
                map[column] = columns.get(equationKey(equationSystem.getIndex().getEquationAtColumn(column)));
            }
            return map;
        }

        private int[] rowMap(EquationSystem<AcVariableType, AcEquationType> equationSystem) {
            int[] map = new int[equationSystem.getIndex().getRowCount()];
            for (Variable<AcVariableType> variable : equationSystem.getIndex().getSortedVariablesToFind()) {
                map[variable.getRow()] = rows.get(variable);
            }
            return map;
        }
    }

    /**
     * Checks the solver matrix of the reference structure filled for a mapped structure: the model matrix of the current
     * structure at the solver positions of its equations and variables in the reference layout (bitwise), exact zeros
     * elsewhere in live rows and columns, and in the dead ones a single unit pivot, on the diagonal: each removed equation
     * is paired with the removed variable it was paired with in the reference layout.
     */
    private static void assertPhysicalMatrix(Matrix physicalMatrix, Matrix modelMatrix, int[] columnMap, int[] rowMap, int pairCount) {
        DenseMatrix physical = physicalMatrix.toDense();
        DenseMatrix model = modelMatrix.toDense();
        int size = physical.getRowCount();
        boolean[] liveRows = new boolean[size];
        boolean[] liveColumns = new boolean[size];
        for (int row = 0; row < model.getRowCount(); row++) {
            liveRows[rowMap[row]] = true;
            for (int column = 0; column < model.getColumnCount(); column++) {
                liveColumns[columnMap[column]] = true;
                assertEquals(model.get(row, column), physical.get(rowMap[row], columnMap[column]), 0);
            }
        }
        int deadCount = 0;
        for (int column = 0; column < size; column++) {
            for (int row = 0; row < size; row++) {
                if (liveRows[row] && liveColumns[column]) {
                    continue;
                }
                double expected = !liveRows[row] && row == column ? 1 : 0;
                assertEquals(expected, physical.get(row, column), 0, "element (" + row + ", " + column + ") of a dead row or column");
            }
            if (!liveColumns[column]) {
                assertFalse(liveRows[column], "dead column " + column + " without its dead diagonal row");
                assertTrue(column < pairCount, "dead column " + column + " paired in the reference layout");
                deadCount++;
            }
        }
        assertEquals(size - model.getColumnCount(), deadCount);
    }

    /**
     * IEEE 14 with the AC model pairing: losses of bus 8 (voltage controlled), bus 12 (PQ) and of the island of buses 13
     * and 14 are mapped onto the solver matrix of the base case, without any new decomposition, removed equations and
     * variables being paired on its diagonal, and solved as with a full decomposition of the model matrix; the
     * restoration reuses the solver layout of the base case.
     */
    @ParameterizedTest(name = "{0} vectorized={1}")
    @MethodSource("factoriesAndVectorization")
    void testBusLossesMappedOntoPairedReference(String factoryName, boolean vectorized) {
        LfNetwork network = Networks.load(IeeeCdfNetworkFactory.create14(), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = createEquationSystem(network, vectorized);
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(factory(factoryName).get());
        List<List<LfBranch>> lostBranches = List.of(
                List.of(network.getBranchById("L7-8-1")),
                List.of(network.getBranchById("L6-12-1"), network.getBranchById("L12-13-1")),
                List.of(network.getBranchById("L6-13-1"), network.getBranchById("L12-13-1"), network.getBranchById("L9-14-1"), network.getBranchById("L13-14-1")));
        List<List<LfBus>> lostBuses = List.of(
                List.of(network.getBusById("VL8_0")),
                List.of(network.getBusById("VL12_0")),
                List.of(network.getBusById("VL13_0"), network.getBusById("VL14_0")));
        LfBranch meshedLine = network.getBranchById("L1-2-1");

        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(equationSystem, matrixFactory, true, true, true)) {
            assertSameAsFullDecomposition(j, equationSystem);
            JacobianSolverLayout baseLayout = j.getSolverLayout();
            assertNotNull(baseLayout, "the AC model pairing permutes the vectorized and the non vectorized systems");
            SolverPositions reference = SolverPositions.of(equationSystem, baseLayout);
            // the matrix given to the LU decomposition is the first one created: the model matrix is built on demand only
            Matrix physicalMatrix = matrixFactory.getMatrices().getFirst();
            assertEquals(1, matrixFactory.getDecompositions());

            for (int k = 0; k < lostBuses.size(); k++) {
                setDisabled(lostBranches.get(k), lostBuses.get(k), true);
                assertSameAsFullDecomposition(j, equationSystem);
                assertNull(j.getLayoutMismatch());
                assertNull(j.getSolverLayout(), "the mapping replaces the solver layout");
                assertThrows(IllegalStateException.class, j::getMatrix);
                try (JacobianMatrix<AcVariableType, AcEquationType> model = new OracleJacobianMatrix<>(equationSystem, new DenseMatrixFactory())) {
                    assertPhysicalMatrix(physicalMatrix, model.getMatrix(), reference.columnMap(equationSystem), reference.rowMap(equationSystem),
                            reference.pairCount());
                }

                // a Newton-Raphson iteration, and values and zeros changing with a mapped structure
                j.onStateUpdate();
                assertSameAsFullDecomposition(j, equationSystem);
                meshedLine.setDisabled(true);
                assertSameAsFullDecomposition(j, equationSystem);

                // restoration: identical to the reference structure, with the same pairing
                meshedLine.setDisabled(false);
                setDisabled(lostBranches.get(k), lostBuses.get(k), false);
                assertSameAsFullDecomposition(j, equationSystem);
                assertEquals(JacobianMatrix.LayoutMismatch.SAME_ITEMS_AS_PAIRED_REFERENCE, j.getLayoutMismatch());
                assertSame(baseLayout, j.getSolverLayout());
                assertNotNull(j.getMatrix());
                assertEquals(1, matrixFactory.getDecompositions());
            }
            // the solver matrix of the base case, and its model matrix built on demand at the first restoration and kept with it
            assertEquals(2, matrixFactory.getMatrices().size());
        }
    }

    /**
     * A mapped structure chosen as the reference one gets its own matrix, pairing layout and full decomposition: the base
     * case, which has more equations, then gets a new matrix, and the chosen structure, when restored, reuses the layout
     * and the LU decomposition chosen.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", "sparse"})
    void testMappedStructureChosenAsPairedReference(String factoryName) {
        LfNetwork network = Networks.load(IeeeCdfNetworkFactory.create14(), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = createEquationSystem(network, false);
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(factory(factoryName).get());
        List<LfBranch> lostBranches = List.of(network.getBranchById("L6-12-1"), network.getBranchById("L12-13-1"));
        List<LfBus> lostBuses = List.of(network.getBusById("VL12_0"));

        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(equationSystem, matrixFactory, true, true, true)) {
            assertSameAsFullDecomposition(j, equationSystem);
            JacobianSolverLayout baseLayout = j.getSolverLayout();
            setDisabled(lostBranches, lostBuses, true);
            assertSameAsFullDecomposition(j, equationSystem);
            assertNull(j.getSolverLayout());
            assertEquals(1, matrixFactory.getDecompositions());

            j.useCurrentStructureAsReference();
            JacobianSolverLayout chosenLayout = j.getSolverLayout();
            assertNotNull(chosenLayout);
            assertNotSame(baseLayout, chosenLayout);
            assertSameAsFullDecomposition(j, equationSystem);
            assertEquals(2, matrixFactory.getDecompositions());

            setDisabled(lostBranches, lostBuses, false);
            assertSameAsFullDecomposition(j, equationSystem);
            assertEquals(JacobianMatrix.LayoutMismatch.EQUATION_ADDED, j.getLayoutMismatch());
            assertEquals(3, matrixFactory.getDecompositions());

            setDisabled(lostBranches, lostBuses, true);
            assertSameAsFullDecomposition(j, equationSystem);
            assertSame(chosenLayout, j.getSolverLayout());
            assertEquals(3, matrixFactory.getDecompositions());
        }
    }

    /**
     * Componentwise backward error (Oettli-Prager) of x as a solution of A^T x = b, A in compressed sparse columns.
     */
    private static double backwardError(SparseMatrix a, double[] x, double[] b) {
        int[] columnStart = a.getColumnStart();
        int[] rowIndices = a.getRowIndices();
        double[] values = a.getValues();
        double error = 0;
        for (int c = 0; c < a.getColumnCount(); c++) {
            double residual = b[c];
            double scale = Math.abs(b[c]);
            for (int k = columnStart[c]; k < columnStart[c + 1]; k++) {
                residual -= values[k] * x[rowIndices[k]];
                scale += Math.abs(values[k] * x[rowIndices[k]]);
            }
            if (scale > 0) {
                error = Math.max(error, Math.abs(residual) / scale);
            }
        }
        return error;
    }

    /**
     * Voltages away from the flat start (magnitudes within 1 +/- 0.03 pu, angles within +/- 0.05 rad), to define a
     * solution of the equations (the state whose equation values are the target) without the targets of the network,
     * whose vector belongs to the AC layer.
     */
    private static final class PerturbedVoltageInitializer implements VoltageInitializer {

        @Override
        public void prepare(LfNetwork network, ReportNode reportNode) {
            // nothing to prepare
        }

        @Override
        public double getMagnitude(LfBus bus) {
            return 1 + 0.03 * Math.sin(bus.getNum());
        }

        @Override
        public double getAngle(LfBus bus) {
            return 0.05 * Math.cos(bus.getNum());
        }

        @Override
        public double getDcVoltage(LfDcBus dcBus) {
            return 1;
        }
    }

    private static Stream<Arguments> networks() {
        return Stream.of(
                Arguments.of("IEEE30", (Supplier<Network>) IeeeCdfNetworkFactory::create30),
                Arguments.of("IEEE118", (Supplier<Network>) IeeeCdfNetworkFactory::create118),
                Arguments.of("IEEE300", (Supplier<Network>) IeeeCdfNetworkFactory::create300));
    }

    /**
     * KLU (default settings) accuracy with mapped structures: Newton-Raphson iterations from a flat start on the base case,
     * then after the loss of the PQ buses connected by a single branch (mapped onto the paired solver matrix of the base case, solved
     * with its LU decomposition re-factorized and then refactorized with pivot reuse), then after the restoration. Every
     * solve has a componentwise backward error, with respect to the model matrix of the current structure, within the
     * bound of the natural pairing.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("networks")
    void testKluBackwardErrorWithMappedStructures(String name, Supplier<Network> networkSupplier) {
        LfNetwork network = Networks.load(networkSupplier.get(), new MostMeshedSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = createEquationSystem(network, false);
        List<LfBus> lostBuses = network.getBuses().stream()
                .filter(bus -> !bus.isSlack() && !bus.isGeneratorVoltageControlled() && bus.getBranches().size() == 1)
                .toList();
        assertFalse(lostBuses.isEmpty(), name);
        List<LfBranch> lostBranches = lostBuses.stream().map(bus -> bus.getBranches().getFirst()).toList();
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(new SparseMatrixFactory());
        int solveCount = 0;
        double[] target = null;
        try (var equationVector = new EquationVector<>(equationSystem);
             var j = new JacobianMatrix<>(equationSystem, matrixFactory, true, true, true)) {
            for (int iteration = 0; iteration < 9; iteration++) {
                if (iteration == 0 || iteration == 3 || iteration == 6) {
                    if (iteration > 0) {
                        setDisabled(lostBranches, lostBuses, iteration == 3);
                    }
                    // Newton-Raphson from a flat start towards a known non trivial state of the current structure
                    AcStateVectorUtil.initStateVector(network, equationSystem, new PerturbedVoltageInitializer());
                    target = equationVector.getArray().clone();
                    AcStateVectorUtil.initStateVector(network, equationSystem, new UniformValueVoltageInitializer());
                }
                double[] mismatch = equationVector.getArray().clone();
                Vectors.minus(mismatch, target);
                double[] dx = mismatch.clone();
                j.solveTransposed(dx);
                if (iteration >= 3 && iteration < 6) {
                    assertNull(j.getLayoutMismatch(), name + " mapped structure");
                    assertNull(j.getSolverLayout(), name + " mapped structure");
                } else {
                    assertNotNull(j.getSolverLayout(), name + " paired structure");
                }
                double error;
                try (var model = new OracleJacobianMatrix<>(equationSystem, new SparseMatrixFactory())) {
                    error = backwardError((SparseMatrix) model.getMatrix(), dx, mismatch);
                }
                assertTrue(error <= MAX_BACKWARD_ERROR, name + " iteration " + iteration + " backward error " + error);
                solveCount++;
                equationSystem.getStateVector().minus(dx);
            }
        }
        assertEquals(9, solveCount);
        assertEquals(1, matrixFactory.getDecompositions(), name + ": mapped and restored structures without new decomposition");
    }
}
