/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.equations;

import com.powsybl.commons.PowsyblException;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.test.EurostagTutorialExample1Factory;
import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.LUDecomposition;
import com.powsybl.math.matrix.Matrix;
import com.powsybl.math.matrix.MatrixException;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.ac.equations.AcEquationSystemCreator;
import com.powsybl.openloadflow.ac.equations.AcEquationType;
import com.powsybl.openloadflow.ac.equations.AcStateVectorUtil;
import com.powsybl.openloadflow.ac.equations.AcVariableType;
import com.powsybl.openloadflow.ac.equations.vector.AcVectorizedEquationSystemCreator;
import com.powsybl.openloadflow.equations.JacobianMatrix.LayoutMismatch;
import com.powsybl.openloadflow.network.FirstSlackBusSelector;
import com.powsybl.openloadflow.network.LfBranch;
import com.powsybl.openloadflow.network.LfBus;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.impl.Networks;
import com.powsybl.openloadflow.network.util.UniformValueVoltageInitializer;
import com.powsybl.openloadflow.test.CountingMatrixFactory;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Preservation of the structure by {@link JacobianMatrix}: a structure made of a subset of the equations and variables
 * of the reference structure is mapped onto the reference matrix, removed equations and variables being paired by unit
 * pivots, and solved with the reference LU decomposition re-factorized without pivot reuse. Anything else falls back to
 * a new matrix and a full decomposition.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class JacobianMatrixStructurePreservationTest {

    /**
     * Relative tolerance on solutions compared with the ones of a full decomposition of the logical matrix. Both are
     * exact solutions of the same system up to rounding errors, which differ as pivots are chosen in another order (with
     * KLU, the ordering of the reference structure is reused). The Jacobian matrices of these small networks at a flat
     * start are well conditioned: differences are of the order of 1e-14, while a mapping error gives differences of the
     * order of the solution.
     */
    private static final double SOLUTION_TOLERANCE = 1e-10;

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

    private static void assertClose(DenseMatrix expected, DenseMatrix actual, String what) {
        assertEquals(expected.getRowCount(), actual.getRowCount());
        assertEquals(expected.getColumnCount(), actual.getColumnCount());
        for (int j = 0; j < expected.getColumnCount(); j++) {
            for (int i = 0; i < expected.getRowCount(); i++) {
                assertClose(expected.get(i, j), actual.get(i, j), what);
            }
        }
    }

    /**
     * Solves with the Jacobian matrix under test and with a new oracle Jacobian matrix on the same equation system and
     * state (full decomposition of the logical matrix), with vector and matrix right-hand sides in both directions.
     */
    private static <V extends Enum<V> & Quantity, E extends Enum<E> & Quantity> void assertSameAsFullDecomposition(
            JacobianMatrix<V, E> j, EquationSystem<V, E> equationSystem, MatrixFactory freshMatrixFactory, int rhsColumnCount) {
        int n = equationSystem.getIndex().getColumnCount();
        double[] expected = createRhs(n);
        double[] expectedTransposed = createRhs(n);
        DenseMatrix expectedMatrix = createRhsMatrix(n, rhsColumnCount);
        DenseMatrix expectedMatrixTransposed = createRhsMatrix(n, rhsColumnCount);
        try (JacobianMatrix<V, E> fresh = new OracleJacobianMatrix<>(equationSystem, freshMatrixFactory)) {
            fresh.solve(expected);
            fresh.solveTransposed(expectedTransposed);
            fresh.solve(expectedMatrix);
            fresh.solveTransposed(expectedMatrixTransposed);
        }
        double[] actual = createRhs(n);
        double[] actualTransposed = createRhs(n);
        DenseMatrix actualMatrix = createRhsMatrix(n, rhsColumnCount);
        DenseMatrix actualMatrixTransposed = createRhsMatrix(n, rhsColumnCount);
        j.solve(actual);
        j.solveTransposed(actualTransposed);
        j.solve(actualMatrix);
        j.solveTransposed(actualMatrixTransposed);
        for (int i = 0; i < n; i++) {
            assertClose(expected[i], actual[i], "solve");
            assertClose(expectedTransposed[i], actualTransposed[i], "solveTransposed");
        }
        assertClose(expectedMatrix, actualMatrix, "solve matrix");
        assertClose(expectedMatrixTransposed, actualMatrixTransposed, "solveTransposed matrix");
    }

    private static <V extends Enum<V> & Quantity, E extends Enum<E> & Quantity> void assertSameAsFullDecomposition(
            JacobianMatrix<V, E> j, EquationSystem<V, E> equationSystem, MatrixFactory freshMatrixFactory) {
        assertSameAsFullDecomposition(j, equationSystem, freshMatrixFactory, 3);
    }

    /**
     * Columns of equations and rows of variables of a structure, identified independently of the implementation under
     * test, to check the physical layout.
     */
    private record Layout(Map<String, Integer> columns, Map<Variable<AcVariableType>, Integer> rows) {

        private static String key(Equation<AcVariableType, AcEquationType> equation) {
            return equation.getType() + "-" + equation.getElementNum();
        }

        private static Layout of(EquationSystem<AcVariableType, AcEquationType> equationSystem) {
            Map<String, Integer> columns = new HashMap<>();
            for (int column = 0; column < equationSystem.getIndex().getColumnCount(); column++) {
                columns.put(key(equationSystem.getIndex().getEquationAtColumn(column)), column);
            }
            Map<Variable<AcVariableType>, Integer> rows = new HashMap<>();
            for (Variable<AcVariableType> variable : equationSystem.getIndex().getSortedVariablesToFind()) {
                rows.put(variable, variable.getRow());
            }
            return new Layout(columns, rows);
        }

        /** Physical column of each column of the current structure. */
        private int[] columnMap(EquationSystem<AcVariableType, AcEquationType> equationSystem) {
            int[] map = new int[equationSystem.getIndex().getColumnCount()];
            for (int column = 0; column < map.length; column++) {
                map[column] = columns.get(key(equationSystem.getIndex().getEquationAtColumn(column)));
            }
            return map;
        }

        /** Physical row of each row of the current structure. */
        private int[] rowMap(EquationSystem<AcVariableType, AcEquationType> equationSystem) {
            int[] map = new int[equationSystem.getIndex().getRowCount()];
            for (Variable<AcVariableType> variable : equationSystem.getIndex().getSortedVariablesToFind()) {
                map[variable.getRow()] = rows.get(variable);
            }
            return map;
        }
    }

    private static boolean[] live(int size, int[] map) {
        boolean[] live = new boolean[size];
        for (int physical : map) {
            live[physical] = true;
        }
        return live;
    }

    /**
     * Checks the physical matrix of a mapped structure: the logical matrix at the mapped rows and columns (bitwise, the
     * derivatives being the same), exact zeros in all the other elements of live rows and columns, and in dead rows and
     * columns exactly one 1, each dead column being paired with one dead row.
     *
     * @return for each dead column, its paired dead row
     */
    private static Map<Integer, Integer> assertExactPhysicalMatrix(Matrix physicalMatrix, Matrix logicalMatrix, int[] columnMap, int[] rowMap) {
        DenseMatrix physical = physicalMatrix.toDense();
        DenseMatrix logical = logicalMatrix.toDense();
        int size = physical.getRowCount();
        for (int row = 0; row < logical.getRowCount(); row++) {
            for (int column = 0; column < logical.getColumnCount(); column++) {
                assertEquals(logical.get(row, column), physical.get(rowMap[row], columnMap[column]), 0);
            }
        }
        boolean[] liveRows = live(size, rowMap);
        boolean[] liveColumns = live(size, columnMap);
        Map<Integer, Integer> pairs = new HashMap<>();
        int[] onesByRow = new int[size];
        for (int column = 0; column < size; column++) {
            for (int row = 0; row < size; row++) {
                double value = physical.get(row, column);
                if (liveRows[row] && liveColumns[column]) {
                    continue;
                }
                if (!liveRows[row] && !liveColumns[column] && value != 0) {
                    assertEquals(1, value, 0);
                    assertNull(pairs.put(column, row), "dead column " + column + " paired twice");
                    onesByRow[row]++;
                } else {
                    assertEquals(0, value, 0, "element (" + row + ", " + column + ") of a dead row or column");
                }
            }
        }
        for (int i = 0; i < size; i++) {
            assertEquals(liveColumns[i] ? 0 : 1, pairs.containsKey(i) ? 1 : 0, "pair of dead column " + i);
            assertEquals(liveRows[i] ? 0 : 1, onesByRow[i], "pair of dead row " + i);
        }
        return pairs;
    }

    /**
     * Solves directly with the physical LU decomposition, with arbitrary finite values in the dead slots of the
     * right-hand side: the live part of the solution is bitwise the one of the Jacobian matrix under test, which puts
     * zeros there, and the dead part is the paired right-hand side (decoupling of the unit pivots, exact in floating
     * point).
     */
    private static void assertDeadSlotsDecoupled(JacobianMatrix<AcVariableType, AcEquationType> j, LUDecomposition physicalLu, int size,
                                                 int[] columnMap, int[] rowMap, Map<Integer, Integer> pairs) {
        for (boolean transposed : new boolean[] {false, true}) {
            // a transposed solve takes a right-hand side indexed by equations (columns), a solve by variables (rows)
            int[] rhsMap = transposed ? columnMap : rowMap;
            int[] solutionMap = transposed ? rowMap : columnMap;
            double[] b = createRhs(rhsMap.length);
            double[] physicalB = new double[size];
            for (int i = 0; i < size; i++) {
                physicalB[i] = 1000.0 * (i + 1); // dead slots
            }
            for (int i = 0; i < rhsMap.length; i++) {
                physicalB[rhsMap[i]] = b[i];
            }
            double[] physicalX = physicalB.clone();
            if (transposed) {
                j.solveTransposed(b);
                physicalLu.solveTransposed(physicalX);
            } else {
                j.solve(b);
                physicalLu.solve(physicalX);
            }
            for (int i = 0; i < solutionMap.length; i++) {
                assertEquals(b[i], physicalX[solutionMap[i]], 0, "live solution, transposed=" + transposed);
            }
            for (Map.Entry<Integer, Integer> pair : pairs.entrySet()) {
                int deadColumn = pair.getKey();
                int deadRow = pair.getValue();
                // J^T x = b: x[deadRow] = b[deadColumn]; J x = b: x[deadColumn] = b[deadRow]
                assertEquals(transposed ? physicalB[deadColumn] : physicalB[deadRow], physicalX[transposed ? deadRow : deadColumn], 0);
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

    private static void setDisabled(LfNetwork network, List<String> branchIds, List<LfBus> buses, boolean disabled) {
        // branches disabled before their buses and enabled after them
        if (disabled) {
            branchIds.forEach(id -> network.getBranchById(id).setDisabled(true));
            buses.forEach(bus -> bus.setDisabled(true));
        } else {
            buses.forEach(bus -> bus.setDisabled(false));
            branchIds.forEach(id -> network.getBranchById(id).setDisabled(false));
        }
    }

    /**
     * IEEE 14: losses of bus 8 (voltage controlled, behind L7-8-1), of bus 12 (PQ) and of the island of buses 13 and
     * 14 are mapped onto the base case structure: no full decomposition, one update without pivot reuse per structure
     * change, Newton-Raphson iterations with pivot reuse as without structure preservation. Branch outages and the
     * restoration (identical structure) are updates without pivot reuse too.
     */
    @ParameterizedTest(name = "{0} vectorized={1}")
    @MethodSource("factoriesAndVectorization")
    void testBusLossesMappedOntoReference(String factoryName, boolean vectorized) {
        LfNetwork network = Networks.load(IeeeCdfNetworkFactory.create14(), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = createEquationSystem(network, vectorized);
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(factory(factoryName).get());
        List<List<String>> lostBranches = List.of(
                List.of("L7-8-1"),
                List.of("L6-12-1", "L12-13-1"),
                List.of("L6-13-1", "L12-13-1", "L9-14-1", "L13-14-1"));
        List<List<LfBus>> lostBuses = List.of(
                List.of(network.getBusById("VL8_0")),
                List.of(network.getBusById("VL12_0")),
                List.of(network.getBusById("VL13_0"), network.getBusById("VL14_0")));
        LfBranch meshedLine = network.getBranchById("L1-2-1");

        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(equationSystem, matrixFactory, true, false, true)) {
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            matrixFactory.assertCounts(1, 0, 0);
            Matrix baseMatrix = j.getMatrix();
            int baseSize = equationSystem.getIndex().getColumnCount();

            for (int k = 0; k < lostBuses.size(); k++) {
                setDisabled(network, lostBranches.get(k), lostBuses.get(k), true);
                assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
                assertNull(j.getLayoutMismatch());
                assertEquals(baseSize - 2 * lostBuses.get(k).size(), equationSystem.getIndex().getColumnCount());
                assertThrows(IllegalStateException.class, j::getMatrix);
                matrixFactory.assertCounts(1, 3 * k + 1, 2 * k);

                // a Newton-Raphson iteration
                j.onStateUpdate();
                assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
                matrixFactory.assertCounts(1, 3 * k + 1, 2 * k + 1);

                // values and zeros change with a mapped structure
                meshedLine.setDisabled(true);
                assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
                matrixFactory.assertCounts(1, 3 * k + 2, 2 * k + 1);

                // restoration: identical to the reference structure
                meshedLine.setDisabled(false);
                setDisabled(network, lostBranches.get(k), lostBuses.get(k), false);
                assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
                assertSame(baseMatrix, j.getMatrix());
                matrixFactory.assertCounts(1, 3 * k + 3, 2 * k + 1);
                j.onStateUpdate();
                assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
                matrixFactory.assertCounts(1, 3 * k + 3, 2 * k + 2);
            }
            assertEquals(0, matrixFactory.getCloses());
            assertEquals(1, matrixFactory.getMatrices().size());
        }
        assertEquals(1, matrixFactory.getCloses());
    }

    /**
     * Exactness of the decoupling, with KLU and dense LU: the physical matrix holds the logical one at the mapped
     * positions, exact zeros elsewhere in live rows and columns and in dead ones except one unit pivot per pair; the live
     * solution does not depend on the values of the dead right-hand side slots, and the dead solution equals them.
     */
    @ParameterizedTest(name = "{0} vectorized={1}")
    @MethodSource("factoriesAndVectorization")
    void testDeadSlotsExactlyDecoupled(String factoryName, boolean vectorized) {
        LfNetwork network = Networks.load(IeeeCdfNetworkFactory.create14(), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = createEquationSystem(network, vectorized);
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(factory(factoryName).get());

        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(equationSystem, matrixFactory, true, false, true)) {
            j.solve(createRhs(equationSystem.getIndex().getColumnCount()));
            Layout reference = Layout.of(equationSystem);
            int size = equationSystem.getIndex().getColumnCount();
            Matrix physicalMatrix = matrixFactory.getMatrices().getFirst();
            LUDecomposition physicalLu = matrixFactory.getLuDecompositions().getFirst();

            // loss of the PQ bus 12 and of the island of buses 13 and 14, with a state update
            setDisabled(network, List.of("L6-12-1", "L12-13-1", "L6-13-1", "L9-14-1", "L13-14-1"),
                    List.of(network.getBusById("VL12_0"), network.getBusById("VL13_0"), network.getBusById("VL14_0")), true);
            for (int iteration = 0; iteration < 2; iteration++) {
                j.solve(createRhs(equationSystem.getIndex().getColumnCount()));
                int[] columnMap = reference.columnMap(equationSystem);
                int[] rowMap = reference.rowMap(equationSystem);
                Map<Integer, Integer> pairs;
                try (JacobianMatrix<AcVariableType, AcEquationType> logical = new OracleJacobianMatrix<>(equationSystem, new DenseMatrixFactory())) {
                    pairs = assertExactPhysicalMatrix(physicalMatrix, logical.getMatrix(), columnMap, rowMap);
                }
                assertEquals(6, pairs.size());
                assertDeadSlotsDecoupled(j, physicalLu, size, columnMap, rowMap, pairs);
                j.onStateUpdate();
            }
            matrixFactory.assertCounts(1, 1, 1);
        }
    }

    /**
     * Without preference, removed equations and variables are paired in their order; a preference (natural pairs)
     * pairs the active power balance of a lost bus with its voltage angle and the reactive power balance with its
     * voltage magnitude.
     */
    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void testNaturalPairs(boolean withPreference) {
        LfNetwork network = Networks.load(IeeeCdfNetworkFactory.create14(), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = createEquationSystem(network, false);
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(new DenseMatrixFactory());
        LfBus bus12 = network.getBusById("VL12_0");

        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(equationSystem, matrixFactory, true, false, true) {
            @Override
            protected AcVariableType getPairedVariableType(AcEquationType equationType) {
                if (!withPreference) {
                    return null;
                }
                return switch (equationType) {
                    case BUS_TARGET_P -> AcVariableType.BUS_PHI;
                    case BUS_TARGET_Q -> AcVariableType.BUS_V;
                    default -> null;
                };
            }
        }) {
            j.solve(createRhs(equationSystem.getIndex().getColumnCount()));
            Layout reference = Layout.of(equationSystem);
            setDisabled(network, List.of("L6-12-1", "L12-13-1"), List.of(bus12), true);
            j.solve(createRhs(equationSystem.getIndex().getColumnCount()));
            Map<Integer, Integer> pairs;
            try (JacobianMatrix<AcVariableType, AcEquationType> logical = new OracleJacobianMatrix<>(equationSystem, new DenseMatrixFactory())) {
                pairs = assertExactPhysicalMatrix(matrixFactory.getMatrices().getFirst(), logical.getMatrix(),
                        reference.columnMap(equationSystem), reference.rowMap(equationSystem));
            }
            int pColumn = reference.columns().get("BUS_TARGET_P-" + bus12.getNum());
            int qColumn = reference.columns().get("BUS_TARGET_Q-" + bus12.getNum());
            int vRow = reference.rows().get(equationSystem.getVariable(bus12.getNum(), AcVariableType.BUS_V));
            int phiRow = reference.rows().get(equationSystem.getVariable(bus12.getNum(), AcVariableType.BUS_PHI));
            // rows are ordered by variable type (voltage magnitude first): without preference, the first dead column
            // (active power) takes the first dead row
            assertEquals(Map.of(pColumn, withPreference ? phiRow : vRow, qColumn, withPreference ? vRow : phiRow), pairs);
            matrixFactory.assertCounts(1, 1, 0);
        }
    }

    /**
     * Right-hand side matrices from one column to more columns than a block of physical right-hand sides (2^15 values):
     * solved by one or several blocks, the last one padded with zero columns. Right-hand sides are checked against the
     * size of the current structure.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", "sparse"})
    void testManyRightHandSides(String factoryName) {
        LfNetwork network = Networks.load(IeeeCdfNetworkFactory.create14(), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = createEquationSystem(network, true);
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(factory(factoryName).get());

        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(equationSystem, matrixFactory, true, false, true)) {
            int size = equationSystem.getIndex().getColumnCount();
            j.solve(createRhs(size));
            setDisabled(network, List.of("L7-8-1"), List.of(network.getBusById("VL8_0")), true);
            // one block, one full block, 2 blocks with a padding column if needed, 3 blocks of
            // (2 * columnsPerBlock + 2) / 3 columns, the last one with 2 padding columns
            int columnsPerBlock = (1 << 15) / size;
            for (int columnCount : new int[] {1, columnsPerBlock, columnsPerBlock + 1, 2 * columnsPerBlock + 2}) {
                assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get(), columnCount);
            }
            matrixFactory.assertCounts(1, 1, 0);

            // no right-hand side, right-hand sides of the reference structure size
            DenseMatrix empty = new DenseMatrix(size - 2, 0);
            j.solveTransposed(empty);
            assertEquals(0, empty.getColumnCount());
            assertThrows(IllegalArgumentException.class, () -> j.solve(new double[size]));
            assertThrows(IllegalArgumentException.class, () -> j.solveTransposed(new DenseMatrix(size, 1)));
        }
    }

    /**
     * Non-finite values left in the work memory by a previous solve (here from right-hand sides that are not finite) do
     * not reach the next solutions: the physical right-hand side slots of the dead columns or rows are set to 0 at each
     * solve, as a stored zero of the factors multiplied by a non-finite value is not 0.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", "sparse"})
    void testNonFiniteValuesOfPreviousSolves(String factoryName) {
        LfNetwork network = Networks.load(IeeeCdfNetworkFactory.create14(), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = createEquationSystem(network, false);

        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(equationSystem, factory(factoryName).get(), true, false, true)) {
            j.solve(createRhs(equationSystem.getIndex().getColumnCount()));
            setDisabled(network, List.of("L7-8-1"), List.of(network.getBusById("VL8_0")), true);
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            int size = equationSystem.getIndex().getColumnCount();
            for (boolean transposed : new boolean[] {false, true}) {
                double[] b = new double[size];
                Arrays.fill(b, Double.NaN);
                DenseMatrix bMatrix = new DenseMatrix(size, 2);
                for (int i = 0; i < size; i++) {
                    bMatrix.set(i, 0, Double.NaN);
                    bMatrix.set(i, 1, Double.POSITIVE_INFINITY);
                }
                if (transposed) {
                    j.solveTransposed(b);
                    j.solveTransposed(bMatrix);
                } else {
                    j.solve(b);
                    j.solve(bMatrix);
                }
                // matrix solves first, as vector solves overwrite the whole work memory
                try (JacobianMatrix<AcVariableType, AcEquationType> fresh = new OracleJacobianMatrix<>(equationSystem, factory(factoryName).get())) {
                    for (boolean nextTransposed : new boolean[] {false, true}) {
                        DenseMatrix expected = createRhsMatrix(size, 2);
                        DenseMatrix actual = createRhsMatrix(size, 2);
                        if (nextTransposed) {
                            fresh.solveTransposed(expected);
                            j.solveTransposed(actual);
                        } else {
                            fresh.solve(expected);
                            j.solve(actual);
                        }
                        assertClose(expected, actual, "matrix solve after non-finite values, transposed=" + nextTransposed);
                    }
                }
                assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            }
        }
    }

    /**
     * IEEE 14: switching bus 6 to PQ adds its reactive power balance, which is not in the base case structure: new
     * matrix and full decomposition. The base case structure is mapped again afterwards (switch back after a
     * fallback), and the bus loss structures as well, while the PQ switching structure is not the reference.
     */
    @ParameterizedTest(name = "{0} vectorized={1}")
    @MethodSource("factoriesAndVectorization")
    void testEquationAdded(String factoryName, boolean vectorized) {
        LfNetwork network = Networks.load(IeeeCdfNetworkFactory.create14(), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = createEquationSystem(network, vectorized);
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(factory(factoryName).get());
        LfBus bus6 = network.getBusById("VL6_0");

        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(equationSystem, matrixFactory, true, false, true)) {
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            bus6.setGeneratorVoltageControlEnabledAndRecomputeTargetQ(false);
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            assertEquals(LayoutMismatch.EQUATION_ADDED, j.getLayoutMismatch());
            matrixFactory.assertCounts(2, 0, 0);

            // a bus loss with bus 6 still PQ: not in the reference structure either
            setDisabled(network, List.of("L7-8-1"), List.of(network.getBusById("VL8_0")), true);
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            assertEquals(LayoutMismatch.EQUATION_ADDED, j.getLayoutMismatch());
            matrixFactory.assertCounts(3, 0, 0);

            // bus 6 back to PV: mapped onto the reference structure
            bus6.setGeneratorVoltageControlEnabledAndRecomputeTargetQ(true);
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            assertNull(j.getLayoutMismatch());
            matrixFactory.assertCounts(3, 1, 0);

            setDisabled(network, List.of("L7-8-1"), List.of(network.getBusById("VL8_0")), false);
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            matrixFactory.assertCounts(3, 2, 0);
            assertEquals(2, matrixFactory.getCloses());
        }
        assertEquals(3, matrixFactory.getCloses());
    }

    /**
     * Small equation system on 3 variables of the Eurostag tutorial network, to build each other fallback case.
     */
    private static final class SmallSystem {

        private final EquationSystem<AcVariableType, AcEquationType> equationSystem;

        private final Variable<AcVariableType> x0;

        private final Variable<AcVariableType> x1;

        private final Variable<AcVariableType> x2;

        private SmallSystem() {
            LfNetwork network = Networks.load(EurostagTutorialExample1Factory.create(), new FirstSlackBusSelector()).getFirst();
            equationSystem = new EquationSystem<>(AcEquationType.class, network);
            x0 = equationSystem.getVariable(0, AcVariableType.BUS_V);
            x1 = equationSystem.getVariable(1, AcVariableType.BUS_V);
            x2 = equationSystem.getVariable(2, AcVariableType.BUS_V);
        }

        private SingleEquationTerm<AcVariableType, AcEquationType> term(Variable<AcVariableType> variable, double factor) {
            return variable.<AcEquationType>createTerm().multiply(factor);
        }
    }

    private static void assertSolution(JacobianMatrix<AcVariableType, AcEquationType> j, double[] b, double[] expected) {
        double[] x = b.clone();
        j.solveTransposed(x);
        assertArrayEquals(expected, x, 1e-15);
    }

    /**
     * A variable that is not in the reference structure: new matrix and full decomposition, then mapped again.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", "sparse"})
    void testVariableAdded(String factoryName) {
        SmallSystem s = new SmallSystem();
        s.equationSystem.createEquation(0, AcEquationType.BUS_TARGET_V).addTerm(s.term(s.x1, 2));
        SingleEquationTerm<AcVariableType, AcEquationType> t12 = s.term(s.x2, 4);
        SingleEquationTerm<AcVariableType, AcEquationType> t10 = s.term(s.x0, 8);
        s.equationSystem.createEquation(1, AcEquationType.BUS_TARGET_V).addTerm(t12).addTerm(t10);
        t10.setActive(false);
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(factory(factoryName).get());

        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(s.equationSystem, matrixFactory, true, false, true)) {
            assertSolution(j, new double[] {2, 4}, new double[] {1, 1});
            // second equation on x0 instead of x2: same equations, new variable, and another pattern as x0 comes
            // first (a structure with the same pattern would be identical, and its matrix reused, see
            // JacobianMatrixReferenceStructureTest)
            t12.setActive(false);
            t10.setActive(true);
            assertSolution(j, new double[] {2, 4}, new double[] {0.5, 1});
            assertEquals(LayoutMismatch.VARIABLE_ADDED, j.getLayoutMismatch());
            matrixFactory.assertCounts(2, 0, 0);
            t12.setActive(true);
            t10.setActive(false);
            assertSolution(j, new double[] {2, 4}, new double[] {1, 1});
            assertNull(j.getLayoutMismatch());
            matrixFactory.assertCounts(2, 1, 0);
        }
    }

    /**
     * Structures that are not square have no LU decomposition: never mapped (current or reference structure not square).
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", "sparse"})
    void testNotSquare(String factoryName) {
        SmallSystem s = new SmallSystem();
        var e0 = s.equationSystem.createEquation(0, AcEquationType.BUS_TARGET_V).addTerm(s.term(s.x0, 2)).addTerm(s.term(s.x1, 1));
        var e1 = s.equationSystem.createEquation(1, AcEquationType.BUS_TARGET_V).addTerm(s.term(s.x1, 4));
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(factory(factoryName).get());

        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(s.equationSystem, matrixFactory, true, false, true)) {
            assertSolution(j, new double[] {2, 4}, new double[] {0.5, 1});
            // e1 removed, x1 still used by e0
            e1.setActive(false);
            assertNotNull(j.getMatrix());
            assertEquals(LayoutMismatch.NOT_SQUARE, j.getLayoutMismatch());
            assertThrows(PowsyblException.class, () -> j.solveTransposed(new double[] {2}));
            matrixFactory.assertCounts(1, 0, 0);
            e1.setActive(true);
            assertSolution(j, new double[] {2, 4}, new double[] {0.5, 1});
            assertNull(j.getLayoutMismatch());
            matrixFactory.assertCounts(1, 1, 0);
        }

        // the reference structure is not square (the first one), a later square structure is not mapped
        e1.setActive(false);
        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(s.equationSystem, matrixFactory, true, false, true)) {
            assertNotNull(j.getMatrix());
            e0.setActive(false);
            e1.setActive(true);
            s.equationSystem.createEquation(2, AcEquationType.BUS_TARGET_V).addTerm(s.term(s.x0, 2));
            assertSolution(j, new double[] {2, 4}, new double[] {2, 0.5});
            assertEquals(LayoutMismatch.NOT_SQUARE, j.getLayoutMismatch());
        }
    }

    /**
     * A removed equation whose elements are all on live rows, and a removed variable whose elements are all in live
     * columns (as when a remote voltage controller is lost while the controlled bus is kept): no pairing.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", "sparse"})
    void testUnpairable(String factoryName) {
        SmallSystem s = new SmallSystem();
        SingleEquationTerm<AcVariableType, AcEquationType> t00 = s.term(s.x0, 2);
        s.equationSystem.createEquation(0, AcEquationType.BUS_TARGET_V).addTerm(t00).addTerm(s.term(s.x1, 1));
        var e1 = s.equationSystem.createEquation(1, AcEquationType.BUS_TARGET_V).addTerm(s.term(s.x1, 4));
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(factory(factoryName).get());

        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(s.equationSystem, matrixFactory, true, false, true)) {
            assertSolution(j, new double[] {2, 4}, new double[] {0.5, 1});
            // e1 (only on x1) and x0 (only in e0) removed: e0 = x1
            e1.setActive(false);
            t00.setActive(false);
            assertSolution(j, new double[] {2}, new double[] {2});
            assertEquals(LayoutMismatch.UNPAIRABLE, j.getLayoutMismatch());
            matrixFactory.assertCounts(2, 0, 0);
            e1.setActive(true);
            t00.setActive(true);
            assertSolution(j, new double[] {2, 4}, new double[] {0.5, 1});
            assertNull(j.getLayoutMismatch());
            matrixFactory.assertCounts(2, 1, 0);
        }
    }

    /**
     * Pairing needing augmenting paths: dead columns {e0, e1} and dead rows {x0, x1}, where the first dead column can
     * take both rows and the second one only the first row.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", "sparse"})
    void testPairingWithAugmentingPath(String factoryName) {
        SmallSystem s = new SmallSystem();
        var e0 = s.equationSystem.createEquation(0, AcEquationType.BUS_TARGET_V).addTerm(s.term(s.x0, 2)).addTerm(s.term(s.x1, 1));
        var e1 = s.equationSystem.createEquation(1, AcEquationType.BUS_TARGET_V).addTerm(s.term(s.x0, 4));
        SingleEquationTerm<AcVariableType, AcEquationType> t21 = s.term(s.x1, 1);
        s.equationSystem.createEquation(2, AcEquationType.BUS_TARGET_V).addTerm(s.term(s.x2, 8)).addTerm(t21);
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(factory(factoryName).get());

        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(s.equationSystem, matrixFactory, true, false, true)) {
            assertSolution(j, new double[] {3, 4, 9}, new double[] {1, 1, 1});
            Layout reference = Layout.of(s.equationSystem);
            // e2 keeps x1 in the structure: remove its x1 term too
            e0.setActive(false);
            e1.setActive(false);
            t21.setActive(false);
            assertSolution(j, new double[] {8}, new double[] {1});
            assertNull(j.getLayoutMismatch());
            matrixFactory.assertCounts(1, 1, 0);
            try (JacobianMatrix<AcVariableType, AcEquationType> logical = new OracleJacobianMatrix<>(s.equationSystem, new DenseMatrixFactory())) {
                Map<Integer, Integer> pairs = assertExactPhysicalMatrix(matrixFactory.getMatrices().getFirst(), logical.getMatrix(),
                        reference.columnMap(s.equationSystem), reference.rowMap(s.equationSystem));
                int x0Row = reference.rows().get(s.x0);
                int x1Row = reference.rows().get(s.x1);
                assertEquals(Map.of(reference.columns().get("BUS_TARGET_V-0"), x1Row, reference.columns().get("BUS_TARGET_V-1"), x0Row), pairs);
            }
        }
    }

    /**
     * An equation removed and created again with the same type and element (as distribution equations of a shared
     * voltage control) and other derivatives: mapped if its derivatives are elements of its column in the reference
     * structure, not otherwise, even when the derivative is in the reference structure in another column.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", "sparse"})
    void testElementOutsideReference(String factoryName) {
        SmallSystem s = new SmallSystem();
        s.equationSystem.createEquation(0, AcEquationType.DISTR_Q).addTerm(s.term(s.x0, 2)).addTerm(s.term(s.x1, 1));
        s.equationSystem.createEquation(1, AcEquationType.DISTR_Q).addTerm(s.term(s.x1, 4));
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(factory(factoryName).get());

        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(s.equationSystem, matrixFactory, true, false, true)) {
            assertSolution(j, new double[] {3, 4}, new double[] {1, 1});

            // recreated with a subset of its derivatives: mapped
            s.equationSystem.removeEquation(0, AcEquationType.DISTR_Q);
            s.equationSystem.createEquation(0, AcEquationType.DISTR_Q).addTerm(s.term(s.x0, 3));
            assertSolution(j, new double[] {3, 4}, new double[] {1, 1});
            assertNull(j.getLayoutMismatch());
            matrixFactory.assertCounts(1, 1, 0);

            // second equation recreated on x0, an element of the reference structure but not of its column
            s.equationSystem.removeEquation(1, AcEquationType.DISTR_Q);
            s.equationSystem.createEquation(1, AcEquationType.DISTR_Q).addTerm(s.term(s.x1, 4)).addTerm(s.term(s.x0, 1));
            assertSolution(j, new double[] {3, 5}, new double[] {1, 1});
            assertEquals(LayoutMismatch.ELEMENT_OUTSIDE_REFERENCE, j.getLayoutMismatch());
            matrixFactory.assertCounts(2, 1, 0);
            j.onStateUpdate();
            assertSolution(j, new double[] {3, 5}, new double[] {1, 1});
            matrixFactory.assertCounts(2, 1, 1);

            // back inside the reference structure: element indexes cached by the equations set again
            s.equationSystem.removeEquation(1, AcEquationType.DISTR_Q);
            s.equationSystem.createEquation(1, AcEquationType.DISTR_Q).addTerm(s.term(s.x1, 2));
            assertSolution(j, new double[] {3, 2}, new double[] {1, 1});
            assertNull(j.getLayoutMismatch());
            matrixFactory.assertCounts(2, 2, 1);
            j.onStateUpdate();
            assertSolution(j, new double[] {3, 2}, new double[] {1, 1});
            matrixFactory.assertCounts(2, 2, 2);
        }
    }

    /**
     * A failed update without pivot reuse of a mapped structure (singular matrix) is thrown, and the next update goes
     * through the same path again: update without pivot reuse, never with pivot reuse or a full decomposition.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", "sparse"})
    void testFailedUpdateRecovery(String factoryName) {
        SmallSystem s = new SmallSystem();
        // x0 - x0 = 0 when the cancelling term is active: singular matrix with the same structure
        SingleEquationTerm<AcVariableType, AcEquationType> cancellingTerm = s.x0.<AcEquationType>createTerm().minus();
        s.equationSystem.createEquation(0, AcEquationType.BUS_TARGET_V).addTerm(s.x0.createTerm()).addTerm(cancellingTerm);
        cancellingTerm.setActive(false);
        var e1 = s.equationSystem.createEquation(1, AcEquationType.BUS_TARGET_V).addTerm(s.x1.createTerm());
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(factory(factoryName).get());

        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(s.equationSystem, matrixFactory, true, false, true)) {
            j.solve(new double[] {2, 3});
            matrixFactory.assertCounts(1, 0, 0);

            // mapped structure with singular values: KLU fails at the update, dense LU at the solve
            boolean failsAtUpdate = "sparse".equals(factoryName);
            e1.setActive(false);
            cancellingTerm.setActive(true);
            assertThrows(MatrixException.class, () -> j.solve(new double[] {2}));
            matrixFactory.assertCounts(1, 1, 0);
            assertThrows(MatrixException.class, () -> j.solve(new double[] {2}));
            matrixFactory.assertCounts(1, failsAtUpdate ? 2 : 1, 0);

            // non singular values again
            cancellingTerm.setActive(false);
            double[] x = {2};
            j.solve(x);
            assertEquals(2, x[0], 0);
            assertNull(j.getLayoutMismatch());
            matrixFactory.assertCounts(1, failsAtUpdate ? 3 : 2, 0);
        }
    }

    /**
     * The reference structure chosen explicitly is the current one, also when the current structure is mapped onto the
     * previous reference: its matrix is built at once, with the current values, and fully decomposed at the next solve.
     * Chosen while the structure is invalid, the structure built at the next update becomes the reference one, even if
     * it could be mapped onto the previous reference.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", "sparse"})
    void testUseCurrentStructureAsReference(String factoryName) {
        LfNetwork network = Networks.load(IeeeCdfNetworkFactory.create14(), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = createEquationSystem(network, false);
        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(factory(factoryName).get());
        List<String> lostBranches = List.of("L7-8-1");
        List<LfBus> lostBuses = List.of(network.getBusById("VL8_0"));
        List<String> otherLostBranches = List.of("L6-12-1", "L12-13-1");
        List<LfBus> otherLostBuses = List.of(network.getBusById("VL12_0"));

        try (JacobianMatrix<AcVariableType, AcEquationType> j = new JacobianMatrix<>(equationSystem, matrixFactory, true, false, true)) {
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            setDisabled(network, lostBranches, lostBuses, true);
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            assertThrows(IllegalStateException.class, j::getMatrix); // mapped onto the base structure
            matrixFactory.assertCounts(1, 1, 0);

            // chosen while mapped, after a state change: the bus loss structure becomes the reference at once, with the
            // current values, the base one being released
            double[] x = equationSystem.getStateVector().get().clone();
            x[0] += 0.01;
            equationSystem.getStateVector().set(x);
            j.useCurrentStructureAsReference();
            assertEquals(2, matrixFactory.getMatrices().size());
            assertEquals(1, matrixFactory.getCloses());
            assertSame(matrixFactory.getMatrices().get(1), j.getMatrix());
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            matrixFactory.assertCounts(2, 1, 0);

            // the base structure is not a subset of the bus loss one
            setDisabled(network, lostBranches, lostBuses, false);
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            assertEquals(LayoutMismatch.EQUATION_ADDED, j.getLayoutMismatch());
            matrixFactory.assertCounts(3, 1, 0);

            // the bus loss structure again: identical to the reference one
            setDisabled(network, lostBranches, lostBuses, true);
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            assertSame(matrixFactory.getMatrices().get(1), j.getMatrix());
            matrixFactory.assertCounts(3, 2, 0);

            // chosen while invalid: the loss of buses 8 and 12, a subset of the reference structure, becomes the
            // reference instead of being mapped onto it, the bus loss one being released
            setDisabled(network, otherLostBranches, otherLostBuses, true);
            j.useCurrentStructureAsReference();
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            matrixFactory.assertCounts(4, 2, 0);
            assertEquals(3, matrixFactory.getCloses());
            assertSame(matrixFactory.getMatrices().get(3), j.getMatrix());

            // and the loss of bus 8 alone is not a subset of it
            setDisabled(network, otherLostBranches, otherLostBuses, false);
            assertSameAsFullDecomposition(j, equationSystem, factory(factoryName).get());
            assertEquals(LayoutMismatch.EQUATION_ADDED, j.getLayoutMismatch());
            matrixFactory.assertCounts(5, 2, 0);
        }
        assertEquals(matrixFactory.getDecompositions(), matrixFactory.getCloses());
    }
}
