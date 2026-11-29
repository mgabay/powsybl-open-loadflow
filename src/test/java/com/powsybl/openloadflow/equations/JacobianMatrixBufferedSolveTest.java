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
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.ac.equations.AcEquationSystemCreator;
import com.powsybl.openloadflow.ac.equations.AcEquationType;
import com.powsybl.openloadflow.ac.equations.AcStateVectorUtil;
import com.powsybl.openloadflow.ac.equations.AcVariableType;
import com.powsybl.openloadflow.network.FirstSlackBusSelector;
import com.powsybl.openloadflow.network.LfBranch;
import com.powsybl.openloadflow.network.LfBus;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.impl.Networks;
import com.powsybl.openloadflow.network.util.UniformValueVoltageInitializer;
import com.powsybl.openloadflow.util.BufferedDenseMatrix;
import com.powsybl.openloadflow.util.lu.BlockLuMatrixFactory;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Multiple right-hand side solves of a {@link JacobianMatrix} with a {@link BufferedDenseMatrix}: with the block LU
 * solver they go through bulk copies and arrays (solver layout, structure mapped onto the reference one with dead slots,
 * blocks of columns), with exactly the solutions of the same solves with a plain dense matrix; with KLU, the plain path.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class JacobianMatrixBufferedSolveTest {

    private static void fill(DenseMatrix plain, DenseMatrix buffered, long seed) {
        Random random = new Random(seed);
        for (int j = 0; j < plain.getColumnCount(); j++) {
            for (int i = 0; i < plain.getRowCount(); i++) {
                double value = random.nextDouble() - 0.5;
                plain.set(i, j, value);
                buffered.set(i, j, value);
            }
        }
    }

    private static void assertSameSolves(JacobianMatrix<AcVariableType, AcEquationType> j, int columnCount) {
        int n = j.equationSystem.getIndex().getColumnCount();
        for (boolean transposed : new boolean[] {false, true}) {
            DenseMatrix plain = new DenseMatrix(n, columnCount);
            BufferedDenseMatrix buffered = new BufferedDenseMatrix(n, columnCount);
            fill(plain, buffered, columnCount + (transposed ? 1 : 0));
            if (transposed) {
                j.solveTransposed(plain);
                j.solveTransposed(buffered);
            } else {
                j.solve(plain);
                j.solve(buffered);
            }
            for (int c = 0; c < columnCount; c++) {
                for (int i = 0; i < n; i++) {
                    assertEquals(plain.get(i, c), buffered.get(i, c), 0, "transposed " + transposed + " column " + c + " row " + i);
                }
            }
        }
    }

    private static void assertSameSelectedSolves(JacobianMatrix<AcVariableType, AcEquationType> j) {
        int n = j.equationSystem.getIndex().getColumnCount();
        // three sparse right-hand sides (one empty), every second row requested
        int[] rhsStart = {0, 2, 2, 5};
        int[] rhsIndex = {0, n - 1, 1, 3, 1};
        double[] rhsValue = {1, -0.5, 2, 0.25, 1};
        int outCount = (n + 1) / 2;
        int[] outRows = new int[outCount];
        for (int k = 0; k < outCount; k++) {
            outRows[k] = 2 * k;
        }
        double[] out = new double[3 * outCount];
        j.solveTransposedSelected(rhsStart, rhsIndex, rhsValue, 3, outRows, outCount, out);
        DenseMatrix dense = new DenseMatrix(n, 3);
        for (int c = 0; c < 3; c++) {
            for (int q = rhsStart[c]; q < rhsStart[c + 1]; q++) {
                dense.add(rhsIndex[q], c, rhsValue[q]);
            }
        }
        j.solveTransposed(dense);
        for (int c = 0; c < 3; c++) {
            for (int k = 0; k < outCount; k++) {
                assertEquals(dense.get(outRows[k], c), out[c * outCount + k], 0, "column " + c + " row " + outRows[k]);
            }
        }
        int[] wrong = {n};
        assertThrows(IllegalArgumentException.class, () -> j.solveTransposedSelected(new int[] {0, 1}, wrong, new double[] {1}, 1, outRows, 1, new double[1]));
        assertThrows(IllegalArgumentException.class, () -> j.solveTransposedSelected(new int[] {0, 1}, new int[] {0}, new double[] {1}, 1, wrong, 1, new double[1]));
    }

    /**
     * Selected solves (sparse right-hand sides, requested rows) with the block LU solver: the requested rows of the
     * solutions of {@link JacobianMatrix#solveTransposed(DenseMatrix)}, bitwise; with the base structure and with a lost
     * bus (mapped). Not available with KLU.
     */
    @ParameterizedTest
    @ValueSource(strings = {"blockLu", "klu"})
    void testSelectedSolves(String solver) {
        LfNetwork network = Networks.load(IeeeCdfNetworkFactory.create14(), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = new AcEquationSystemCreator(network).create();
        AcStateVectorUtil.initStateVector(network, equationSystem, new UniformValueVoltageInitializer());
        MatrixFactory matrixFactory = "klu".equals(solver) ? new SparseMatrixFactory() : new BlockLuMatrixFactory();
        try (var j = new JacobianMatrix<>(equationSystem, matrixFactory, true, true, true)) {
            if ("klu".equals(solver)) {
                assertFalse(j.supportsSelectedSolves());
                assertThrows(IllegalStateException.class, () -> j.solveTransposedSelected(new int[] {0}, new int[0], new double[0], 0, new int[0], 0, new double[0]));
                return;
            }
            assertTrue(j.supportsSelectedSolves());
            assertSameSelectedSolves(j);
            j.useCurrentStructureAsReference();
            LfBranch line78 = network.getBranchById("L7-8-1");
            line78.setDisabled(true);
            line78.getBus2().setDisabled(true);
            assertSameSelectedSolves(j);
        }
    }

    /**
     * IEEE 14 with natural pairing and structure preservation: the base structure (solver layout), the loss of bus 8
     * (mapped onto the reference structure, with dead slots), and, with the block LU solver, more columns than a block
     * of the buffered path holds.
     */
    @ParameterizedTest
    @ValueSource(strings = {"blockLu", "klu"})
    void testSameSolutionsAsWithAPlainDenseMatrix(String solver) {
        LfNetwork network = Networks.load(IeeeCdfNetworkFactory.create14(), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = new AcEquationSystemCreator(network).create();
        AcStateVectorUtil.initStateVector(network, equationSystem, new UniformValueVoltageInitializer());
        MatrixFactory matrixFactory = "klu".equals(solver) ? new SparseMatrixFactory() : new BlockLuMatrixFactory();
        try (var j = new JacobianMatrix<>(equationSystem, matrixFactory, true, true, true)) {
            assertSameSolves(j, 3);
            assertSameSolves(j, 0);
            j.useCurrentStructureAsReference();

            LfBranch line78 = network.getBranchById("L7-8-1");
            LfBus bus8 = line78.getBus2();
            line78.setDisabled(true);
            bus8.setDisabled(true);
            assertSameSolves(j, 2);
            if ("blockLu".equals(solver)) {
                // 28 rows: blocks of 37449 columns
                assertSameSolves(j, 40000);
            }
        }
    }
}
