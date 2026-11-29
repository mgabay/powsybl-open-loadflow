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
import com.powsybl.math.matrix.MatrixException;
import com.powsybl.openloadflow.ac.equations.AcEquationSystemCreator;
import com.powsybl.openloadflow.ac.equations.AcEquationType;
import com.powsybl.openloadflow.ac.equations.AcStateVectorUtil;
import com.powsybl.openloadflow.ac.equations.AcVariableType;
import com.powsybl.openloadflow.network.FirstSlackBusSelector;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.impl.Networks;
import com.powsybl.openloadflow.network.util.UniformValueVoltageInitializer;
import com.powsybl.openloadflow.util.BufferedDenseMatrix;
import com.powsybl.openloadflow.util.lu.BlockLuMatrixFactory;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Argument checks of the solves of {@link JacobianMatrix} specific to the block LU solver (buffered and selected
 * solves), with and without the solver layout of the natural pairing: invalid arguments are rejected, never solved with
 * a wrong stride or escaping as {@link ArrayIndexOutOfBoundsException}.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class JacobianMatrixSolveArgumentsTest {

    private static JacobianMatrix<AcVariableType, AcEquationType> createJacobian(boolean naturalPairing) {
        LfNetwork network = Networks.load(IeeeCdfNetworkFactory.create14(), new FirstSlackBusSelector()).getFirst();
        EquationSystem<AcVariableType, AcEquationType> equationSystem = new AcEquationSystemCreator(network).create();
        AcStateVectorUtil.initStateVector(network, equationSystem, new UniformValueVoltageInitializer());
        return new JacobianMatrix<>(equationSystem, new BlockLuMatrixFactory(), true, naturalPairing, true);
    }

    private static void fill(DenseMatrix m) {
        for (int c = 0; c < m.getColumnCount(); c++) {
            for (int i = 0; i < m.getRowCount(); i++) {
                m.set(i, c, 1 + i + 0.5 * c);
            }
        }
    }

    /**
     * A buffered matrix of right-hand sides with one row too many is rejected, as a plain {@link DenseMatrix} of the
     * same size is. Without the check, the buffered path without solver layout copied the columns with a stride of
     * n + 1 into an array read with a stride of n (wrong solutions, no exception), and the non-transposed solve with a
     * solver layout failed with an {@link ArrayIndexOutOfBoundsException}.
     */
    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void testBufferedSolveWithTooManyRowsIsRejected(boolean naturalPairing) {
        try (JacobianMatrix<AcVariableType, AcEquationType> j = createJacobian(naturalPairing)) {
            int n = j.equationSystem.getIndex().getColumnCount();
            DenseMatrix plain = new DenseMatrix(n + 1, 3);
            fill(plain);
            assertThrows(MatrixException.class, () -> j.solveTransposed(plain), "plain dense matrix of the wrong size");
            for (int rows : new int[] {n + 1, n - 1}) {
                BufferedDenseMatrix buffered = new BufferedDenseMatrix(rows, 3);
                fill(buffered);
                assertThrows(IllegalArgumentException.class, () -> j.solveTransposed(buffered), rows + " rows, transposed");
                assertThrows(IllegalArgumentException.class, () -> j.solve(buffered), rows + " rows");
            }
            // the right size is solved
            BufferedDenseMatrix buffered = new BufferedDenseMatrix(n, 3);
            fill(buffered);
            assertDoesNotThrow(() -> j.solveTransposed(buffered));
        }
    }

    /**
     * Selected solves with counts or array lengths inconsistent with each other are rejected with
     * {@link IllegalArgumentException}, as out-of-range indexes are.
     */
    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void testSelectedSolveArgumentChecks(boolean naturalPairing) {
        try (JacobianMatrix<AcVariableType, AcEquationType> j = createJacobian(naturalPairing)) {
            assertTrue(j.supportsSelectedSolves());
            int n = j.equationSystem.getIndex().getColumnCount();
            double[] out = new double[16];
            assertAll(
                // two right-hand sides announced, starts of one only
                () -> assertThrows(IllegalArgumentException.class,
                    () -> j.solveTransposedSelected(new int[] {0, 1}, new int[] {0}, new double[] {1}, 2, new int[] {0}, 1, out), "rhsStart too short"),
                // three rows requested, two given
                () -> assertThrows(IllegalArgumentException.class,
                    () -> j.solveTransposedSelected(new int[] {0, 1}, new int[] {0}, new double[] {1}, 1, new int[] {0, 1}, 3, out), "outRows too short"),
                // two non-zeros announced, one given
                () -> assertThrows(IllegalArgumentException.class,
                    () -> j.solveTransposedSelected(new int[] {0, 2}, new int[] {0}, new double[] {1, 2}, 1, new int[] {0}, 1, out), "rhsIndex too short"),
                () -> assertThrows(IllegalArgumentException.class,
                    () -> j.solveTransposedSelected(new int[] {0, 2}, new int[] {0, 1}, new double[] {1}, 1, new int[] {0}, 1, out), "rhsValue too short"),
                // 2 x 9 values to return, 16 places
                () -> assertThrows(IllegalArgumentException.class,
                    () -> j.solveTransposedSelected(new int[] {0, 1, 2}, new int[] {0, 1}, new double[] {1, 1}, 2, new int[] {0, 1, 2, 3, 4, 5, 6, 7, 8}, 9, out),
                    "out too short"),
                () -> assertThrows(IllegalArgumentException.class,
                    () -> j.solveTransposedSelected(new int[] {0, 1}, new int[] {0}, new double[] {1}, -1, new int[] {0}, 1, out), "negative count"),
                () -> assertThrows(IllegalArgumentException.class,
                    () -> j.solveTransposedSelected(new int[] {0, 1}, new int[] {n}, new double[] {1}, 1, new int[] {0}, 1, out), "index out of range"),
                // consistent arguments are solved
                () -> assertDoesNotThrow(() -> j.solveTransposedSelected(new int[] {0, 1}, new int[] {0}, new double[] {1}, 1, new int[] {0, 1}, 2, out)));
        }
    }
}
