/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.util.lu;

import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.LUDecomposition;
import com.powsybl.math.matrix.Matrix;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.*;

/**
 * A matrix decomposed with a regular diagonal (diagonal pairing) whose diagonal values then become exactly zero,
 * the off-diagonal entries forming a cyclic permutation (condition number 1): {@code update} factorizes it, as the
 * sparse (KLU) and dense decompositions of powsybl-core do (requirements R3, R46, R53). With 41 unknowns or more the
 * cascade of perturbed pivots overflows, and the solver's threshold-pivoting fallback decides (decision D57). Found by
 * the adversarial review of phase 1.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class BlockLuZeroPivotChainUpdateTest {

    private static double[] updateToCyclicPermutationAndSolve(MatrixFactory factory, int n) {
        Matrix m = factory.create(n, n, 2 * n);
        int[] diagonal = new int[n];
        for (int j = 0; j < n; j++) {
            // column j: rows j and (j + 1) % n, in increasing row order (required by the sparse matrix)
            int next = (j + 1) % n;
            if (next < j) {
                m.addAndGetIndex(next, j, 1);
                diagonal[j] = m.addAndGetIndex(j, j, 2);
            } else {
                diagonal[j] = m.addAndGetIndex(j, j, 2);
                m.addAndGetIndex(next, j, 1);
            }
        }
        double[] x = new double[n];
        for (int i = 0; i < n; i++) {
            x[i] = i + 1;
        }
        try (LUDecomposition lu = m.decomposeLU()) {
            for (int j = 0; j < n; j++) {
                m.setAtIndex(diagonal[j], 0);
            }
            lu.update(false);
            lu.solve(x);
        }
        return x;
    }

    @ParameterizedTest
    @ValueSource(ints = {3, 5, 9, 40, 41, 60, 200})
    void diagonalValuesBecomingZeroAreFactorizedAsByTheOtherDecompositions(int n) {
        double[] expected = new double[n];
        for (int j = 0; j < n; j++) {
            expected[j] = (j + 1) % n + 1;
        }
        // controls: the decompositions of powsybl-core solve it
        assertArrayEquals(expected, updateToCyclicPermutationAndSolve(new DenseMatrixFactory(), n), 1e-12);
        assertArrayEquals(expected, updateToCyclicPermutationAndSolve(new SparseMatrixFactory(), n), 1e-12);
        double[] x = assertDoesNotThrow(() -> updateToCyclicPermutationAndSolve(new BlockLuMatrixFactory(), n), "order " + n);
        assertArrayEquals(expected, x, 1e-12);
    }
}
