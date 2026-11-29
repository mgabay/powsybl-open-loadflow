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
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * A regular, well-conditioned matrix (entries in {-1, 0, 1}, determinant -9, 1-norm condition number 68.4) is
 * decomposed and solved as by the dense LU (requirements R46 and R47). Its diagonal is not full, so the adapter
 * analyses it with a maximum product matching of its values; the matched static pivots cancel exactly in the
 * elimination, three zero pivots are perturbed and the capacitance of their correction is numerically singular: the
 * solver's threshold-pivoting fallback decides (decision D57). Found by the adversarial review of phase 1 (2 such
 * matrices among 12222 regular random {-1, 0, 1} matrices of order 3 to 9).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class BlockLuSignMatrixTest {

    private static final double[][] A = {
        {0, -1, -1, 1, -1, -1, 0, 0, 1},
        {-1, 0, -1, 0, 0, 1, 0, -1, -1},
        {0, 1, 1, -1, -1, 1, 0, 0, 0},
        {0, 0, 1, 0, 0, 0, -1, 0, -1},
        {1, -1, -1, 0, -1, 0, 0, 0, 0},
        {1, -1, 0, 0, 0, 1, 1, 0, 0},
        {-1, 0, -1, -1, 0, 0, -1, 0, -1},
        {1, 0, 0, 0, 0, 1, 0, 1, -1},
        {0, 0, -1, -1, 1, 1, 0, 0, -1},
    };

    private static Matrix fill(Matrix m) {
        for (int j = 0; j < A.length; j++) {
            for (int i = 0; i < A.length; i++) {
                if (A[i][j] != 0) {
                    m.set(i, j, A[i][j]);
                }
            }
        }
        return m;
    }

    @Test
    void regularMatrixIsDecomposedAndSolved() {
        int n = A.length;
        double[] expected = new double[n];
        double[] x = new double[n];
        for (int i = 0; i < n; i++) {
            expected[i] = i + 1;
            x[i] = i + 1;
        }
        try (LUDecomposition dense = fill(new DenseMatrixFactory().create(n, n, n * n)).decomposeLU()) {
            dense.solve(expected);
        }
        Matrix m = fill(new BlockLuMatrixFactory().create(n, n, n * n));
        try (LUDecomposition lu = assertDoesNotThrow(m::decomposeLU)) {
            lu.solve(x);
        }
        for (int i = 0; i < n; i++) {
            assertEquals(expected[i], x[i], 1e-12 * Math.max(1, Math.abs(expected[i])), "component " + i);
        }
    }
}
