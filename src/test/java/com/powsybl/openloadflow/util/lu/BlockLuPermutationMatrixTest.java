/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.util.lu;

import com.powsybl.math.matrix.LUDecomposition;
import com.powsybl.math.matrix.Matrix;
import com.powsybl.math.matrix.SparseMatrixFactory;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Permutation matrices (condition number 1) are decomposed and updated as by KLU (requirements R3 and R53):
 * with structural diagonal entries whose values are zero, or on a pattern that is the union of two permutations whose
 * values move from one to the other. The elimination with the static pairing overflows (cascade of perturbed zero
 * pivots), and the solver's threshold-pivoting fallback decides (decision D57). Found by the adversarial review of
 * phase 1.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class BlockLuPermutationMatrixTest {

    private static int[] permutation(Random random, int n) {
        List<Integer> list = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            list.add(i);
        }
        Collections.shuffle(list, random);
        return list.stream().mapToInt(Integer::intValue).toArray();
    }

    /** Max |A x - b| for a matrix given by its entries (column order, duplicates summed). */
    private static double residual(Matrix a, double[] x, double[] b) {
        double[] r = b.clone();
        a.iterateNonZeroValue((i, j, v) -> r[i] -= v * x[j]);
        double max = 0;
        for (double v : r) {
            max = Math.max(max, Math.abs(v));
        }
        return max;
    }

    private static double[] rightHandSide(Random random, int n) {
        double[] b = new double[n];
        for (int i = 0; i < n; i++) {
            b[i] = random.nextGaussian();
        }
        return b;
    }

    /**
     * Permutation matrix (values 1 to 2 in absolute value) plus a structural diagonal of explicit zeros, as Open Load
     * Flow gets when it maps equations onto a reference structure. KLU and the dense LU solve it exactly.
     */
    @Test
    void testPermutationMatrixWithStructuralZeroDiagonal() {
        int n = 64;
        for (long seed = 0; seed < 20; seed++) {
            Random random = new Random(seed);
            int[] p = permutation(random, n);
            double[] values = new double[n];
            for (int j = 0; j < n; j++) {
                values[j] = (random.nextBoolean() ? 1 : -1) * (1 + random.nextDouble());
            }
            double[] b = rightHandSide(random, n);
            for (var factory : List.of(new SparseMatrixFactory(), new BlockLuMatrixFactory())) {
                Matrix m = factory.create(n, n, 2 * n);
                for (int j = 0; j < n; j++) {
                    // rows in increasing order within the column
                    if (p[j] < j) {
                        m.set(p[j], j, values[j]);
                        m.set(j, j, 0);
                    } else if (p[j] == j) {
                        m.set(j, j, values[j]);
                    } else {
                        m.set(j, j, 0);
                        m.set(p[j], j, values[j]);
                    }
                }
                double[] x = b.clone();
                long s = seed;
                try (LUDecomposition lu = assertDoesNotThrow(m::decomposeLU, factory.getClass().getSimpleName() + " seed " + s)) {
                    lu.solve(x);
                }
                assertEquals(0, residual(m, x, b), 1e-12, factory.getClass().getSimpleName() + " seed " + seed);
            }
        }
    }

    /**
     * Pattern that is the union of two permutations, decomposed with the values of the first one (the second one
     * explicit zeros) then updated to the values of the second one: still a permutation matrix. KLU is only checked
     * with new pivots ({@code update(false)}): its refactorization on the pivots of the other permutation
     * ({@code update(true)}) meets zero pivots, which powsybl-math-native 1.5.0 reports as singular.
     */
    @Test
    void testUpdateToAnotherPermutation() {
        int n = 96;
        for (long seed = 0; seed < 10; seed++) {
            Random random = new Random(seed);
            int[][] p = {permutation(random, n), permutation(random, n)};
            for (var factory : List.of(new SparseMatrixFactory(), new BlockLuMatrixFactory())) {
                Matrix m = factory.create(n, n, 2 * n);
                int[][] index = new int[2][n];
                for (int j = 0; j < n; j++) {
                    int a = Math.min(p[0][j], p[1][j]);
                    int b = Math.max(p[0][j], p[1][j]);
                    int ia = m.addAndGetIndex(a, j, 0);
                    int ib = a == b ? ia : m.addAndGetIndex(b, j, 0);
                    index[0][j] = p[0][j] == a ? ia : ib;
                    index[1][j] = p[1][j] == a ? ia : ib;
                }
                double[][] values = new double[2][n];
                for (int k = 0; k < 2; k++) {
                    for (int j = 0; j < n; j++) {
                        values[k][j] = (random.nextBoolean() ? 1 : -1) * (1 + random.nextDouble());
                    }
                }
                double[] rhs = rightHandSide(random, n);
                for (int j = 0; j < n; j++) {
                    m.setAtIndex(index[0][j], values[0][j]);
                }
                long s = seed;
                String name = factory.getClass().getSimpleName() + " seed " + seed;
                try (LUDecomposition lu = m.decomposeLU()) {
                    boolean[] updateModes = factory instanceof SparseMatrixFactory ? new boolean[] {false} : new boolean[] {false, true};
                    for (boolean incremental : updateModes) {
                        for (int k = 1; k >= 0; k--) {
                            m.reset();
                            for (int j = 0; j < n; j++) {
                                m.addAtIndex(index[k][j], values[k][j]);
                            }
                            assertDoesNotThrow(() -> lu.update(incremental), name + " update(" + incremental + ") to permutation " + k + " " + s);
                            double[] x = rhs.clone();
                            lu.solve(x);
                            assertEquals(0, residual(m, x, rhs), 1e-12, name);
                        }
                    }
                }
            }
        }
    }
}
