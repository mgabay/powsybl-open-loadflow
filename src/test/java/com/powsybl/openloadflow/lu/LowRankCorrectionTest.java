/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class LowRankCorrectionTest {

    /** Dense solver of a fixed matrix M (reference LU of the test oracle). */
    private static LowRankCorrection.Solver dense(double[][] m) {
        return (v, transposed) -> {
            double[] x = Accuracy.reference(m, v.clone(), transposed);
            System.arraycopy(x, 0, v, 0, v.length);
        };
    }

    @Test
    void exactSolvesWithTheUnmodifiedMatrix() {
        Random random = new Random(31);
        for (int trial = 0; trial < 200; trial++) {
            int n = 2 + random.nextInt(12);
            double[][] a = new double[n][n];
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    a[i][j] = random.nextGaussian();
                }
                a[i][i] += 4 * (random.nextBoolean() ? 1 : -1);
            }
            // M = A + sum delta e_r e_c^T, with distinct (r, c) positions
            double[][] m = new double[n][];
            for (int i = 0; i < n; i++) {
                m[i] = a[i].clone();
            }
            LowRankCorrection correction = new LowRankCorrection(n);
            int rank = 1 + random.nextInt(Math.min(LowRankCorrection.MAX_RANK, n));
            boolean[][] used = new boolean[n][n];
            while (correction.rank() < rank) {
                int r = random.nextInt(n);
                int c = random.nextInt(n);
                if (!used[r][c]) {
                    used[r][c] = true;
                    double delta = random.nextGaussian();
                    m[r][c] += delta;
                    correction.add(r, c, delta);
                }
            }
            assertTrue(correction.prepare(dense(m), 0));
            for (boolean transposed : new boolean[] {false, true}) {
                double[] b = new double[n];
                for (int i = 0; i < n; i++) {
                    b[i] = random.nextGaussian();
                }
                double[] z = b.clone();
                dense(m).solve(z, transposed);
                correction.apply(z, transposed);
                double[] expected = Accuracy.reference(a, b, transposed);
                double cond = Accuracy.componentwiseCondition(a, expected, b, transposed);
                // Woodbury is exact; rounding is amplified by the conditioning of M and C (moderate here)
                assertTrue(Accuracy.forwardError(z, expected) < 1e-10 * Math.max(1, cond), "trial " + trial + " " + transposed);
            }
            correction.clear();
            assertEquals(0, correction.rank());
        }
    }

    @Test
    void singularCapacitanceDetected() {
        // A = [[1, 1], [1, 1]] is singular; M = A + 1 e_0 e_0^T is regular: C = I - F^T M^-1 E is singular
        double[][] m = {{2, 1}, {1, 1}};
        LowRankCorrection correction = new LowRankCorrection(2);
        correction.add(0, 0, 1);
        assertFalse(correction.prepare(dense(m), 0));
        // a regular A with the same M: A = [[1.5, 1], [1, 1]], capacitance pivot 1/2
        LowRankCorrection regular = new LowRankCorrection(2);
        regular.add(0, 0, 0.5);
        assertTrue(regular.prepare(dense(m), 0.4));
        // the same pivot below the rounding noise given by the caller: numerically singular
        assertFalse(regular.prepare(dense(m), 0.6));
        assertTrue(regular.prepare(dense(m), 0));
        double[] z = {2.5, 2};
        dense(m).solve(z, false);
        regular.apply(z, false);
        assertArrayEquals(new double[] {1, 1}, z, 1e-14);
    }
}
