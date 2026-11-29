/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

import java.util.Arrays;

/**
 * Estimate of the 1-norm of the inverse of a matrix from a few solves with it and its transpose: Hager's method with
 * Higham's refinements (W. W. Hager, "Condition estimates", SIAM J. Sci. Stat. Comput. 5, 1984; N. J. Higham,
 * "FORTRAN codes for estimating the one-norm of a real or complex matrix, with applications to condition
 * estimation", ACM TOMS 14, 1988; N. J. Higham, "Accuracy and Stability of Numerical Algorithms", 2nd ed., SIAM, 2002,
 * chapter 15).
 * <p>
 * The method maximizes the convex function {@code ||B^-1 x||_1} over the unit 1-norm ball by a gradient ascent that
 * moves between vertices {@code e_j}; it returns a lower bound of {@code ||B^-1||_1}, almost always within a factor 3
 * of it. Higham's safeguards are applied: at most 5 iterations, stop when the sign vector repeats or the estimate
 * stops increasing, and an extra estimate from the vector {@code x_i = (-1)^i (1 + i / (n - 1))}, which catches the
 * matrices where the ascent stalls.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
final class ConditionEstimator {

    /** Solves with the matrix whose inverse norm is estimated. */
    interface Solver {

        /**
         * Replaces {@code v} by {@code B^-1 v}, or {@code B^-T v} if {@code transposed}.
         */
        void solve(double[] v, boolean transposed);
    }

    private static final int MAX_ITERATIONS = 5;

    private ConditionEstimator() {
    }

    /**
     * Returns an estimate (a lower bound) of {@code ||B^-1||_1}.
     *
     * @param n order of the matrix
     * @param solver solves with the matrix
     * @param x workspace of at least {@code n} values
     * @param z workspace of at least {@code n} values
     * @param sign workspace of at least {@code n} values
     */
    static double inverseNorm1(int n, Solver solver, double[] x, double[] z, double[] sign) {
        if (n == 0) {
            return 0;
        }
        Arrays.fill(x, 0, n, 1.0 / n);
        double estimate = 0;
        int vertex = -1;
        for (int iteration = 0; iteration < MAX_ITERATIONS; iteration++) {
            solver.solve(x, false); // x <- y = B^-1 x
            double norm = norm1(x, n);
            if (iteration > 0 && (norm <= estimate || sameSigns(x, sign, n))) {
                estimate = Math.max(estimate, norm);
                break;
            }
            estimate = norm;
            // gradient of ||B^-1 x||_1: z = B^-T sign(y)
            for (int i = 0; i < n; i++) {
                sign[i] = x[i] >= 0 ? 1 : -1;
                z[i] = sign[i];
            }
            solver.solve(z, true);
            int j = 0;
            for (int i = 1; i < n; i++) {
                if (Math.abs(z[i]) > Math.abs(z[j])) {
                    j = i;
                }
            }
            // the current vertex e_vertex is a local maximum when no coordinate of the gradient beats z^T e_vertex
            if (vertex >= 0 && (j == vertex || Math.abs(z[j]) <= z[vertex])) {
                break;
            }
            Arrays.fill(x, 0, n, 0.0);
            x[j] = 1;
            vertex = j;
        }
        // alternative vector with alternating signs and increasing magnitudes
        for (int i = 0; i < n; i++) {
            x[i] = (i % 2 == 0 ? 1 : -1) * (1 + (n == 1 ? 0 : (double) i / (n - 1)));
        }
        solver.solve(x, false);
        return Math.max(estimate, 2 * norm1(x, n) / (3 * n));
    }

    private static double norm1(double[] v, int n) {
        double s = 0;
        for (int i = 0; i < n; i++) {
            s += Math.abs(v[i]);
        }
        return s;
    }

    private static boolean sameSigns(double[] y, double[] sign, int n) {
        for (int i = 0; i < n; i++) {
            if ((y[i] >= 0 ? 1 : -1) != sign[i]) {
                return false;
            }
        }
        return true;
    }
}
