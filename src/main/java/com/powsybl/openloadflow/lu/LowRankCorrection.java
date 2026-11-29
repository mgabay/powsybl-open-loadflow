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
 * Exact solves with a matrix {@code A} from the factorization of a modified matrix {@code M = A + E F^T}, where the
 * modification changes a few entries: {@code E F^T = sum_t delta_t e_(row_t) e_(col_t)^T} (Sherman-Morrison-Woodbury
 * formula, e.g. G. H. Golub, C. F. Van Loan, "Matrix Computations", section 2.1.4; W. W. Hager, "Updating the inverse
 * of a matrix", SIAM Review 31(2), 1989).
 * <p>
 * With the capacitance matrix {@code C = I - F^T M^-1 E} (rank x rank):
 * <ul>
 *     <li>{@code A^-1 y = M^-1 y + W C^-1 F^T M^-1 y}, with {@code W = M^-1 E};</li>
 *     <li>{@code A^-T y = M^-T y + V C^-T E^T M^-T y}, with {@code V = M^-T F}, since
 *     {@code I - E^T M^-T F = C^T};</li>
 *     <li>{@code det A = det M det C}: {@code A} is singular if and only if {@code C} is.</li>
 * </ul>
 * Preparing costs {@code rank} solves and {@code rank} transposed solves; each corrected solve costs {@code 2 rank}
 * passes over a vector. Vectors are in the internal (slot) numbering of the factorization.
 * <p>
 * The factorization uses it to correct its perturbed pivots (static pivoting replaces tiny pivots, see
 * {@link LuOptions#perturbationThreshold()}): solves are then exact for the original matrix rather than for the
 * perturbed one, and the singularity verdict and the condition estimate see the original matrix. It is meant to also
 * serve compensation (solves with a reference factorization after a few entries change).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
final class LowRankCorrection {

    /**
     * Largest rank handled; beyond it the correction is not used (static pivoting then relies on refinement, and the
     * factorization reports the matrix singular when refinement does not converge).
     */
    static final int MAX_RANK = 8;

    /** Solves with the factorized matrix {@code M}, in slot numbering, in place. */
    interface Solver {

        /**
         * Replaces {@code v} by {@code M^-1 v}, or {@code M^-T v} if {@code transposed}.
         */
        void solve(double[] v, boolean transposed);
    }

    private final int size;

    private final int[] row = new int[MAX_RANK];

    private final int[] col = new int[MAX_RANK];

    private final double[] delta = new double[MAX_RANK];

    private int rank;

    // M^-1 E and M^-T F, one vector per modified entry, allocated at first use
    private double[][] w;
    private double[][] v;

    /** LU with partial pivoting of C, row-major, and its row permutation. */
    private final double[] lu = new double[MAX_RANK * MAX_RANK];
    private final int[] perm = new int[MAX_RANK];
    private final double[] work = new double[MAX_RANK];

    LowRankCorrection(int size) {
        this.size = size;
    }

    /**
     * Forgets the modifications.
     */
    void clear() {
        rank = 0;
    }

    /**
     * Records that {@code M = A + delta e_row e_col^T} (cumulative); at most {@link #MAX_RANK} entries.
     */
    void add(int rowSlot, int colSlot, double value) {
        row[rank] = rowSlot;
        col[rank] = colSlot;
        delta[rank] = value;
        rank++;
    }

    int rank() {
        return rank;
    }

    /**
     * Computes {@code W}, {@code V} and the factorization of {@code C}.
     *
     * @param noise relative rounding noise of the terms {@code (F^T W)_st}, computed by solves with the perturbed
     *              factors: about {@code eps} times the growth of the factorization (the caller's estimate)
     * @return false if {@code C} is numerically singular, i.e. if a pivot of its partial pivoting LU is not finite or
     *         below {@code max(rank * eps, noise)} times the magnitude of the terms {@code 1} and {@code (F^T W)_st} it
     *         is computed from: such a pivot is zero up to the rounding of the operations that formed it. The first
     *         bound catches capacitances that cancel to the last bits (observed: pivot exactly 0 on synthetic lost
     *         angle references); the second one capacitances of exactly singular matrices computed from factors with
     *         a large growth (a growth of 1e9 left noise around 3e-7 in the capacitance of an exactly singular 4x4
     *         matrix, whose condition estimate through the corrected solves was then 1.2). The caller decides such
     *         verdicts with a more robust factorization
     */
    boolean prepare(Solver solver, double noise) {
        if (w == null) {
            w = new double[MAX_RANK][size];
            v = new double[MAX_RANK][size];
        }
        double termMagnitude = 1;
        for (int t = 0; t < rank; t++) {
            Arrays.fill(w[t], 0);
            w[t][row[t]] = delta[t];
            solver.solve(w[t], false);
            Arrays.fill(v[t], 0);
            v[t][col[t]] = 1;
            solver.solve(v[t], true);
        }
        for (int s = 0; s < rank; s++) {
            for (int t = 0; t < rank; t++) {
                double ftw = w[t][col[s]];
                termMagnitude = Math.max(termMagnitude, Math.abs(ftw));
                lu[s * MAX_RANK + t] = (s == t ? 1 : 0) - ftw;
            }
        }
        double tolerance = Math.max(rank * 0x1.0p-52, noise) * termMagnitude;
        for (int k = 0; k < rank; k++) {
            perm[k] = k;
        }
        for (int k = 0; k < rank; k++) {
            int p = k;
            for (int i = k + 1; i < rank; i++) {
                if (Math.abs(lu[i * MAX_RANK + k]) > Math.abs(lu[p * MAX_RANK + k])) {
                    p = i;
                }
            }
            if (p != k) {
                for (int j = 0; j < rank; j++) {
                    double tmp = lu[k * MAX_RANK + j];
                    lu[k * MAX_RANK + j] = lu[p * MAX_RANK + j];
                    lu[p * MAX_RANK + j] = tmp;
                }
                int tmp = perm[k];
                perm[k] = perm[p];
                perm[p] = tmp;
            }
            double pivot = lu[k * MAX_RANK + k];
            if (!(Math.abs(pivot) > tolerance) || !Double.isFinite(pivot)) {
                return false;
            }
            for (int i = k + 1; i < rank; i++) {
                double m = lu[i * MAX_RANK + k] / pivot;
                lu[i * MAX_RANK + k] = m;
                for (int j = k + 1; j < rank; j++) {
                    lu[i * MAX_RANK + j] -= m * lu[k * MAX_RANK + j];
                }
            }
        }
        return true;
    }

    /**
     * Turns {@code z = M^-1 y} into {@code A^-1 y}, or {@code z = M^-T y} into {@code A^-T y} if {@code transposed}.
     */
    void apply(double[] z, boolean transposed) {
        if (transposed) {
            // h = C^-T E^T z: C^T = U^T L^T P, solve U^T a = g, L^T b = a, h = P^T b
            for (int t = 0; t < rank; t++) {
                work[t] = delta[t] * z[row[t]];
            }
            for (int k = 0; k < rank; k++) {
                double s = work[k];
                for (int i = 0; i < k; i++) {
                    s -= lu[i * MAX_RANK + k] * work[i];
                }
                work[k] = s / lu[k * MAX_RANK + k];
            }
            for (int k = rank - 1; k >= 0; k--) {
                double s = work[k];
                for (int i = k + 1; i < rank; i++) {
                    s -= lu[i * MAX_RANK + k] * work[i];
                }
                work[k] = s;
            }
            for (int k = 0; k < rank; k++) {
                double h = work[k];
                double[] vk = v[perm[k]];
                for (int i = 0; i < size; i++) {
                    z[i] += vk[i] * h;
                }
            }
        } else {
            // h = C^-1 F^T z: P C = L U
            for (int k = 0; k < rank; k++) {
                double s = z[col[perm[k]]];
                for (int j = 0; j < k; j++) {
                    s -= lu[k * MAX_RANK + j] * work[j];
                }
                work[k] = s;
            }
            for (int k = rank - 1; k >= 0; k--) {
                double s = work[k];
                for (int j = k + 1; j < rank; j++) {
                    s -= lu[k * MAX_RANK + j] * work[j];
                }
                work[k] = s / lu[k * MAX_RANK + k];
            }
            for (int t = 0; t < rank; t++) {
                double h = work[t];
                double[] wt = w[t];
                for (int i = 0; i < size; i++) {
                    z[i] += wt[i] * h;
                }
            }
        }
    }
}
