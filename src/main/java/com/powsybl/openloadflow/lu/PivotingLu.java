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
 * Sparse LU with threshold partial pivoting (decision D23 of the design, step 3 of the fallback chain): the robust
 * factorization used, for the values of one factorization, when the static block factorization and refinement cannot
 * reach the accuracy target (e.g. more badly paired pivots than the perturbation correction handles).
 * <p>
 * Left-looking algorithm of J. R. Gilbert and T. Peierls ("Sparse partial pivoting in time proportional to arithmetic
 * operations", SIAM J. Sci. Stat. Comput. 9(5), 1988), written from T. A. Davis, "Direct Methods for Sparse Linear
 * Systems", SIAM, 2006, chapter 6: for each column, in the column order of the analysis, a sparse triangular solve with
 * the columns of {@code L} computed so far (reach by depth-first search), then the pivot is chosen among the rows not
 * yet pivotal: the paired row of the column if its magnitude is at least {@link #THRESHOLD} times the largest one
 * (keeping the analysis' structure when it is numerically acceptable), otherwise the largest. The matrix is
 * factorized scaled by the power-of-2 factors of the static factorization ({@code R A C}, exact), so that magnitudes
 * are compared on an equilibrated matrix. The pattern of the factors is dynamic: this class allocates while it
 * factorizes (a documented exception to the allocation-free steady state, requirement R20).
 * <p>
 * Unrefined, it is less accurate than the static factorization on Open Load Flow Jacobians (backward errors up to
 * 2e-11 on the stressed dumps against 5e-14), so its solves are always refined (one step reaches 4e-16). "No acceptable
 * pivot" means an exactly zero or non-finite candidate column: tiny pivots are accepted and left to the condition
 * estimate.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
final class PivotingLu {

    /** Threshold of the pivot choice: the preferred row is kept if its magnitude is at least this times the largest. */
    static final double THRESHOLD = 0.1;

    private final int n;

    /** Column of A eliminated at each step. */
    private final int[] q;

    /** Step at which each row of A became pivotal. */
    private final int[] pinv;

    private final double[] rowScale;

    private final double[] colScale;

    // L by columns (unit diagonal not stored), U by columns (diagonal last in each column), row indices in step numbering
    private int[] lStart;
    private int[] lIndex;
    private double[] lValue;
    private int[] uStart;
    private int[] uIndex;
    private double[] uValue;

    private final double[] work;

    private PivotingLu(int n, int[] q, double[] rowScale, double[] colScale) {
        this.n = n;
        this.q = q;
        this.pinv = new int[n];
        this.rowScale = rowScale.clone();
        this.colScale = colScale.clone();
        this.work = new double[n];
    }

    /**
     * Factorizes {@code R A C}.
     *
     * @param pattern the pattern of the values
     * @param values the values
     * @param columnOrder caller columns in elimination order (a permutation)
     * @param preferredRow the preferred pivot row of each caller column (its paired row)
     * @param rowScale power-of-2 row scale factors {@code R} (caller numbering)
     * @param colScale power-of-2 column scale factors {@code C} (caller numbering)
     * @return the factorization, or null if a column has no non-zero candidate pivot (singular matrix)
     */
    static PivotingLu factorize(CscPattern pattern, double[] values, int[] columnOrder, int[] preferredRow, double[] rowScale, double[] colScale) {
        int n = pattern.n;
        PivotingLu lu = new PivotingLu(n, columnOrder.clone(), rowScale, colScale);
        return lu.factorize(pattern, values, preferredRow) ? lu : null;
    }

    private boolean factorize(CscPattern pattern, double[] values, int[] preferredRow) {
        int[] colStart = pattern.colStart;
        int[] rowIndex = pattern.rowIndex;
        int capacity = Math.max(16, 2 * pattern.nonZeroCount());
        lStart = new int[n + 1];
        uStart = new int[n + 1];
        lIndex = new int[capacity];
        lValue = new double[capacity];
        uIndex = new int[capacity];
        uValue = new double[capacity];
        Arrays.fill(pinv, -1);
        double[] x = work;
        int[] stack = new int[n];
        int[] childPosition = new int[n];
        int[] reach = new int[n];
        boolean[] marked = new boolean[n];
        int lSize = 0;
        int uSize = 0;
        for (int k = 0; k < n; k++) {
            int col = q[k];
            // reach of the column's rows in the graph of L (rows already pivotal lead to the rows of their L column),
            // in topological order (reverse postorder of the depth-first search)
            int top = n;
            for (int e = colStart[col]; e < colStart[col + 1]; e++) {
                int start = rowIndex[e];
                if (marked[start]) {
                    continue;
                }
                int head = 0;
                stack[0] = start;
                marked[start] = true;
                childPosition[start] = pinv[start] >= 0 ? lStart[pinv[start]] : 0;
                while (head >= 0) {
                    int i = stack[head];
                    int step = pinv[i];
                    boolean pushed = false;
                    if (step >= 0) {
                        int end = lStart[step + 1];
                        while (childPosition[i] < end) {
                            int child = lIndex[childPosition[i]++]; // a row number during the factorization
                            if (!marked[child]) {
                                marked[child] = true;
                                childPosition[child] = pinv[child] >= 0 ? lStart[pinv[child]] : 0;
                                stack[++head] = child;
                                pushed = true;
                                break;
                            }
                        }
                    }
                    if (!pushed) {
                        head--;
                        reach[--top] = i;
                    }
                }
            }
            // x = L \\ (R A C)(:, col) on the reach
            for (int t = top; t < n; t++) {
                x[reach[t]] = 0;
            }
            for (int e = colStart[col]; e < colStart[col + 1]; e++) {
                int i = rowIndex[e];
                x[i] += values[e] * rowScale[i] * colScale[col];
            }
            for (int t = top; t < n; t++) {
                int i = reach[t];
                int step = pinv[i];
                if (step < 0) {
                    continue;
                }
                double xi = x[i];
                for (int p = lStart[step]; p < lStart[step + 1]; p++) {
                    x[lIndex[p]] -= lValue[p] * xi;
                }
            }
            // pivot: the preferred row if acceptable, otherwise the largest candidate (smallest row on ties)
            int pivotRow = -1;
            double max = -1;
            for (int t = top; t < n; t++) {
                int i = reach[t];
                if (pinv[i] < 0) {
                    double a = Math.abs(x[i]);
                    if (a > max || a == max && i < pivotRow) {
                        max = a;
                        pivotRow = i;
                    }
                }
            }
            if (!(max > 0) || !Double.isFinite(max)) {
                clearMarks(marked, reach, top);
                return false;
            }
            int preferred = preferredRow[col];
            if (preferred >= 0 && pinv[preferred] < 0 && marked[preferred] && Math.abs(x[preferred]) >= THRESHOLD * max) {
                pivotRow = preferred;
            }
            double pivot = x[pivotRow];
            // multipliers must be finite: the threshold rule bounds the finite ones by 1 / THRESHOLD, but a NaN candidate
            // (not seen by the comparisons above) would spread through L
            for (int t = top; t < n; t++) {
                int i = reach[t];
                if (pinv[i] < 0 && i != pivotRow && !Double.isFinite(x[i] / pivot)) {
                    clearMarks(marked, reach, top);
                    return false;
                }
            }
            // U(:, k): rows already pivotal, then the diagonal; L(:, k): the other candidates divided by the pivot
            int needed = n - top + 1;
            if (uSize + needed > uIndex.length) {
                uIndex = Arrays.copyOf(uIndex, Math.max(2 * uIndex.length, uSize + needed));
                uValue = Arrays.copyOf(uValue, uIndex.length);
            }
            if (lSize + needed > lIndex.length) {
                lIndex = Arrays.copyOf(lIndex, Math.max(2 * lIndex.length, lSize + needed));
                lValue = Arrays.copyOf(lValue, lIndex.length);
            }
            pinv[pivotRow] = k;
            for (int t = top; t < n; t++) {
                int i = reach[t];
                if (i == pivotRow) {
                    continue;
                }
                if (pinv[i] >= 0) {
                    uIndex[uSize] = pinv[i];
                    uValue[uSize++] = x[i];
                } else {
                    lIndex[lSize] = i; // row number for now, converted to step numbering at the end
                    lValue[lSize++] = x[i] / pivot;
                }
            }
            uIndex[uSize] = k;
            uValue[uSize++] = pivot;
            lStart[k + 1] = lSize;
            uStart[k + 1] = uSize;
            clearMarks(marked, reach, top);
        }
        // L row indices: row numbers during the factorization (the depth-first search follows rows), steps for the solves
        for (int p = 0; p < lSize; p++) {
            lIndex[p] = pinv[lIndex[p]];
        }
        return true;
    }

    private static void clearMarks(boolean[] marked, int[] reach, int top) {
        for (int t = top; t < marked.length; t++) {
            marked[reach[t]] = false;
        }
    }

    /**
     * Solves {@code A x = b} (or {@code A^T x = b}) in place, caller numbering.
     */
    void solve(double[] b, boolean transposed) {
        double[] w = work;
        if (!transposed) {
            // R A C = P^T L U Q^T: x = C Q U^-1 L^-1 P R b
            for (int i = 0; i < n; i++) {
                w[pinv[i]] = b[i] * rowScale[i];
            }
            for (int k = 0; k < n; k++) {
                double wk = w[k];
                for (int p = lStart[k]; p < lStart[k + 1]; p++) {
                    w[lIndex[p]] -= lValue[p] * wk;
                }
            }
            for (int k = n - 1; k >= 0; k--) {
                double wk = w[k] / uValue[uStart[k + 1] - 1];
                w[k] = wk;
                for (int p = uStart[k]; p < uStart[k + 1] - 1; p++) {
                    w[uIndex[p]] -= uValue[p] * wk;
                }
            }
            for (int k = 0; k < n; k++) {
                b[q[k]] = w[k] * colScale[q[k]];
            }
        } else {
            // (R A C)^T = Q U^T L^T P: x = R P^T L^-T U^-T Q^T C b
            for (int k = 0; k < n; k++) {
                w[k] = b[q[k]] * colScale[q[k]];
            }
            for (int k = 0; k < n; k++) {
                double sum = w[k];
                for (int p = uStart[k]; p < uStart[k + 1] - 1; p++) {
                    sum -= uValue[p] * w[uIndex[p]];
                }
                w[k] = sum / uValue[uStart[k + 1] - 1];
            }
            for (int k = n - 1; k >= 0; k--) {
                double sum = w[k];
                for (int p = lStart[k]; p < lStart[k + 1]; p++) {
                    sum -= lValue[p] * w[lIndex[p]];
                }
                w[k] = sum;
            }
            for (int i = 0; i < n; i++) {
                b[i] = w[pinv[i]] * rowScale[i];
            }
        }
    }

    /** Number of stored entries of L and U (diagonal of U included). */
    int factorSize() {
        return lStart[n] + uStart[n];
    }
}
