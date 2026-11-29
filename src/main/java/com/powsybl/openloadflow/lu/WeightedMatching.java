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
 * Maximum product matching of columns with rows (decision D11 of the design): among the perfect matchings of the
 * free columns with the free rows on the structural entries, one maximizing the product of the matched magnitudes, so
 * that the paired (static) pivots are as large as possible relative to their columns.
 * <p>
 * Option 5 of MC64 (I. S. Duff and J. Koster, "On algorithms for permuting large entries to the diagonal of a sparse
 * matrix", SIAM J. Matrix Anal. Appl. 22(4), 2001), written from the paper: with {@code a_j} the largest magnitude of
 * free column {@code j}, the cost {@code c_ij = log a_j - log |a_ij| >= 0} of each entry turns the problem into a
 * minimum cost perfect matching, solved by successive shortest augmenting paths (Dijkstra on reduced costs
 * {@code c_ij - u_i - v_j >= 0}, with row and column dual variables kept so that matched entries have reduced cost 0).
 * Structural entries with a zero (or non-finite) value get a cost far above any logarithm difference
 * ({@value #ZERO_COST}, a single entry costs at most about 1454): they are used only when no perfect matching exists
 * without them, as long as the number of free columns times 1454 stays below that cost (about 70 columns; beyond, a
 * matching with one structural zero could cost less than one without, which only matters for nearly singular remainders).
 * <p>
 * Deterministic: columns are augmented in increasing order, ties of the heap broken by the smallest row.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
final class WeightedMatching {

    /** Cost of a structural zero: above any difference of logarithms of finite doubles (about 1490). */
    static final double ZERO_COST = 1e5;

    private WeightedMatching() {
    }

    /**
     * Completes {@code rowOfCol} (-1 for the free columns; free rows are those not taken in it) by a maximum product
     * matching of the free columns with the free rows.
     *
     * @return the number of free columns left unmatched (0 when a perfect matching exists)
     */
    static int complete(CscPattern pattern, double[] values, int[] rowOfCol) {
        int n = pattern.n;
        int[] colStart = pattern.colStart;
        int[] rowIndex = pattern.rowIndex;
        boolean[] rowTaken = new boolean[n];
        for (int j = 0; j < n; j++) {
            if (rowOfCol[j] >= 0) {
                rowTaken[rowOfCol[j]] = true;
            }
        }
        // costs of the entries between free columns and free rows (NaN for the others: not used)
        double[] cost = new double[colStart[n]];
        double[] v = new double[n];
        for (int j = 0; j < n; j++) {
            if (rowOfCol[j] >= 0) {
                continue;
            }
            double max = 0;
            for (int e = colStart[j]; e < colStart[j + 1]; e++) {
                double a = Math.abs(values[e]);
                if (!rowTaken[rowIndex[e]] && Double.isFinite(a)) {
                    max = Math.max(max, a); // non-finite values cost as structural zeros (the factorization reports them)
                }
            }
            double logMax = max > 0 ? Math.log(max) : 0;
            double minCost = Double.POSITIVE_INFINITY;
            for (int e = colStart[j]; e < colStart[j + 1]; e++) {
                if (rowTaken[rowIndex[e]]) {
                    cost[e] = Double.NaN;
                    continue;
                }
                double a = Math.abs(values[e]);
                cost[e] = a > 0 && Double.isFinite(a) ? logMax - Math.log(a) : ZERO_COST;
                minCost = Math.min(minCost, cost[e]);
            }
            v[j] = Double.isFinite(minCost) ? minCost : 0; // reduced costs non-negative with u = 0
        }
        double[] u = new double[n];
        int[] colOfRow = new int[n];
        Arrays.fill(colOfRow, -1);
        for (int j = 0; j < n; j++) {
            if (rowOfCol[j] >= 0) {
                colOfRow[rowOfCol[j]] = -2; // caller pair: never moved
            }
        }
        // cheap initial matching on zero reduced cost entries, the diagonal first (ties keep the natural pairing)
        for (int j = 0; j < n; j++) {
            if (rowOfCol[j] < 0) {
                for (int e = colStart[j]; e < colStart[j + 1]; e++) {
                    if (rowIndex[e] == j && !rowTaken[j] && colOfRow[j] == -1 && cost[e] - u[j] - v[j] == 0) {
                        rowOfCol[j] = j;
                        colOfRow[j] = j;
                        break;
                    }
                }
            }
            if (rowOfCol[j] < 0) {
                for (int e = colStart[j]; e < colStart[j + 1]; e++) {
                    int i = rowIndex[e];
                    if (!rowTaken[i] && colOfRow[i] == -1 && cost[e] - u[i] - v[j] == 0) {
                        rowOfCol[j] = i;
                        colOfRow[i] = j;
                        break;
                    }
                }
            }
        }
        double[] dist = new double[n];
        Arrays.fill(dist, Double.POSITIVE_INFINITY);
        int[] previousCol = new int[n]; // column from which each row was reached
        boolean[] done = new boolean[n];
        int[] visited = new int[n];
        RowHeap heap = new RowHeap(n, dist);
        int unmatched = 0;
        for (int j0 = 0; j0 < n; j0++) {
            if (rowOfCol[j0] >= 0) {
                continue;
            }
            // Dijkstra from column j0 over rows; a row's matched column is reached at the row's distance
            int visitedCount = 0;
            int freeRow = -1;
            double best = Double.POSITIVE_INFINITY;
            int j = j0;
            double dj = 0;
            while (true) {
                for (int e = colStart[j]; e < colStart[j + 1]; e++) {
                    int i = rowIndex[e];
                    if (rowTaken[i] || done[i]) {
                        continue;
                    }
                    // reduced costs are non-negative up to rounding (about 1e-11 when structural zeros, cost 1e5,
                    // mix with logarithms); finalized rows are never revisited, so a tiny negative value is harmless
                    double d = dj + (cost[e] - u[i] - v[j]);
                    if (d < dist[i]) {
                        if (dist[i] == Double.POSITIVE_INFINITY) {
                            visited[visitedCount++] = i;
                        }
                        dist[i] = d;
                        previousCol[i] = j;
                        heap.update(i);
                    }
                }
                if (heap.isEmpty()) {
                    break;
                }
                int i = heap.pop();
                done[i] = true;
                if (colOfRow[i] == -1) {
                    freeRow = i;
                    best = dist[i];
                    break;
                }
                j = colOfRow[i];
                dj = dist[i];
            }
            if (freeRow < 0) {
                unmatched++;
            } else {
                // dual update on the finalized nodes, then augmentation along the path
                for (int t = 0; t < visitedCount; t++) {
                    int i = visited[t];
                    if (done[i] && dist[i] < best) {
                        u[i] -= best - dist[i];
                        int jm = colOfRow[i];
                        v[jm] += best - dist[i];
                    }
                }
                v[j0] += best;
                int i = freeRow;
                while (true) {
                    int jp = previousCol[i];
                    int next = rowOfCol[jp];
                    rowOfCol[jp] = i;
                    colOfRow[i] = jp;
                    if (jp == j0) {
                        break;
                    }
                    i = next;
                }
            }
            heap.clear();
            for (int t = 0; t < visitedCount; t++) {
                int i = visited[t];
                dist[i] = Double.POSITIVE_INFINITY;
                done[i] = false;
            }
        }
        return unmatched;
    }

    /** Binary min-heap of rows keyed by their distance (ties: smallest row), with decrease-key. */
    private static final class RowHeap {

        private final int[] heap;

        private final int[] position;

        private final double[] dist;

        private int size;

        RowHeap(int n, double[] dist) {
            heap = new int[n];
            position = new int[n];
            Arrays.fill(position, -1);
            this.dist = dist;
        }

        boolean isEmpty() {
            return size == 0;
        }

        /** Inserts a row, or moves it up after its distance decreased. */
        void update(int row) {
            int k = position[row];
            if (k < 0) {
                k = size++;
            }
            while (k > 0) {
                int parent = (k - 1) >>> 1;
                if (!less(row, heap[parent])) {
                    break;
                }
                heap[k] = heap[parent];
                position[heap[k]] = k;
                k = parent;
            }
            heap[k] = row;
            position[row] = k;
        }

        int pop() {
            int top = heap[0];
            position[top] = -1;
            int last = heap[--size];
            if (size > 0) {
                int k = 0;
                while (true) {
                    int child = 2 * k + 1;
                    if (child >= size) {
                        break;
                    }
                    if (child + 1 < size && less(heap[child + 1], heap[child])) {
                        child++;
                    }
                    if (!less(heap[child], last)) {
                        break;
                    }
                    heap[k] = heap[child];
                    position[heap[k]] = k;
                    k = child;
                }
                heap[k] = last;
                position[last] = k;
            }
            return top;
        }

        /** Empties the heap. */
        void clear() {
            for (int k = 0; k < size; k++) {
                position[heap[k]] = -1;
            }
            size = 0;
        }

        private boolean less(int a, int b) {
            return dist[a] < dist[b] || dist[a] == dist[b] && a < b;
        }
    }
}
