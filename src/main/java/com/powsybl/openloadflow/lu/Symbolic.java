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
 * Symbolic factorization of the symmetrized kernel-block pattern, blocks numbered in elimination order (decisions D5
 * and D14 of the design).
 * <p>
 * The strict lower block pattern of {@code L}, stored by block columns with sorted rows, is also the strict upper
 * block pattern of {@code U} stored by block rows: the pattern is symmetrized, so one index array serves both, and the
 * position {@code q} of block row {@code i} in column {@code k} addresses both {@code L(i, k)} and {@code U(k, i)}.
 * The transposed index lists, for each block column {@code j}, the blocks {@code k < j} with a {@code U(k, j)} block,
 * in increasing order (the left-looking kernel visits them in that order).
 * <p>
 * The column patterns are obtained from the elimination tree: the pattern of column {@code j} is the union of its
 * own lower adjacency and of the patterns of its children, minus {@code j} (T. A. Davis, "Direct Methods for Sparse
 * Linear Systems", SIAM, 2006, section 4.4).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
final class Symbolic {

    /** Number of kernel blocks. */
    final int blockCount;

    /** Parent of each block in the elimination tree, -1 for roots. */
    final int[] parent;

    /** Start of the strict lower pattern of each block column of L (= block row of U), {@code blockCount + 1} values. */
    final int[] lColStart;

    /** Block rows of L by columns (= block columns of U by rows), sorted within each column. */
    final int[] lBlockRow;

    /** Start of the strict upper pattern of each block column of U, {@code blockCount + 1} values. */
    final int[] uColStart;

    /** Block rows {@code k} of the U blocks of each block column, increasing. */
    final int[] uColBlock;

    /** Position in {@link #lBlockRow} (and in the factor value arrays) of each {@code U(k, j)} block. */
    final int[] uColPos;

    /**
     * Computes the symbolic factorization of a graph whose nodes are numbered in elimination order.
     */
    static Symbolic of(BlockGraph graph) {
        int nb = graph.nodeCount;
        int[] identity = new int[nb];
        Arrays.setAll(identity, k -> k);
        int[] parent = EliminationTree.parents(graph, identity, identity);
        int[] head = new int[nb];
        int[] next = new int[nb];
        Arrays.fill(head, -1);
        for (int k = nb - 1; k >= 0; k--) {
            if (parent[k] != -1) {
                next[k] = head[parent[k]];
                head[parent[k]] = k;
            }
        }
        int[] lColStart = new int[nb + 1];
        int[] lBlockRow = new int[Math.max(16, graph.adjacencySize())];
        int[] mark = new int[nb];
        Arrays.fill(mark, -1);
        int size = 0;
        for (int j = 0; j < nb; j++) {
            int start = size;
            mark[j] = j;
            // own lower adjacency, then the patterns of the children (complete before j: children are numbered lower)
            for (int p = graph.adjStart[j]; p < graph.adjStart[j + 1]; p++) {
                int i = graph.adjacency[p];
                if (i > j && mark[i] != j) {
                    mark[i] = j;
                    lBlockRow = append(lBlockRow, size++, i);
                }
            }
            for (int c = head[j]; c != -1; c = next[c]) {
                for (int p = lColStart[c]; p < lColStart[c + 1]; p++) {
                    int i = lBlockRow[p];
                    if (mark[i] != j) {
                        mark[i] = j;
                        lBlockRow = append(lBlockRow, size++, i);
                    }
                }
            }
            Arrays.sort(lBlockRow, start, size);
            lColStart[j + 1] = size;
        }
        return new Symbolic(nb, parent, lColStart, Arrays.copyOf(lBlockRow, size));
    }

    private static int[] append(int[] array, int index, int value) {
        int[] result = index < array.length ? array : Arrays.copyOf(array, 2 * array.length);
        result[index] = value;
        return result;
    }

    /**
     * Builds the symbolic factorization from the strict lower pattern of the factor, already computed (by the
     * ordering), blocks numbered in elimination order.
     *
     * @param lColStart start of each column, {@code blockCount + 1} values
     * @param lBlockRow block rows of each column, sorted increasingly (kept, not copied)
     */
    static Symbolic ofColumns(int[] lColStart, int[] lBlockRow) {
        int nb = lColStart.length - 1;
        int[] parent = new int[nb];
        for (int j = 0; j < nb; j++) {
            // the parent is the first block coupled with j when it is eliminated, the smallest row of its column
            parent[j] = lColStart[j + 1] > lColStart[j] ? lBlockRow[lColStart[j]] : -1;
        }
        return new Symbolic(nb, parent, lColStart, lBlockRow);
    }

    private Symbolic(int nb, int[] parent, int[] lColStart, int[] lBlockRow) {
        blockCount = nb;
        this.parent = parent;
        this.lColStart = lColStart;
        this.lBlockRow = lBlockRow;
        int total = lBlockRow.length;
        int[] uCount = new int[nb + 1];
        for (int q = 0; q < total; q++) {
            uCount[lBlockRow[q] + 1]++;
        }
        for (int j = 0; j < nb; j++) {
            uCount[j + 1] += uCount[j];
        }
        uColStart = uCount;
        uColBlock = new int[total];
        uColPos = new int[total];
        int[] fill = Arrays.copyOf(uColStart, nb);
        for (int k = 0; k < nb; k++) {
            for (int q = lColStart[k]; q < lColStart[k + 1]; q++) {
                int j = lBlockRow[q];
                uColBlock[fill[j]] = k;
                uColPos[fill[j]++] = q;
            }
        }
    }

    /**
     * Returns the number of strict lower blocks of L (equal to the number of strict upper blocks of U).
     */
    int factorBlockCount() {
        return lBlockRow.length;
    }

    /**
     * Returns the height of the elimination forest (number of blocks on its longest leaf-to-root path).
     */
    int treeHeight() {
        int[] depth = new int[blockCount];
        int height = 0;
        for (int k = blockCount - 1; k >= 0; k--) {
            depth[k] = parent[k] == -1 ? 1 : depth[parent[k]] + 1;
            height = Math.max(height, depth[k]);
        }
        return height;
    }

    /**
     * Returns the number of block updates of a factorization, {@code sum_k c_k^2} with {@code c_k} the number of
     * strict lower blocks of column {@code k} (one {@code L(i, k) U(k, j)} product per pair of blocks of the column).
     */
    long blockUpdateCount() {
        long count = 0;
        for (int k = 0; k < blockCount; k++) {
            long c = lColStart[k + 1] - lColStart[k];
            count += c * c;
        }
        return count;
    }
}
