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
    Symbolic(BlockGraph graph) {
        int nb = graph.nodeCount;
        blockCount = nb;
        int[] identity = new int[nb];
        Arrays.setAll(identity, k -> k);
        parent = EliminationTree.parents(graph, identity, identity);
        int[] head = new int[nb];
        int[] next = new int[nb];
        Arrays.fill(head, -1);
        for (int k = nb - 1; k >= 0; k--) {
            if (parent[k] != -1) {
                next[k] = head[parent[k]];
                head[parent[k]] = k;
            }
        }
        int[][] columns = new int[nb][];
        int[] mark = new int[nb];
        Arrays.fill(mark, -1);
        int[] buffer = new int[nb];
        int total = 0;
        for (int j = 0; j < nb; j++) {
            int size = 0;
            mark[j] = j;
            for (int p = graph.adjStart[j]; p < graph.adjStart[j + 1]; p++) {
                int i = graph.adjacency[p];
                if (i > j && mark[i] != j) {
                    mark[i] = j;
                    buffer[size++] = i;
                }
            }
            for (int c = head[j]; c != -1; c = next[c]) {
                for (int i : columns[c]) {
                    if (mark[i] != j) {
                        mark[i] = j;
                        buffer[size++] = i;
                    }
                }
            }
            columns[j] = Arrays.copyOf(buffer, size);
            Arrays.sort(columns[j]);
            total += size;
        }
        lColStart = new int[nb + 1];
        lBlockRow = new int[total];
        int[] uCount = new int[nb + 1];
        for (int j = 0; j < nb; j++) {
            System.arraycopy(columns[j], 0, lBlockRow, lColStart[j], columns[j].length);
            lColStart[j + 1] = lColStart[j] + columns[j].length;
            for (int i : columns[j]) {
                uCount[i + 1]++;
            }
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
