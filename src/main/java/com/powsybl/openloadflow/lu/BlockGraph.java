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
 * Undirected graph of the symmetrized block pattern of a matrix: one node per block (or item), an edge between two
 * distinct nodes when the matrix has an entry in one of the two off-diagonal blocks they define. Self loops are not
 * stored. Each node has a weight (its number of kernel blocks), used by the ordering.
 * <p>
 * Stored as sorted adjacency lists in compressed form. Immutable.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
final class BlockGraph {

    /** Number of nodes. */
    final int nodeCount;

    /** Start of the neighbors of each node in {@link #adjacency}, {@code nodeCount + 1} values. */
    final int[] adjStart;

    /** Neighbors of each node, sorted increasingly. */
    final int[] adjacency;

    /** Weight of each node (positive). */
    final int[] weight;

    BlockGraph(int nodeCount, int[] adjStart, int[] adjacency, int[] weight) {
        this.nodeCount = nodeCount;
        this.adjStart = adjStart;
        this.adjacency = adjacency;
        this.weight = weight;
    }

    /**
     * Builds the graph of a matrix pattern.
     *
     * @param pattern the matrix pattern
     * @param nodeOfRow node of each row
     * @param nodeOfColumn node of each column
     * @param weight weight of each node, whose length is the number of nodes (kept, not copied)
     */
    static BlockGraph of(CscPattern pattern, int[] nodeOfRow, int[] nodeOfColumn, int[] weight) {
        int nodeCount = weight.length;
        int[] colStart = pattern.colStart;
        int[] rowIndex = pattern.rowIndex;
        // directed edges (both directions) in node-major order, with duplicates, then deduplicated and sorted
        int[] count = new int[nodeCount + 1];
        for (int j = 0; j < pattern.n; j++) {
            int c = nodeOfColumn[j];
            for (int e = colStart[j]; e < colStart[j + 1]; e++) {
                int r = nodeOfRow[rowIndex[e]];
                if (r != c) {
                    count[r + 1]++;
                    count[c + 1]++;
                }
            }
        }
        for (int v = 0; v < nodeCount; v++) {
            count[v + 1] += count[v];
        }
        int[] edges = new int[count[nodeCount]];
        int[] fill = Arrays.copyOf(count, nodeCount);
        for (int j = 0; j < pattern.n; j++) {
            int c = nodeOfColumn[j];
            for (int e = colStart[j]; e < colStart[j + 1]; e++) {
                int r = nodeOfRow[rowIndex[e]];
                if (r != c) {
                    edges[fill[r]++] = c;
                    edges[fill[c]++] = r;
                }
            }
        }
        int[] mark = new int[nodeCount];
        Arrays.fill(mark, -1);
        int[] adjStart = new int[nodeCount + 1];
        int size = 0;
        for (int v = 0; v < nodeCount; v++) {
            int start = size;
            for (int p = count[v]; p < count[v + 1]; p++) {
                int u = edges[p];
                if (mark[u] != v) {
                    mark[u] = v;
                    edges[size++] = u; // compacting in place: size <= p
                }
            }
            Arrays.sort(edges, start, size);
            adjStart[v + 1] = size;
        }
        return new BlockGraph(nodeCount, adjStart, Arrays.copyOf(edges, size), weight);
    }

    /**
     * Returns the number of neighbors of a node.
     */
    int degree(int node) {
        return adjStart[node + 1] - adjStart[node];
    }

    /**
     * Returns the number of stored adjacency entries (twice the number of edges).
     */
    int adjacencySize() {
        return adjacency.length;
    }
}
