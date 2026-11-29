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
        int n = pattern.n;
        int[] colStart = pattern.colStart;
        int[] rowIndex = pattern.rowIndex;
        // columns grouped by node (counting sort), so that the row nodes of each node can be deduplicated at once: the
        // deduplicated directed edges are ~4 times fewer than the entries of a matrix of 2x2 blocks
        int[] nodeColStart = new int[nodeCount + 1];
        for (int j = 0; j < n; j++) {
            nodeColStart[nodeOfColumn[j] + 1]++;
        }
        for (int v = 0; v < nodeCount; v++) {
            nodeColStart[v + 1] += nodeColStart[v];
        }
        int[] columns = new int[n];
        int[] fill = Arrays.copyOf(nodeColStart, nodeCount);
        for (int j = 0; j < n; j++) {
            columns[fill[nodeOfColumn[j]]++] = j;
        }
        // directed edges column node -> row node, deduplicated, and the size of each symmetrized list (with duplicates)
        int[] mark = new int[nodeCount];
        Arrays.fill(mark, -1);
        int[] directedStart = new int[nodeCount + 1];
        int[] directed = new int[pattern.nonZeroCount()];
        int[] count = new int[nodeCount + 1];
        int size = 0;
        for (int c = 0; c < nodeCount; c++) {
            mark[c] = c; // no self loop
            for (int p = nodeColStart[c]; p < nodeColStart[c + 1]; p++) {
                int j = columns[p];
                for (int e = colStart[j]; e < colStart[j + 1]; e++) {
                    int r = nodeOfRow[rowIndex[e]];
                    if (mark[r] != c) {
                        mark[r] = c;
                        directed[size++] = r;
                        count[r + 1]++;
                    }
                }
            }
            count[c + 1] += size - directedStart[c];
            directedStart[c + 1] = size;
        }
        for (int v = 0; v < nodeCount; v++) {
            count[v + 1] += count[v];
        }
        // both directions, then deduplicated and sorted
        int[] edges = new int[count[nodeCount]];
        fill = Arrays.copyOf(count, nodeCount);
        for (int c = 0; c < nodeCount; c++) {
            for (int p = directedStart[c]; p < directedStart[c + 1]; p++) {
                int r = directed[p];
                edges[fill[r]++] = c;
                edges[fill[c]++] = r;
            }
        }
        Arrays.fill(mark, -1);
        int[] adjStart = new int[nodeCount + 1];
        size = 0;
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
     * Returns the same graph with its nodes renumbered.
     *
     * @param label new number of each node (a permutation)
     * @param newWeight weight of each node in the new numbering (kept, not copied)
     */
    BlockGraph relabel(int[] label, int[] newWeight) {
        int[] newStart = new int[nodeCount + 1];
        for (int v = 0; v < nodeCount; v++) {
            newStart[label[v] + 1] = degree(v);
        }
        for (int v = 0; v < nodeCount; v++) {
            newStart[v + 1] += newStart[v];
        }
        int[] newAdjacency = new int[adjacency.length];
        for (int v = 0; v < nodeCount; v++) {
            int q = newStart[label[v]];
            for (int p = adjStart[v]; p < adjStart[v + 1]; p++) {
                newAdjacency[q++] = label[adjacency[p]];
            }
            Arrays.sort(newAdjacency, newStart[label[v]], q);
        }
        return new BlockGraph(nodeCount, newStart, newAdjacency, newWeight);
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
