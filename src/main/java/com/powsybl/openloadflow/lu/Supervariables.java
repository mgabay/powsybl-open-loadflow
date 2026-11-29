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
 * Supervariable 2-blocks for matrices given without blocks (decision D12 of the design): two items of one paired
 * column each, coupled with each other and with exactly the same other items in the symmetrized pattern
 * (indistinguishable nodes of the graph, equal closed neighbourhoods), are grouped into one item of size 2. On a
 * matrix of 2x2 bus blocks given without its partition (the generic adapter path), the two unknowns of each bus are
 * found this way, so that the 2x2 block kernel applies: same fill, about 3 times faster kernels.
 * <p>
 * Greedy in increasing item number, pairs only (no larger groups), deterministic.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
final class Supervariables {

    private Supervariables() {
    }

    /**
     * Returns the block structure with the supervariable pairs of single-column items grouped (the pairing is the
     * completed one).
     *
     * @param rowOfColumn the completed pairing
     */
    static BlockStructure group(CscPattern pattern, int[] rowOfColumn, BlockStructure blocks) {
        int n = pattern.n;
        int itemCount = blocks.itemCount;
        int[] itemSize = new int[itemCount];
        for (int c = 0; c < n; c++) {
            itemSize[blocks.itemOfColumn[c]]++;
        }
        int[] itemOfRow = new int[n];
        for (int c = 0; c < n; c++) {
            itemOfRow[rowOfColumn[c]] = blocks.itemOfColumn[c];
        }
        int[] ones = new int[itemCount];
        Arrays.fill(ones, 1);
        BlockGraph graph = BlockGraph.of(pattern, itemOfRow, blocks.itemOfColumn, ones);
        int[] representative = new int[itemCount];
        boolean[] grouped = new boolean[itemCount];
        for (int u = 0; u < itemCount; u++) {
            representative[u] = u;
        }
        for (int u = 0; u < itemCount; u++) {
            if (itemSize[u] != 1 || grouped[u]) {
                continue;
            }
            for (int p = graph.adjStart[u]; p < graph.adjStart[u + 1]; p++) {
                int v = graph.adjacency[p];
                if (v > u && itemSize[v] == 1 && !grouped[v] && graph.degree(v) == graph.degree(u) && sameOtherNeighbours(graph, u, v)) {
                    grouped[u] = true;
                    grouped[v] = true;
                    representative[v] = u;
                    break;
                }
            }
        }
        int[] itemOfColumn = new int[n];
        for (int c = 0; c < n; c++) {
            itemOfColumn[c] = representative[blocks.itemOfColumn[c]];
        }
        return BlockStructure.of(rowOfColumn, itemOfColumn);
    }

    /** Whether the sorted adjacency lists of u and v are equal once v is removed from u's and u from v's. */
    private static boolean sameOtherNeighbours(BlockGraph graph, int u, int v) {
        int p = graph.adjStart[u];
        int pEnd = graph.adjStart[u + 1];
        int q = graph.adjStart[v];
        int qEnd = graph.adjStart[v + 1];
        while (true) {
            while (p < pEnd && graph.adjacency[p] == v) {
                p++;
            }
            while (q < qEnd && graph.adjacency[q] == u) {
                q++;
            }
            if (p == pEnd || q == qEnd) {
                return p == pEnd && q == qEnd;
            }
            if (graph.adjacency[p] != graph.adjacency[q]) {
                return false;
            }
            p++;
            q++;
        }
    }
}
