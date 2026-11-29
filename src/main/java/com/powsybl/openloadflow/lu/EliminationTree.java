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
 * Elimination tree of a symmetric pattern for a given elimination order, and its postorder.
 * <p>
 * The parent of a node is the first node, in elimination order, of its column of the Cholesky-like factor of the
 * symmetric pattern: eliminating a node only creates fill among its ancestors. The tree is computed without forming
 * the factor, with the ancestor path compression of J. W. H. Liu, "The role of elimination trees in sparse
 * factorization", SIAM J. Matrix Anal. Appl. 11(1), 1990 (see also T. A. Davis, "Direct Methods for Sparse Linear
 * Systems", SIAM, 2006, section 4.1).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
final class EliminationTree {

    private EliminationTree() {
    }

    /**
     * Returns the parent of each elimination position (-1 for a root), positions being indices in {@code order}.
     *
     * @param graph the symmetric pattern
     * @param order node eliminated at each position
     * @param position position of each node (inverse of {@code order})
     */
    static int[] parents(BlockGraph graph, int[] order, int[] position) {
        int n = graph.nodeCount;
        int[] parent = new int[n];
        int[] ancestor = new int[n];
        for (int k = 0; k < n; k++) {
            parent[k] = -1;
            ancestor[k] = -1;
            int v = order[k];
            for (int p = graph.adjStart[v]; p < graph.adjStart[v + 1]; p++) {
                // climb from each earlier neighbor to the root of its current subtree, compressing the path to k
                int i = position[graph.adjacency[p]];
                while (i != -1 && i < k) {
                    int next = ancestor[i];
                    ancestor[i] = k;
                    if (next == -1) {
                        parent[i] = k;
                    }
                    i = next;
                }
            }
        }
        return parent;
    }

    /**
     * Returns a postorder of a forest: {@code post[k]} is the k-th node visited by a depth-first search that lists
     * each node after its descendants. Children and roots are visited in increasing order, so that the result only
     * depends on the forest, and a node's subtree occupies the contiguous range ending at it.
     *
     * @param parent parent of each node, -1 for roots, with {@code parent[k] > k}
     */
    static int[] postorder(int[] parent) {
        int n = parent.length;
        int[] head = new int[n];
        int[] next = new int[n];
        Arrays.fill(head, -1);
        // children lists in increasing order: insert in decreasing order at the head
        for (int k = n - 1; k >= 0; k--) {
            if (parent[k] != -1) {
                next[k] = head[parent[k]];
                head[parent[k]] = k;
            }
        }
        int[] post = new int[n];
        int[] stack = new int[n];
        int count = 0;
        for (int root = 0; root < n; root++) {
            if (parent[root] != -1) {
                continue;
            }
            int top = 0;
            stack[0] = root;
            while (top >= 0) {
                int k = stack[top];
                int child = head[k];
                if (child == -1) {
                    post[count++] = k;
                    top--;
                } else {
                    head[k] = next[child]; // consume the child
                    stack[++top] = child;
                }
            }
        }
        return post;
    }
}
