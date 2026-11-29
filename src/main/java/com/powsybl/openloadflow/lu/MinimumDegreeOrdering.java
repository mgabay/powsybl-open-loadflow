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
 * Exact minimum degree ordering on the explicit elimination graph (W. F. Tinney and J. W. Walker, "Direct solutions of
 * sparse network equations by optimally ordered triangular factorization", Proc. IEEE 55(11), 1967: scheme 2),
 * followed by a postorder of the elimination tree (decision D13 of the design).
 * <ul>
 *     <li>The degree of a node is the sum of the weights of its neighbors in the elimination graph (the number of
 *     kernel blocks it couples with). Ties are broken by the smallest node number, so that the order only depends on
 *     the graph.</li>
 *     <li>Eliminating a node connects all its neighbors pairwise (the fill of the factorization). On power grids the
 *     elimination graph stays small (RTE 6515: 87k fill operations for 16k adjacency entries), so the exact degree is
 *     affordable and gives the same fill as approximate minimum degree on these matrices.</li>
 *     <li>Dense nodes, whose degree exceeds {@code max(denseNodeMinDegree, denseNodeFactor * sqrt(nodes))} in the
 *     original graph (e.g. a slack distribution equation coupling many buses), would make the elimination graph
 *     quadratic: they are left out of the minimum degree pass and ordered after all other nodes, in increasing node
 *     number (the final postorder may then move a dense node before nodes that do not descend from it).</li>
 *     <li>If the work (adjacency entries scanned while eliminating) exceeds {@code orderingWorkCapFactor} times the
 *     adjacency size of the graph, the ordering gives up and returns the natural order, dense nodes still last, which
 *     is reported in the result.</li>
 *     <li>The order is finally replaced by a postorder of its elimination tree, which has the same fill and keeps
 *     subtrees contiguous (memory locality, contiguous elimination paths); the work cap fallback is postordered too.</li>
 * </ul>
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
final class MinimumDegreeOrdering implements BlockOrdering {

    @Override
    public Result order(BlockGraph graph, LuOptions options) {
        int n = graph.nodeCount;
        double threshold = Math.max(options.denseNodeMinDegree(), options.denseNodeFactor() * Math.sqrt(n));
        boolean[] dense = new boolean[n];
        int denseCount = 0;
        for (int v = 0; v < n; v++) {
            if (graph.degree(v) > threshold) {
                dense[v] = true;
                denseCount++;
            }
        }
        long workCap = (long) Math.ceil(options.orderingWorkCapFactor() * Math.max(1, graph.adjacencySize()));
        int[] order = minimumDegree(graph, dense, workCap);
        boolean workCapReached = order == null;
        if (workCapReached) {
            order = naturalOrder(dense);
        }
        int[] position = inverse(order);
        int[] post = EliminationTree.postorder(EliminationTree.parents(graph, order, position));
        int[] postordered = new int[n];
        for (int k = 0; k < n; k++) {
            postordered[k] = order[post[k]];
        }
        return new Result(postordered, denseCount, workCapReached);
    }

    static int[] inverse(int[] permutation) {
        int[] inverse = new int[permutation.length];
        for (int k = 0; k < permutation.length; k++) {
            inverse[permutation[k]] = k;
        }
        return inverse;
    }

    private static int[] naturalOrder(boolean[] dense) {
        int n = dense.length;
        int[] order = new int[n];
        int k = 0;
        for (int v = 0; v < n; v++) {
            if (!dense[v]) {
                order[k++] = v;
            }
        }
        for (int v = 0; v < n; v++) {
            if (dense[v]) {
                order[k++] = v;
            }
        }
        return order;
    }

    /**
     * Returns the minimum degree order (dense nodes last, in increasing number), before postordering, or null if the
     * work exceeds {@code workCap}.
     */
    static int[] minimumDegree(BlockGraph graph, boolean[] dense, long workCap) {
        int n = graph.nodeCount;
        int[] weight = graph.weight;
        // explicit elimination graph without dense nodes: one growable unsorted adjacency list per node
        int[][] adj = new int[n][];
        int[] size = new int[n];
        long[] degree = new long[n];
        LongHeap heap = new LongHeap(n);
        for (int v = 0; v < n; v++) {
            if (dense[v]) {
                continue;
            }
            adj[v] = new int[Math.max(4, graph.degree(v))];
            for (int p = graph.adjStart[v]; p < graph.adjStart[v + 1]; p++) {
                int u = graph.adjacency[p];
                if (!dense[u]) {
                    adj[v][size[v]++] = u;
                    degree[v] += weight[u];
                }
            }
            heap.push(key(degree[v], v));
        }
        boolean[] eliminated = new boolean[n];
        int[] mark = new int[n];
        Arrays.fill(mark, -1);
        int[] order = new int[n];
        int k = 0;
        long work = 0;
        while (!heap.isEmpty()) {
            long top = heap.pop();
            int v = (int) top;
            if (eliminated[v] || top >>> 32 != degree[v]) {
                continue; // stale entry
            }
            eliminated[v] = true;
            order[k++] = v;
            int[] av = adj[v];
            int sv = size[v];
            for (int p = 0; p < sv; p++) {
                int u = av[p];
                work += size[u] + sv;
                if (work > workCap) {
                    return null;
                }
                // remove v from adj(u), then add the other neighbors of v that u does not have yet
                int[] au = adj[u];
                int su = size[u];
                for (int q = 0; q < su; q++) {
                    if (au[q] == v) {
                        au[q] = au[--su];
                        break;
                    }
                }
                degree[u] -= weight[v];
                for (int q = 0; q < su; q++) {
                    mark[au[q]] = u;
                }
                for (int q = 0; q < sv; q++) {
                    int w = av[q];
                    if (w != u && mark[w] != u) {
                        if (su == au.length) {
                            au = Arrays.copyOf(au, 2 * su);
                            adj[u] = au;
                        }
                        au[su++] = w;
                        degree[u] += weight[w];
                    }
                }
                size[u] = su;
                heap.push(key(degree[u], u));
            }
            adj[v] = null;
        }
        for (int v = 0; v < n; v++) {
            if (dense[v]) {
                order[k++] = v;
            }
        }
        return order;
    }

    /** Heap key: degree in the high 32 bits, node in the low 32 bits (smallest degree, then smallest node first). */
    private static long key(long degree, int node) {
        return degree << 32 | node;
    }

    /** Binary min-heap of primitive longs. */
    private static final class LongHeap {

        private long[] values;

        private int size;

        LongHeap(int capacity) {
            values = new long[Math.max(capacity, 4)];
        }

        boolean isEmpty() {
            return size == 0;
        }

        void push(long value) {
            if (size == values.length) {
                values = Arrays.copyOf(values, 2 * size);
            }
            int i = size++;
            while (i > 0) {
                int parent = (i - 1) >>> 1;
                if (values[parent] <= value) {
                    break;
                }
                values[i] = values[parent];
                i = parent;
            }
            values[i] = value;
        }

        long pop() {
            long result = values[0];
            long last = values[--size];
            int i = 0;
            while (true) {
                int child = 2 * i + 1;
                if (child >= size) {
                    break;
                }
                if (child + 1 < size && values[child + 1] < values[child]) {
                    child++;
                }
                if (last <= values[child]) {
                    break;
                }
                values[i] = values[child];
                i = child;
            }
            values[i] = last;
            return result;
        }
    }
}
