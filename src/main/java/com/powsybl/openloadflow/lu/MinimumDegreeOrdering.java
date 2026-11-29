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
 *     <li>Without dense nodes, the neighbors of each node when it is eliminated are exactly the pattern of its factor
 *     column: they are recorded and returned in the final numbering ({@link BlockOrdering.Result#filledColumns()}), so
 *     that the analysis does not recompute the symbolic factorization (on RTE 6515, about a quarter of the analysis
 *     time).</li>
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
        // without dense nodes, the neighbors of each node when it is eliminated are the complete pattern of its factor
        // column: record them, which gives the elimination tree and spares the symbolic factorization
        FilledPattern filled = denseCount == 0 ? new FilledPattern(n, graph.adjacencySize()) : null;
        int[] order = minimumDegree(graph, dense, workCap, BUCKET_DEGREE_LIMIT, filled);
        boolean workCapReached = order == null;
        if (workCapReached) {
            order = naturalOrder(dense);
            filled = null;
        }
        int[] position = inverse(order);
        int[] parent = filled != null ? filled.parents(position) : EliminationTree.parents(graph, order, position);
        int[] post = EliminationTree.postorder(parent);
        int[] postordered = new int[n];
        for (int k = 0; k < n; k++) {
            postordered[k] = order[post[k]];
        }
        if (filled == null) {
            return new Result(postordered, denseCount, workCapReached);
        }
        // the postorder renumbers the filled graph without changing it: map the recorded columns to the final positions
        int[] finalPosition = inverse(postordered);
        int[] columnStart = new int[n + 1];
        int[] columns = new int[filled.start[n]];
        int size = 0;
        for (int k = 0; k < n; k++) {
            int mdPosition = post[k];
            for (int p = filled.start[mdPosition]; p < filled.start[mdPosition + 1]; p++) {
                columns[size++] = finalPosition[filled.nodes[p]];
            }
            Arrays.sort(columns, columnStart[k], size);
            columnStart[k + 1] = size;
        }
        return new Result(postordered, denseCount, false, columnStart, columns);
    }

    /**
     * Neighbors of each node in the elimination graph when it is eliminated, in elimination order: the strict lower
     * pattern of the factor (in node numbers).
     */
    static final class FilledPattern {

        /** Start of the neighbors of the node eliminated at each position, {@code n + 1} values. */
        final int[] start;

        private int[] nodes;

        private int count;

        FilledPattern(int n, int capacity) {
            start = new int[n + 1];
            nodes = new int[Math.max(16, capacity)];
        }

        void add(int position, int[] neighbors, int size) {
            if (count + size > nodes.length) {
                nodes = Arrays.copyOf(nodes, Math.max(2 * nodes.length, count + size));
            }
            System.arraycopy(neighbors, 0, nodes, count, size);
            count += size;
            start[position + 1] = count;
        }

        /**
         * Returns the elimination tree (parent of each position, -1 for roots): the parent of a node is its neighbor
         * eliminated first.
         */
        int[] parents(int[] position) {
            int n = start.length - 1;
            int[] parent = new int[n];
            for (int k = 0; k < n; k++) {
                int first = -1;
                for (int p = start[k]; p < start[k + 1]; p++) {
                    int pos = position[nodes[p]];
                    if (first == -1 || pos < first) {
                        first = pos;
                    }
                }
                parent[k] = first;
            }
            return parent;
        }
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
     * Degrees below this value are kept in bitset buckets, larger ones in a heap (see {@link DegreeQueue}). Exact
     * minimum degree on power grids stays far below (RTE 6515: largest column count 31).
     */
    static final int BUCKET_DEGREE_LIMIT = 256;

    /**
     * Returns the minimum degree order (dense nodes last, in increasing number), before postordering, or null if the
     * work exceeds {@code workCap}.
     */
    static int[] minimumDegree(BlockGraph graph, boolean[] dense, long workCap) {
        return minimumDegree(graph, dense, workCap, BUCKET_DEGREE_LIMIT, null);
    }

    /**
     * {@link #minimumDegree(BlockGraph, boolean[], long)} with a given bucket degree limit (tests exercise the heap of
     * large degrees with a small limit; the order does not depend on it), recording the neighbors of each eliminated
     * node in {@code filled} if not null.
     */
    static int[] minimumDegree(BlockGraph graph, boolean[] dense, long workCap, int bucketDegreeLimit, FilledPattern filled) {
        int n = graph.nodeCount;
        int[] weight = graph.weight;
        // explicit elimination graph without dense nodes: one growable unsorted adjacency list per node
        int[][] adj = new int[n][];
        int[] size = new int[n];
        long[] degree = new long[n];
        DegreeQueue queue = new DegreeQueue(n, bucketDegreeLimit, degree);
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
            queue.add(v);
        }
        int[] mark = new int[n];
        Arrays.fill(mark, -1);
        int[] order = new int[n];
        int k = 0;
        long work = 0;
        int v;
        while ((v = queue.pollMin()) >= 0) {
            int[] av = adj[v];
            int sv = size[v];
            if (filled != null) {
                filled.add(k, av, sv);
            }
            order[k++] = v;
            for (int p = 0; p < sv; p++) {
                int u = av[p];
                work += size[u] + sv;
                if (work > workCap) {
                    return null;
                }
                queue.remove(u);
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
                queue.add(u);
            }
            adj[v] = null;
        }
        for (int u = 0; u < n; u++) {
            if (dense[u]) {
                order[k++] = u;
            }
        }
        return order;
    }

    /** Heap key: degree in the high 32 bits, node in the low 32 bits (smallest degree, then smallest node first). */
    private static long key(long degree, int node) {
        return degree << 32 | node;
    }

    /**
     * Set of the nodes still to eliminate, giving the node of smallest degree, smallest number first.
     * <p>
     * Nodes of degree below a limit are kept in one bitset per degree, two-level (one bit per node, and one summary
     * bit per non-zero word), allocated at first use: insertion and removal are a few bit operations, and the smallest
     * node of a degree is found with two trailing-zero counts. A binary heap with keys {@code (degree, node)}, measured
     * twice as slow on RTE 6515 because of unpredictable branches, would cost as much as the elimination itself. Nodes
     * of larger degree go to such a heap, with lazy deletion (entries whose degree is no longer the node's are skipped),
     * which bounds the memory of the bitsets to {@code limit * n / 8} bytes whatever the graph.
     */
    private static final class DegreeQueue {

        private final int limit;

        /** Current degree of each node, owned by the caller; read when a node is added, removed or polled. */
        private final long[] degree;

        private final int words;

        private final long[][] bits;

        private final long[][] summary;

        private final int[] count;

        /** No bucket below this degree holds a node. */
        private int minDegree;

        private final boolean[] inHeap;

        private final LongHeap heap;

        DegreeQueue(int n, int limit, long[] degree) {
            this.limit = limit;
            this.degree = degree;
            words = (n + 63) >>> 6;
            bits = new long[limit][];
            summary = new long[limit][];
            count = new int[limit];
            minDegree = limit;
            inHeap = new boolean[n];
            heap = new LongHeap(16);
        }

        /** Adds a node with its current degree. */
        void add(int v) {
            long d = degree[v];
            if (d >= limit) {
                heap.push(key(d, v));
                inHeap[v] = true;
                return;
            }
            int b = (int) d;
            if (bits[b] == null) {
                bits[b] = new long[words];
                summary[b] = new long[(words + 63) >>> 6];
            }
            int w = v >>> 6;
            if (bits[b][w] == 0) {
                summary[b][w >>> 6] |= 1L << w;
            }
            bits[b][w] |= 1L << v;
            count[b]++;
            minDegree = Math.min(minDegree, b);
        }

        /** Removes a node, before its degree changes. */
        void remove(int v) {
            if (inHeap[v]) {
                inHeap[v] = false; // its heap entries are now stale
                return;
            }
            int b = (int) degree[v];
            int w = v >>> 6;
            bits[b][w] &= ~(1L << v);
            if (bits[b][w] == 0) {
                summary[b][w >>> 6] &= ~(1L << w);
            }
            count[b]--;
        }

        /** Removes and returns the node of smallest degree (smallest number first), -1 if empty. */
        int pollMin() {
            while (minDegree < limit && count[minDegree] == 0) {
                minDegree++;
            }
            if (minDegree < limit) {
                long[] s = summary[minDegree];
                int sw = 0;
                while (s[sw] == 0) {
                    sw++;
                }
                int w = (sw << 6) + Long.numberOfTrailingZeros(s[sw]);
                int v = (w << 6) + Long.numberOfTrailingZeros(bits[minDegree][w]);
                remove(v);
                return v;
            }
            while (!heap.isEmpty()) {
                long top = heap.pop();
                int v = (int) top;
                if (inHeap[v] && top >>> 32 == degree[v]) {
                    inHeap[v] = false;
                    return v;
                }
            }
            return -1;
        }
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
