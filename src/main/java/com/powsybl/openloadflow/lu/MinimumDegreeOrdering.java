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
 *     kernel blocks it couples with). Ties are broken by the smallest level in the elimination tree, then by the
 *     smallest node number, so that the order only depends on the graph (see
 *     {@link #minimumDegree(BlockGraph, boolean[], long, QueueLimits, FilledPattern)}).</li>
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
        int[] order = minimumDegree(graph, dense, workCap, DEFAULT_LIMITS, filled);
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

    /** Default limits of the bitset buckets of {@link EliminationQueue} (degree, level, number of bitsets). */
    static final QueueLimits DEFAULT_LIMITS = new QueueLimits(128, 128, 1024);

    /**
     * Limits of the bitset buckets of {@link EliminationQueue}: keys with a degree or a level beyond them, or beyond the
     * number of bitsets, go to the heap. The order does not depend on them (tests use small limits).
     */
    record QueueLimits(int degree, int level, int bitsets) {
    }

    /**
     * Returns the minimum degree order (dense nodes last, in increasing number), before postordering, or null if the
     * work exceeds {@code workCap}.
     */
    static int[] minimumDegree(BlockGraph graph, boolean[] dense, long workCap) {
        return minimumDegree(graph, dense, workCap, DEFAULT_LIMITS, null);
    }

    /**
     * {@link #minimumDegree(BlockGraph, boolean[], long)} with given queue limits, recording the neighbors of each
     * eliminated node in {@code filled} if not null.
     * <p>
     * Ties of minimum degree are broken by the smallest level, the height of the subtree the node would close in the
     * elimination tree (1 + the largest level of the eliminated nodes it was coupled with), then by the smallest node
     * number (P4 of the design, the "minimum level" rule of A. Gomez and L. G. Franquelo, IEEE Trans. Power Systems
     * 3(1), 1988). On the RTE 6515 and 1888 Jacobians it lowers the elimination tree (84 to 70, 45 to 37 blocks) at
     * the same fill (+0.2% and +0.8% factor blocks), and the backward error of the unrefined solves by 5 to 50 times
     * on all the dumped classes (worst 3.8e-13 to 5.3e-14), with smaller growth (largest scaled |L| 630 to 256).
     */
    static int[] minimumDegree(BlockGraph graph, boolean[] dense, long workCap, QueueLimits limits, FilledPattern filled) {
        int n = graph.nodeCount;
        int[] weight = graph.weight;
        // explicit elimination graph without dense nodes: one growable unsorted adjacency list per node
        int[][] adj = new int[n][];
        int[] size = new int[n];
        int[] degree = new int[n];
        int[] level = new int[n]; // largest level of the eliminated nodes coupled with each node
        long totalWeight = 0;
        for (int w : weight) {
            totalWeight += w;
        }
        EliminationQueue queue = new EliminationQueue(n, limits, degree, level, totalWeight);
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
            int levelOfV = level[v] + 1;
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
                level[u] = Math.max(level[u], levelOfV);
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

    /**
     * Set of the nodes still to eliminate, giving the node of smallest key {@code (degree, level)}, smallest number
     * first. The keys are read from the caller's arrays when a node is added, removed or polled: a node is removed
     * before its key changes and added again after.
     * <p>
     * Small keys are kept in one bitset per key, two-level (one bit per node, and one summary bit per non-zero word),
     * allocated at first use, plus an occupancy bitset over the keys: insertion and removal are a few bit operations,
     * and the smallest node of the smallest key is found with trailing-zero counts. A binary heap, measured twice as
     * slow on RTE 6515 because of unpredictable branches, would cost as much as the elimination itself. The other keys
     * (degree or level beyond the limits, or no bitset left) go to such a heap of {@code (key, node)} entries with lazy
     * deletion (an entry whose key is no longer its node's is skipped), which bounds the memory of the bitsets to
     * {@code limits.bitsets() * n / 8} bytes whatever the graph. The smallest node is the smaller of both.
     */
    private static final class EliminationQueue {

        private final int degreeLimit;

        private final int levelLimit;

        private int bitsetsLeft;

        private final int[] degree;

        private final int[] level;

        private final int words;

        /** Bitsets and their summaries by bucket index {@code degree * levelLimit + level}, allocated at first use. */
        private final long[][] bits;

        private final long[][] summary;

        private final int[] count;

        /** Non-empty buckets. */
        private final long[] occupied;

        /** No bucket below this index holds a node. */
        private int minBucket;

        /** Key of the heap entry of each node that is in the heap, -1 for nodes in a bucket or not in the set. */
        private final long[] heapKey;

        private final NodeHeap heap = new NodeHeap();

        EliminationQueue(int n, QueueLimits limits, int[] degree, int[] level, long totalWeight) {
            // no key exceeds the total weight (degree) or n (level): small graphs get small bucket arrays
            this.degreeLimit = (int) Math.min(limits.degree(), totalWeight + 1);
            this.levelLimit = Math.min(limits.level(), n + 1);
            this.bitsetsLeft = limits.bitsets();
            this.degree = degree;
            this.level = level;
            words = (n + 63) >>> 6;
            int buckets = degreeLimit * levelLimit;
            bits = new long[buckets][];
            summary = new long[buckets][];
            count = new int[buckets];
            occupied = new long[(buckets + 63) >>> 6];
            minBucket = buckets;
            heapKey = new long[n];
            Arrays.fill(heapKey, -1);
        }

        private static long key(int degree, int level) {
            return (long) degree << 32 | level;
        }

        /** Bucket index of a node's key, or -1 if the key is kept in the heap. */
        private int bucketOf(int v) {
            int d = degree[v];
            int l = level[v];
            if (d >= degreeLimit || l >= levelLimit) {
                return -1;
            }
            int b = d * levelLimit + l;
            if (bits[b] == null) {
                if (bitsetsLeft == 0) {
                    return -1;
                }
                bitsetsLeft--;
                bits[b] = new long[words];
                summary[b] = new long[(words + 63) >>> 6];
            }
            return b;
        }

        /** Adds a node with its current key. */
        void add(int v) {
            int b = bucketOf(v);
            if (b < 0) {
                long k = key(degree[v], level[v]);
                heapKey[v] = k;
                heap.push(k, v);
                return;
            }
            int w = v >>> 6;
            if (bits[b][w] == 0) {
                summary[b][w >>> 6] |= 1L << w;
            }
            bits[b][w] |= 1L << v;
            if (count[b]++ == 0) {
                occupied[b >>> 6] |= 1L << b;
            }
            minBucket = Math.min(minBucket, b);
        }

        /** Removes a node, before its key changes. */
        void remove(int v) {
            if (heapKey[v] >= 0) {
                heapKey[v] = -1; // its heap entries are now stale
                return;
            }
            int b = degree[v] * levelLimit + level[v];
            int w = v >>> 6;
            bits[b][w] &= ~(1L << v);
            if (bits[b][w] == 0) {
                summary[b][w >>> 6] &= ~(1L << w);
            }
            if (--count[b] == 0) {
                occupied[b >>> 6] &= ~(1L << b);
            }
        }

        /** Removes and returns the node of smallest key (smallest number first), -1 if empty. */
        int pollMin() {
            // smallest non-empty bucket and its smallest node
            int bucket = -1;
            int node = -1;
            for (int ow = minBucket >>> 6; ow < occupied.length; ow++) {
                long word = ow == minBucket >>> 6 ? occupied[ow] & (-1L << minBucket) : occupied[ow];
                if (word != 0) {
                    bucket = (ow << 6) + Long.numberOfTrailingZeros(word);
                    long[] s = summary[bucket];
                    int sw = 0;
                    while (s[sw] == 0) {
                        sw++;
                    }
                    int w = (sw << 6) + Long.numberOfTrailingZeros(s[sw]);
                    node = (w << 6) + Long.numberOfTrailingZeros(bits[bucket][w]);
                    break;
                }
            }
            minBucket = bucket < 0 ? count.length : bucket;
            // smallest valid heap entry
            while (!heap.isEmpty() && heap.topKey() != heapKey[heap.topNode()]) {
                heap.pop();
            }
            if (!heap.isEmpty()) {
                long k = heap.topKey();
                int v = heap.topNode();
                boolean heapFirst = bucket < 0 || k < key(bucket / levelLimit, bucket % levelLimit)
                        || k == key(bucket / levelLimit, bucket % levelLimit) && v < node;
                if (heapFirst) {
                    heap.pop();
                    heapKey[v] = -1;
                    return v;
                }
            }
            if (node >= 0) {
                remove(node);
            }
            return node;
        }
    }

    /** Binary min-heap of {@code (key, node)} entries, ordered by key then node. */
    private static final class NodeHeap {

        private long[] keys = new long[16];

        private int[] nodes = new int[16];

        private int size;

        boolean isEmpty() {
            return size == 0;
        }

        long topKey() {
            return keys[0];
        }

        int topNode() {
            return nodes[0];
        }

        private boolean less(long k1, int n1, long k2, int n2) {
            return k1 < k2 || k1 == k2 && n1 < n2;
        }

        void push(long key, int node) {
            if (size == keys.length) {
                keys = Arrays.copyOf(keys, 2 * size);
                nodes = Arrays.copyOf(nodes, 2 * size);
            }
            int i = size++;
            while (i > 0) {
                int parent = (i - 1) >>> 1;
                if (!less(key, node, keys[parent], nodes[parent])) {
                    break;
                }
                keys[i] = keys[parent];
                nodes[i] = nodes[parent];
                i = parent;
            }
            keys[i] = key;
            nodes[i] = node;
        }

        void pop() {
            long key = keys[--size];
            int node = nodes[size];
            int i = 0;
            while (true) {
                int child = 2 * i + 1;
                if (child >= size) {
                    break;
                }
                if (child + 1 < size && less(keys[child + 1], nodes[child + 1], keys[child], nodes[child])) {
                    child++;
                }
                if (!less(keys[child], nodes[child], key, node)) {
                    break;
                }
                keys[i] = keys[child];
                nodes[i] = nodes[child];
                i = child;
            }
            keys[i] = key;
            nodes[i] = node;
        }
    }
}
