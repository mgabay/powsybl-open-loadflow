/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.TreeSet;

import static org.junit.jupiter.api.Assertions.*;

/**
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class MinimumDegreeOrderingTest {

    /** Graph from an edge list, with given weights. */
    static BlockGraph graph(int[] weight, int... edges) {
        int n = weight.length;
        CscMatrix.Builder b = CscMatrix.builder(n);
        List<int[]> list = new ArrayList<>();
        for (int k = 0; k < edges.length; k += 2) {
            list.add(new int[] {edges[k], edges[k + 1]});
        }
        list.sort((x, y) -> x[1] - y[1]);
        for (int[] e : list) {
            b.add(e[0], e[1], 1);
        }
        int[] identity = new int[n];
        Arrays.setAll(identity, i -> i);
        return BlockGraph.of(b.build().pattern(), identity, identity, weight);
    }

    static int[] ones(int n) {
        int[] w = new int[n];
        Arrays.fill(w, 1);
        return w;
    }

    static BlockGraph randomGraph(Random random, int n, double density) {
        List<Integer> edges = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                if (i != j && random.nextDouble() < density) {
                    edges.add(i);
                    edges.add(j);
                }
            }
        }
        int[] w = new int[n];
        for (int i = 0; i < n; i++) {
            w[i] = 1 + random.nextInt(3);
        }
        return graph(w, edges.stream().mapToInt(Integer::intValue).toArray());
    }

    /** Brute-force elimination graph: adjacency sets. */
    static List<TreeSet<Integer>> sets(BlockGraph g) {
        List<TreeSet<Integer>> adj = new ArrayList<>();
        for (int v = 0; v < g.nodeCount; v++) {
            TreeSet<Integer> s = new TreeSet<>();
            for (int p = g.adjStart[v]; p < g.adjStart[v + 1]; p++) {
                s.add(g.adjacency[p]);
            }
            adj.add(s);
        }
        return adj;
    }

    /** Number of off-diagonal factor entries (one triangle) when eliminating in the given order. */
    static long fill(BlockGraph g, int[] order) {
        List<TreeSet<Integer>> adj = sets(g);
        long count = 0;
        for (int v : order) {
            TreeSet<Integer> nb = adj.get(v);
            count += nb.size();
            for (int u : nb) {
                adj.get(u).remove(v);
                for (int w : nb) {
                    if (w != u) {
                        adj.get(u).add(w);
                    }
                }
            }
            adj.set(v, new TreeSet<>());
        }
        return count;
    }

    static void assertPermutation(int[] order, int n) {
        assertEquals(n, order.length);
        boolean[] seen = new boolean[n];
        for (int v : order) {
            assertFalse(seen[v]);
            seen[v] = true;
        }
    }

    @Test
    void graphConstruction() {
        // duplicates, both directions and self loops collapse
        BlockGraph g = graph(new int[] {1, 2, 3}, 0, 0, 1, 0, 0, 1, 1, 0, 2, 2);
        assertEquals(3, g.nodeCount);
        assertArrayEquals(new int[] {0, 1, 2, 2}, g.adjStart);
        assertArrayEquals(new int[] {1, 0}, g.adjacency);
        assertEquals(1, g.degree(0));
        assertEquals(0, g.degree(2));
        assertEquals(2, g.adjacencySize());
    }

    @Test
    void graphOfPairedColumnsAndRows() {
        // 5 columns in nodes {0, 1}, {2}, {3, 4}; rows mapped to nodes through a pairing (rows 0..4 -> 2, 0, 1, 0, 2)
        int[] nodeOfColumn = {0, 0, 1, 2, 2};
        int[] nodeOfRow = {2, 0, 1, 0, 2};
        CscMatrix.Builder b = CscMatrix.builder(5);
        b.add(1, 0, 1); // inside node 0: no self loop
        b.add(2, 0, 1); // nodes 1 and 0
        b.add(2, 1, 1); // nodes 1 and 0 again, from another column: one edge
        b.add(0, 3, 1); // inside node 2
        b.add(3, 4, 1); // nodes 0 and 2, in one triangle only: edge in both directions
        int[] weight = {2, 1, 2};
        BlockGraph g = BlockGraph.of(b.build().pattern(), nodeOfRow, nodeOfColumn, weight);
        assertEquals(3, g.nodeCount);
        assertArrayEquals(new int[] {0, 2, 3, 4}, g.adjStart);
        assertArrayEquals(new int[] {1, 2, 0, 0}, g.adjacency);
        assertSame(weight, g.weight);
        // swapping the row and column mappings gives another graph (edges 0-2 and 1-2, 0-1)
        BlockGraph swapped = BlockGraph.of(b.build().pattern(), nodeOfColumn, nodeOfRow, weight);
        assertArrayEquals(new int[] {1, 2, 0, 2, 0, 1}, swapped.adjacency);
    }

    @Test
    void minimumDegreePropertyAndFill() {
        long seed = 7L;
        Random random = new Random(seed);
        MinimumDegreeOrdering ordering = new MinimumDegreeOrdering();
        for (int trial = 0; trial < 300; trial++) {
            int n = 1 + random.nextInt(25);
            BlockGraph g = randomGraph(random, n, 0.02 + 0.2 * random.nextDouble());
            String context = "seed " + seed + " trial " + trial;
            int[] md = MinimumDegreeOrdering.minimumDegree(g, new boolean[n], Long.MAX_VALUE);
            assertPermutation(md, n);
            // keys beyond small limits, or all keys, kept in the heap rather than in the bitsets: same order
            for (MinimumDegreeOrdering.QueueLimits limits : new MinimumDegreeOrdering.QueueLimits[] {
                new MinimumDegreeOrdering.QueueLimits(1, 1, 0), new MinimumDegreeOrdering.QueueLimits(3, 2, 100),
                new MinimumDegreeOrdering.QueueLimits(8, 8, 2)}) {
                assertArrayEquals(md, MinimumDegreeOrdering.minimumDegree(g, new boolean[n], Long.MAX_VALUE, limits, null), context + " " + limits);
            }
            // each step eliminates a node of minimum weighted degree, then of minimum level (height of the subtree it
            // closes in the elimination tree), then of smallest number
            List<TreeSet<Integer>> adj = sets(g);
            boolean[] done = new boolean[n];
            int[] height = new int[n]; // level each node would get: 1 + largest height of the eliminated nodes coupled with it
            Arrays.fill(height, 1);
            for (int v : md) {
                long best = Long.MAX_VALUE;
                int bestHeight = Integer.MAX_VALUE;
                int bestNode = -1;
                for (int u = 0; u < n; u++) {
                    if (!done[u]) {
                        long d = adj.get(u).stream().mapToLong(w -> g.weight[w]).sum();
                        if (d < best || d == best && height[u] < bestHeight) {
                            best = d;
                            bestHeight = height[u];
                            bestNode = u;
                        }
                    }
                }
                assertEquals(bestNode, v, context);
                done[v] = true;
                TreeSet<Integer> nb = adj.get(v);
                for (int u : nb) {
                    height[u] = Math.max(height[u], height[v] + 1);
                }
                for (int u : nb) {
                    adj.get(u).remove(v);
                    for (int w : nb) {
                        if (w != u) {
                            adj.get(u).add(w);
                        }
                    }
                }
            }
            // the postordered result is a permutation with the same fill, and is deterministic
            BlockOrdering.Result result = ordering.order(g, LuOptions.DEFAULT);
            assertPermutation(result.order(), n);
            assertEquals(fill(g, md), fill(g, result.order()), context);
            assertArrayEquals(result.order(), ordering.order(g, LuOptions.DEFAULT).order(), context);
            assertFalse(result.workCapReached());
            assertEquals(0, result.denseNodeCount());
        }
    }

    @Test
    void filledPatternIsTheEliminationPattern() {
        Random random = new Random(13);
        for (int trial = 0; trial < 200; trial++) {
            int n = 1 + random.nextInt(30);
            BlockGraph g = randomGraph(random, n, 0.02 + 0.2 * random.nextDouble());
            BlockOrdering.Result result = new MinimumDegreeOrdering().order(g, LuOptions.DEFAULT);
            int[] order = result.order();
            int[] position = MinimumDegreeOrdering.inverse(order);
            // brute force: eliminating in the returned (postordered) order, the neighbors of each node are its column
            List<TreeSet<Integer>> adj = sets(g);
            for (int k = 0; k < n; k++) {
                TreeSet<Integer> nb = adj.get(order[k]);
                int[] expected = nb.stream().mapToInt(u -> position[u]).sorted().toArray();
                int[] actual = Arrays.copyOfRange(result.filledColumns(), result.filledColumnStart()[k], result.filledColumnStart()[k + 1]);
                assertArrayEquals(expected, actual, "trial " + trial + " position " + k);
                for (int u : nb) {
                    adj.get(u).remove(order[k]);
                    for (int w : nb) {
                        if (w != u) {
                            adj.get(u).add(w);
                        }
                    }
                }
            }
            // and the recorded parents are those of the elimination tree
            int[] md = MinimumDegreeOrdering.minimumDegree(g, new boolean[n], Long.MAX_VALUE);
            MinimumDegreeOrdering.FilledPattern filled = new MinimumDegreeOrdering.FilledPattern(n, 0);
            MinimumDegreeOrdering.minimumDegree(g, new boolean[n], Long.MAX_VALUE, MinimumDegreeOrdering.DEFAULT_LIMITS, filled);
            int[] mdPosition = MinimumDegreeOrdering.inverse(md);
            assertArrayEquals(EliminationTree.parents(g, md, mdPosition), filled.parents(mdPosition));
        }
    }

    @Test
    void noFilledPatternWithDenseNodesOrWorkCap() {
        int n = 41;
        int[] edges = new int[2 * (n - 1)];
        for (int i = 1; i < n; i++) {
            edges[2 * i - 2] = 0;
            edges[2 * i - 1] = i;
        }
        BlockGraph star = graph(ones(n), edges);
        assertNull(new MinimumDegreeOrdering().order(star, LuOptions.builder().denseNodeFactor(1).build()).filledColumns());
        assertNotNull(new MinimumDegreeOrdering().order(star, LuOptions.DEFAULT).filledColumns());
        assertNull(new MinimumDegreeOrdering().order(star, LuOptions.builder().orderingWorkCapFactor(0.01).build()).filledColumns());
    }

    @Test
    void graphOfRandomPatternsMatchesBruteForce() {
        Random random = new Random(17);
        for (int trial = 0; trial < 200; trial++) {
            int n = 1 + random.nextInt(30);
            int nodes = 1 + random.nextInt(n);
            int[] nodeOfRow = new int[n];
            int[] nodeOfColumn = new int[n];
            for (int k = 0; k < n; k++) {
                nodeOfRow[k] = random.nextInt(nodes);
                nodeOfColumn[k] = random.nextInt(nodes);
            }
            CscMatrix.Builder b = CscMatrix.builder(n);
            List<TreeSet<Integer>> expected = new ArrayList<>();
            for (int v = 0; v < nodes; v++) {
                expected.add(new TreeSet<>());
            }
            for (int j = 0; j < n; j++) {
                for (int i = 0; i < n; i++) {
                    if (random.nextDouble() < 0.15) {
                        b.add(i, j, 1);
                        int r = nodeOfRow[i];
                        int c = nodeOfColumn[j];
                        if (r != c) {
                            expected.get(r).add(c);
                            expected.get(c).add(r);
                        }
                    }
                }
            }
            BlockGraph g = BlockGraph.of(b.build().pattern(), nodeOfRow, nodeOfColumn, ones(nodes));
            for (int v = 0; v < nodes; v++) {
                int[] actual = Arrays.copyOfRange(g.adjacency, g.adjStart[v], g.adjStart[v + 1]);
                assertArrayEquals(expected.get(v).stream().mapToInt(Integer::intValue).toArray(), actual, "trial " + trial + " node " + v);
            }
        }
    }

    @Test
    void relabel() {
        // path 0 - 1 - 2 renumbered 0 -> 2, 1 -> 0, 2 -> 1: edges 2 - 0 - 1
        BlockGraph g = graph(ones(3), 0, 1, 1, 2);
        int[] weight = {5, 6, 7};
        BlockGraph r = g.relabel(new int[] {2, 0, 1}, weight);
        assertArrayEquals(new int[] {0, 2, 3, 4}, r.adjStart);
        assertArrayEquals(new int[] {1, 2, 0, 0}, r.adjacency);
        assertSame(weight, r.weight);
    }

    @Test
    void postorderedTreeHasContiguousSubtrees() {
        Random random = new Random(11);
        for (int trial = 0; trial < 100; trial++) {
            int n = 1 + random.nextInt(30);
            BlockGraph g = randomGraph(random, n, 0.1);
            int[] order = new MinimumDegreeOrdering().order(g, LuOptions.DEFAULT).order();
            int[] parent = EliminationTree.parents(g, order, MinimumDegreeOrdering.inverse(order));
            // in a postorder each parent follows its children and the descendants of k are k - size + 1 .. k
            int[] subtreeSize = new int[n];
            for (int k = 0; k < n; k++) {
                subtreeSize[k]++;
                if (parent[k] != -1) {
                    assertTrue(parent[k] > k);
                    subtreeSize[parent[k]] += subtreeSize[k];
                }
            }
            for (int k = 0; k < n; k++) {
                for (int d = k - subtreeSize[k] + 1; d < k; d++) {
                    int a = d;
                    while (a != -1 && a < k) {
                        a = parent[a];
                    }
                    assertEquals(k, a, "node " + d + " must descend from " + k);
                }
            }
        }
    }

    @Test
    void eliminationTreeMatchesBruteForce() {
        Random random = new Random(3);
        for (int trial = 0; trial < 200; trial++) {
            int n = 1 + random.nextInt(20);
            BlockGraph g = randomGraph(random, n, 0.15);
            int[] order = new int[n];
            Arrays.setAll(order, i -> n - 1 - i);
            int[] position = MinimumDegreeOrdering.inverse(order);
            int[] parent = EliminationTree.parents(g, order, position);
            // brute force: parent = first later node (by position) adjacent in the elimination graph
            List<TreeSet<Integer>> adj = sets(g);
            for (int k = 0; k < n; k++) {
                int v = order[k];
                int expected = adj.get(v).stream().mapToInt(u -> position[u]).min().orElse(-1);
                assertEquals(expected, parent[k]);
                TreeSet<Integer> nb = adj.get(v);
                for (int u : nb) {
                    adj.get(u).remove(v);
                    for (int w : nb) {
                        if (w != u) {
                            adj.get(u).add(w);
                        }
                    }
                }
            }
        }
    }

    @Test
    void denseNodeOrderedLast() {
        // star: center 0 linked to 40 leaves; with factor 1 the threshold is max(16, sqrt(41)) = 16 < 40
        int n = 41;
        int[] edges = new int[2 * (n - 1)];
        for (int i = 1; i < n; i++) {
            edges[2 * i - 2] = 0;
            edges[2 * i - 1] = i;
        }
        BlockGraph g = graph(ones(n), edges);
        LuOptions options = LuOptions.builder().denseNodeFactor(1).build();
        BlockOrdering.Result result = new MinimumDegreeOrdering().order(g, options);
        assertEquals(1, result.denseNodeCount());
        assertEquals(0, result.order()[n - 1]);
        assertPermutation(result.order(), n);
        // with the default threshold (max(16, 64)) the center is not dense: minimum degree eliminates the leaves until
        // the center ties with the last leaf; the leaf has the smaller level (1, the center would get 2) and goes first
        BlockOrdering.Result defaultResult = new MinimumDegreeOrdering().order(g, LuOptions.DEFAULT);
        assertEquals(0, defaultResult.denseNodeCount());
        int[] md = MinimumDegreeOrdering.minimumDegree(g, new boolean[n], Long.MAX_VALUE);
        assertEquals(n - 1, md[n - 2]);
        assertEquals(0, md[n - 1]);
    }

    @Test
    void workCapGivesNaturalOrder() {
        // a 6x6 grid needs more work than 0.01 times its adjacency size
        int side = 6;
        List<Integer> edges = new ArrayList<>();
        for (int i = 0; i < side; i++) {
            for (int j = 0; j < side; j++) {
                int v = i * side + j;
                if (j + 1 < side) {
                    edges.add(v);
                    edges.add(v + 1);
                }
                if (i + 1 < side) {
                    edges.add(v);
                    edges.add(v + side);
                }
            }
        }
        BlockGraph g = graph(ones(side * side), edges.stream().mapToInt(Integer::intValue).toArray());
        BlockOrdering.Result result = new MinimumDegreeOrdering().order(g, LuOptions.builder().orderingWorkCapFactor(0.01).build());
        assertTrue(result.workCapReached());
        assertPermutation(result.order(), side * side);
        // natural order of a grid: postorder of its tree (a path) is the natural order itself
        for (int k = 0; k < side * side; k++) {
            assertEquals(k, result.order()[k]);
        }
        assertFalse(new MinimumDegreeOrdering().order(g, LuOptions.DEFAULT).workCapReached());
    }

    @Test
    void emptyGraph() {
        BlockOrdering.Result result = new MinimumDegreeOrdering().order(graph(new int[0]), LuOptions.DEFAULT);
        assertEquals(0, result.order().length);
    }
}
