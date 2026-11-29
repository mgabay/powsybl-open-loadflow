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

import static org.junit.jupiter.api.Assertions.*;

/**
 * Maximum product matching ({@link WeightedMatching}) against brute force, the generic analysis with values (pairing
 * computed from them) and supervariable blocks.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class WeightedMatchingTest {

    /** Largest product of a perfect matching, by enumeration of the permutations (0 if none). */
    private static double bestProduct(double[][] d) {
        int n = d.length;
        int[] p = new int[n];
        Arrays.setAll(p, i -> i);
        double[] best = {0};
        permute(d, p, 0, best);
        return best[0];
    }

    private static void permute(double[][] d, int[] p, int k, double[] best) {
        int n = p.length;
        if (k == n) {
            double product = 1;
            for (int j = 0; j < n; j++) {
                product *= Math.abs(d[p[j]][j]);
            }
            best[0] = Math.max(best[0], product);
            return;
        }
        for (int i = k; i < n; i++) {
            int t = p[k];
            p[k] = p[i];
            p[i] = t;
            permute(d, p, k + 1, best);
            p[i] = p[k];
            p[k] = t;
        }
    }

    @Test
    void maximumProductAgainstBruteForce() {
        Random random = new Random(21);
        for (int trial = 0; trial < 300; trial++) {
            int n = 1 + random.nextInt(7);
            double[][] d = new double[n][n];
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    if (random.nextDouble() < 0.5) {
                        d[i][j] = Math.scalb(random.nextGaussian(), random.nextInt(40) - 20);
                    }
                }
            }
            double best = bestProduct(d);
            CscMatrix m = LuFactorizationTest.matrix(d);
            int[] rowOfCol = new int[n];
            Arrays.fill(rowOfCol, -1);
            int unmatched = WeightedMatching.complete(m.pattern(), m.values(), rowOfCol);
            if (best == 0) {
                // no matching on non-zero entries: only the structural diagonal entries (kept by matrix()) can help
                continue;
            }
            assertEquals(0, unmatched, "trial " + trial);
            double product = 1;
            boolean[] taken = new boolean[n];
            for (int j = 0; j < n; j++) {
                assertFalse(taken[rowOfCol[j]], "trial " + trial);
                taken[rowOfCol[j]] = true;
                product *= Math.abs(d[rowOfCol[j]][j]);
            }
            assertEquals(1, product / best, 1e-12, "trial " + trial);
        }
    }

    @Test
    void callerPairsAreKeptAndDeficiencyCounted() {
        // [0 2 1; 3 0 0; 0 1 4]: best product 3 * 2 * 4 with columns (0 -> 1, 1 -> 0, 2 -> 2)
        double[][] d = {{0, 2, 1}, {3, 0, 0}, {0, 1, 4}};
        CscMatrix m = LuFactorizationTest.matrix(d);
        int[] free = {-1, -1, -1};
        assertEquals(0, WeightedMatching.complete(m.pattern(), m.values(), free));
        assertArrayEquals(new int[] {1, 0, 2}, free);
        // column 2 paired with row 0 by the caller: columns 0 and 1 take rows 1 and 2
        int[] withPair = {-1, -1, 0};
        assertEquals(0, WeightedMatching.complete(m.pattern(), m.values(), withPair));
        assertArrayEquals(new int[] {1, 2, 0}, withPair);
        // columns 1 and 2 paired with rows 2 and 1: column 0 only has the structural zero of row 0 left, used as a last
        // resort (the matrix is then singular, which the factorization reports)
        int[] two = {-1, 2, 1};
        assertEquals(0, WeightedMatching.complete(m.pattern(), m.values(), two));
        assertEquals(0, two[0]);
        // without any entry left in a free row: unmatched
        int[] blocked = {-1, 1};
        assertEquals(1, WeightedMatching.complete(PairingTest.pattern(2, 1, 0, 0, 1), new double[] {1, 1}, blocked));
    }

    /** The matrix with its columns permuted: column j of the result is column perm[j] of the input. */
    private static double[][] permuteColumns(double[][] d, int[] perm) {
        int n = d.length;
        double[][] p = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                p[i][j] = d[i][perm[j]];
            }
        }
        return p;
    }

    private static void assertAccurate(LuAnalysis a, CscMatrix m, double[][] dense, String context) {
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), m.values());
            Random random = new Random(1);
            for (boolean transposed : new boolean[] {false, true}) {
                double[] b = new double[dense.length];
                for (int i = 0; i < b.length; i++) {
                    b[i] = random.nextGaussian();
                }
                double[] x = b.clone();
                if (transposed) {
                    f.solveTransposed(x);
                } else {
                    f.solve(x);
                }
                double berr = Accuracy.backwardError(dense, x, b, transposed);
                assertTrue(berr <= 1e-12, context + " transposed " + transposed + " berr " + berr);
            }
        }
    }

    @Test
    void randomMatricesWithoutPairingAreSolvedToR41() {
        // block diagonally dominant random systems with their columns scrambled: no usable structural diagonal
        Random random = new Random(22);
        for (int trial = 0; trial < 100; trial++) {
            RandomSystems.Case c = RandomSystems.generate(random, RandomSystems.Params.DEFAULT.withMaxItems(1 + random.nextInt(30)));
            double[][] dense = permuteColumns(c.matrix().toDense(), RandomSystems.permutation(random, c.matrix().size()));
            CscMatrix m = LuFactorizationTest.matrix(dense);
            int n = dense.length;
            LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.none(n), LuOptions.DEFAULT, m.values());
            assertAccurate(a, m, dense, "trial " + trial);
            // deterministic
            LuAnalysis again = LuAnalysis.analyze(m.pattern(), BlockStructure.none(n), LuOptions.DEFAULT, m.values());
            assertArrayEquals(a.rowOfSlot, again.rowOfSlot);
            assertArrayEquals(a.columnOfSlot, again.columnOfSlot);
        }
    }

    @Test
    void permutedJacobianRecoversItsBusPairsAndBlocks() {
        // AC Jacobian with scrambled columns (as a vectorized equation layout): the matching pairs each variable with
        // an equation of its own bus, and supervariables group the two unknowns of each bus into a 2x2 block
        int buses = 50;
        Random random = new Random(23);
        SyntheticGrids.Grid grid = SyntheticGrids.randomGrid(random, buses, 15);
        double[][] jacobian = SyntheticGrids.acJacobian(grid, random, 0.5, 1, new boolean[buses]);
        int[] perm = RandomSystems.permutation(random, 2 * buses);
        double[][] dense = permuteColumns(jacobian, perm);
        // non-zeros only (the test helper keeps the diagonal, which would couple unrelated buses here)
        int n = 2 * buses;
        CscMatrix.Builder builder = CscMatrix.builder(n);
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < n; i++) {
                if (dense[i][j] != 0) {
                    builder.add(i, j, dense[i][j]);
                }
            }
        }
        CscMatrix m = builder.build();
        LuAnalysis plain = LuAnalysis.analyze(m.pattern(), BlockStructure.none(n), LuOptions.DEFAULT, m.values());
        assertEquals(1, plain.kernelBlockSize());
        int sameBus = 0;
        for (int slot = 0; slot < n; slot++) {
            sameBus += plain.rowOfSlot[slot] / 2 == perm[plain.columnOfSlot[slot]] / 2 ? 1 : 0;
        }
        assertEquals(n, sameBus);
        assertAccurate(plain, m, dense, "matching");
        LuAnalysis grouped = LuAnalysis.analyze(m.pattern(), BlockStructure.none(n), LuOptions.builder().supervariables(true).build(), m.values());
        assertEquals(2, grouped.kernelBlockSize());
        // every bus but the slack (whose reference row couples it with a neighbour only) is one 2x2 block
        assertTrue(grouped.blockCount() <= buses + 1, "blocks " + grouped.blockCount());
        assertAccurate(grouped, m, dense, "supervariables");
        // without values: a maximum transversal, still a valid (structural) pairing
        LuAnalysis structural = LuAnalysis.analyze(m.pattern(), BlockStructure.none(n), LuOptions.DEFAULT);
        assertEquals(n, structural.size());
    }

    @Test
    void errors() {
        // rows 0 and 1 only: structurally singular whatever the values
        CscPattern noRow2 = PairingTest.pattern(3, 0, 0, 1, 0, 0, 1, 1, 1, 0, 2, 1, 2);
        assertThrows(StructurallySingularException.class,
                () -> LuAnalysis.analyze(noRow2, BlockStructure.none(3), LuOptions.DEFAULT, new double[6]));
        CscMatrix m = LuFactorizationTest.matrix(new double[][] {{1, 1}, {0, 2}});
        assertThrows(IllegalArgumentException.class, () -> LuAnalysis.analyze(m.pattern(), BlockStructure.none(2), LuOptions.DEFAULT, new double[1]));
        assertThrows(NullPointerException.class, () -> LuAnalysis.analyze(m.pattern(), BlockStructure.none(2), LuOptions.DEFAULT, null));
    }

    @Test
    void nonFiniteValuesAndTies() {
        // a non-finite entry costs as a structural zero: the other entries still decide, the matching stays perfect
        for (double bad : new double[] {Double.POSITIVE_INFINITY, Double.NaN}) {
            double[][] d = {{1, bad}, {4, 2}};
            CscMatrix m = LuFactorizationTest.matrix(d);
            int[] rows = {-1, -1};
            assertEquals(0, WeightedMatching.complete(m.pattern(), m.values(), rows));
            assertArrayEquals(new int[] {0, 1}, rows, "bad value " + bad);
        }
        // equal magnitudes: the diagonal is kept
        CscMatrix ties = LuFactorizationTest.matrix(new double[][] {{1, 1, 0}, {1, 1, 1}, {0, 1, 1}});
        int[] rows = {-1, -1, -1};
        assertEquals(0, WeightedMatching.complete(ties.pattern(), ties.values(), rows));
        assertArrayEquals(new int[] {0, 1, 2}, rows);
    }

    @Test
    void supervariablesGroupOnlyIndistinguishableSingleItems() {
        // items 0 and 1 coupled with each other and with item 2 only: grouped; items 2 and 3 (a caller item of size
        // 2: columns 3, 4) and item 4 (column 5) differ
        int[][] couplings = {{0, 1}, {0, 2}, {1, 2}, {2, 3}, {3, 5}, {4, 5}, {3, 4}};
        List<Integer> entries = new ArrayList<>();
        for (int k = 0; k < 6; k++) {
            entries.add(k);
            entries.add(k);
        }
        for (int[] c : couplings) {
            entries.add(c[0]);
            entries.add(c[1]);
            entries.add(c[1]);
            entries.add(c[0]);
        }
        CscPattern p = PairingTest.pattern(6, entries.stream().mapToInt(Integer::intValue).toArray());
        int[] diagonal = {0, 1, 2, 3, 4, 5};
        BlockStructure grouped = Supervariables.group(p, diagonal, BlockStructure.of(new int[] {-1, -1, -1, -1, -1, -1}, new int[] {0, 1, 2, 3, 3, 5}));
        assertEquals(grouped.item(0), grouped.item(1));
        assertNotEquals(grouped.item(0), grouped.item(2));
        assertEquals(grouped.item(3), grouped.item(4));
        assertNotEquals(grouped.item(2), grouped.item(5));
        assertEquals(4, grouped.itemCount());
        assertEquals(1, grouped.pairedRow(1));
    }
}
