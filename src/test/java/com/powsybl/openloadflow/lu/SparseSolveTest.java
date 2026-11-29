/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Sparse right-hand sides and selected outputs ({@link LuFactorization#solveSparse}): each output equals the
 * corresponding entry of a dense solve exactly, since it goes through the same operations in the same order.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class SparseSolveTest {

    private static final long SEED = 20261130L;

    /** Random sparse right-hand side (1 to maxNnz entries, duplicates possible) and outputs (duplicates possible). */
    private record Query(int[] rhsIndex, double[] rhsValue, int[] outIndex) {

        static Query random(Random random, int n, int maxNnz, int maxOut) {
            int nnz = 1 + random.nextInt(maxNnz);
            int[] rhsIndex = new int[nnz];
            double[] rhsValue = new double[nnz];
            for (int q = 0; q < nnz; q++) {
                rhsIndex[q] = random.nextInt(n);
                rhsValue[q] = random.nextGaussian();
            }
            int out = 1 + random.nextInt(maxOut);
            int[] outIndex = new int[out];
            for (int k = 0; k < out; k++) {
                outIndex[k] = random.nextInt(n);
            }
            return new Query(rhsIndex, rhsValue, outIndex);
        }

        double[] dense(int n) {
            double[] b = new double[n];
            for (int q = 0; q < rhsIndex.length; q++) {
                b[rhsIndex[q]] += rhsValue[q];
            }
            return b;
        }
    }

    /** Checks sparse solves against dense ones on a factorized system, both orientations, then the batched form. */
    private static void check(LuFactorization f, int n, Random random, int maxNnz, int maxOut, String context) {
        for (int trial = 0; trial < 20; trial++) {
            boolean transposed = trial % 2 == 1;
            Query query = Query.random(random, n, maxNnz, maxOut);
            double[] x = query.dense(n);
            if (transposed) {
                f.solveTransposed(x);
            } else {
                f.solve(x);
            }
            double[] out = new double[query.outIndex.length];
            f.solveSparse(query.rhsIndex, query.rhsValue, query.rhsIndex.length, query.outIndex, query.outIndex.length, out, transposed);
            for (int k = 0; k < out.length; k++) {
                assertEquals(x[query.outIndex[k]], out[k], 0.0, context + " trial " + trial + " output " + k);
            }
        }
        // batched: three right-hand sides (one empty), the same outputs, equal to the single solves
        Query[] queries = {Query.random(random, n, maxNnz, maxOut), Query.random(random, n, maxNnz, maxOut)};
        int[] outIndex = queries[0].outIndex;
        int nnz = queries[0].rhsIndex.length + queries[1].rhsIndex.length;
        int[] rhsStart = {0, queries[0].rhsIndex.length, queries[0].rhsIndex.length, nnz};
        int[] rhsIndex = new int[nnz];
        double[] rhsValue = new double[nnz];
        System.arraycopy(queries[0].rhsIndex, 0, rhsIndex, 0, rhsStart[1]);
        System.arraycopy(queries[0].rhsValue, 0, rhsValue, 0, rhsStart[1]);
        System.arraycopy(queries[1].rhsIndex, 0, rhsIndex, rhsStart[2], queries[1].rhsIndex.length);
        System.arraycopy(queries[1].rhsValue, 0, rhsValue, rhsStart[2], queries[1].rhsIndex.length);
        for (boolean transposed : new boolean[] {false, true}) {
            double[] batch = new double[3 * outIndex.length];
            f.solveSparse(rhsStart, rhsIndex, rhsValue, 3, outIndex, outIndex.length, batch, transposed);
            int[] order = {0, -1, 1};
            for (int r = 0; r < 3; r++) {
                double[] single = new double[outIndex.length];
                if (order[r] >= 0) {
                    Query q = queries[order[r]];
                    f.solveSparse(q.rhsIndex, q.rhsValue, q.rhsIndex.length, outIndex, outIndex.length, single, transposed);
                }
                for (int k = 0; k < outIndex.length; k++) {
                    assertEquals(single[k], batch[r * outIndex.length + k], 0.0, context + " batch column " + r);
                }
            }
        }
    }

    @Test
    void sparseSolvesEqualDenseSolvesOnRandomSystems() {
        Random random = new Random(SEED);
        for (int trial = 0; trial < 300; trial++) {
            RandomSystems.Case c = RandomSystems.generate(random, RandomSystems.Params.DEFAULT.withMaxItems(1 + random.nextInt(60)));
            LuOptions options = trial % 2 == 0 ? LuOptions.DEFAULT : LuFactorizationTest.SCALAR;
            LuAnalysis a = LuAnalysis.analyze(c.matrix().pattern(), c.blocks(), options);
            try (LuFactorization f = a.newFactorization()) {
                f.factorize(a.entryMap(), c.matrix().values());
                check(f, c.matrix().size(), random, 4, 16, "seed " + SEED + " trial " + trial + " " + options.kernel() + " " + c.description());
            }
        }
    }

    @Test
    void longPathUnionsOnAGrid() {
        // 400-bus AC Jacobian: unions of many paths (more than 64 blocks) take the mark-scan branch
        Random random = new Random(SEED + 1);
        SyntheticGrids.Grid grid = SyntheticGrids.randomGrid(random, 400, 200);
        CscMatrix m = SyntheticGrids.sparse(SyntheticGrids.acJacobian(grid, random, 0.5, 1, new boolean[400]));
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), SyntheticGrids.acBlocks(400), LuOptions.DEFAULT);
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), m.values());
            assertFalse(f.report().refinementArmed());
            check(f, m.size(), random, 40, 300, "grid");
            // the whole matrix as outputs and a unit right-hand side: full backward solve
            int n = m.size();
            int[] all = new int[n];
            for (int i = 0; i < n; i++) {
                all[i] = i;
            }
            double[] out = new double[n];
            f.solveSparse(new int[] {17}, new double[] {1}, 1, all, n, out, true);
            double[] x = new double[n];
            x[17] = 1;
            f.solveTransposed(x);
            assertArrayEquals(x, out, 0.0);
            // 20 single solves, per orientation a batch of 3 and 2 single solves, then the last one
            assertEquals(20 + 2 * (3 + 2) + 1, f.counters().getSparseSolves());
        }
    }

    @Test
    void refinedAndCorrectedFactorizationsSolveDensely() {
        // STRICT policy: every solve is refined, so a sparse solve is a dense refined solve, equal to solve()
        Random random = new Random(SEED + 2);
        RandomSystems.Case c = RandomSystems.generate(random, RandomSystems.Params.DEFAULT.withMaxItems(30));
        LuOptions strict = LuOptions.builder().accuracyPolicy(LuOptions.AccuracyPolicy.STRICT).build();
        LuAnalysis a = LuAnalysis.analyze(c.matrix().pattern(), c.blocks(), strict);
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), c.matrix().values());
            long refined = f.counters().getRefinedSolves();
            check(f, c.matrix().size(), random, 4, 8, "strict");
            assertTrue(f.counters().getRefinedSolves() > refined + 20);
        }
        // a perturbed pivot (tiny leading pivot of a regular matrix): corrected and refined solves, done densely
        double[][] d = {{1e-20, 1, 0}, {1, 1, 1}, {0, 1, 3}};
        CscMatrix m = LuFactorizationTest.matrix(d);
        LuAnalysis b = LuAnalysis.analyze(m.pattern(), BlockStructure.of(new int[] {0, 1, 2}, new int[] {0, 1, 2}), LuFactorizationTest.SCALAR);
        try (LuFactorization f = b.newFactorization()) {
            f.factorize(b.entryMap(), m.values());
            assertTrue(f.report().perturbedPivots() > 0);
            check(f, 3, random, 2, 3, "perturbed");
            double[] out = new double[3];
            f.solveSparse(new int[] {0}, new double[] {1}, 1, new int[] {0, 1, 2}, 3, out, false);
            double[] r = Accuracy.residual(d, out, new double[] {1, 0, 0}, false);
            assertTrue(Accuracy.normInf(r) <= 1e-15, "residual " + Accuracy.normInf(r));
        }
    }

    @Test
    void argumentsAndLifecycle() {
        double[][] d = {{4, 1}, {1, 3}};
        CscMatrix m = LuFactorizationTest.matrix(d);
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.none(2), LuOptions.DEFAULT);
        int[] idx = {0};
        double[] val = {1};
        double[] out = new double[2];
        try (LuFactorization f = a.newFactorization()) {
            assertThrows(IllegalStateException.class, () -> f.solveSparse(idx, val, 1, idx, 1, out, false));
            f.factorize(a.entryMap(), m.values());
            assertThrows(IllegalArgumentException.class, () -> f.solveSparse(new int[] {2}, val, 1, idx, 1, out, false));
            assertThrows(IllegalArgumentException.class, () -> f.solveSparse(new int[] {-1}, val, 1, idx, 1, out, false));
            assertThrows(IllegalArgumentException.class, () -> f.solveSparse(idx, val, 1, new int[] {2}, 1, out, false));
            assertThrows(IllegalArgumentException.class, () -> f.solveSparse(idx, val, 2, idx, 1, out, false));
            assertThrows(IllegalArgumentException.class, () -> f.solveSparse(idx, val, -1, idx, 1, out, false));
            assertThrows(IllegalArgumentException.class, () -> f.solveSparse(idx, val, 1, idx, 2, out, false));
            assertThrows(IllegalArgumentException.class, () -> f.solveSparse(idx, val, 1, new int[] {0, 1, 0}, 3, out, false));
            assertThrows(NullPointerException.class, () -> f.solveSparse(null, val, 1, idx, 1, out, false));
            assertThrows(IllegalArgumentException.class, () -> f.solveSparse(new int[] {0, 1}, idx, val, 2, idx, 1, out, false));
            assertThrows(IllegalArgumentException.class, () -> f.solveSparse(new int[] {1, 0}, idx, val, 1, idx, 1, out, false));
            assertThrows(IllegalArgumentException.class, () -> f.solveSparse(new int[] {0, 1}, idx, val, 1, idx, 1, new double[0], false));
            assertThrows(IllegalArgumentException.class, () -> f.solveSparse(new int[] {0, 1}, idx, val, -1, idx, 1, out, false));
            // nothing requested, nothing given
            f.solveSparse(idx, val, 0, idx, 0, out, false);
            f.solveSparse(new int[] {0}, idx, val, 0, idx, 1, out, false);
            // values: x = A^-1 e_0 = (3, -1) / 11
            f.solveSparse(idx, val, 1, new int[] {1, 0}, 2, out, false);
            assertEquals(-1.0 / 11, out[0], 1e-15);
            assertEquals(3.0 / 11, out[1], 1e-15);
        }
        LuFactorization closed = a.newFactorization();
        closed.close();
        assertThrows(IllegalStateException.class, () -> closed.solveSparse(idx, val, 1, idx, 1, out, false));
    }
}
