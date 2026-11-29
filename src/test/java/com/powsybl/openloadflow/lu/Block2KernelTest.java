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
 * Factorization and solves with the 2x2 block kernel.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class Block2KernelTest {

    static final LuOptions BLOCK = LuOptions.builder().kernel(LuOptions.KernelSelection.BLOCK_2X2).build();

    @Test
    void differentialWithRandomPartitions() {
        long seed = 291126L;
        Random random = new Random(seed);
        int armed = 0;
        for (int trial = 0; trial < 300; trial++) {
            // moderate scaling, see LuFactorizationTest.differentialScalarKernel
            RandomSystems.Params params = RandomSystems.Params.DEFAULT
                    .withScale(2)
                    .withMaxItems(1 + random.nextInt(30))
                    .withPairedFraction(trial % 4 == 0 ? 0.5 : 1.0);
            RandomSystems.Case c = RandomSystems.generate(random, params);
            LuFactorizationTest.Outcome o = LuFactorizationTest.check(c, BLOCK, random, 1e-12, "seed " + seed + " trial " + trial + " " + c.description());
            armed += o.armed() ? 1 : 0;
        }
        // the generated blocks are well conditioned with moderate couplings: refinement is rarely armed
        assertTrue(armed < 30, "armed " + armed);
    }

    @Test
    void wideScalingIsAccurateOrFlagged() {
        // observed with this seed: 93 of 300 factorizations armed (before the perturbation correction, their worst
        // unrefined berr was 0.95)
        double[] armed = LuFactorizationTest.wideScalingSafetyNet(BLOCK, RandomSystems.Params.DEFAULT, 1131L, 300);
        assertTrue(armed[0] > 0 && armed[0] < 150, "armed " + armed[0]);
        // the perturbation correction makes even the unrefined solves of the armed factorizations accurate
        assertTrue(armed[1] <= 1e-12, "worst unrefined berr of the armed factorizations " + armed[1]);
    }

    @Test
    void zeroInBlockDiagonalSolvedWithoutPerturbation() {
        // two PV-like buses with blocks [[0 1], [1 1]] (zero in-block diagonal), coupled
        double[][] d = {
            {0, 1, 0.2, 0},
            {1, 1, 0, 0.1},
            {0.1, 0, 0, 2},
            {0, 0.3, 3, 1}};
        CscMatrix m = LuFactorizationTest.matrix(d);
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.of(new int[] {0, 1, 2, 3}, new int[] {0, 0, 1, 1}), BLOCK);
        assertEquals(2, a.kernelBlockSize());
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), m.values());
            FactorizationReport r = f.report();
            assertEquals(0, r.perturbedPivots());
            assertEquals(2, r.inBlockSwaps());
            assertFalse(r.refinementArmed());
            for (boolean transposed : new boolean[] {false, true}) {
                double[] b = {1, 2, 3, 4};
                double[] x = b.clone();
                if (transposed) {
                    f.solveTransposed(x);
                } else {
                    f.solve(x);
                }
                assertTrue(Accuracy.backwardError(d, x, b, transposed) < 1e-15);
            }
        }
        // the scalar kernel needs to perturb the zero diagonal (static pivoting without in-block pivoting)
        LuAnalysis scalar = LuAnalysis.analyze(m.pattern(), BlockStructure.of(new int[] {0, 1, 2, 3}, new int[] {0, 0, 1, 1}), LuFactorizationTest.SCALAR);
        try (LuFactorization f = scalar.newFactorization()) {
            f.factorize(scalar.entryMap(), m.values());
            assertTrue(f.report().perturbedPivots() > 0);
        }
    }

    /** Three 2x2 items (the second with a zero in-block diagonal entry), a padded 1x1 item and an explicit zero. */
    private static CscMatrix blockMatrix() {
        double[][] d = {
            {4, 1, 0.5, 0, 0, 0, 0.2},
            {1, 3, 0, 0.3, 0, 0, 0},
            {0.2, 0, 0, 2, 0.1, 0, 0},
            {0, 0.4, 3, 1, 0, 0.2, 0},
            {0, 0, 0.3, 0, 5, 1, 0},
            {0, 0, 0, 0.1, 1, 4, 0.3},
            {0.1, 0, 0, 0, 0, 0.2, 2}};
        CscMatrix.Builder b = CscMatrix.builder(7);
        for (int j = 0; j < 7; j++) {
            for (int i = 0; i < 7; i++) {
                if (d[i][j] != 0 || i == j || i == 0 && j == 4) {
                    b.add(i, j, d[i][j]); // (0, 4) is an explicit zero, (2, 2) a zero in-block diagonal entry
                }
            }
        }
        return b.build();
    }

    private static BlockStructure blockMatrixStructure() {
        return BlockStructure.of(new int[] {0, 1, 2, 3, 4, 5, 6}, new int[] {0, 0, 1, 1, 2, 2, 3});
    }

    @Test
    void nonFiniteValuesDetectedInEveryEntry() {
        LuAnalysis a = LuAnalysis.analyze(blockMatrix().pattern(), blockMatrixStructure(), BLOCK);
        assertEquals(1, a.paddingCount());
        LuFactorizationTest.checkNonFiniteInEveryEntry(blockMatrix(), blockMatrixStructure(), BLOCK);
    }

    @Test
    void perturbationOfEitherPivotOfABlock() {
        BlockStructure buses = BlockStructure.of(new int[] {0, 1, 2, 3}, new int[] {0, 0, 1, 1});
        // first block [[0, 1], [0, 2]] (eliminated first): zero first column, the first pivot is perturbed
        CscMatrix zeroColumn = LuFactorizationTest.matrix(new double[][] {{0, 1, 0, 0}, {0, 2, 0, 1}, {1, 0, 2, 0.5}, {0, 0, 0.5, 2}});
        // first block [[1, 1], [1, 1 + 1e-12]]: the second pivot u = 1e-12 is perturbed
        CscMatrix tinyU = LuFactorizationTest.matrix(new double[][] {{1, 1, 0, 0}, {1, 1 + 1e-12, 0, 1}, {1, 0, 2, 0.5}, {0, 0, 0.5, 2}});
        for (CscMatrix m : new CscMatrix[] {zeroColumn, tinyU}) {
            LuAnalysis a = LuAnalysis.analyze(m.pattern(), buses, BLOCK);
            assertEquals(0, a.columnOfSlot[0] / 2, "the first bus is eliminated first");
            try (LuFactorization f = a.newFactorization()) {
                f.factorize(a.entryMap(), m.values());
                assertEquals(1, f.report().perturbedPivots());
                assertTrue(f.report().refinementArmed());
            }
            LuAnalysis strict = LuAnalysis.analyze(m.pattern(), buses, BLOCK.toBuilder().perturbation(false).build());
            try (LuFactorization f = strict.newFactorization()) {
                SingularMatrixException e = assertThrows(SingularMatrixException.class, () -> f.factorize(strict.entryMap(), m.values()));
                assertTrue(e.getMessage().contains("block 0"), e.getMessage());
            }
        }
    }

    @Test
    void indicatorsMatchADenseBlockFactorizationOfTheEquilibratedMatrix() {
        // badly scaled 3-item matrix with fill, rows rotated by the pairing, one block needing a swap
        double[][] base = {
            {4, 1, 1, 0.5, 1, 0},
            {1, 3, 0, 1, 0, 1},
            {1, 0, 0.1, 3, 0.5, 0},
            {0, 1, 2, 1, 0, 0.5},
            {1, 0, 1, 0, 5, 1},
            {0, 1, 0, 1, 1, 4}};
        double[] r = {1e5, 1e-2, 1, 1e-6, 1e3, 1};
        double[] c = {1e-3, 1, 1e4, 1e-1, 1, 1e2};
        int n = 6;
        double[][] rotated = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                rotated[(i + 1) % n][j] = r[i] * base[i][j] * c[j];
            }
        }
        CscMatrix m = LuFactorizationTest.matrix(rotated);
        BlockStructure blocks = BlockStructure.of(new int[] {1, 2, 3, 4, 5, 0}, new int[] {0, 0, 1, 1, 2, 2});
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), blocks, BLOCK);
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), m.values());
            FactorizationReport report = f.report();
            assertEquals(0, report.perturbedPivots());
            // dense block elimination of B = R A C (test-side equilibration) in slot order
            double[][] e = LuFactorizationTest.equilibrate(rotated);
            double[][] b = new double[n][n];
            for (int s = 0; s < n; s++) {
                for (int t = 0; t < n; t++) {
                    b[s][t] = e[a.rowOfSlot[s]][a.columnOfSlot[t]];
                }
            }
            double[] colMax = new double[n];
            double[] colMaxU = new double[n];
            for (int t = 0; t < n; t++) {
                for (int s = 0; s < n; s++) {
                    colMax[t] = Math.max(colMax[t], Math.abs(b[s][t]));
                }
            }
            double minPivot = Double.POSITIVE_INFINITY;
            double maxL = 0;
            int swaps = 0;
            for (int k = 0; k < n / 2; k++) {
                int o = 2 * k;
                // U blocks of block row k (final values of the Schur complement) enter the column maxima of U
                for (int t = o + 2; t < n; t++) {
                    colMaxU[t] = Math.max(colMaxU[t], Math.max(Math.abs(b[o][t]), Math.abs(b[o + 1][t])));
                }
                int p = Math.abs(b[o + 1][o]) > Math.abs(b[o][o]) ? 1 : 0;
                int q = 1 - p;
                swaps += p;
                double pa = b[o + p][o];
                double pb = b[o + p][o + 1];
                double pc = b[o + q][o];
                double pd = b[o + q][o + 1];
                double mm = pc / pa;
                double pu = pd - mm * pb;
                minPivot = Math.min(minPivot, Math.min(Math.abs(pa), Math.abs(pu)));
                colMaxU[o] = Math.max(colMaxU[o], Math.abs(pa));
                colMaxU[o + 1] = Math.max(colMaxU[o + 1], Math.max(Math.abs(pb), Math.abs(pu)));
                double det = b[o][o] * b[o + 1][o + 1] - b[o][o + 1] * b[o + 1][o];
                double[] inv = {b[o + 1][o + 1] / det, -b[o + 1][o] / det, -b[o][o + 1] / det, b[o][o] / det}; // column-major
                for (int i = o + 2; i < n; i += 2) {
                    // L(i, k) = X_i D_k^-1, then Schur update of the trailing rows
                    double[] l = new double[4];
                    for (int rr = 0; rr < 2; rr++) {
                        l[rr] = b[i + rr][o] * inv[0] + b[i + rr][o + 1] * inv[1];
                        l[2 + rr] = b[i + rr][o] * inv[2] + b[i + rr][o + 1] * inv[3];
                        maxL = Math.max(maxL, Math.max(Math.abs(l[rr]), Math.abs(l[2 + rr])));
                    }
                    for (int t = o + 2; t < n; t++) {
                        for (int rr = 0; rr < 2; rr++) {
                            b[i + rr][t] -= l[rr] * b[o][t] + l[2 + rr] * b[o + 1][t];
                        }
                    }
                }
            }
            double rgrowth = 1;
            for (int t = 0; t < n; t++) {
                rgrowth = Math.min(rgrowth, colMax[t] / colMaxU[t]);
            }
            assertEquals(minPivot, report.minScaledPivot(), 1e-12 * minPivot);
            assertEquals(maxL, report.maxScaledL(), 1e-10 * maxL);
            assertEquals(rgrowth, report.reciprocalPivotGrowth(), 1e-12 * rgrowth);
            assertEquals(swaps, report.inBlockSwaps());
            assertTrue(swaps >= 1 && maxL > 0.1, "swaps " + swaps + " maxL " + maxL);
        }
    }

    @Test
    void rotatedBlocksAtAnyAngle() {
        // chain of 5 blocks, each a rotation by theta times a magnitude (asymmetrical sequence-like orientation)
        for (int degrees = 0; degrees < 360; degrees += 15) {
            double theta = Math.toRadians(degrees);
            int buses = 5;
            double[][] d = new double[2 * buses][2 * buses];
            for (int k = 0; k < buses; k++) {
                double mag = 1 + k;
                d[2 * k][2 * k] = mag * Math.cos(theta);
                d[2 * k][2 * k + 1] = -mag * Math.sin(theta);
                d[2 * k + 1][2 * k] = mag * Math.sin(theta);
                d[2 * k + 1][2 * k + 1] = mag * Math.cos(theta);
                if (k > 0) {
                    d[2 * k][2 * k - 2] = 0.2;
                    d[2 * k - 2][2 * k] = 0.3;
                    d[2 * k + 1][2 * k - 1] = -0.1;
                    d[2 * k - 1][2 * k + 1] = 0.25;
                }
            }
            CscMatrix m = LuFactorizationTest.matrix(d);
            int[] pairing = new int[2 * buses];
            int[] ids = new int[2 * buses];
            for (int i = 0; i < 2 * buses; i++) {
                pairing[i] = i;
                ids[i] = i / 2;
            }
            LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.of(pairing, ids), BLOCK);
            try (LuFactorization f = a.newFactorization()) {
                f.factorize(a.entryMap(), m.values());
                assertEquals(0, f.report().perturbedPivots(), "angle " + degrees);
                for (boolean transposed : new boolean[] {false, true}) {
                    double[] b = new double[2 * buses];
                    for (int i = 0; i < b.length; i++) {
                        b[i] = i + 1;
                    }
                    double[] x = b.clone();
                    if (transposed) {
                        f.solveTransposed(x);
                    } else {
                        f.solve(x);
                    }
                    assertTrue(Accuracy.backwardError(d, x, b, transposed) < 1e-15, "angle " + degrees);
                }
            }
        }
    }

    @Test
    void scalarAndBlockKernelsAgree() {
        Random random = new Random(42);
        int compared = 0;
        for (int trial = 0; trial < 200; trial++) {
            RandomSystems.Case c = RandomSystems.generate(random, RandomSystems.Params.DEFAULT.withScale(2).withMaxItems(1 + random.nextInt(25)));
            CscMatrix m = c.matrix();
            int n = m.size();
            LuAnalysis scalar = LuAnalysis.analyze(m.pattern(), c.blocks(), LuFactorizationTest.SCALAR);
            LuAnalysis block = LuAnalysis.analyze(m.pattern(), c.blocks(), BLOCK);
            try (LuFactorization fs = scalar.newFactorization(); LuFactorization fb = block.newFactorization()) {
                fs.factorize(scalar.entryMap(), m.values());
                fb.factorize(block.entryMap(), m.values());
                if (fs.report().refinementArmed() || fb.report().refinementArmed()) {
                    // the scalar kernel pivoted on a small or zero in-block diagonal entry (growth or perturbation):
                    // such solves are only accurate after refinement, compared in AccuracyControlTest
                    continue;
                }
                double[] b = new double[n];
                for (int i = 0; i < n; i++) {
                    b[i] = random.nextGaussian();
                }
                double[] xs = b.clone();
                double[] xb = b.clone();
                fs.solve(xs);
                fb.solve(xb);
                double[][] d = m.toDense();
                // both solutions are backward stable (R41), so they agree within condcw times their backward errors
                double berr = Math.max(Accuracy.backwardError(d, xs, b, false), Accuracy.backwardError(d, xb, b, false));
                assertTrue(berr <= 1e-12, "trial " + trial + " berr " + berr);
                berr = Math.max(Accuracy.backwardError(d, xs, b, false, false), Accuracy.backwardError(d, xb, b, false, false));
                double condcw = Accuracy.componentwiseCondition(d, Accuracy.reference(d, b, false), b, false);
                assertTrue(Accuracy.forwardError(xs, xb) <= 20 * condcw * Math.max(berr, Accuracy.eps()), "trial " + trial);
                compared++;
            }
        }
        assertTrue(compared > 100, "compared " + compared);
    }

    @Test
    void paddedAndSplitItems() {
        // items of sizes 1, 3 and 6: padded unknowns and split items, both orientations, against the dense reference
        Random random = new Random(9);
        int padded = 0;
        int split = 0;
        for (int trial = 0; trial < 100; trial++) {
            RandomSystems.Case c = RandomSystems.generate(random, RandomSystems.Params.DEFAULT.withScale(2).withMaxItems(12));
            LuAnalysis a = LuAnalysis.analyze(c.matrix().pattern(), c.blocks(), BLOCK);
            padded += a.paddingCount() > 0 ? 1 : 0;
            split += a.blockCount() > c.blocks().itemCount() ? 1 : 0;
            LuFactorizationTest.check(c, BLOCK, random, 1e-12, "trial " + trial + " " + c.description() + " padding " + a.paddingCount());
        }
        assertTrue(padded > 20 && split > 20, "padded " + padded + " split " + split);
    }
}
