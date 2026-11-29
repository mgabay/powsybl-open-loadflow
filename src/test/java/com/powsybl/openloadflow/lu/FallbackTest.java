/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Threshold-pivoting fallback ({@link PivotingLu}): accurate on its own, forced
 * on the differential cases, triggered when static pivoting and refinement cannot reach the target, and left at the
 * next factorization.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class FallbackTest {

    private static final double ACCURACY_TARGET = 1e-12;

    private static double solveAndCheck(LuFactorization f, double[][] dense, Random random, boolean transposed) {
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
        return Accuracy.backwardError(dense, x, b, transposed);
    }

    @Test
    void thresholdPivotingWithABadPreferredPairing() {
        // random block dominant systems with moderate scaling (the solver factorizes the equilibrated matrix), scrambled
        // preferred rows: the threshold rule rejects the bad pivots
        Random random = new Random(31);
        for (int trial = 0; trial < 100; trial++) {
            RandomSystems.Case c = RandomSystems.generate(random, RandomSystems.Params.DEFAULT.withMaxItems(1 + random.nextInt(30)).withScale(1));
            CscMatrix m = c.matrix();
            int n = m.size();
            int[] order = RandomSystems.permutation(random, n);
            int[] preferred = RandomSystems.permutation(random, n);
            double[] ones = new double[n];
            Arrays.fill(ones, 1);
            PivotingLu lu = PivotingLu.factorize(m.pattern(), m.values(), order, preferred, ones, ones);
            assertNotNull(lu);
            assertTrue(lu.factorSize() >= n);
            double[][] dense = m.toDense();
            for (boolean transposed : new boolean[] {false, true}) {
                double[] b = new double[n];
                for (int i = 0; i < n; i++) {
                    b[i] = random.nextGaussian();
                }
                double[] x = b.clone();
                lu.solve(x, transposed);
                double berr = Accuracy.backwardError(dense, x, b, transposed);
                assertTrue(berr <= ACCURACY_TARGET, "trial " + trial + " transposed " + transposed + " berr " + berr);
            }
        }
    }

    @Test
    void forcedFallbackOnTheDifferentialSuites() {
        // the generators, seeds and checks of LuFactorizationTest.differentialScalarKernel and
        // Block2KernelTest.differentialWithRandomPartitions, every factorization replaced by the fallback
        LuOptions scalar = LuFactorizationTest.SCALAR.toBuilder().forceFallback(true).build();
        Random random = new Random(1129L);
        for (int trial = 0; trial < 300; trial++) {
            RandomSystems.Params params = RandomSystems.Params.DEFAULT.withScale(2).withItemSize(1)
                    .withMaxItems(1 + random.nextInt(60)).withPairedFraction(trial % 4 == 0 ? 0.5 : 1.0);
            RandomSystems.Case c = RandomSystems.generate(random, params);
            LuFactorizationTest.check(c, scalar, random, ACCURACY_TARGET, "scalar trial " + trial + " " + c.description());
        }
        LuOptions block = Block2KernelTest.BLOCK.toBuilder().forceFallback(true).build();
        random = new Random(291126L);
        for (int trial = 0; trial < 300; trial++) {
            RandomSystems.Params params = RandomSystems.Params.DEFAULT.withScale(2)
                    .withMaxItems(1 + random.nextInt(30)).withPairedFraction(trial % 4 == 0 ? 0.5 : 1.0);
            RandomSystems.Case c = RandomSystems.generate(random, params);
            LuFactorizationTest.check(c, block, random, ACCURACY_TARGET, "block trial " + trial + " " + c.description());
        }
    }

    @Test
    void forcedFallbackWithAllSolveKinds() {
        Random random = new Random(32);
        LuOptions forced = LuOptions.builder().forceFallback(true).build();
        for (int trial = 0; trial < 100; trial++) {
            RandomSystems.Case c = RandomSystems.generate(random, RandomSystems.Params.DEFAULT.withMaxItems(1 + random.nextInt(30)));
            CscMatrix m = c.matrix();
            LuAnalysis a = LuAnalysis.analyze(m.pattern(), c.blocks(), forced);
            try (LuFactorization f = a.newFactorization()) {
                f.factorize(a.entryMap(), m.values());
                assertEquals(FactorizationReport.Kind.FALLBACK, f.report().kind());
                assertEquals(1, f.counters().getFallbacks());
                double[][] dense = m.toDense();
                assertTrue(solveAndCheck(f, dense, random, false) <= ACCURACY_TARGET, "trial " + trial);
                assertTrue(solveAndCheck(f, dense, random, true) <= ACCURACY_TARGET, "trial " + trial);
                // sparse and multiple right-hand sides go through the fallback too (dense path, column by column)
                int n = m.size();
                double[] x = new double[n];
                x[0] = 1;
                double[] b = x.clone();
                f.solve(x);
                double[] out = new double[n];
                int[] all = new int[n];
                Arrays.setAll(all, i -> i);
                f.solveSparse(new int[] {0}, new double[] {1}, 1, all, n, out, false);
                assertArrayEquals(x, out, 1e-15 * Accuracy.normInf(x));
                double[] two = new double[2 * n];
                two[0] = 1;
                f.solve(two, 2, LuFactorization.RhsLayout.COLUMN_MAJOR, false);
                assertArrayEquals(x, Arrays.copyOf(two, n), 1e-15 * Accuracy.normInf(x));
                assertTrue(Accuracy.backwardError(dense, x, b, false) <= ACCURACY_TARGET);
            }
        }
    }

    /** Block diagonal matrix of 2x2 blocks [0 1; 1 0] with the diagonal pairing: every scalar pivot is exactly zero. */
    private static double[][] swappedBlocks(int blocks) {
        double[][] d = new double[2 * blocks][2 * blocks];
        for (int k = 0; k < blocks; k++) {
            d[2 * k][2 * k + 1] = 1 + k;
            d[2 * k + 1][2 * k] = 2 + k;
            d[2 * k + 1][2 * k + 1] = 1e-300; // structural, numerically zero after the perturbed pivot
        }
        return d;
    }

    @Test
    void triggeredWhenRefinementCannotReachTheTarget() {
        // 9 zero pivots with the scalar kernel and the diagonal pairing: perturbed beyond the correction's rank, and
        // no refinement step allowed: the static solves cannot reach the target, the fallback takes over
        double[][] d = swappedBlocks(LowRankCorrection.MAX_RANK + 1);
        CscMatrix m = LuFactorizationTest.matrix(d);
        int n = d.length;
        int[] diagonal = new int[n];
        Arrays.setAll(diagonal, i -> i);
        LuOptions options = LuOptions.builder().kernel(LuOptions.KernelSelection.SCALAR).refinementMaxStepsPerturbed(0).build();
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.of(diagonal, diagonal), options);
        Random random = new Random(33);
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), m.values());
            FactorizationReport report = f.report();
            assertTrue(report.perturbedPivots() > LowRankCorrection.MAX_RANK);
            assertEquals(FactorizationReport.Kind.FALLBACK, report.kind());
            assertTrue(report.conditionEstimate() < 1e3, "condition estimate " + report.conditionEstimate());
            assertTrue(solveAndCheck(f, d, random, false) <= ACCURACY_TARGET);
            assertTrue(solveAndCheck(f, d, random, true) <= ACCURACY_TARGET);
            assertEquals(1, f.counters().getFallbacks());
            assertFalse(f.accuracyTargetMissed());
            // the scale factors were recomputed for the values of the fallback
            for (int slot = 0; slot < n; slot++) {
                int row = a.rowOfSlot[slot];
                double max = 0;
                for (int j = 0; j < n; j++) {
                    max = Math.max(max, Math.abs(d[row][j]));
                }
                assertEquals(LuFactorization.powerOfTwoScale(max), f.factors().rowScale[slot], 0.0, "slot " + slot);
            }
            // the next factorization tries the static path again
            double[][] dominant = new double[n][n];
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    dominant[i][j] = d[i][j] == 0 && i != j ? 0 : (i == j ? 10 : d[i][j]);
                }
            }
            CscMatrix good = LuFactorizationTest.matrix(dominant);
            f.factorize(a.entryMap(), good.values());
            assertEquals(FactorizationReport.Kind.FULL, f.report().kind());
            assertEquals(0, f.report().perturbedPivots());
            assertTrue(solveAndCheck(f, dominant, random, true) <= ACCURACY_TARGET);
            assertEquals(1, f.counters().getFallbacks());
        }
    }

    @Test
    void singularWhenThresholdPivotingFindsNoPivot() {
        // 9 exactly singular 2x2 blocks [1 1; 1 1]: 9 perturbed pivots (beyond the correction's rank), refinement does
        // not converge, and the fallback meets an exactly zero column: singular, without a fallback in place
        int blocks = LowRankCorrection.MAX_RANK + 1;
        double[][] d = new double[2 * blocks][2 * blocks];
        for (int k = 0; k < blocks; k++) {
            d[2 * k][2 * k] = 1;
            d[2 * k][2 * k + 1] = 1;
            d[2 * k + 1][2 * k] = 1;
            d[2 * k + 1][2 * k + 1] = 1;
        }
        CscMatrix m = LuFactorizationTest.matrix(d);
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.none(2 * blocks), LuFactorizationTest.SCALAR);
        try (LuFactorization f = a.newFactorization()) {
            SingularMatrixException e = assertThrows(SingularMatrixException.class, () -> f.factorize(a.entryMap(), m.values()));
            assertTrue(e.getMessage().contains("threshold pivoting finds no pivot"), e.getMessage());
            assertEquals(1, f.counters().getFailedFactorizations());
            assertEquals(0, f.counters().getFallbacks());
            assertThrows(IllegalStateException.class, () -> f.solve(new double[2 * blocks]));
        }
    }

    @Test
    void thresholdPivotingReportsAZeroColumn() {
        double[][] d = {{1, 1}, {1, 1}};
        CscMatrix m = LuFactorizationTest.matrix(d);
        double[] ones = {1, 1};
        assertNull(PivotingLu.factorize(m.pattern(), m.values(), new int[] {0, 1}, new int[] {0, 1}, ones, ones));
        // a NaN candidate (the threshold rule bounds the finite multipliers by 10): no usable factorization either
        double[][] nan = {{1, 1}, {Double.NaN, 1}};
        CscMatrix t = LuFactorizationTest.matrix(nan);
        assertNull(PivotingLu.factorize(t.pattern(), t.values(), new int[] {0, 1}, new int[] {0, 1}, ones, ones));
    }

    @Test
    void reusedScaleFactorsAreRefreshedBeforePerturbing() {
        // the second values have their first row 1e-10 times smaller: with the scale factors of the first values its
        // pivot looks tiny (perturbed); with fresh ones it is regular
        double[][] d = {{4, 1, 0, 0}, {1, 4, 1, 0}, {0, 1, 4, 1}, {0, 0, 1, 4}};
        CscMatrix m = LuFactorizationTest.matrix(d);
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.none(4), LuFactorizationTest.SCALAR);
        double[][] small = {{4e-10, 1e-10, 0, 0}, {1, 4, 1, 0}, {0, 1, 4, 1}, {0, 0, 1, 4}};
        CscMatrix ms = LuFactorizationTest.matrix(small);
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), m.values());
            f.factorize(a.entryMap(), ms.values());
            assertEquals(0, f.report().perturbedPivots());
            assertEquals(1, f.counters().getRescaleRetries());
            assertTrue(solveAndCheck(f, small, new Random(34), false) <= ACCURACY_TARGET);
            // the refreshed scale factors are kept: no retry when the same values come again
            f.factorize(a.entryMap(), ms.values());
            assertEquals(1, f.counters().getRescaleRetries());
            // singular to rounding with the same pattern (last pivot 1/3 - 1/3): the retry does not help, still singular
            double[][] singular = {{1, 1, 0, 0}, {1, 2, 1, 0}, {0, 1, 4, 1}, {0, 0, 1, 1.0 / 3}};
            CscMatrix sm = LuFactorizationTest.matrix(singular);
            assertThrows(SingularMatrixException.class, () -> f.factorize(a.entryMap(), sm.values()));
            assertEquals(2, f.counters().getRescaleRetries());
            f.factorize(a.entryMap(), m.values());
            assertTrue(solveAndCheck(f, d, new Random(35), true) <= ACCURACY_TARGET);
        }
    }

    @Test
    void missedAccuracyTargetIsReported() {
        // a non-finite right-hand side: the checked solve cannot reach the target, and no factorization helps
        double[][] d = {{4, 1}, {1, 3}};
        CscMatrix m = LuFactorizationTest.matrix(d);
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.none(2), LuOptions.builder().accuracyPolicy(LuOptions.AccuracyPolicy.STRICT).build());
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), m.values());
            f.solve(new double[] {1, 2});
            assertFalse(f.accuracyTargetMissed());
            f.solve(new double[] {Double.NaN, 2});
            assertTrue(f.accuracyTargetMissed());
            assertTrue(Double.isNaN(f.lastBackwardError()));
            assertEquals(0, f.counters().getFallbacks());
            // sticky until the next factorization
            f.solve(new double[] {1, 2});
            assertTrue(f.accuracyTargetMissed());
            f.factorize(a.entryMap(), m.values());
            assertFalse(f.accuracyTargetMissed());
        }
    }
}
