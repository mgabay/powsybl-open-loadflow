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
 * Refinement, singularity verdict and condition estimate.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class AccuracyControlTest {

    private static final double ACCURACY_TARGET = 1e-12;

    /** Solves op(A) x = b for a random b and returns the double-double backward error. */
    private static double solveAndCheck(LuFactorization f, double[][] dense, Random random, boolean transposed) {
        int n = dense.length;
        double[] b = new double[n];
        for (int i = 0; i < n; i++) {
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

    private static boolean[] randomPv(Random random, int buses) {
        boolean[] pv = new boolean[buses];
        for (int i = 1; i < buses; i++) {
            pv[i] = random.nextDouble() < 0.3;
        }
        return pv;
    }

    @Test
    void lostAngleReferenceIsSingular() {
        // delta = 0: exactly singular in exact arithmetic, on AC (2x2 kernel and scalar kernel) and DC matrices,
        // neighbor and far reference buses, many random grids: always reported singular
        Random random = new Random(2026);
        int cases = 0;
        for (int trial = 0; trial < 40; trial++) {
            int buses = 5 + random.nextInt(25);
            SyntheticGrids.Grid grid = SyntheticGrids.randomGrid(random, buses, buses / 3);
            int neighbor = trial % 2 == 0 ? 1 : buses / 2;
            double[][] ac = SyntheticGrids.acJacobian(grid, random, 0, neighbor, randomPv(random, buses));
            CscMatrix acm = SyntheticGrids.sparse(ac);
            for (LuOptions options : new LuOptions[] {LuOptions.DEFAULT, LuFactorizationTest.SCALAR}) {
                LuAnalysis a = LuAnalysis.analyze(acm.pattern(), SyntheticGrids.acBlocks(buses), options);
                try (LuFactorization f = a.newFactorization()) {
                    // verdict from the perturbation correction (singular capacitance) or from the condition estimate
                    SingularMatrixException e = assertThrows(SingularMatrixException.class, () -> f.factorize(a.entryMap(), acm.values()), "trial " + trial);
                    assertTrue(e.getMessage().contains("condition number") || e.getMessage().contains("correction"), e.getMessage());
                    assertThrows(IllegalStateException.class, () -> f.solve(new double[2 * buses]));
                    assertEquals(1, f.counters().getFailedFactorizations());
                    // a singular verdict with perturbed pivots is confirmed by the fallback, never overruled
                    assertEquals(0, f.counters().getRescuedSingularVerdicts());
                    cases++;
                }
            }
            double[][] dc = SyntheticGrids.dcMatrix(grid, 0, neighbor);
            CscMatrix dcm = SyntheticGrids.sparse(dc);
            LuAnalysis a = LuAnalysis.analyze(dcm.pattern(), BlockStructure.none(buses), LuOptions.DEFAULT);
            try (LuFactorization f = a.newFactorization()) {
                assertThrows(SingularMatrixException.class, () -> f.factorize(a.entryMap(), dcm.values()), "DC trial " + trial);
                cases++;
            }
        }
        assertEquals(120, cases);
    }

    @Test
    void regularGridsAreSolvedToR41() {
        // delta = 1 (normal angle reference): regular, solved accurately without refinement
        Random random = new Random(7);
        for (int trial = 0; trial < 40; trial++) {
            int buses = 5 + random.nextInt(25);
            SyntheticGrids.Grid grid = SyntheticGrids.randomGrid(random, buses, buses / 3);
            double[][] ac = SyntheticGrids.acJacobian(grid, random, 1, 1, randomPv(random, buses));
            CscMatrix m = SyntheticGrids.sparse(ac);
            LuAnalysis a = LuAnalysis.analyze(m.pattern(), SyntheticGrids.acBlocks(buses), LuOptions.DEFAULT);
            assertEquals(2, a.kernelBlockSize());
            try (LuFactorization f = a.newFactorization()) {
                f.factorize(a.entryMap(), m.values());
                assertTrue(Double.isNaN(f.report().conditionEstimate()));
                assertTrue(solveAndCheck(f, ac, random, true) <= 1e-14);
                assertTrue(solveAndCheck(f, ac, random, false) <= 1e-14);
            }
        }
    }

    @Test
    void nearlyLostReferenceVerdicts() {
        // delta = 1e-12: condition numbers 1.5e13..1.6e14 (dense oracle) -> singular (tau_c = 1e12); delta = 1e-8:
        // at most 1.4e10 -> regular, and the solves meet the accuracy target (the tiny pivot is perturbed and corrected); AC and DC
        Random random = new Random(11);
        for (double delta : new double[] {1e-12, 1e-8}) {
            for (int trial = 0; trial < 20; trial++) {
                int buses = 5 + random.nextInt(20);
                SyntheticGrids.Grid grid = SyntheticGrids.randomGrid(random, buses, buses / 3);
                int neighbor = 1 + random.nextInt(buses - 1);
                double[][] ac = SyntheticGrids.acJacobian(grid, random, delta, neighbor, randomPv(random, buses));
                checkVerdict(SyntheticGrids.sparse(ac), ac, SyntheticGrids.acBlocks(buses), delta, random, "AC delta " + delta + " trial " + trial);
                double[][] dc = SyntheticGrids.dcMatrix(grid, delta, neighbor);
                checkVerdict(SyntheticGrids.sparse(dc), dc, BlockStructure.none(buses), delta, random, "DC delta " + delta + " trial " + trial);
            }
        }
    }

    @Test
    void regularVerdictImpliesAccuracyBetweenTheCalibrationPoints() {
        // between the calibrated points (delta 1e-8 regular, 1e-12 singular) either verdict is acceptable, but a regular
        // verdict must come with accurate solves (no silent failure)
        Random random = new Random(29);
        int singular = 0;
        int regular = 0;
        for (double delta : new double[] {1e-9, 1e-10, 3e-11}) {
            for (int trial = 0; trial < 15; trial++) {
                int buses = 5 + random.nextInt(20);
                double[][] ac = SyntheticGrids.acJacobian(SyntheticGrids.randomGrid(random, buses, buses / 3), random, delta, 1, randomPv(random, buses));
                CscMatrix m = SyntheticGrids.sparse(ac);
                LuAnalysis a = LuAnalysis.analyze(m.pattern(), SyntheticGrids.acBlocks(buses), LuOptions.DEFAULT);
                try (LuFactorization f = a.newFactorization()) {
                    f.factorize(a.entryMap(), m.values());
                    regular++;
                    assertTrue(solveAndCheck(f, ac, random, false) <= ACCURACY_TARGET, "delta " + delta + " trial " + trial);
                    assertTrue(solveAndCheck(f, ac, random, true) <= ACCURACY_TARGET, "delta " + delta + " trial " + trial);
                } catch (SingularMatrixException e) {
                    singular++;
                }
            }
        }
        assertTrue(singular > 0 && regular > 0, "singular " + singular + ", regular " + regular);
    }

    @Test
    void seriesCompensatedGrids() {
        // a series capacitor (negative series reactance) makes the rows of its buses non diagonally dominant, the
        // physical case behind the largest unrefined backward errors on real data: solves meet the accuracy target with the default
        // policy, both orientations
        Random random = new Random(31);
        for (int trial = 0; trial < 40; trial++) {
            int buses = 6 + random.nextInt(25);
            SyntheticGrids.Grid grid = SyntheticGrids.withSeriesCapacitor(SyntheticGrids.randomGrid(random, buses, buses / 3), random);
            double[][] ac = SyntheticGrids.acJacobian(grid, random, 1, 1, randomPv(random, buses));
            CscMatrix m = SyntheticGrids.sparse(ac);
            LuAnalysis a = LuAnalysis.analyze(m.pattern(), SyntheticGrids.acBlocks(buses), LuOptions.DEFAULT);
            try (LuFactorization f = a.newFactorization()) {
                f.factorize(a.entryMap(), m.values());
                assertTrue(solveAndCheck(f, ac, random, true) <= ACCURACY_TARGET, "trial " + trial);
                assertTrue(solveAndCheck(f, ac, random, false) <= ACCURACY_TARGET, "trial " + trial);
            }
        }
    }

    private static void checkVerdict(CscMatrix m, double[][] dense, BlockStructure blocks, double delta, Random random, String context) {
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), blocks, LuOptions.DEFAULT);
        try (LuFactorization f = a.newFactorization()) {
            if (delta < 1e-10) {
                assertThrows(SingularMatrixException.class, () -> f.factorize(a.entryMap(), m.values()), context);
            } else {
                f.factorize(a.entryMap(), m.values());
                // NaN when no pivot was tiny enough to run the check
                assertFalse(f.report().conditionEstimate() >= 1e12, context);
                assertTrue(solveAndCheck(f, dense, random, false) <= ACCURACY_TARGET, context);
                assertTrue(solveAndCheck(f, dense, random, true) <= ACCURACY_TARGET, context);
            }
        }
    }

    /** AC Jacobian whose first eliminated block is made singular (or nearly), the matrix staying regular. */
    private static double[][] badLeadingBlock(Random random, int buses, double relativeGap, LuAnalysis[] analysisOut) {
        SyntheticGrids.Grid grid = SyntheticGrids.randomGrid(random, buses, buses / 3);
        boolean[] pv = new boolean[buses]; // PQ buses only, so that every block is a full 2x2 block
        double[][] ac = SyntheticGrids.acJacobian(grid, random, 1, 1, pv);
        CscMatrix m = SyntheticGrids.sparse(ac);
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), SyntheticGrids.acBlocks(buses), LuOptions.DEFAULT);
        int c0 = a.columnOfSlot[0];
        int bus = c0 / 2;
        if (bus == 0) {
            return null; // slack block (identity-like) first: not representative
        }
        int p = 2 * bus;
        // a22 := a21 a12 / a11 (1 + gap): the block's determinant becomes 0 (or relatively tiny)
        ac[p + 1][p + 1] = ac[p + 1][p] * ac[p][p + 1] / ac[p][p] * (1 + relativeGap);
        analysisOut[0] = a;
        return ac;
    }

    @Test
    void badStaticPivotIsRegularAndRefined() {
        // static pivoting breaks down on an exactly singular leading block of a regular matrix: the pivot is perturbed,
        // the condition estimate says regular, and refinement restores the accuracy target
        Random random = new Random(3);
        int tested = 0;
        for (int trial = 0; trial < 60 && tested < 20; trial++) {
            LuAnalysis[] a = new LuAnalysis[1];
            double[][] ac = badLeadingBlock(random, 8 + random.nextInt(20), 0, a);
            if (ac == null) {
                continue;
            }
            CscMatrix m = SyntheticGrids.sparse(ac);
            LuAnalysis analysis = LuAnalysis.analyze(m.pattern(), SyntheticGrids.acBlocks(ac.length / 2), LuOptions.DEFAULT);
            try (LuFactorization f = analysis.newFactorization()) {
                f.factorize(analysis.entryMap(), m.values());
                FactorizationReport r = f.report();
                assertTrue(r.perturbedPivots() >= 1, "trial " + trial);
                assertTrue(r.refinementArmed());
                assertTrue(r.conditionEstimate() > 1 && r.conditionEstimate() < 1e12, "cond " + r.conditionEstimate());
                assertTrue(solveAndCheck(f, ac, random, true) <= ACCURACY_TARGET, "trial " + trial);
                assertTrue(f.lastRefinementSteps() >= 1);
                assertTrue(f.lastBackwardError() <= ACCURACY_TARGET);
                assertTrue(solveAndCheck(f, ac, random, false) <= ACCURACY_TARGET, "trial " + trial);
                assertEquals(1, f.counters().getConditionEstimates());
                assertEquals(0, f.counters().getRefinementFailures());
                tested++;
            }
        }
        assertEquals(20, tested);
    }

    @Test
    void nearSingularBlockIsRefined() {
        Random random = new Random(5);
        int tested = 0;
        for (int trial = 0; trial < 60 && tested < 10; trial++) {
            LuAnalysis[] a = new LuAnalysis[1];
            double[][] ac = badLeadingBlock(random, 8 + random.nextInt(20), 1e-10, a);
            if (ac == null) {
                continue;
            }
            CscMatrix m = SyntheticGrids.sparse(ac);
            LuAnalysis analysis = LuAnalysis.analyze(m.pattern(), SyntheticGrids.acBlocks(ac.length / 2), LuOptions.DEFAULT);
            try (LuFactorization f = analysis.newFactorization()) {
                f.factorize(analysis.entryMap(), m.values());
                assertTrue(f.report().refinementArmed());
                assertTrue(solveAndCheck(f, ac, random, true) <= ACCURACY_TARGET);
                assertTrue(solveAndCheck(f, ac, random, false) <= ACCURACY_TARGET);
                tested++;
            }
        }
        assertEquals(10, tested);
    }

    @Test
    void refinementStopRulesAndPolicies() {
        Random random = new Random(13);
        LuAnalysis[] holder = new LuAnalysis[1];
        double[][] ac = null;
        while (ac == null) {
            ac = badLeadingBlock(random, 15, 0, holder);
        }
        CscMatrix m = SyntheticGrids.sparse(ac);
        BlockStructure blocks = SyntheticGrids.acBlocks(15);
        // budget: a single step allowed
        LuAnalysis oneStep = LuAnalysis.analyze(m.pattern(), blocks, LuOptions.builder().refinementMaxStepsPerturbed(1).build());
        try (LuFactorization f = oneStep.newFactorization()) {
            f.factorize(oneStep.entryMap(), m.values());
            solveAndCheck(f, ac, random, false);
            assertEquals(1, f.lastRefinementSteps());
        }
        // NONE: never refined even when armed
        LuAnalysis none = LuAnalysis.analyze(m.pattern(), blocks, LuOptions.builder().accuracyPolicy(LuOptions.AccuracyPolicy.NONE).build());
        try (LuFactorization f = none.newFactorization()) {
            f.factorize(none.entryMap(), m.values());
            assertTrue(f.report().refinementArmed());
            double berr = solveAndCheck(f, ac, random, false);
            assertTrue(Double.isNaN(f.lastBackwardError()));
            assertEquals(0, f.lastRefinementSteps());
            assertTrue(berr > ACCURACY_TARGET, "unrefined backward error " + berr); // the perturbation shows without refinement
        }
        // STRICT: every solve checked, even on a regular matrix that needs no step; the target is reached
        double[][] regular = SyntheticGrids.acJacobian(SyntheticGrids.randomGrid(random, 15, 5), random, 1, 1, new boolean[15]);
        CscMatrix rm = SyntheticGrids.sparse(regular);
        LuAnalysis strict = LuAnalysis.analyze(rm.pattern(), blocks, LuOptions.builder().accuracyPolicy(LuOptions.AccuracyPolicy.STRICT).build());
        try (LuFactorization f = strict.newFactorization()) {
            f.factorize(strict.entryMap(), rm.values());
            assertFalse(f.report().refinementArmed());
            double berr = solveAndCheck(f, regular, random, true);
            assertTrue(f.lastBackwardError() <= LuFactorization.REFINEMENT_TARGET, "berr " + f.lastBackwardError());
            assertTrue(berr <= 1e-15);
            assertEquals(1, f.counters().getRefinedSolves());
            // the caller may change its values after the factorization: refinement uses the factorized values
            rm.values()[0] = 1e6;
            solveAndCheck(f, regular, random, false);
            assertTrue(f.lastBackwardError() <= LuFactorization.REFINEMENT_TARGET);
        }
    }

    @Test
    void badlyScaledAndNonDominantDifferential() {
        // row and column scale factors over 16 orders of magnitude: one-pass equilibration can make good pivots look
        // tiny; they are perturbed and the perturbation is corrected exactly (both kernels)
        Random random = new Random(37);
        int perturbed = 0;
        for (int trial = 0; trial < 300; trial++) {
            LuOptions options = trial % 2 == 0 ? LuOptions.DEFAULT : LuFactorizationTest.SCALAR;
            RandomSystems.Params params = RandomSystems.Params.DEFAULT.withMaxItems(1 + random.nextInt(30));
            if (options == LuFactorizationTest.SCALAR) {
                params = params.withItemSize(1);
            }
            RandomSystems.Case c = RandomSystems.generate(random, params);
            LuFactorizationTest.Outcome o = LuFactorizationTest.check(c, options, random, ACCURACY_TARGET, "trial " + trial + " " + c.description());
            perturbed += o.perturbed() ? 1 : 0;
        }
        assertTrue(perturbed > 5, "perturbed cases " + perturbed);
        // non-dominant systems (larger couplings, no dominance inside items), kept when their static pivots are
        // moderate (smallest scaled pivot above 1e-6): the static path without dominance
        int tested = 0;
        int smallPivot = 0;
        int singular = 0;
        for (int trial = 0; trial < 400 && tested < 150; trial++) {
            RandomSystems.Case c = RandomSystems.generate(random, RandomSystems.Params.DEFAULT.nonDominant().withScale(2).withMaxItems(1 + random.nextInt(25)));
            LuAnalysis a = LuAnalysis.analyze(c.matrix().pattern(), c.blocks(), LuOptions.DEFAULT);
            try (LuFactorization f = a.newFactorization()) {
                f.factorize(a.entryMap(), c.matrix().values());
                smallPivot += f.report().minScaledPivot() < 1e-6 ? 1 : 0; // checked too (perturbed and corrected)
            } catch (SingularMatrixException e) {
                // a singular verdict must be right: the dense condition number of the equilibrated matrix is huge
                double[][] d = equilibrate(c.matrix().toDense());
                double cond = norm1(d) * norm1(inverse(d));
                assertTrue(cond > 1e11, "trial " + trial + " reported singular with dense condition number " + cond);
                singular++;
                continue;
            }
            LuFactorizationTest.check(c, LuOptions.DEFAULT, random, ACCURACY_TARGET, "non-dominant trial " + trial + " " + c.description());
            tested++;
        }
        assertEquals(150, tested, "small pivots " + smallPivot + ", singular " + singular);
        assertTrue(smallPivot > 0 && singular < 50, "small pivots " + smallPivot + ", singular " + singular);
    }

    @Test
    void tinyStaticPivotsAreCorrected() {
        // the first eliminated block made nearly singular (relative gap 1e-12): its pivot is perturbed, the matrix is
        // regular, and the corrected solves meet the accuracy target without needing refinement steps
        Random random = new Random(41);
        int tested = 0;
        for (int trial = 0; trial < 60 && tested < 10; trial++) {
            LuAnalysis[] holder = new LuAnalysis[1];
            double[][] ac = badLeadingBlock(random, 8 + random.nextInt(20), 1e-12, holder);
            if (ac == null) {
                continue;
            }
            CscMatrix m = SyntheticGrids.sparse(ac);
            LuAnalysis a = LuAnalysis.analyze(m.pattern(), SyntheticGrids.acBlocks(ac.length / 2), LuOptions.DEFAULT);
            try (LuFactorization f = a.newFactorization()) {
                f.factorize(a.entryMap(), m.values());
                assertEquals(1, f.report().perturbedPivots());
                assertTrue(solveAndCheck(f, ac, random, false) <= ACCURACY_TARGET);
                assertTrue(f.lastRefinementSteps() <= 1, "steps " + f.lastRefinementSteps());
                assertTrue(solveAndCheck(f, ac, random, true) <= ACCURACY_TARGET);
                tested++;
            }
        }
        assertEquals(10, tested);
    }

    @Test
    void beyondTheRankCap() {
        // 9 and 12 independent copies of an exactly singular AC Jacobian (lost angle reference) on the diagonal: one
        // perturbed pivot each, above the correction's rank cap. The perturbed factors are used as they are, the
        // condition estimate then sees the perturbed matrix (about 1e11), but the refinement of its solves does not
        // converge: the threshold-pivoting fallback factorizes the matrix itself, whose condition estimate reports it
        // singular. With the cap reached by regular blocks, refinement converges and the matrix is regular.
        Random random = new Random(17);
        for (int copies : new int[] {LowRankCorrection.MAX_RANK + 1, 12}) {
            double[][] big = blockDiagonal(random, copies, 0);
            CscMatrix m = SyntheticGrids.sparse(big);
            LuAnalysis a = LuAnalysis.analyze(m.pattern(), SyntheticGrids.acBlocks(big.length / 2), LuOptions.DEFAULT);
            try (LuFactorization f = a.newFactorization()) {
                SingularMatrixException e = assertThrows(SingularMatrixException.class, () -> f.factorize(a.entryMap(), m.values()));
                assertTrue(e.getMessage().contains("condition number"), e.getMessage());
                assertTrue(f.counters().getFallbacks() > 0);
            }
        }
        // regular Jacobians whose leaf blocks of the elimination tree (pivot block = original block) are all made
        // exactly singular: more than 8 bad static pivots of a regular matrix, refinement converges, regular and accurate
        double[][] big = blockDiagonal(random, 6, 1);
        CscMatrix m = SyntheticGrids.sparse(big);
        BlockStructure blocks = SyntheticGrids.acBlocks(big.length / 2);
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), blocks, LuOptions.DEFAULT);
        for (int j = 0; j < a.blockCount(); j++) {
            int p = a.columnOfSlot[2 * j];
            boolean leaf = a.symbolic.uColStart[j] == a.symbolic.uColStart[j + 1];
            if (leaf && p % 24 != 0) { // not a slack block
                big[p + 1][p + 1] = big[p + 1][p] * big[p][p + 1] / big[p][p];
            }
        }
        CscMatrix bad = SyntheticGrids.sparse(big);
        assertEquals(m.pattern().nonZeroCount(), bad.pattern().nonZeroCount());
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), bad.values());
            assertTrue(f.report().perturbedPivots() > LowRankCorrection.MAX_RANK, "perturbed " + f.report().perturbedPivots());
            assertTrue(solveAndCheck(f, big, random, true) <= ACCURACY_TARGET);
            assertTrue(solveAndCheck(f, big, random, false) <= ACCURACY_TARGET);
        }
    }

    /**
     * Block-diagonal matrix of copies of 12-bus AC Jacobians (PQ buses only), with angle reference parameter
     * {@code delta} (0: lost reference, singular; 1: regular).
     */
    private static double[][] blockDiagonal(Random random, int copies, double delta) {
        int buses = 12;
        int size = 2 * buses;
        double[][] big = new double[size * copies][size * copies];
        for (int k = 0; k < copies; k++) {
            double[][] ac = SyntheticGrids.acJacobian(SyntheticGrids.randomGrid(random, buses, 4), random, delta, 1, new boolean[buses]);
            for (int i = 0; i < size; i++) {
                System.arraycopy(ac[i], 0, big[k * size + i], k * size, size);
            }
        }
        return big;
    }

    @Test
    void conditionEstimateWithinFactorTenOfDense() {
        Random random = new Random(19);
        for (int trial = 0; trial < 100; trial++) {
            RandomSystems.Case c = RandomSystems.generate(random, RandomSystems.Params.DEFAULT.withMaxItems(1 + random.nextInt(15)));
            // duplicates merged into their first entry, so that the solver's scaling sees the dense values
            double[][] dense = c.matrix().toDense();
            CscMatrix m = rebuild(c.matrix(), dense);
            // the solver estimates the condition number of R A C, its iterated 1-norm equilibration of A
            double[][] d = equilibrate(dense);
            LuAnalysis a = LuAnalysis.analyze(m.pattern(), c.blocks(), LuOptions.DEFAULT);
            try (LuFactorization f = a.newFactorization()) {
                f.factorize(a.entryMap(), m.values());
                double estimate = f.conditionEstimate(m.values());
                double exact = norm1(d) * norm1(inverse(d));
                // a lower bound, up to the test-side replication of the equilibration (the stopping test may end one
                // pass apart with another summation order) and the rounding of the solves
                assertTrue(estimate <= exact * (1 + 1e-3) && estimate >= exact / 10, "trial " + trial + " estimate " + estimate + " exact " + exact);
            }
        }
    }

    @Test
    void backwardErrorSafeguardIsPerRow() {
        // (a) rows of very different magnitudes: the small row keeps its componentwise denominator (a global threshold,
        // relative to ||A|| ||x||, would replace it by the normwise one and hide the error of that row)
        CscMatrix diag = LuFactorizationTest.matrix(new double[][] {{1e10, 0}, {0, 1}});
        double[] x = {1, 1.1e-12};
        double[] b = {1e10, 1e-12};
        double expected = Math.abs(b[1] - x[1]) / (Math.abs(x[1]) + Math.abs(b[1])); // 0.0476: a 10% error on x_2
        // (b) voltage target-like row with x_2 = b_2 = 0 and a tiny coupling: the componentwise ratio would be 1, the
        // row's normwise denominator (|a_21| + |a_22|) ||x|| gives the meaningful 1e-20
        CscMatrix target = LuFactorizationTest.matrix(new double[][] {{2, 1}, {1e-20, 1}});
        double[] xt = {1, 0};
        double[] bt = {2, 0};
        double expectedTarget = 1e-20 / (1e-20 + 1);
        for (Object[] c : new Object[][] {{diag, x, b, expected}, {target, xt, bt, expectedTarget}}) {
            CscMatrix m = (CscMatrix) c[0];
            double[] xx = (double[]) c[1];
            double[] bb = (double[]) c[2];
            double e = (double) c[3];
            LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.none(2), LuOptions.DEFAULT);
            try (LuFactorization f = a.newFactorization()) {
                assertEquals(e, f.backwardError(m.values(), xx, bb, false), 1e-15 * e);
                assertEquals(e, Accuracy.backwardError(m.toDense(), xx, bb, false), 1e-15 * e);
            }
        }
    }

    @Test
    void publicBackwardErrorMatchesOracle() {
        Random random = new Random(23);
        RandomSystems.Case c = RandomSystems.generate(random, RandomSystems.Params.DEFAULT.withMaxItems(20));
        CscMatrix m = c.matrix();
        int n = m.size();
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), c.blocks(), LuOptions.DEFAULT);
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), m.values());
            double[] b = new double[n];
            for (int i = 0; i < n; i++) {
                b[i] = random.nextGaussian();
            }
            double[] x = b.clone();
            for (int i = 0; i < n; i++) {
                x[i] *= 1 + 1e-9 * random.nextGaussian(); // a perturbed "solution" with a sizable backward error
            }
            for (boolean transposed : new boolean[] {false, true}) {
                double expected = Accuracy.backwardError(m.toDense(), x, b, transposed);
                // duplicates are summed by the solver as in the dense oracle: only the rounding of the double residual
                // and of the summation order, about 1e-16 absolute
                double actual = f.backwardError(m.values(), x, b, transposed);
                assertEquals(expected, actual, 1e-6 * expected + 1e-15);
            }
            assertThrows(IllegalArgumentException.class, () -> f.backwardError(new double[0], x, b, false));
            assertThrows(IllegalArgumentException.class, () -> f.conditionEstimate(new double[0]));
        }
    }

    /**
     * Power-of-2 row then column max-norm equilibration, then iterated 1-norm equilibration (rows and columns divided
     * by the square roots of their 1-norms) until all 1-norms are within 10% of 1 (the scaling of the solver's
     * condition estimate).
     */
    private static double[][] equilibrate(double[][] d) {
        int n = d.length;
        double[][] e = LuFactorizationTest.equilibrate(d);
        for (int iteration = 0; iteration < 50; iteration++) {
            double[] rows = new double[n];
            double[] cols = new double[n];
            boolean converged = true;
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    rows[i] += Math.abs(e[i][j]);
                    cols[j] += Math.abs(e[i][j]);
                }
            }
            for (int k = 0; k < n; k++) {
                converged &= Math.abs(rows[k] - 1) <= 0.1 && Math.abs(cols[k] - 1) <= 0.1;
            }
            if (converged) {
                break;
            }
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    e[i][j] /= Math.sqrt(rows[i]) * Math.sqrt(cols[j]);
                }
            }
        }
        return e;
    }

    /** Same pattern, values taken from a dense matrix (duplicates: first entry gets the value, others 0). */
    private static CscMatrix rebuild(CscMatrix m, double[][] d) {
        double[] values = new double[m.pattern().nonZeroCount()];
        boolean[][] done = new boolean[d.length][d.length];
        for (int j = 0; j < d.length; j++) {
            for (int e = m.pattern().columnStart(j); e < m.pattern().columnStart(j + 1); e++) {
                int i = m.pattern().rowIndex(e);
                if (!done[i][j]) {
                    values[e] = d[i][j];
                    done[i][j] = true;
                }
            }
        }
        return new CscMatrix(m.pattern(), values);
    }

    private static double norm1(double[][] d) {
        double max = 0;
        for (int j = 0; j < d.length; j++) {
            double s = 0;
            for (double[] row : d) {
                s += Math.abs(row[j]);
            }
            max = Math.max(max, s);
        }
        return max;
    }

    private static double[][] inverse(double[][] d) {
        int n = d.length;
        double[][] inv = new double[n][n];
        for (int j = 0; j < n; j++) {
            double[] e = new double[n];
            e[j] = 1;
            double[] col = Accuracy.reference(d, e, false);
            for (int i = 0; i < n; i++) {
                inv[i][j] = col[i];
            }
        }
        return inv;
    }

    private static final double[][] COMBINED_GROWTH = {
        {0.010998695628076684, 2.7229260317233757, 0, 0, 0, -8.652533881409756},
        {0.3220707367004543, -0.026240350845518123, -1.82123517092141, 0, 0, 2.574233201165493},
        {0, 0.29174187329557905, -0.006550331432008973, 0, -3.2710622993830594, 1.888448672244259},
        {1.0125691879895857, 0, 0, 9.400290990269906E-4, 0, 0},
        {0.4141364764655867, 0, 0, 0, -0.1066551606403234, 0},
        {5.393947535737297, 0, 0, -1.3717165123922406, 0, -0.7633545762684127},
    };

    private static final double[] COMBINED_GROWTH_RHS = {0.5936119686180236, -1.221548660631368, 0.0679041913357092, -3.9681767964694075E-6,
        -1.955979570551149E-6, -0.0020636729385573975};

    /**
     * Growth indicators each within their thresholds (max |L| 365, reciprocal pivot growth 0.0158) but together large
     * (ratio 2.3e4), and a solution spanning 6 decades: unrefined, the backward error was 5.5e-11 (found by the
     * an adversarial review). The ratio arms refinement, which meets the accuracy target.
     */
    @Test
    void combinedGrowthArmsRefinement() {
        int n = COMBINED_GROWTH.length;
        int[] identity = new int[n];
        for (int j = 0; j < n; j++) {
            identity[j] = j;
        }
        CscMatrix m = LuFactorizationTest.matrix(COMBINED_GROWTH);
        LuAnalysis analysis = LuAnalysis.analyze(m.pattern(), BlockStructure.of(identity, identity), LuOptions.DEFAULT);
        try (LuFactorization f = analysis.newFactorization()) {
            f.factorize(analysis.entryMap(), m.values());
            double[] x = COMBINED_GROWTH_RHS.clone();
            f.solve(x);
            double berr = Accuracy.backwardError(COMBINED_GROWTH, x, COMBINED_GROWTH_RHS, false);
            assertTrue(f.report().refinementArmed());
            assertTrue(berr <= 1e-12, "backward error " + berr);
        }
    }
}
