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
 * Factorization and solves with the scalar kernel, lifecycle and error paths.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class LuFactorizationTest {

    static final LuOptions SCALAR = LuOptions.builder().kernel(LuOptions.KernelSelection.SCALAR).build();

    /** Outcome of the differential check of one solve. */
    record Outcome(double berr, double ferr, double condcw, boolean armed, boolean perturbed) {
    }

    /**
     * Factorizes a system, solves it in both orientations for a random right-hand side, and checks the solution
     * against the dense reference: componentwise backward error {@code <= maxBerr} (double-double residual) and
     * forward error {@code <= 10 condcw max(berr, eps)} (requirement R42). Returns the worst outcome.
     */
    static Outcome check(RandomSystems.Case c, LuOptions options, Random random, double maxBerr, String context) {
        CscMatrix a = c.matrix();
        int n = a.size();
        double[][] dense = a.toDense();
        LuAnalysis analysis = LuAnalysis.analyze(a.pattern(), c.blocks(), options);
        Outcome worst = new Outcome(0, 0, 0, false, false);
        try (LuFactorization f = analysis.newFactorization()) {
            f.factorize(analysis.entryMap(), a.values());
            for (boolean transposed : new boolean[] {false, true}) {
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
                // R41 on the backward error of R40 (with the Arioli-Demmel-Duff safeguard)
                double berr = Accuracy.backwardError(dense, x, b, transposed);
                // R42 on the pure componentwise backward error, the one of the forward error bound
                double berrCw = Accuracy.backwardError(dense, x, b, transposed, false);
                double[] reference = Accuracy.reference(dense, b, transposed);
                double ferr = Accuracy.forwardError(x, reference);
                double condcw = Accuracy.componentwiseCondition(dense, reference, b, transposed);
                String where = context + (transposed ? " transposed" : "") + " berr " + berr + " componentwise " + berrCw
                        + " ferr " + ferr + " condcw " + condcw;
                assertTrue(berr <= maxBerr, where);
                assertTrue(ferr <= 10 * condcw * Math.max(berrCw, Accuracy.eps()), where);
                if (berr >= worst.berr()) {
                    worst = new Outcome(berr, ferr, condcw, f.report().refinementArmed(), f.report().perturbedPivots() > 0);
                }
            }
        }
        return worst;
    }

    @Test
    void differentialScalarKernel() {
        long seed = 1129L;
        Random random = new Random(seed);
        for (int trial = 0; trial < 300; trial++) {
            // 1x1 items: the scalar kernel pivots on the paired entries only, which must then be well chosen; items
            // needing pivoting inside a block are for the 2x2 kernel (Block2KernelTest)
            // moderate scaling (factors 1e-2..1e2): with factors over 16 orders of magnitude, one-pass equilibration can
            // make a good pivot look tiny, a case for the perturbation correction (AccuracyControlTest)
            RandomSystems.Params params = RandomSystems.Params.DEFAULT
                    .withScale(2)
                    .withItemSize(1)
                    .withMaxItems(1 + random.nextInt(60))
                    .withPairedFraction(trial % 4 == 0 ? 0.5 : 1.0);
            RandomSystems.Case c = RandomSystems.generate(random, params);
            check(c, SCALAR, random, 1e-12, "seed " + seed + " trial " + trial + " " + c.description());
        }
    }

    @Test
    void wideScalingIsAccurateOrFlagged() {
        // observed with this seed: 100 of 300 factorizations armed (before the perturbation correction, their worst
        // unrefined berr was 0.98)
        double[] armed = wideScalingSafetyNet(SCALAR, RandomSystems.Params.DEFAULT.withItemSize(1), 1130L, 300);
        assertTrue(armed[0] > 0 && armed[0] < 150, "armed " + armed[0]);
        // the perturbation correction makes even the unrefined solves of the armed factorizations accurate
        assertTrue(armed[1] <= 1e-12, "worst unrefined berr of the armed factorizations " + armed[1]);
    }

    /**
     * Row and column scale factors over 16 orders of magnitude: one-pass equilibration can make good pivots look
     * tiny, and the kernel then perturbs them. Safety net (D21): every unrefined solve either meets R41 or comes from
     * a factorization that armed refinement. Returns the number of armed factorizations and the worst unrefined
     * backward error among them.
     */
    static double[] wideScalingSafetyNet(LuOptions options, RandomSystems.Params params, long seed, int trials) {
        Random random = new Random(seed);
        int armedCount = 0;
        double worstArmed = 0;
        for (int trial = 0; trial < trials; trial++) {
            RandomSystems.Case c = RandomSystems.generate(random, params.withMaxItems(1 + random.nextInt(60)));
            CscMatrix a = c.matrix();
            double[][] dense = a.toDense();
            LuAnalysis analysis = LuAnalysis.analyze(a.pattern(), c.blocks(), options.toBuilder().accuracyPolicy(LuOptions.AccuracyPolicy.NONE).build());
            try (LuFactorization f = analysis.newFactorization()) {
                f.factorize(analysis.entryMap(), a.values());
                boolean armed = f.report().refinementArmed();
                armedCount += armed ? 1 : 0;
                for (boolean transposed : new boolean[] {false, true}) {
                    double[] b = new double[a.size()];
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
                    if (armed) {
                        worstArmed = Math.max(worstArmed, berr);
                    } else {
                        assertTrue(berr <= 1e-12, "seed " + seed + " trial " + trial + " berr " + berr + " " + c.description());
                    }
                }
            }
        }
        return new double[] {armedCount, worstArmed};
    }

    @Test
    void indicatorsMatchADenseFactorizationOfTheEquilibratedMatrix() {
        // badly scaled 4x4 matrix with fill and a non-identity elimination order; the indicators are recomputed from a
        // dense LU without pivoting of R A C (power-of-2 row then column max-norm equilibration) in slot order
        // (scale factors chosen so that the elimination order of the minimum degree ordering has growth: maxL 20,
        // rgrowth 0.14)
        double[][] base = {{1, 2, 0, 2}, {2, 1, 2, 0}, {0, 2, 1, 2}, {2, 0, 2, 1.5}};
        double[] r = {8, 1e-3, 1, 1e-2};
        double[] c = {1e-1, 1e2, 1e1, 1};
        double[][] d = new double[4][4];
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                d[i][j] = r[i] * base[i][j] * c[j];
            }
        }
        CscMatrix m = matrix(d);
        // pairing: column j with row (j + 1) % 4 permuted rows: A' = A with rows rotated, so slots differ from columns
        double[][] rotated = new double[4][];
        for (int i = 0; i < 4; i++) {
            rotated[(i + 1) % 4] = d[i];
        }
        CscMatrix mr = matrix(rotated);
        int[] pairing = {1, 2, 3, 0};
        LuAnalysis a = LuAnalysis.analyze(mr.pattern(), BlockStructure.of(pairing, new int[] {0, 1, 2, 3}), SCALAR);
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), mr.values());
            FactorizationReport report = f.report();
            assertEquals(0, report.perturbedPivots());
            double[][] e = equilibrate(rotated);
            int n = 4;
            double[][] b = new double[n][n];
            for (int s = 0; s < n; s++) {
                for (int t = 0; t < n; t++) {
                    b[s][t] = e[a.rowOfSlot[s]][a.columnOfSlot[t]];
                }
            }
            double[] colMax = new double[n];
            for (int t = 0; t < n; t++) {
                for (int s = 0; s < n; s++) {
                    colMax[t] = Math.max(colMax[t], Math.abs(b[s][t]));
                }
            }
            double minPivot = Double.POSITIVE_INFINITY;
            double maxL = 0;
            for (int k = 0; k < n; k++) {
                minPivot = Math.min(minPivot, Math.abs(b[k][k]));
                for (int i = k + 1; i < n; i++) {
                    b[i][k] /= b[k][k];
                    maxL = Math.max(maxL, Math.abs(b[i][k]));
                    for (int j = k + 1; j < n; j++) {
                        b[i][j] -= b[i][k] * b[k][j];
                    }
                }
            }
            double rgrowth = 1;
            for (int k = 0; k < n; k++) {
                double uMax = 0;
                for (int i = 0; i <= k; i++) {
                    uMax = Math.max(uMax, Math.abs(b[i][k]));
                }
                rgrowth = Math.min(rgrowth, colMax[k] / uMax);
            }
            assertEquals(minPivot, report.minScaledPivot(), 1e-12 * minPivot);
            assertEquals(maxL, report.maxScaledL(), 1e-12 * maxL);
            assertEquals(rgrowth, report.reciprocalPivotGrowth(), 1e-12 * rgrowth);
            assertTrue(maxL > 1 && rgrowth < 1, "non-trivial indicators: maxL " + maxL + " rgrowth " + rgrowth);
        }
        assertEquals(4, m.size());
    }

    /** Power-of-2 row then column max-norm equilibration (decision D18), as the solver's virtual scaling. */
    static double[][] equilibrate(double[][] d) {
        int n = d.length;
        double[][] e = new double[n][];
        for (int i = 0; i < n; i++) {
            e[i] = d[i].clone();
            double max = 0;
            for (double v : e[i]) {
                max = Math.max(max, Math.abs(v));
            }
            double s = max > 0 ? Math.scalb(1.0, -Math.getExponent(max)) : 1;
            for (int j = 0; j < n; j++) {
                e[i][j] *= s;
            }
        }
        for (int j = 0; j < n; j++) {
            double max = 0;
            for (int i = 0; i < n; i++) {
                max = Math.max(max, Math.abs(e[i][j]));
            }
            double s = max > 0 ? Math.scalb(1.0, -Math.getExponent(max)) : 1;
            for (int i = 0; i < n; i++) {
                e[i][j] *= s;
            }
        }
        return e;
    }

    @Test
    void oversizedVectorsKeepTheirExtraValues() {
        CscMatrix m = matrix(new double[][] {{2, 1}, {1, 2}});
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.none(2), SCALAR);
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), m.values());
            double[] b = {3, 3, 42};
            f.solve(b);
            assertArrayEquals(new double[] {1, 1, 42}, b, 1e-15);
            double[] bt = {3, 3, -7};
            f.solveTransposed(bt);
            assertArrayEquals(new double[] {1, 1, -7}, bt, 1e-15);
        }
    }

    @Test
    void orderZeroAndOne() {
        LuAnalysis empty = LuAnalysis.analyze(new CscPattern(0, new int[] {0}, new int[0]), BlockStructure.none(0), SCALAR);
        try (LuFactorization f = empty.newFactorization()) {
            f.factorize(empty.entryMap(), new double[0]);
            double[] b = new double[0];
            f.solve(b);
            f.solveTransposed(b);
            assertEquals(1, f.report().reciprocalPivotGrowth());
        }
        CscMatrix one = matrix(new double[][] {{4}});
        LuAnalysis a = LuAnalysis.analyze(one.pattern(), BlockStructure.none(1), SCALAR);
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), one.values());
            double[] b = {2};
            f.solve(b);
            assertEquals(0.5, b[0]);
            b[0] = 2;
            f.solveTransposed(b);
            assertEquals(0.5, b[0]);
            assertSame(a, f.analysis());
        }
    }

    static CscMatrix matrix(double[][] dense) {
        int n = dense.length;
        CscMatrix.Builder b = CscMatrix.builder(n);
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < n; i++) {
                if (dense[i][j] != 0 || i == j) {
                    b.add(i, j, dense[i][j]);
                }
            }
        }
        return b.build();
    }

    @Test
    void refactorizationWithNewValuesAndReportsAndCounters() {
        CscMatrix m = matrix(new double[][] {{4, 1, 0}, {1, 4, 1}, {0, 1, 4}});
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.none(3), SCALAR);
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), m.values());
            FactorizationReport r = f.report();
            assertFalse(r.refinementArmed());
            assertEquals(0, r.perturbedPivots());
            assertEquals(0, r.inBlockSwaps());
            assertTrue(r.minScaledPivot() > 0.5 && r.minScaledPivot() <= 2, "min pivot " + r.minScaledPivot());
            assertTrue(r.maxScaledL() > 0 && r.maxScaledL() < 1);
            assertTrue(r.reciprocalPivotGrowth() > 0.4);
            assertTrue(r.nanos() >= 0);
            // values change, pattern stays: solve with the new factors only
            double[] values = m.values().clone();
            for (int e = 0; e < values.length; e++) {
                values[e] *= 2;
            }
            f.factorize(a.entryMap(), values);
            values[0] = 1000; // later changes of the caller array do not affect the factors
            double[] b = {5, 6, 5};
            f.solve(b);
            assertArrayEquals(new double[] {0.5, 0.5, 0.5}, b, 1e-15);
            LuCounters counters = f.counters();
            assertEquals(2, counters.getFactorizations());
            assertEquals(1, counters.getSolves());
            assertEquals(0, counters.getTransposedSolves());
            assertEquals(0, counters.getFailedFactorizations());
            assertEquals(0, counters.getArmedFactorizations());
            assertEquals(0, counters.getPerturbedFactorizations());
            assertTrue(counters.getFactorizationNanos() >= 0 && counters.getSolveNanos() >= 0);
        }
    }

    @Test
    void lifecycleErrors() {
        CscMatrix m = matrix(new double[][] {{2, 1}, {1, 2}});
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.none(2), SCALAR);
        LuAnalysis other = LuAnalysis.analyze(m.pattern(), BlockStructure.none(2), SCALAR);
        LuFactorization f = a.newFactorization();
        double[] b = {1, 1};
        assertThrows(IllegalStateException.class, () -> f.solve(b));
        assertThrows(IllegalStateException.class, f::report);
        assertThrows(IllegalArgumentException.class, () -> f.factorize(other.entryMap(), m.values()));
        assertThrows(IllegalArgumentException.class, () -> f.factorize(a.entryMap(), new double[2]));
        assertThrows(NullPointerException.class, () -> f.factorize(null, m.values()));
        assertThrows(NullPointerException.class, () -> f.factorize(a.entryMap(), null));
        f.factorize(a.entryMap(), m.values());
        assertThrows(IllegalArgumentException.class, () -> f.solve(new double[1]));
        assertThrows(NullPointerException.class, () -> f.solveTransposed(null));
        f.close();
        f.close();
        assertThrows(IllegalStateException.class, () -> f.solve(b));
        assertThrows(IllegalStateException.class, () -> f.solveTransposed(b));
        assertThrows(IllegalStateException.class, () -> f.factorize(a.entryMap(), m.values()));
        assertThrows(IllegalStateException.class, f::report);
    }

    @Test
    void zeroPivotIsPerturbed() {
        // the paired diagonal entry of column 0 is an explicit zero: the scalar kernel perturbs it (static pivoting)
        CscMatrix m = matrix(new double[][] {{0, 1}, {1, 1}});
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.none(2), SCALAR);
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), m.values());
            FactorizationReport r = f.report();
            assertEquals(1, r.perturbedPivots());
            assertEquals(0, r.minScaledPivot());
            assertTrue(r.refinementArmed());
            assertEquals(1, f.counters().getPerturbedFactorizations());
            assertEquals(1, f.counters().getArmedFactorizations());
        }
        // without perturbation the tiny pivot is reported as singular, and the factorization is unusable
        LuAnalysis strict = LuAnalysis.analyze(m.pattern(), BlockStructure.none(2), SCALAR.toBuilder().perturbation(false).build());
        try (LuFactorization f = strict.newFactorization()) {
            SingularMatrixException e = assertThrows(SingularMatrixException.class, () -> f.factorize(strict.entryMap(), m.values()));
            assertTrue(e.getMessage().contains("block 0"), e.getMessage());
            assertThrows(IllegalStateException.class, () -> f.solve(new double[2]));
            assertEquals(1, f.counters().getFailedFactorizations());
            // a regular matrix afterwards factorizes normally (work vector cleared after the failure)
            double[] regular = {2, 1, 1, 2};
            f.factorize(strict.entryMap(), regular);
            double[] b = {3, 3};
            f.solve(b);
            assertArrayEquals(new double[] {1, 1}, b, 1e-15);
        }
    }

    @Test
    void nonFiniteValuesDetectedInEveryPositionClass() {
        // tridiagonal 4x4 with an explicit zero at (0, 3) and (3, 0): positions on the diagonal, in L, in U and on the
        // explicit zero, for NaN and both infinities
        double[][] d = {{4, 1, 0, 0}, {1, 4, 1, 0}, {0, 1, 4, 1}, {0, 0, 1, 4}};
        CscMatrix.Builder builder = CscMatrix.builder(4);
        for (int j = 0; j < 4; j++) {
            for (int i = 0; i < 4; i++) {
                if (d[i][j] != 0 || i + j == 3 && i != j) {
                    builder.add(i, j, d[i][j]);
                }
            }
        }
        CscMatrix m = builder.build();
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.none(4), SCALAR);
        int[] slot = a.slotOfColumn;
        boolean[] classes = new boolean[4];
        try (LuFactorization f = a.newFactorization()) {
            for (int c = 0; c < 4; c++) {
                for (int e = m.pattern().columnStart(c); e < m.pattern().columnStart(c + 1); e++) {
                    int r = m.pattern().rowIndex(e);
                    int positionClass = m.values()[e] == 0 ? 3 : Integer.compare(a.slotOfRow[r], slot[c]) + 1; // 0: U, 1: diagonal, 2: L
                    classes[positionClass] = true;
                    for (double bad : new double[] {Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY}) {
                        double[] values = m.values().clone();
                        values[e] = bad;
                        assertThrows(NonFiniteValueException.class, () -> f.factorize(a.entryMap(), values), "entry " + e + " value " + bad);
                        assertThrows(IllegalStateException.class, () -> f.solve(new double[4]));
                    }
                    // the factorization recovers with finite values
                    f.factorize(a.entryMap(), m.values());
                    double[] b = {5, 6, 6, 5};
                    f.solve(b);
                    assertArrayEquals(new double[] {1, 1, 1, 1}, b, 1e-14);
                }
            }
        }
        assertArrayEquals(new boolean[] {true, true, true, true}, classes);
    }

    /**
     * NaN and both infinities in every entry of a matrix, one at a time: each factorization fails with
     * {@link NonFiniteValueException}, and the next factorization with the finite values succeeds (work vector cleared).
     */
    static void checkNonFiniteInEveryEntry(CscMatrix m, BlockStructure blocks, LuOptions options) {
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), blocks, options);
        int n = m.size();
        double[][] dense = m.toDense();
        try (LuFactorization f = a.newFactorization()) {
            for (int e = 0; e < m.pattern().nonZeroCount(); e++) {
                for (double bad : new double[] {Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY}) {
                    double[] values = m.values().clone();
                    values[e] = bad;
                    assertThrows(NonFiniteValueException.class, () -> f.factorize(a.entryMap(), values), "entry " + e + " value " + bad);
                    assertThrows(IllegalStateException.class, () -> f.solve(new double[n]));
                }
                f.factorize(a.entryMap(), m.values());
                double[] b = new double[n];
                for (int i = 0; i < n; i++) {
                    b[i] = i + 1;
                }
                double[] x = b.clone();
                f.solve(x);
                assertTrue(Accuracy.backwardError(dense, x, b, false) <= 1e-14);
            }
        }
    }

    @Test
    void overflowWithFiniteValuesIsDecidedByTheFallback() {
        // diagonal pivoting on [[1e298, 1e305], [1e305, 1e305]]: the first scaled pivot (1e-7) is accepted, the
        // multiplier is 1e7 and the second pivot overflows to -infinity. The values are finite and the matrix regular:
        // the threshold-pivoting fallback factorizes it (decision D57)
        double[][] d = {{1e298, 1e305}, {1e305, 1e305}};
        CscMatrix m = matrix(d);
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.of(new int[] {0, 1}, new int[] {0, 1}), SCALAR);
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), m.values());
            assertEquals(FactorizationReport.Kind.FALLBACK, f.report().kind());
            assertEquals(1, f.counters().getOverflowFallbacks());
            double[] b = {1e305, 2e305};
            double[] x = b.clone();
            f.solve(x);
            assertTrue(Accuracy.backwardError(d, x, b, false) <= 1e-15);
            // with a non-finite value, the overflow is reported
            CscMatrix nan = matrix(new double[][] {{1e298, 1e305}, {Double.POSITIVE_INFINITY, 1e305}});
            NonFiniteValueException e = assertThrows(NonFiniteValueException.class, () -> f.factorize(a.entryMap(), nan.values()));
            assertTrue(e.getMessage().contains("block"), e.getMessage());
            assertEquals(1, f.counters().getOverflowFallbacks());
        }
    }

    @Test
    void nonFiniteRightHandSideGivesNonFiniteSolution() {
        CscMatrix m = matrix(new double[][] {{2, 1}, {1, 2}});
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.none(2), SCALAR);
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), m.values());
            double[] b = {Double.NaN, 1};
            f.solve(b);
            assertTrue(Double.isNaN(b[0]) && Double.isNaN(b[1]));
            // and the next solve is not polluted
            double[] b2 = {3, 3};
            f.solve(b2);
            assertArrayEquals(new double[] {1, 1}, b2, 1e-15);
        }
    }

    @Test
    void scalingUsedForPivotIndicatorsOnly() {
        // badly scaled rows and columns (1e-8 .. 1e8): same scaled indicators as the unscaled matrix, exact solution
        double[][] d = {{4, 1, 0}, {1, 4, 1}, {0, 1, 4}};
        double[] r = {1e8, 1, 1e-8};
        double[] c = {1e-8, 1e4, 1};
        double[][] scaled = new double[3][3];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                scaled[i][j] = r[i] * d[i][j] * c[j];
            }
        }
        CscMatrix m = matrix(scaled);
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.none(3), SCALAR);
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), m.values());
            assertFalse(f.report().refinementArmed());
            assertTrue(f.report().minScaledPivot() > 0.5);
            double[] b = new double[3];
            double[] x = {1 / c[0], 2 / c[1], 3 / c[2]};
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    b[i] += scaled[i][j] * x[j];
                }
            }
            double[] sol = b.clone();
            f.solve(sol);
            assertTrue(Accuracy.backwardError(scaled, sol, b, false) < 1e-15);
        }
    }

    @Test
    void rescaleEveryFactorizationOption() {
        // with scale factors frozen at the first factorization, a row multiplied by 1e10 later looks like growth;
        // recomputing them at every factorization gives the indicators of the new values
        CscMatrix m = matrix(new double[][] {{4, 1, 0}, {1, 4, 1}, {0, 1, 4}});
        double[] values = m.values().clone();
        double[] grown = values.clone();
        for (int e = m.pattern().columnStart(0); e < m.pattern().columnStart(3); e++) {
            if (m.pattern().rowIndex(e) == 1) {
                grown[e] *= 1e10;
            }
        }
        for (boolean rescale : new boolean[] {false, true}) {
            LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.none(3), SCALAR.toBuilder().rescaleEveryFactorization(rescale).build());
            try (LuFactorization f = a.newFactorization()) {
                f.factorize(a.entryMap(), values);
                f.factorize(a.entryMap(), grown);
                assertEquals(!rescale, f.report().refinementArmed());
            }
        }
    }

    @Test
    void powerOfTwoScaleMatchesScalb() {
        // the bit construction must give exactly 2^-e, from the largest normal down to subnormal maxima
        double[] maxima = {1, 1.5, 2, 0.75, 3e-300, Double.MIN_NORMAL, Double.MIN_VALUE, 1e-310, 1e300, Double.MAX_VALUE, 0x1.0p1022, 0x1.0p1023};
        for (double max : maxima) {
            double expected = Math.scalb(1.0, -Math.getExponent(max));
            assertEquals(Double.doubleToRawLongBits(expected), Double.doubleToRawLongBits(LuFactorization.powerOfTwoScale(max)), "max " + max);
            double scaled = max * LuFactorization.powerOfTwoScale(max);
            if (max >= Double.MIN_NORMAL) {
                assertTrue(scaled >= 1 && scaled < 2, "max " + max);
            }
        }
        assertEquals(1, LuFactorization.powerOfTwoScale(0));
        assertEquals(1, LuFactorization.powerOfTwoScale(Double.NaN));
        assertEquals(1, LuFactorization.powerOfTwoScale(Double.POSITIVE_INFINITY));
    }
}
