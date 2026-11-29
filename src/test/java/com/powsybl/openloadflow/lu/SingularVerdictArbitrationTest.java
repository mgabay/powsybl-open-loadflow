/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

import org.junit.jupiter.api.Test;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Arbitration of the singular verdicts of static factorizations with perturbed pivots by the threshold-pivoting
 * fallback: a static pairing that no longer suits the values
 * (exact zeros on its pivots) must not make a regular matrix reported singular, singular matrices stay reported
 * singular, and a map whose verdicts keep being overruled goes directly to the fallback.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class SingularVerdictArbitrationTest {

    private static final double ACCURACY_TARGET = 1e-12;

    /** Options of the generic adapter of Open Load Flow (supervariables), and the defaults. */
    private static final LuOptions[] OPTIONS = {LuOptions.builder().supervariables(true).build(), LuOptions.DEFAULT};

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

    /**
     * Two cyclic permutations: column {@code j} has the value {@code matched} at row {@code (j + 1) % n} and
     * {@code other} at row {@code (j + 2) % n}.
     */
    private static double[][] twoCycles(int n, double matched, double other) {
        double[][] d = new double[n][n];
        for (int j = 0; j < n; j++) {
            d[(j + 1) % n][j] = matched;
            d[(j + 2) % n][j] = other;
        }
        return d;
    }

    /** Sparse copy of {@code d} on the pattern of {@code pattern}'s non-zeros (explicit zeros where {@code d} is zero). */
    private static CscMatrix onPattern(double[][] pattern, double[][] d) {
        int n = d.length;
        CscMatrix.Builder b = CscMatrix.builder(n);
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < n; i++) {
                if (pattern[i][j] != 0) {
                    b.add(i, j, d[i][j]);
                }
            }
        }
        return b.build();
    }

    /**
     * Analysis with a weighted matching of values whose entries at rows {@code (j + 1) % n} dominate, then values where
     * they vanish, leaving the regular cyclic permutation of the entries at rows {@code (j + 2) % n}: every static pivot
     * is exactly zero (as the unit entries of a structure mapped by Open Load Flow onto a reference structure, off the
     * pivots of a matching). Without arbitration, the orders 6 to 9 were reported singular.
     */
    @Test
    void cyclicPermutationsOnZeroStaticPivots() {
        Random random = new Random(57);
        StringBuilder rescuedOrders = new StringBuilder();
        for (LuOptions options : OPTIONS) {
            for (int n = 3; n <= 12; n++) {
                double[][] pattern = twoCycles(n, 10, 1);
                CscMatrix initial = onPattern(pattern, pattern);
                LuAnalysis a = LuAnalysis.analyze(initial.pattern(), BlockStructure.none(n), options, initial.values());
                double[][] d = new double[n][n];
                for (int j = 0; j < n; j++) {
                    d[(j + 2) % n][j] = j + 1d;
                }
                CscMatrix m = onPattern(pattern, d);
                try (LuFactorization f = a.newFactorization()) {
                    f.factorize(a.entryMap(), initial.values());
                    f.factorize(a.entryMap(), m.values());
                    assertTrue(f.report().perturbedPivots() > 0, "order " + n);
                    boolean rescued = f.counters().getRescuedSingularVerdicts() == 1;
                    // the fallback also replaces the static factorization when refinement cannot correct more than 8
                    // perturbed pivots, or when the growth makes the static condition estimate unreliable
                    assertEquals(f.counters().getFallbacks() == 1, f.report().kind() == FactorizationReport.Kind.FALLBACK, "order " + n);
                    assertTrue(!rescued || f.counters().getFallbacks() == 1, "order " + n);
                    if (rescued) {
                        rescuedOrders.append(n).append(' ');
                    }
                    assertTrue(f.report().conditionEstimate() < 1e3, "order " + n + ": " + f.report().conditionEstimate());
                    assertTrue(solveAndCheck(f, d, random, false) <= ACCURACY_TARGET, "order " + n);
                    assertTrue(solveAndCheck(f, d, random, true) <= ACCURACY_TARGET, "order " + n);
                    assertFalse(f.accuracyTargetMissed());
                    assertEquals(0, f.counters().getDirectFallbacks());
                    // the next factorization tries the static path again
                    f.factorize(a.entryMap(), initial.values());
                    assertEquals(FactorizationReport.Kind.FULL, f.report().kind());
                    assertTrue(solveAndCheck(f, pattern, random, false) <= ACCURACY_TARGET, "order " + n);
                }
            }
        }
        // the orders whose static verdict was singular, all rescued: which orders get a false verdict depends on the growth
        // of their static factors and on rounding (an effect of the kernel, not an invariant), pinned here so that a
        // change of the kernel or of the counters is noticed
        assertEquals("3 4 5 6 7 8 9 3 4 5 6 7 8 9 ", rescuedOrders.toString());
    }

    /**
     * The Jacobian of the Open Load Flow test that found the defect (resource {@code luMappedIeee14Jacobian.txt}): an
     * IEEE 14 bus structure mapped onto a reference structure, paired by a weighted matching of earlier values, whose
     * current values put 8 exact zeros on static pivots. Without arbitration, the correction of the 8 perturbed pivots
     * was reported singular; the matrix is regular (dense reference) and solved to the accuracy target.
     */
    @Test
    void mappedIeee14Jacobian() throws IOException {
        List<String> lines;
        try (BufferedReader reader = new BufferedReader(new InputStreamReader(
                Objects.requireNonNull(getClass().getResourceAsStream("/luMappedIeee14Jacobian.txt")), StandardCharsets.UTF_8))) {
            lines = reader.lines().filter(l -> !l.startsWith("#")).toList();
        }
        int n = Integer.parseInt(lines.get(0).split(" ")[0]);
        int[] colStart = Arrays.stream(lines.get(1).split(" ")).mapToInt(Integer::parseInt).toArray();
        int[] rowIndex = Arrays.stream(lines.get(2).split(" ")).mapToInt(Integer::parseInt).toArray();
        double[] initial = Arrays.stream(lines.get(3).split(" ")).mapToDouble(Double::parseDouble).toArray();
        double[] values = Arrays.stream(lines.get(4).split(" ")).mapToDouble(Double::parseDouble).toArray();
        CscPattern pattern = new CscPattern(n, colStart, rowIndex);
        double[][] d = new double[n][n];
        for (int j = 0; j < n; j++) {
            for (int e = colStart[j]; e < colStart[j + 1]; e++) {
                d[rowIndex[e]][j] += values[e];
            }
        }
        Random random = new Random(5759);
        for (LuOptions options : OPTIONS) {
            LuAnalysis a = LuAnalysis.analyze(pattern, BlockStructure.none(n), options, initial);
            try (LuFactorization f = a.newFactorization()) {
                f.factorize(a.entryMap(), initial);
                f.factorize(a.entryMap(), values);
                assertTrue(f.report().perturbedPivots() > 0);
                assertTrue(f.report().conditionEstimate() < 100, "condition estimate " + f.report().conditionEstimate()); // dense: 3.3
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
                    assertTrue(Accuracy.backwardError(d, x, b, transposed) <= ACCURACY_TARGET);
                    // the solution of the regular matrix: forward error within 10 condcw eps (condition number 3.3)
                    assertTrue(Accuracy.forwardError(x, Accuracy.reference(d, b, transposed)) <= 1e-14);
                }
            }
        }
    }

    /**
     * Random case of {@link #randomRegularMatricesWithZeroedPivots()}: values given to the analysis (the entries of a
     * random permutation {@code P} dominate), and regular values (exact zeros on the entries of {@code P} in a random
     * subset of the columns, another permutation {@code Q} dominating every column), on the same pattern.
     */
    private record ZeroedPivotCase(double[][] initial, double[][] values, double[][] pattern, int[] q) {

        static ZeroedPivotCase generate(Random random) {
            int n = 4 + random.nextInt(57);
            int[] p = RandomSystems.permutation(random, n);
            int[] q = RandomSystems.permutation(random, n);
            boolean[][] structural = new boolean[n][n];
            for (int j = 0; j < n; j++) {
                structural[p[j]][j] = true;
                structural[q[j]][j] = true;
                for (int k = random.nextInt(4); k > 0; k--) {
                    structural[random.nextInt(n)][j] = true;
                }
            }
            double[][] initial = new double[n][n];
            double[][] d = new double[n][n];
            for (int j = 0; j < n; j++) {
                int others = 0;
                for (int i = 0; i < n; i++) {
                    others += structural[i][j] && i != q[j] ? 1 : 0;
                }
                boolean zeroed = random.nextInt(3) > 0 || j == 0;
                for (int i = 0; i < n; i++) {
                    if (!structural[i][j]) {
                        continue;
                    }
                    double small = (random.nextDouble() - 0.5) / Math.max(1, others); // |column sum of the others| < 1/2
                    initial[i][j] = i == p[j] ? 10 + random.nextDouble() : small;
                    if (i == q[j]) {
                        d[i][j] = random.nextBoolean() ? 1 + random.nextDouble() : -1 - random.nextDouble();
                    } else {
                        d[i][j] = i == p[j] && zeroed ? 0 : small;
                    }
                }
            }
            double[][] pattern = new double[n][n];
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    pattern[i][j] = structural[i][j] ? 1 : 0;
                }
            }
            return new ZeroedPivotCase(initial, d, pattern, q);
        }
    }

    /**
     * Random regular matrices: an analysis paired on a random permutation {@code P} whose entries dominate the values
     * given to the analysis, then values where the entries of {@code P} are exactly zero on a random subset of the
     * columns (at least one) and another permutation {@code Q} dominates every column (so that the matrix is regular and
     * well conditioned: {@code A Q^T} is strictly diagonally dominant by columns). No singular verdict, and the accuracy target is met.
     */
    @Test
    void randomRegularMatricesWithZeroedPivots() {
        Random random = new Random(5757);
        int rescued = 0;
        int perturbed = 0;
        for (int trial = 0; trial < 1000; trial++) {
            ZeroedPivotCase c = ZeroedPivotCase.generate(random);
            CscMatrix a0 = onPattern(c.pattern(), c.initial());
            CscMatrix m = onPattern(c.pattern(), c.values());
            double[][] d = c.values();
            LuOptions options = OPTIONS[trial % 2];
            LuAnalysis a = LuAnalysis.analyze(a0.pattern(), BlockStructure.none(d.length), options, a0.values());
            try (LuFactorization f = a.newFactorization()) {
                f.factorize(a.entryMap(), m.values());
                assertTrue(solveAndCheck(f, d, random, false) <= ACCURACY_TARGET, "trial " + trial);
                assertTrue(solveAndCheck(f, d, random, true) <= ACCURACY_TARGET, "trial " + trial);
                assertFalse(f.accuracyTargetMissed(), "trial " + trial);
                rescued += (int) f.counters().getRescuedSingularVerdicts();
                perturbed += f.report().perturbedPivots() > 0 ? 1 : 0;
            }
        }
        // the zeroed pivots are perturbed in most trials, and the arbitration is exercised
        assertTrue(perturbed > 500, "perturbed " + perturbed);
        assertTrue(rescued >= 10, "rescued " + rescued);
    }

    /**
     * The random cases of {@link #randomRegularMatricesWithZeroedPivots()} made singular, or near singular, by a rank-1
     * change of one dominant entry {@code (q_j, j)}: {@code det(A + t e_i e_j^T) = det(A) (1 + t (A^-1)_ji)} vanishes for
     * {@code t = -1 / (A^-1)_ji}, taken {@code (1 + delta)} times (cases found missing by a numerical review).
     * Near singular ({@code delta = 1e-6}): regular and solved to the accuracy target. At {@code delta = 0}, rounding leaves about
     * half of the matrices exactly singular, the others with scaled condition numbers from 1e10 to beyond 1e19
     * (unscaled: 1e16 and more): each is reported singular, never overruled by the fallback, or regular with solves
     * meeting the accuracy target (280 of 300 are reported singular; the numerical review checked with exact determinants that the
     * matrices reported regular are regular, with scaled condition numbers 2.3e10 to 1.2e12).
     */
    @Test
    void randomSingularAndNearSingularMatricesWithZeroedPivots() {
        Random random = new Random(5762);
        int singular = 0;
        for (int trial = 0; trial < 300; trial++) {
            ZeroedPivotCase c = ZeroedPivotCase.generate(random);
            double[][] d = c.values();
            int n = d.length;
            // (A^-1)_(j, q_j) for each column j, from the dense reference solves of A x = e_(q_j)
            int jj = 0;
            double best = 0;
            for (int j = 0; j < n; j++) {
                double[] e = new double[n];
                e[c.q()[j]] = 1;
                double inverseEntry = Accuracy.reference(d, e, false)[j];
                if (Math.abs(inverseEntry) > Math.abs(best)) {
                    best = inverseEntry;
                    jj = j;
                }
            }
            CscMatrix a0 = onPattern(c.pattern(), c.initial());
            LuAnalysis a = LuAnalysis.analyze(a0.pattern(), BlockStructure.none(n), OPTIONS[trial % 2], a0.values());
            for (double delta : new double[] {0, 1e-6}) {
                double[][] dd = new double[n][];
                for (int i = 0; i < n; i++) {
                    dd[i] = d[i].clone();
                }
                dd[c.q()[jj]][jj] -= (1 + delta) / best;
                CscMatrix m = onPattern(c.pattern(), dd);
                try (LuFactorization f = a.newFactorization()) {
                    if (delta == 0) {
                        try {
                            f.factorize(a.entryMap(), m.values());
                            assertTrue(solveAndCheck(f, dd, random, false) <= ACCURACY_TARGET, "trial " + trial);
                            assertTrue(solveAndCheck(f, dd, random, true) <= ACCURACY_TARGET, "trial " + trial);
                            assertFalse(f.accuracyTargetMissed(), "trial " + trial);
                        } catch (SingularMatrixException e) {
                            assertEquals(0, f.counters().getRescuedSingularVerdicts(), "trial " + trial);
                            singular++;
                        }
                    } else {
                        f.factorize(a.entryMap(), m.values());
                        assertTrue(solveAndCheck(f, dd, random, false) <= ACCURACY_TARGET, "trial " + trial);
                        assertTrue(solveAndCheck(f, dd, random, true) <= ACCURACY_TARGET, "trial " + trial);
                    }
                }
            }
        }
        assertTrue(singular >= 250, "singular " + singular);
    }

    /**
     * Sticky rule: after {@value LuFactorization#STICKY_RESCUES} consecutive rescued verdicts on one entry
     * map, its factorizations with perturbed pivots go directly to the fallback; without perturbed pivots they take the
     * static path again, which resets the count. Rescues of another map are counted separately, and the reference
     * factorization of a rescued matrix is factorized again by the restore and by partial factorizations.
     */
    @Test
    void stickyFallbackPerMap() {
        Random random = new Random(5758);
        int n = 5; // statically reported singular (see cyclicPermutationsOnZeroStaticPivots)
        double[][] pattern = twoCycles(n, 10, 1);
        CscMatrix good = onPattern(pattern, pattern);
        double[][] d = twoCycles(n, 0, 1);
        CscMatrix bad = onPattern(pattern, d);
        double[][] singularDense = new double[n][n];
        CscMatrix singular = onPattern(pattern, singularDense);
        LuAnalysis a = LuAnalysis.analyze(good.pattern(), BlockStructure.none(n), OPTIONS[0], good.values());
        EntryMap other = a.mapEntries(good.pattern());
        assertNotSame(a.entryMap(), other);
        try (LuFactorization f = a.newFactorization()) {
            LuCounters c = f.counters();
            f.factorize(a.entryMap(), bad.values());
            assertEquals(1, c.getRescuedSingularVerdicts());
            // a statically regular factorization of the map resets the count
            f.factorize(a.entryMap(), good.values());
            assertEquals(FactorizationReport.Kind.FULL, f.report().kind());
            for (int k = 1; k <= LuFactorization.STICKY_RESCUES; k++) {
                f.factorize(a.entryMap(), bad.values());
                assertEquals(1 + k, c.getRescuedSingularVerdicts());
                assertEquals(FactorizationReport.Kind.FALLBACK, f.report().kind());
                // factorizations of another map, statically regular, leave the count unchanged
                f.factorize(other, good.values());
                assertEquals(FactorizationReport.Kind.FULL, f.report().kind());
            }
            assertEquals(0, c.getDirectFallbacks());
            long fallbacks = c.getFallbacks();
            // fourth rescue in a row due: directly to the fallback, same accuracy
            f.factorize(a.entryMap(), bad.values());
            assertEquals(1 + LuFactorization.STICKY_RESCUES, c.getRescuedSingularVerdicts());
            assertEquals(1, c.getDirectFallbacks());
            assertEquals(fallbacks + 1, c.getFallbacks());
            assertEquals(FactorizationReport.Kind.FALLBACK, f.report().kind());
            assertTrue(f.report().perturbedPivots() > 0);
            assertTrue(f.report().conditionEstimate() < 1e3);
            assertTrue(solveAndCheck(f, d, random, false) <= ACCURACY_TARGET);
            assertTrue(solveAndCheck(f, d, random, true) <= ACCURACY_TARGET);
            // a singular matrix is still reported singular, directly by the fallback, and the map stays in direct mode
            SingularMatrixException e = assertThrows(SingularMatrixException.class, () -> f.factorize(a.entryMap(), singular.values()));
            assertTrue(e.getMessage().contains("threshold pivoting") && e.getMessage().contains("skipped"), e.getMessage());
            assertEquals(2, c.getDirectFallbacks());
            f.factorize(a.entryMap(), bad.values());
            assertEquals(3, c.getDirectFallbacks());
            // the other map has its own count: its rescue is not direct
            f.factorize(other, bad.values());
            assertEquals(2 + LuFactorization.STICKY_RESCUES, c.getRescuedSingularVerdicts());
            assertEquals(3, c.getDirectFallbacks());
            // no perturbed pivot: static path, and the count of the map is reset
            f.factorize(a.entryMap(), good.values());
            assertEquals(FactorizationReport.Kind.FULL, f.report().kind());
            f.factorize(a.entryMap(), bad.values());
            assertEquals(3 + LuFactorization.STICKY_RESCUES, c.getRescuedSingularVerdicts());
            assertEquals(3, c.getDirectFallbacks());

            // reference of a rescued matrix: the restore and partial factorizations factorize it again (its static
            // factors have perturbed pivots), with the same arbitration
            f.factorizeReference(a.entryMap(), bad.values());
            assertEquals(FactorizationReport.Kind.FALLBACK, f.report().kind());
            f.factorize(a.entryMap(), good.values());
            f.restoreReference();
            assertEquals(FactorizationReport.Kind.FALLBACK, f.report().kind());
            assertTrue(solveAndCheck(f, d, random, true) <= ACCURACY_TARGET);
            assertEquals(5 + LuFactorization.STICKY_RESCUES, c.getRescuedSingularVerdicts());
            f.factorizePartial(a.entryMap(), bad.values(), null, 0);
            assertEquals(FactorizationReport.Kind.PARTIAL_REQUESTED_FULL_PERFORMED, f.report().kind());
            assertEquals(6 + LuFactorization.STICKY_RESCUES, c.getRescuedSingularVerdicts());
            assertEquals(3, c.getDirectFallbacks());
            assertTrue(solveAndCheck(f, d, random, false) <= ACCURACY_TARGET);
        }
    }

    /**
     * The rescued verdicts counted by the sticky rule are forgotten at the start of a contingency (restore of
     * the reference, partial factorization) and at a new reference: the factorizations of a contingency do not depend on the contingencies
     * factorized before it.
     */
    @Test
    void rescuedVerdictsAreForgottenAtContingencyStarts() {
        int n = 5;
        double[][] pattern = twoCycles(n, 10, 1);
        CscMatrix good = onPattern(pattern, pattern);
        CscMatrix bad = onPattern(pattern, twoCycles(n, 0, 1));
        LuAnalysis a = LuAnalysis.analyze(good.pattern(), BlockStructure.none(n), OPTIONS[0], good.values());
        try (LuFactorization f = a.newFactorization()) {
            LuCounters c = f.counters();
            f.factorizeReference(a.entryMap(), good.values());
            Runnable[] contingencyStarts = {f::restoreReference, () -> f.factorizePartial(a.entryMap(), good.values(), null, 0),
                () -> f.factorizeReference(a.entryMap(), good.values())};
            for (Runnable start : contingencyStarts) {
                for (int k = 0; k < LuFactorization.STICKY_RESCUES; k++) {
                    f.factorize(a.entryMap(), bad.values());
                }
                start.run();
                long rescued = c.getRescuedSingularVerdicts();
                f.factorize(a.entryMap(), bad.values());
                assertEquals(rescued + 1, c.getRescuedSingularVerdicts());
                assertEquals(0, c.getDirectFallbacks());
                start.run();
            }
        }
    }

    /**
     * A reference factorization that ended on the fallback is factorized again by the restore (its static factors are
     * not those its solves used): with forced fallbacks, the restored factorization is a fallback again.
     */
    @Test
    void restoreOfAFallbackReference() {
        double[][] d = {{4, 1, 0}, {1, 4, 1}, {0, 1, 4}};
        double[][] other = {{5, 1, 0}, {1, 5, 1}, {0, 1, 5}};
        CscMatrix m = LuFactorizationTest.matrix(d);
        CscMatrix o = LuFactorizationTest.matrix(other);
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.none(3), LuOptions.builder().forceFallback(true).build());
        try (LuFactorization f = a.newFactorization()) {
            f.factorizeReference(a.entryMap(), m.values());
            assertEquals(FactorizationReport.Kind.FALLBACK, f.report().kind());
            f.factorize(a.entryMap(), o.values());
            f.restoreReference();
            assertEquals(FactorizationReport.Kind.FALLBACK, f.report().kind());
            assertEquals(3, f.counters().getFallbacks());
            assertTrue(solveAndCheck(f, d, new Random(5760), false) <= ACCURACY_TARGET);
            f.factorizePartial(a.entryMap(), o.values(), null, 0);
            assertEquals(FactorizationReport.Kind.PARTIAL_REQUESTED_FULL_PERFORMED, f.report().kind());
            assertEquals(1, f.counters().getPartialRequestedFullPerformed());
        }
    }

    /**
     * Exactly singular matrix (row 2 = 3 row 0 + row 1) whose zero pivot is perturbed, with factors of growth 2e7: the
     * correction is accepted, but the refinement of the static estimate's solves does not converge (static estimate
     * 1.2e10 without refinement): the fallback decides, and finds an exactly zero pivot.
     */
    @Test
    void singularMatrixWithLargeGrowthIsDecidedByTheFallback() {
        double[][] d = {
            {3, 55001843, 37735147},
            {58597449, 0, 17454412},
            {58597458, 165005529, 130659853},
        };
        CscMatrix m = LuFactorizationTest.matrix(d);
        int[] identity = {0, 1, 2};
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.of(identity, identity), LuOptions.DEFAULT);
        try (LuFactorization f = a.newFactorization()) {
            SingularMatrixException e = assertThrows(SingularMatrixException.class, () -> f.factorize(a.entryMap(), m.values()));
            assertTrue(e.getMessage().contains("threshold pivoting"), e.getMessage());
            assertEquals(0, f.counters().getRescuedSingularVerdicts());
        }
    }

    /**
     * Regular matrix whose static condition estimate (4e8) the growth of its factors (5e7, from a small first pivot)
     * makes unreliable ({@code eps x growth x estimate} about 4): the fallback decides, regular, and solves to the accuracy target.
     */
    @Test
    void unreliableRegularStaticEstimateIsDecidedByTheFallback() {
        double[][] d = {
            {2e-8, 1, 0, 0},
            {1, 1, 0, 0},
            {0, 0, 1, 1},
            {0, 0, 1, 1 + 1e-8},
        };
        CscMatrix m = LuFactorizationTest.matrix(d);
        int[] identity = {0, 1, 2, 3};
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.of(identity, identity), LuFactorizationTest.SCALAR);
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), m.values());
            assertEquals(1, f.counters().getUnreliableEstimateFallbacks());
            assertEquals(FactorizationReport.Kind.FALLBACK, f.report().kind());
            assertTrue(f.report().conditionEstimate() > 1e8 && f.report().conditionEstimate() < 1e10, "estimate " + f.report().conditionEstimate());
            Random random = new Random(5761);
            assertTrue(solveAndCheck(f, d, random, false) <= ACCURACY_TARGET);
            assertTrue(solveAndCheck(f, d, random, true) <= ACCURACY_TARGET);
        }
    }

    /** A 1x1 matrix with a subnormal value is regular and solved (power-of-2 scaling brings it to 1). */
    @Test
    void subnormalScalar() {
        CscMatrix m = LuFactorizationTest.matrix(new double[][] {{Double.MIN_VALUE * 3}});
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.none(1), LuOptions.DEFAULT);
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), m.values());
            double[] x = {Double.MIN_VALUE * 6};
            f.solve(x);
            assertEquals(2, x[0], 1e-15);
        }
    }

    /**
     * A column with a single tiny entry (what a cancelled rank-1 change can leave): regular, since column scaling makes
     * it well conditioned (scale invariance), as KLU and the dense LU also find it.
     */
    @Test
    void singleTinyEntryColumnIsRegular() {
        double[][] d = {
            {-0x1.0p-52, 1, 2},
            {0, 3, 1},
            {0, 1, 4},
        };
        CscMatrix m = LuFactorizationTest.matrix(d);
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.none(3), LuOptions.DEFAULT, m.values());
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), m.values());
            Random random = new Random(5763);
            assertTrue(solveAndCheck(f, d, random, false) <= ACCURACY_TARGET);
            assertTrue(solveAndCheck(f, d, random, true) <= ACCURACY_TARGET);
        }
    }
}
