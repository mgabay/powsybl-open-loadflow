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
 * fallback (decision D57 of the design, requirements R46 and R47): a static pairing that no longer suits the values
 * (exact zeros on its pivots) must not make a regular matrix reported singular, singular matrices stay reported
 * singular, and a map whose verdicts keep being overruled goes directly to the fallback.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class SingularVerdictArbitrationTest {

    private static final double R41 = 1e-12;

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
                    // beyond the correction's rank (more than 8 perturbed pivots), refinement cannot correct the
                    // perturbations and the fallback takes over without a static verdict
                    boolean beyondRank = f.report().perturbedPivots() > LowRankCorrection.MAX_RANK;
                    assertEquals(rescued || beyondRank, f.report().kind() == FactorizationReport.Kind.FALLBACK, "order " + n);
                    if (rescued) {
                        rescuedOrders.append(n).append(' ');
                    }
                    assertTrue(f.report().conditionEstimate() < 1e3, "order " + n + ": " + f.report().conditionEstimate());
                    assertTrue(solveAndCheck(f, d, random, false) <= R41, "order " + n);
                    assertTrue(solveAndCheck(f, d, random, true) <= R41, "order " + n);
                    assertFalse(f.accuracyTargetMissed());
                    assertEquals(0, f.counters().getDirectFallbacks());
                    // the next factorization tries the static path again
                    f.factorize(a.entryMap(), initial.values());
                    assertEquals(FactorizationReport.Kind.FULL, f.report().kind());
                    assertTrue(solveAndCheck(f, pattern, random, false) <= R41, "order " + n);
                }
            }
        }
        // the orders whose static verdict was singular, all rescued: which orders get a false verdict depends on the growth
        // of their static factors and on rounding (an effect of the kernel, not an invariant), pinned here so that a
        // change of the kernel or of the counters is noticed
        assertEquals("6 7 8 9 6 7 8 9 ", rescuedOrders.toString());
    }

    /**
     * The Jacobian of the Open Load Flow test that found the defect (resource {@code luMappedIeee14Jacobian.txt}): an
     * IEEE 14 bus structure mapped onto a reference structure, paired by a weighted matching of earlier values, whose
     * current values put 8 exact zeros on static pivots. Without arbitration, the correction of the 8 perturbed pivots
     * was reported singular; the matrix is regular (dense reference) and solved to R41.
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
                assertTrue(f.report().conditionEstimate() < 1e6, "condition estimate " + f.report().conditionEstimate());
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
                    assertTrue(Accuracy.backwardError(d, x, b, transposed) <= R41);
                    // the solution of the regular matrix (forward error bounded by the dense reference's accuracy)
                    assertTrue(Accuracy.forwardError(x, Accuracy.reference(d, b, transposed)) <= 1e-10);
                }
            }
        }
    }

    /**
     * Random regular matrices: an analysis paired on a random permutation {@code P} whose entries dominate the values
     * given to the analysis, then values where the entries of {@code P} are exactly zero on a random subset of the
     * columns (at least one) and another permutation {@code Q} dominates every column (so that the matrix is regular and
     * well conditioned: {@code A Q^T} is strictly diagonally dominant by columns). No singular verdict, and R41.
     */
    @Test
    void randomRegularMatricesWithZeroedPivots() {
        Random random = new Random(5757);
        int rescued = 0;
        int perturbed = 0;
        for (int trial = 0; trial < 1000; trial++) {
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
            CscMatrix a0 = onPattern(pattern, initial);
            CscMatrix m = onPattern(pattern, d);
            LuOptions options = OPTIONS[trial % 2];
            LuAnalysis a = LuAnalysis.analyze(a0.pattern(), BlockStructure.none(n), options, a0.values());
            try (LuFactorization f = a.newFactorization()) {
                f.factorize(a.entryMap(), m.values());
                assertTrue(solveAndCheck(f, d, random, false) <= R41, "trial " + trial);
                assertTrue(solveAndCheck(f, d, random, true) <= R41, "trial " + trial);
                assertFalse(f.accuracyTargetMissed(), "trial " + trial);
                rescued += (int) f.counters().getRescuedSingularVerdicts();
                perturbed += f.report().perturbedPivots() > 0 ? 1 : 0;
            }
        }
        // the zeroed pivots are perturbed in most trials, and the arbitration is exercised
        assertTrue(perturbed > 500, "perturbed " + perturbed);
        assertTrue(rescued >= 10, "rescued " + rescued); // 27 of the 1000 trials
    }

    /**
     * Sticky rule (decision D57): after {@value LuFactorization#STICKY_RESCUES} consecutive rescued verdicts on one entry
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
            assertTrue(solveAndCheck(f, d, random, false) <= R41);
            assertTrue(solveAndCheck(f, d, random, true) <= R41);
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
            assertTrue(solveAndCheck(f, d, random, true) <= R41);
            assertEquals(5 + LuFactorization.STICKY_RESCUES, c.getRescuedSingularVerdicts());
            f.factorizePartial(a.entryMap(), bad.values(), null, 0);
            assertEquals(FactorizationReport.Kind.PARTIAL_REQUESTED_FULL_PERFORMED, f.report().kind());
            assertEquals(6 + LuFactorization.STICKY_RESCUES, c.getRescuedSingularVerdicts());
            assertEquals(3, c.getDirectFallbacks());
            assertTrue(solveAndCheck(f, d, random, false) <= R41);
        }
    }
}
