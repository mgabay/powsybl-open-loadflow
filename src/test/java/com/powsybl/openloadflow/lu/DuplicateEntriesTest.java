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
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Duplicate entries of a pattern are summed ({@link CscPattern}, {@link EntryMap}) before the factorization reads the
 * values: the scaling, the comparison with the reference of a partial factorization, the condition estimate behind the
 * singularity verdict and the backward errors are those of the summed matrix, so that duplicates that cancel cannot
 * distort them.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class DuplicateEntriesTest {

    /**
     * The 2x2 identity with its entry (0, 0) given as two duplicates {@code big} and {@code 1 - big} (both exact in
     * double).
     */
    private static CscMatrix identityWithCancellingDuplicates(double big) {
        CscMatrix.Builder builder = CscMatrix.builder(2);
        builder.add(0, 0, big);
        builder.add(0, 0, 1 - big);
        builder.add(1, 1, 1);
        return builder.build();
    }

    /**
     * The identity matrix (condition number 1) given with cancelling duplicates is regular: taken one by one, the
     * duplicates would give a 1-norm of {@code 2 big} instead of 1 and an estimated condition number of about 2e12, above
     * the singularity threshold.
     */
    @Test
    void identityGivenWithCancellingDuplicatesIsNotSingular() {
        CscMatrix m = identityWithCancellingDuplicates(0x1.0p40);
        assertArrayEquals(new double[][] {{1, 0}, {0, 1}}, m.toDense());
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.none(2), LuOptions.DEFAULT);
        try (LuFactorization f = a.newFactorization()) {
            assertDoesNotThrow(() -> f.factorize(a.entryMap(), m.values()), "identity matrix reported singular");
            double[] x = {3, 5};
            f.solve(x);
            assertArrayEquals(new double[] {3, 5}, x, 0);
            assertEquals(1, f.conditionEstimate(m.values()), 1e-15);
        }
    }

    /**
     * With a change tolerance of 2^-48 (that of the Open Load Flow adapter), each duplicate changes by less than the
     * tolerance but their sum, the matrix entry, changes from 1 to {@code 1 + 2^-29}: compared one by one, the partial
     * factorization would keep the reference factors and return solutions with a backward error of about 2^-30 = 9.3e-10
     * on the actual matrix. Compared summed, the entry changes and is factorized.
     */
    @Test
    void partialFactorizationComparesSummedValues() {
        double big = 0x1.0p20;
        CscMatrix m = identityWithCancellingDuplicates(big);
        LuOptions options = LuOptions.builder().partialChangeTolerance(0x1.0p-48).build();
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.none(2), options);
        double[] changed = m.values().clone();
        changed[0] = big + 0x1.0p-29; // relative change 2^-49 of the duplicate, below the tolerance
        double[][] dense = new CscMatrix(m.pattern(), changed).toDense();
        assertEquals(1 + 0x1.0p-29, dense[0][0]);
        try (LuFactorization f = a.newFactorization()) {
            f.factorizeReference(a.entryMap(), m.values());
            f.refactorize(a.entryMap(), changed);
            assertEquals(FactorizationReport.Kind.PARTIAL, f.report().kind());
            assertFalse(f.report().refinementArmed());
            double[] b = {1, 1};
            double[] x = b.clone();
            f.solve(x);
            double berr = Accuracy.backwardError(dense, x, b, false);
            assertTrue(berr <= 1e-13, "backward error " + berr + " of the partial factorization");
        }
    }

    /**
     * The weighted matching of an analysis with values pairs on the summed values: [1 1; 0 1] with its (1, 0) entry
     * given as cancelling duplicates {@code 2^40} and {@code -2^40} is paired on its diagonal, not on the (1, 0) entry
     * that the duplicates taken one by one would make the largest of its column (a zero static pivot).
     */
    @Test
    void weightedMatchingPairsOnSummedValues() {
        CscMatrix.Builder builder = CscMatrix.builder(2);
        builder.add(0, 0, 1);
        builder.add(1, 0, 0x1.0p40);
        builder.add(1, 0, -0x1.0p40);
        builder.add(0, 1, 1);
        builder.add(1, 1, 1);
        CscMatrix m = builder.build();
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.none(2), LuOptions.DEFAULT, m.values());
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), m.values());
            assertEquals(0, f.report().perturbedPivots());
            assertFalse(f.report().refinementArmed());
            double[] x = {2, 1};
            f.solve(x);
            assertArrayEquals(new double[] {1, 1}, x, 0);
        }
    }

    @Test
    void summedPatternOfDistinctPositions() {
        CscMatrix.Builder builder = CscMatrix.builder(3);
        builder.add(1, 0, 1);
        builder.add(0, 0, 2);
        builder.add(1, 0, 3); // duplicate of entry 0, not consecutive
        builder.add(2, 1, 4);
        builder.add(1, 2, 5);
        builder.add(1, 2, 6); // consecutive duplicate
        builder.add(1, 2, 7); // and a third one
        CscPattern pattern = builder.build().pattern();
        LuAnalysis a = LuAnalysis.analyze(pattern, BlockStructure.none(3), LuOptions.DEFAULT);
        EntryMap map = a.entryMap();
        assertSame(pattern, map.pattern());
        assertArrayEquals(new int[] {0, 1, 0, 2, 3, 3, 3}, map.summedEntry);
        CscPattern summed = map.summedPattern;
        assertEquals(4, summed.nonZeroCount());
        assertArrayEquals(new int[] {0, 2, 3, 4}, new int[] {summed.columnStart(0), summed.columnStart(1), summed.columnStart(2), summed.columnStart(3)});
        assertArrayEquals(new int[] {1, 0, 2, 1}, new int[] {summed.rowIndex(0), summed.rowIndex(1), summed.rowIndex(2), summed.rowIndex(3)});

        // without duplicates, the caller pattern is its own summed pattern
        CscMatrix.Builder distinct = CscMatrix.builder(2);
        distinct.add(0, 0, 1);
        distinct.add(1, 1, 1);
        CscPattern distinctPattern = distinct.build().pattern();
        EntryMap distinctMap = LuAnalysis.analyze(distinctPattern, BlockStructure.none(2), LuOptions.DEFAULT).entryMap();
        assertNull(distinctMap.summedEntry);
        assertSame(distinctPattern, distinctMap.summedPattern);
    }

    /**
     * A random matrix whose entries are split into exact halves appended at the end of their column (so that the first
     * entries keep the order of the original pattern) is factorized bitwise as the original matrix through the same
     * analysis, by full, reference, partial and Newton refactorizations, and gets the same backward errors and
     * condition estimates.
     */
    @Test
    void splitEntriesFactorizeBitwiseAsTheSummedMatrix() {
        Random random = new Random(5);
        for (int trial = 0; trial < 20; trial++) {
            RandomSystems.Case c = RandomSystems.generate(random, RandomSystems.Params.DEFAULT.withMaxItems(2 + random.nextInt(15)));
            double[][] dense = c.matrix().toDense();
            int n = dense.length;
            CscMatrix original = sparse(dense, null, random);
            List<int[]> splits = new ArrayList<>();
            CscMatrix split = sparse(dense, splits, random);
            LuAnalysis a = LuAnalysis.analyze(original.pattern(), c.blocks(), LuOptions.builder().partialChangeTolerance(0x1.0p-48).build());
            EntryMap splitMap = a.mapEntries(split.pattern());
            assertEquals(splits.isEmpty(), splitMap.summedEntry == null);
            // a few entries of a column changed, for the partial factorization, and all entries scaled, for a Newton
            // refactorization
            double[][] changed = copy(dense);
            int column = random.nextInt(n);
            for (int i = 0; i < n; i++) {
                changed[i][column] *= 1.5;
            }
            double[][] scaled = copy(dense);
            for (double[] row : scaled) {
                for (int j = 0; j < n; j++) {
                    row[j] *= 1 + 0.01 * j;
                }
            }
            try (LuFactorization f = a.newFactorization(); LuFactorization g = a.newFactorization()) {
                f.factorize(a.entryMap(), original.values());
                g.factorize(splitMap, split.values());
                assertSameSolutions(f, g, original, split, random, "trial " + trial + " full");
                f.factorizeReference(a.entryMap(), original.values());
                g.factorizeReference(splitMap, split.values());
                f.refactorize(a.entryMap(), values(original, changed));
                g.refactorize(splitMap, values(split, changed));
                assertEquals(f.report().kind(), g.report().kind());
                assertSameSolutions(f, g, sparse(changed, original), sparse(changed, split), random, "trial " + trial + " partial");
                f.refactorize(a.entryMap(), values(original, scaled));
                g.refactorize(splitMap, values(split, scaled));
                assertEquals(f.report().kind(), g.report().kind());
                assertSameSolutions(f, g, sparse(scaled, original), sparse(scaled, split), random, "trial " + trial + " refactorization");
            }
        }
    }

    private static void assertSameSolutions(LuFactorization f, LuFactorization g, CscMatrix original, CscMatrix split, Random random, String context) {
        int n = original.size();
        assertEquals(f.report().refinementArmed(), g.report().refinementArmed(), context);
        for (boolean transposed : new boolean[] {false, true}) {
            double[] b = new double[n];
            for (int i = 0; i < n; i++) {
                b[i] = random.nextGaussian();
            }
            double[] x = b.clone();
            double[] y = b.clone();
            if (transposed) {
                f.solveTransposed(x);
                g.solveTransposed(y);
            } else {
                f.solve(x);
                g.solve(y);
            }
            assertArrayEquals(x, y, 0, context + " transposed " + transposed);
            assertEquals(f.backwardError(original.values(), x, b, transposed), g.backwardError(split.values(), y, b, transposed), 0, context);
        }
        assertEquals(f.conditionEstimate(original.values()), g.conditionEstimate(split.values()), 0, context);
    }

    /**
     * Sparse copy of a dense matrix, columns in order, rows in increasing order; with {@code splits} non-null, about a
     * third of the non-zeros are split into two exact halves, the second half inserted at a random place after the first
     * one in the column, so that the first entries of the positions keep the order of the copy without splits (the
     * positions split are added to {@code splits}).
     */
    private static CscMatrix sparse(double[][] dense, List<int[]> splits, Random random) {
        int n = dense.length;
        CscMatrix.Builder builder = CscMatrix.builder(n);
        for (int j = 0; j < n; j++) {
            List<double[]> column = new ArrayList<>(); // (row, value) in column order
            for (int i = 0; i < n; i++) {
                if (dense[i][j] != 0) {
                    column.add(new double[] {i, dense[i][j]});
                }
            }
            if (splits != null) {
                for (int k = column.size() - 1; k >= 0; k--) {
                    double[] entry = column.get(k);
                    if (random.nextInt(3) == 0) {
                        entry[1] /= 2;
                        column.add(k + 1 + random.nextInt(column.size() - k), new double[] {entry[0], entry[1]});
                        splits.add(new int[] {(int) entry[0], j});
                    }
                }
            }
            for (double[] entry : column) {
                builder.add((int) entry[0], j, entry[1]);
            }
        }
        return builder.build();
    }

    /** Values of a dense matrix in the entries of {@code like}: split entries (duplicates) get exact halves. */
    private static double[] values(CscMatrix like, double[][] dense) {
        CscPattern p = like.pattern();
        double[] values = new double[p.nonZeroCount()];
        for (int j = 0; j < p.size(); j++) {
            int[] seen = new int[dense.length];
            for (int e = p.columnStart(j); e < p.columnStart(j + 1); e++) {
                seen[p.rowIndex(e)]++;
            }
            for (int e = p.columnStart(j); e < p.columnStart(j + 1); e++) {
                int i = p.rowIndex(e);
                values[e] = seen[i] == 2 ? dense[i][j] / 2 : dense[i][j];
            }
        }
        return values;
    }

    private static CscMatrix sparse(double[][] dense, CscMatrix like) {
        return new CscMatrix(like.pattern(), values(like, dense));
    }

    private static double[][] copy(double[][] d) {
        double[][] c = new double[d.length][];
        for (int i = 0; i < d.length; i++) {
            c[i] = d[i].clone();
        }
        return c;
    }
}
