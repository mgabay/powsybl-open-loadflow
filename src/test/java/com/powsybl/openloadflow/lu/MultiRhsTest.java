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
 * Multiple dense right-hand sides ({@link LuFactorization#solve(double[], int, LuFactorization.RhsLayout, boolean)}):
 * bitwise equal to single solves, whatever the panel width, layout and orientation.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class MultiRhsTest {

    private static final long SEED = 20261131L;

    private static final int[] COLUMNS = {0, 1, 5, 16, 17, 40};

    /** Solves {@code columns} random right-hand sides in both layouts and orientations and compares with single solves. */
    private static void check(LuFactorization f, int n, Random random, String context) {
        for (int columns : COLUMNS) {
            for (boolean transposed : new boolean[] {false, true}) {
                double[][] rhs = new double[columns][n];
                double[][] expected = new double[columns][];
                for (int c = 0; c < columns; c++) {
                    for (int i = 0; i < n; i++) {
                        rhs[c][i] = random.nextGaussian();
                    }
                    expected[c] = rhs[c].clone();
                    if (transposed) {
                        f.solveTransposed(expected[c]);
                    } else {
                        f.solve(expected[c]);
                    }
                }
                double[] columnMajor = new double[columns * n];
                double[] interleaved = new double[columns * n];
                for (int c = 0; c < columns; c++) {
                    for (int i = 0; i < n; i++) {
                        columnMajor[c * n + i] = rhs[c][i];
                        interleaved[i * columns + c] = rhs[c][i];
                    }
                }
                f.solve(columnMajor, columns, LuFactorization.RhsLayout.COLUMN_MAJOR, transposed);
                f.solve(interleaved, columns, LuFactorization.RhsLayout.INTERLEAVED, transposed);
                for (int c = 0; c < columns; c++) {
                    for (int i = 0; i < n; i++) {
                        String where = context + " columns " + columns + " transposed " + transposed + " column " + c + " entry " + i;
                        assertEquals(expected[c][i], columnMajor[c * n + i], 0.0, where);
                        assertEquals(expected[c][i], interleaved[i * columns + c], 0.0, where);
                    }
                }
            }
        }
    }

    @Test
    void panelsEqualSingleSolvesOnRandomSystems() {
        Random random = new Random(SEED);
        int paddedTrials = 0;
        int swappedTrials = 0;
        LuOptions.KernelSelection[] kernels = {LuOptions.KernelSelection.AUTO, LuOptions.KernelSelection.SCALAR, LuOptions.KernelSelection.BLOCK_2X2};
        int[] widths = {1, 3, 16, LuOptions.DEFAULT.panelWidth()};
        for (int trial = 0; trial < 60; trial++) {
            RandomSystems.Case c = RandomSystems.generate(random, RandomSystems.Params.DEFAULT.withMaxItems(1 + random.nextInt(40)));
            int width = widths[trial % widths.length];
            LuOptions.KernelSelection kernel = kernels[trial % kernels.length];
            LuOptions options = LuOptions.builder().kernel(kernel).panelWidth(width).build();
            LuAnalysis a = LuAnalysis.analyze(c.matrix().pattern(), c.blocks(), options);
            try (LuFactorization f = a.newFactorization()) {
                f.factorize(a.entryMap(), c.matrix().values());
                if (a.kernelBlockSize() == 2) {
                    paddedTrials += a.paddingCount() > 0 ? 1 : 0;
                    swappedTrials += f.report().inBlockSwaps() > 0 ? 1 : 0;
                }
                check(f, c.matrix().size(), random, "seed " + SEED + " trial " + trial + " width " + width + " " + kernel + " " + c.description());
            }
        }
        // the padded slots and the in-block row swaps of the 2x2 panel kernels were exercised
        assertTrue(paddedTrials >= 10, "padded trials " + paddedTrials);
        assertTrue(swappedTrials >= 10, "trials with in-block swaps " + swappedTrials);
    }

    @Test
    void refinedAndCorrectedFactorizationsSolveColumnByColumn() {
        Random random = new Random(SEED + 1);
        RandomSystems.Case c = RandomSystems.generate(random, RandomSystems.Params.DEFAULT.withMaxItems(20));
        LuOptions strict = LuOptions.builder().accuracyPolicy(LuOptions.AccuracyPolicy.STRICT).build();
        LuAnalysis a = LuAnalysis.analyze(c.matrix().pattern(), c.blocks(), strict);
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(a.entryMap(), c.matrix().values());
            long refined = f.counters().getRefinedSolves();
            check(f, c.matrix().size(), random, "strict");
            // every column refined: per orientation, the single solves and the two multiple solves of each column count
            assertEquals(refined + 2L * 3 * (1 + 5 + 16 + 17 + 40), f.counters().getRefinedSolves());
        }
        double[][] d = {{1e-20, 1, 0}, {1, 1, 1}, {0, 1, 3}};
        CscMatrix m = LuFactorizationTest.matrix(d);
        LuAnalysis b = LuAnalysis.analyze(m.pattern(), BlockStructure.of(new int[] {0, 1, 2}, new int[] {0, 1, 2}), LuFactorizationTest.SCALAR);
        try (LuFactorization f = b.newFactorization()) {
            f.factorize(b.entryMap(), m.values());
            assertTrue(f.report().perturbedPivots() > 0);
            check(f, 3, random, "perturbed");
        }
    }

    @Test
    void argumentsAndCounters() {
        double[][] d = {{4, 1}, {1, 3}};
        CscMatrix m = LuFactorizationTest.matrix(d);
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.none(2), LuOptions.DEFAULT);
        double[] b = {1, 0, 0, 1};
        try (LuFactorization f = a.newFactorization()) {
            assertThrows(IllegalStateException.class, () -> f.solve(b, 2, LuFactorization.RhsLayout.COLUMN_MAJOR, false));
            f.factorize(a.entryMap(), m.values());
            assertThrows(IllegalArgumentException.class, () -> f.solve(b, 3, LuFactorization.RhsLayout.COLUMN_MAJOR, false));
            assertThrows(IllegalArgumentException.class, () -> f.solve(b, -1, LuFactorization.RhsLayout.COLUMN_MAJOR, false));
            assertThrows(NullPointerException.class, () -> f.solve(b, 2, null, false));
            assertThrows(NullPointerException.class, () -> f.solve(null, 2, LuFactorization.RhsLayout.COLUMN_MAJOR, false));
            // inverse of [4 1; 1 3] = [3 -1; -1 4] / 11, in both layouts (symmetric: same array)
            f.solve(b, 2, LuFactorization.RhsLayout.INTERLEAVED, true);
            assertArrayEquals(new double[] {3.0 / 11, -1.0 / 11, -1.0 / 11, 4.0 / 11}, b, 1e-15);
            assertEquals(2, f.counters().getSolves());
            assertEquals(2, f.counters().getTransposedSolves());
            f.solve(b, 0, LuFactorization.RhsLayout.COLUMN_MAJOR, false);
            assertEquals(2, f.counters().getSolves());
        }
    }
}
