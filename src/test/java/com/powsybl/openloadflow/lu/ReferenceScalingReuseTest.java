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
 * Reuse of the scale factors of the reference without copying them: the factors and the caller numbering remember
 * whether they hold the reference scaling ({@link Factors#referenceScaled}). A stale flag would silently factorize with
 * other scale factors, hence these random sequences of reference, full, partial, Newton and restore factorizations,
 * checking after each step that the flags hold, and that every factorization with a reference (factors, scale factors
 * and solutions) is bitwise the one of a new object factorizing the same reference then the same values (requirement
 * R17).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class ReferenceScalingReuseTest {

    private static final int BUSES = 120;

    private static final SyntheticGrids.Grid NETWORK = SyntheticGrids.randomGrid(new Random(70), BUSES, 20);

    private static double[] values(CscMatrix matrix) {
        return matrix.values().clone();
    }

    /** A contingency-like change: the entries of a few columns multiplied by random factors. */
    private static double[] localChange(Random random, double[] base, CscPattern pattern) {
        double[] v = base.clone();
        int columns = 1 + random.nextInt(4);
        for (int t = 0; t < columns; t++) {
            int j = random.nextInt(pattern.size());
            for (int e = pattern.columnStart(j); e < pattern.columnStart(j + 1); e++) {
                v[e] *= 0.5 + random.nextDouble();
            }
        }
        return v;
    }

    /** A Newton-like iterate: every entry changed by a small relative amount (beyond the partial path bound). */
    private static double[] iterate(Random random, double[] base) {
        double[] v = base.clone();
        for (int e = 0; e < v.length; e++) {
            v[e] *= 1 + 0.05 * random.nextGaussian();
        }
        return v;
    }

    /** Values whose row magnitudes are far from the reference's: the reused scale factors are recomputed. */
    private static double[] rescaled(Random random, double[] base, CscPattern pattern) {
        double[] v = base.clone();
        int row = random.nextInt(pattern.size());
        double factor = Math.scalb(1.0, 20 + random.nextInt(10));
        for (int e = 0; e < v.length; e++) {
            if (pattern.rowIndex(e) == row) {
                v[e] *= factor;
            }
        }
        return v;
    }

    private static double[] solve(LuFactorization f, double[] rhs) {
        double[] x = rhs.clone();
        f.solveTransposed(x);
        f.solve(x);
        return x;
    }

    private static void assertBitwiseEqual(double[] expected, double[] actual, String context) {
        for (int i = 0; i < expected.length; i++) {
            assertEquals(Double.doubleToRawLongBits(expected[i]), Double.doubleToRawLongBits(actual[i]), context + ", unknown " + i);
        }
    }

    /**
     * Same factors and scale factors: the scaling is by powers of 2, so other scale factors may give the same solutions
     * and only change the factors by exact powers of 2 (or the pivot choices inside the blocks).
     */
    private static void assertSameFactors(Factors expected, Factors actual, String context) {
        assertArrayEquals(expected.rowScale, actual.rowScale, 0.0, context + " row scale");
        assertArrayEquals(expected.colScale, actual.colScale, 0.0, context + " column scale");
        assertArrayEquals(expected.colMaxScaled, actual.colMaxScaled, 0.0, context + " column maxima");
        assertArrayEquals(expected.lx, actual.lx, 0.0, context + " L");
        assertArrayEquals(expected.ux, actual.ux, 0.0, context + " DU");
        assertArrayEquals(expected.d, actual.d, 0.0, context + " D");
    }

    @Test
    void randomSequencesKeepTheReferenceScalingFlagsTrue() {
        double[][] dense = SyntheticGrids.acJacobian(NETWORK, new Random(71), 0.5, 1, new boolean[BUSES]);
        CscMatrix matrix = SyntheticGrids.sparse(dense);
        CscPattern pattern = matrix.pattern();
        for (LuOptions options : new LuOptions[] {LuOptions.DEFAULT, LuOptions.builder().forceFallback(true).build()}) {
            LuAnalysis analysis = LuAnalysis.analyze(pattern, SyntheticGrids.acBlocks(BUSES), options);
            EntryMap map = analysis.entryMap();
            Random random = new Random(72);
            double[] rhs = random.doubles(pattern.size(), -1, 1).toArray();
            double[] reference = values(matrix);
            int[] kinds = new int[6];
            try (LuFactorization f = analysis.newFactorization()) {
                f.factorizeReference(map, reference);
                for (int step = 0; step < 400; step++) {
                    String context = "fallback " + options.forceFallback() + ", step " + step;
                    int kind = random.nextInt(20);
                    double[] v = null;
                    if (kind == 0) {
                        // a new reference (another analysis on the same object)
                        reference = iterate(random, values(matrix));
                        f.factorizeReference(map, reference);
                        kinds[0]++;
                    } else if (kind < 4) {
                        f.restoreReference();
                        kinds[1]++;
                    } else if (kind < 8) {
                        v = localChange(random, reference, pattern);
                        f.factorizePartial(map, v, null, 0);
                        kinds[2]++;
                    } else if (kind < 10) {
                        // scale factors of the previous factorization reused (no reference involved)
                        f.factorize(map, kind == 8 ? iterate(random, reference) : rescaled(random, reference, pattern));
                        kinds[3]++;
                    } else if (kind < 12) {
                        v = localChange(random, reference, pattern);
                        f.refactorize(map, v);
                        kinds[4]++;
                    } else {
                        v = kind < 19 ? iterate(random, reference) : rescaled(random, reference, pattern);
                        f.refactorize(map, v);
                        kinds[5]++;
                    }
                    assertTrue(f.referenceScaledFlagsHold(), context);
                    if (v != null) {
                        // partial and refactorizations depend on the values and the reference only
                        try (LuFactorization fresh = analysis.newFactorization()) {
                            fresh.factorizeReference(map, reference);
                            if (kind < 8) {
                                fresh.factorizePartial(map, v, null, 0);
                            } else {
                                fresh.refactorize(map, v);
                            }
                            assertSameFactors(fresh.factors(), f.factors(), context);
                            assertBitwiseEqual(solve(fresh, rhs), solve(f, rhs), context);
                        }
                    } else if (kind < 4) {
                        try (LuFactorization fresh = analysis.newFactorization()) {
                            fresh.factorizeReference(map, reference);
                            assertSameFactors(fresh.factors(), f.factors(), context + " restore");
                            assertBitwiseEqual(solve(fresh, rhs), solve(f, rhs), context + " restore");
                        }
                    }
                }
            }
            // every kind of step was taken
            for (int k = 0; k < kinds.length; k++) {
                assertTrue(kinds[k] > 0, "step kind " + k);
            }
        }
    }
}
