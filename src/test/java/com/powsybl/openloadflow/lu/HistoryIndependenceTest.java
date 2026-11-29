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
 * Dependence of a factorization on the values factorized before it on the same object (adversarial review of phase 1,
 * decision 16 of the design). {@link LuFactorization#factorize} reuses the scale factors of the previous factorization,
 * which steer the pivot choice inside the 2x2 blocks: the factors of given values are not always bitwise those of a new
 * factorization of these values. What is guaranteed, and tested here:
 * <ul>
 *     <li>the results of an analysis depend only on its inputs: after a restore of the reference, a contingency is
 *     factorized bitwise as if no other contingency had been factorized before (full and partial factorizations), so
 *     that security and sensitivity analyses do not depend on the order of the contingencies nor on the threads;</li>
 *     <li>accuracy and singularity verdict do not depend on the history.</li>
 * </ul>
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class HistoryIndependenceTest {

    private static final BlockStructure BLOCKS = BlockStructure.of(new int[] {0, 1, 2, 3}, new int[] {0, 0, 1, 1});

    private static CscMatrix sparse(double[][] d) {
        int n = d.length;
        CscMatrix.Builder builder = CscMatrix.builder(n);
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < n; i++) {
                builder.add(i, j, d[i][j]);
            }
        }
        return builder.build();
    }

    /** Two coupled 2x2 blocks, diagonally dominant: no accuracy issue, no tiny pivot. */
    private static double[][] dominant(Random random) {
        double[][] b = new double[4][4];
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                b[i][j] = random.nextDouble() * 2 - 1;
            }
            b[i][i] += 3;
        }
        return b;
    }

    /** The same values with one row multiplied by 4 to 103 (another Newton iterate, another contingency). */
    private static double[][] withLargerRow(Random random, double[][] b) {
        double[][] a = new double[4][];
        for (int i = 0; i < 4; i++) {
            a[i] = b[i].clone();
        }
        int row = random.nextInt(4);
        double factor = 4 + random.nextInt(100);
        for (int j = 0; j < 4; j++) {
            a[row][j] *= factor;
        }
        return a;
    }

    private static double[] solve(LuFactorization f, double[] rhs) {
        double[] x = rhs.clone();
        f.solve(x);
        return x;
    }

    private static void assertBitwiseEqual(double[] expected, double[] actual, String context) {
        for (int i = 0; i < expected.length; i++) {
            assertEquals(Double.doubleToRawLongBits(expected[i]), Double.doubleToRawLongBits(actual[i]), context + ", unknown " + i);
        }
    }

    @Test
    void contingencyAfterARestoreIsFactorizedAsIfFirst() {
        Random random = new Random(1);
        int differentWithoutRestore = 0;
        for (int trial = 0; trial < 200; trial++) {
            double[][] base = dominant(random);
            double[][] contingencyB = dominant(random);
            double[][] contingencyA = withLargerRow(random, contingencyB);
            CscMatrix mBase = sparse(base);
            CscMatrix mA = sparse(contingencyA);
            CscMatrix mB = sparse(contingencyB);
            LuAnalysis analysis = LuAnalysis.analyze(mBase.pattern(), BLOCKS, LuOptions.DEFAULT);
            double[] rhs = {random.nextDouble(), random.nextDouble(), random.nextDouble(), random.nextDouble()};
            String context = "trial " + trial;
            try (LuFactorization first = analysis.newFactorization(); LuFactorization afterAnother = analysis.newFactorization()) {
                first.factorizeReference(analysis.entryMap(), mBase.values());
                first.factorize(analysis.entryMap(), mB.values());
                double[] xFirst = solve(first, rhs);
                int swapsFirst = first.report().inBlockSwaps();
                first.restoreReference();
                first.factorizePartial(analysis.entryMap(), mB.values(), null, 0);
                double[] xFirstPartial = solve(first, rhs);

                // contingency A, then back to the reference, then contingency B: full and partial factorizations (with two
                // blocks, a partial factorization recomputes most of the work and is often done in full instead; both
                // restart from the reference's scale factors)
                afterAnother.factorizeReference(analysis.entryMap(), mBase.values());
                afterAnother.factorize(analysis.entryMap(), mA.values());
                afterAnother.restoreReference();
                afterAnother.factorize(analysis.entryMap(), mB.values());
                assertEquals(swapsFirst, afterAnother.report().inBlockSwaps(), context);
                assertBitwiseEqual(xFirst, solve(afterAnother, rhs), context + " full");
                afterAnother.restoreReference();
                afterAnother.factorizePartial(analysis.entryMap(), mA.values(), null, 0);
                afterAnother.factorizePartial(analysis.entryMap(), mB.values(), null, 0);
                assertBitwiseEqual(xFirstPartial, solve(afterAnother, rhs), context + " partial");
            }
            // without a reference to restore, B factorized after A uses the scale factors computed from A, not those a
            // new factorization of B computes: the bounded exception
            try (LuFactorization fresh = analysis.newFactorization(); LuFactorization afterA = analysis.newFactorization()) {
                fresh.factorize(analysis.entryMap(), mB.values());
                afterA.factorize(analysis.entryMap(), mA.values());
                afterA.factorize(analysis.entryMap(), mB.values());
                double[] xFresh = solve(fresh, rhs);
                double[] xAfterA = solve(afterA, rhs);
                for (int i = 0; i < 4; i++) {
                    if (Double.doubleToRawLongBits(xFresh[i]) != Double.doubleToRawLongBits(xAfterA[i])) {
                        differentWithoutRestore++;
                        break;
                    }
                }
            }
        }
        // the history does matter without a restore (the guarantee above is not vacuous)
        assertTrue(differentWithoutRestore > 0, "different without restore " + differentWithoutRestore);
    }

    @Test
    void accuracyAndVerdictDoNotDependOnHistory() {
        Random random = new Random(2);
        for (int trial = 0; trial < 200; trial++) {
            double[][] b = dominant(random);
            double[][] a = withLargerRow(random, b);
            // exactly singular: the last row is a copy of the third one
            double[][] singular = new double[4][];
            for (int i = 0; i < 4; i++) {
                singular[i] = b[i].clone();
            }
            singular[3] = b[2].clone();
            CscMatrix mA = sparse(a);
            CscMatrix mB = sparse(b);
            CscMatrix mSingular = sparse(singular);
            LuAnalysis analysis = LuAnalysis.analyze(mA.pattern(), BLOCKS, LuOptions.DEFAULT);
            double[] rhs = {random.nextGaussian(), random.nextGaussian(), random.nextGaussian(), random.nextGaussian()};
            try (LuFactorization f = analysis.newFactorization()) {
                f.factorize(analysis.entryMap(), mA.values());
                f.factorize(analysis.entryMap(), mB.values());
                // the accuracy target of non-stressed matrices (requirement R41)
                assertTrue(Accuracy.backwardError(b, solve(f, rhs), rhs, false) <= 1e-13, "trial " + trial);
                f.factorize(analysis.entryMap(), mA.values());
                assertThrows(SingularMatrixException.class, () -> f.factorize(analysis.entryMap(), mSingular.values()), "trial " + trial);
            }
        }
    }

    /**
     * A reference factorized on an object that factorized other values before, and a reference restored by factorizing
     * it again (one that ended on the fallback), are bitwise those of a new object: their scale factors are computed
     * from the reference values.
     */
    @Test
    void referenceDoesNotDependOnThePreviousAnalysis() {
        Random random = new Random(3);
        for (LuOptions options : new LuOptions[] {LuOptions.DEFAULT, LuOptions.builder().forceFallback(true).build()}) {
            for (int trial = 0; trial < 100; trial++) {
                double[][] base = dominant(random);
                double[][] contingency = dominant(random);
                double[][] previous = withLargerRow(random, base);
                CscMatrix mBase = sparse(base);
                CscMatrix mContingency = sparse(contingency);
                CscMatrix mPrevious = sparse(previous);
                LuAnalysis analysis = LuAnalysis.analyze(mBase.pattern(), BLOCKS, options);
                double[] rhs = {random.nextDouble(), random.nextDouble(), random.nextDouble(), random.nextDouble()};
                String context = "trial " + trial + " forced fallback " + options.forceFallback();
                try (LuFactorization fresh = analysis.newFactorization(); LuFactorization reused = analysis.newFactorization()) {
                    fresh.factorizeReference(analysis.entryMap(), mBase.values());
                    double[] xReference = solve(fresh, rhs);
                    fresh.factorize(analysis.entryMap(), mContingency.values());
                    double[] xContingency = solve(fresh, rhs);

                    // an earlier analysis on the same object, with other values
                    reused.factorizeReference(analysis.entryMap(), mPrevious.values());
                    reused.factorize(analysis.entryMap(), mPrevious.values());
                    reused.factorizeReference(analysis.entryMap(), mBase.values());
                    assertBitwiseEqual(xReference, solve(reused, rhs), context + " reference");
                    reused.factorize(analysis.entryMap(), mContingency.values());
                    assertBitwiseEqual(xContingency, solve(reused, rhs), context + " contingency");
                    reused.factorize(analysis.entryMap(), mPrevious.values());
                    reused.restoreReference();
                    assertBitwiseEqual(xReference, solve(reused, rhs), context + " restored reference");
                }
            }
        }
    }
}
