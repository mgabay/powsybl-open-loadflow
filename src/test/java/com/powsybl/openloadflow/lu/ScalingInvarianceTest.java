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
 * Verdict and accuracy under exact power-of-2 row and column scaling (requirements R44.5 and R46) within the
 * documented range of entry scale factors, 1e-8 to 1e8, on a matrix that is not fully indecomposable (upper block
 * triangular pattern), the case where the equilibration of the condition estimate cannot undo the scaling. Beyond that
 * range the verdict may change: with row and column exponents from -40 to 41, this matrix gets a condition estimate of
 * 2e14 and is reported singular (found by the adversarial review of phase 1; documented in the package).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class ScalingInvarianceTest {

    private static final double[][] B = {
        {2.002552091327634, -0.7270951614118002, 0, 0},
        {0, 1.360817928619488, 0, -0.5360482678808329},
        {0, -0.7587317819816359, -1.9995976244005393, 0},
        {0, 0, 0, -1.3389086521686122},
    };

    @Test
    void powerOfTwoScalingWithinTheDocumentedRangeKeepsTheVerdict() {
        Random random = new Random(7);
        int n = B.length;
        int[] identity = {0, 1, 2, 3};
        for (int trial = 0; trial < 2000; trial++) {
            // row and column exponents in [-13, 13]: entry factors from 2^-26 (1.5e-8) to 2^26 (6.7e7)
            int[] rowExponents = new int[n];
            int[] columnExponents = new int[n];
            for (int i = 0; i < n; i++) {
                rowExponents[i] = random.nextInt(27) - 13;
                columnExponents[i] = random.nextInt(27) - 13;
            }
            double[][] a = new double[n][n];
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    a[i][j] = Math.scalb(B[i][j], rowExponents[i] + columnExponents[j]);
                }
            }
            CscMatrix m = LuFactorizationTest.matrix(a);
            LuAnalysis analysis = LuAnalysis.analyze(m.pattern(), BlockStructure.of(identity, identity), LuOptions.DEFAULT);
            try (LuFactorization f = analysis.newFactorization()) {
                int t = trial;
                assertDoesNotThrow(() -> f.factorize(analysis.entryMap(), m.values()), "trial " + t);
                double[] b = new double[n];
                for (int i = 0; i < n; i++) {
                    b[i] = random.nextGaussian();
                }
                double[] x = b.clone();
                f.solve(x);
                assertTrue(Accuracy.backwardError(a, x, b, false) <= 1e-12, "trial " + trial);
            }
        }
    }
}
