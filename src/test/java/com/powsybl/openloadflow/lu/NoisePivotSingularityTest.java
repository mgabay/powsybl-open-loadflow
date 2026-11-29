/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Exactly singular matrices whose zero pivot is rounding noise amplified by the growth of the elimination
 * (requirements R15 and R46). The matrices are exactly singular in double precision: integer matrices whose last row
 * is an integer combination of two other rows (values below 2^53), and the DC matrix of a meshed network with a lost
 * angle reference and susceptances spanning 8 to 9 decades (values on a 2^-30 grid, rows summing exactly to zero).
 * <p>
 * A weak static pivot makes the Schur complement grow by about 1e7, so that the last pivot, zero in exact
 * arithmetic, comes out as noise of relative size {@code eps x growth}: above the absolute perturbation and singular
 * pivot thresholds, or perturbed but with a correction and a static condition estimate (1.2e10) as inaccurate as the
 * factors. The singularity check runs whenever refinement is armed (here by the growth), the fallback decides when
 * the static solves cannot be refined, and the capacitance of the correction is compared with its rounding noise
 * (decision D57). Found by the adversarial review of phase 1 (326 of 2000 random exactly singular integer matrices
 * of this shape were reported regular with the diagonal pairing).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class NoisePivotSingularityTest {

    private static BlockStructure diagonalPairing(int n) {
        int[] pairing = new int[n];
        int[] items = new int[n];
        for (int j = 0; j < n; j++) {
            pairing[j] = j;
            items[j] = j;
        }
        return BlockStructure.of(pairing, items);
    }

    private static void assertRowCombination(double[][] a, int target, int alpha, int first, int beta, int second) {
        for (int j = 0; j < a.length; j++) {
            assertEquals(a[target][j], alpha * a[first][j] + beta * a[second][j], 0.0, "not exactly singular");
        }
    }

    /** Factorizes and, if no exception, solves A x = e_0 and returns x (the silent meaningless result). */
    private static double[] factorizeAndSolveE0(double[][] dense) {
        CscMatrix m = LuFactorizationTest.matrix(dense);
        LuAnalysis analysis = LuAnalysis.analyze(m.pattern(), diagonalPairing(dense.length), LuOptions.DEFAULT);
        try (LuFactorization f = analysis.newFactorization()) {
            f.factorize(analysis.entryMap(), m.values());
            double[] x = new double[dense.length];
            x[0] = 1;
            f.solve(x);
            return x;
        }
    }

    @Test
    void singularMatrixWithNoisePivotAboveTheThresholds() {
        // row 3 = 3 row 0 + 3 row 2: smallest scaled pivot 7.8e-8, max |L| 2e7 (without the check on growth, the solve of
        // e_0 returned |x| up to 4.3e8 with a backward error of 6e-17 and no flag)
        double[][] a = {
            {3, 40545998, 42302031, 38263924},
            {43654290, -7744077, -8320240, 0},
            {60547570, 0, 0, -16648169},
            {181642719, 121637994, 126906093, 64847265},
        };
        assertRowCombination(a, 3, 3, 0, 3, 2);
        assertThrows(SingularMatrixException.class, () -> factorizeAndSolveE0(a));
    }

    @Test
    void singularMatrixWithPerturbedNoisePivot() {
        // row 2 = 3 row 0 + row 1: 1 perturbed pivot (scaled 9.3e-10), capacitance accepted, static condition estimate
        // 1.16e10 < 1e12 with a growth of 2e7 (unreliable): the fallback finds an exactly zero pivot
        double[][] a = {
            {3, 55001843, 37735147},
            {58597449, 0, 17454412},
            {58597458, 165005529, 130659853},
        };
        assertRowCombination(a, 2, 3, 0, 1, 1);
        assertThrows(SingularMatrixException.class, () -> factorizeAndSolveE0(a));
    }

    @Test
    void dcLostAngleReferenceWithWideSusceptanceRange() {
        // DC matrix of a 9-bus meshed network (susceptances 1.3e-3 to 4.4e5), slack row theta_0 - theta_1 (lost
        // reference): A 1 = 0 exactly. No perturbed pivot (smallest scaled pivot 2.0e-8 > 1.5e-8) but max |L| 6e7: the
        // check armed by the growth runs the condition estimate (1.7e17)
        double[][] a = {
            {1.0, -1.0, 0, 0, 0, 0, 0, 0, 0},
            {-6.583588698878884, 134770.90702521615, -114577.18810000923, 0, -20187.135336508043, 0, 0, 0, 0},
            {0, -114577.18810000923, 114821.78283270635, -0.010588419623672962, -244.58414427749813, 0, 0, 0, 0},
            {0, 0, -0.010588419623672962, 115.2107405345887, -115.20015211496502, 0, 0, 0, 0},
            {0, -20187.135336508043, -244.58414427749813, -115.20015211496502, 89164.94660943653, -68618.02697653603, 0, 0, 0},
            {0, 0, 0, 0, -68618.02697653603, 68631.66958104819, -13.642604512162507, 0, 0},
            {0, 0, 0, 0, 0, -13.642604512162507, 443692.2718865881, -443678.6292820759, 0},
            {0, 0, 0, 0, 0, 0, -443678.6292820759, 443678.6305918582, -0.0013097822666168213},
            {-2531.197687759064, 0, 0, 0, 0, 0, 0, -0.0013097822666168213, 2531.1989975413308},
        };
        for (double[] row : a) {
            // multiples of 2^-30 below 2^19: every partial sum is exact
            double sum = 0;
            for (double v : row) {
                sum += v;
            }
            assertEquals(0.0, sum, 0.0, "not exactly singular");
        }
        assertThrows(SingularMatrixException.class, () -> factorizeAndSolveE0(a));
        CscMatrix m = LuFactorizationTest.matrix(a);
        assertThrows(SingularMatrixException.class, () -> {
            LuAnalysis analysis = LuAnalysis.analyze(m.pattern(), BlockStructure.none(a.length), LuOptions.DEFAULT, m.values());
            try (LuFactorization f = analysis.newFactorization()) {
                f.factorize(analysis.entryMap(), m.values());
            }
        });
    }
}
