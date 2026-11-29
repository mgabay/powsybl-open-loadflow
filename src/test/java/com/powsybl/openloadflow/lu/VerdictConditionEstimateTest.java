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
 * Cost of the condition estimate behind the singularity verdict: the power-of-2 scaling of the factorization first
 * (the iterated equilibration only when that estimate is not conclusive), and refined solves only where refinement may
 * not converge.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class VerdictConditionEstimateTest {

    private static final int[] IDENTITY = {0, 1};

    /** A regular 4x4 block triangular matrix (not fully indecomposable: no canonical equilibration). */
    private static final double[][] B = {
        {2.002552091327634, -0.7270951614118002, 0, 0},
        {0, 1.360817928619488, 0, -0.5360482678808329},
        {0, -0.7587317819816359, -1.9995976244005393, 0},
        {0, 0, 0, -1.3389086521686122},
    };

    private static LuFactorization factorize(double[][] a) {
        CscMatrix m = LuFactorizationTest.matrix(a);
        LuAnalysis analysis = LuAnalysis.analyze(m.pattern(), BlockStructure.of(IDENTITY, IDENTITY), LuOptions.DEFAULT);
        LuFactorization f = analysis.newFactorization();
        f.factorize(analysis.entryMap(), m.values());
        return f;
    }

    /**
     * A well-conditioned matrix whose static diagonal pivot 1e-4 arms refinement (largest multiplier 1e4, above the
     * threshold 1e3) without perturbation: the power-of-2 estimate is conclusive (no equilibration pass) and only the
     * first solve of the estimate is refined. The public estimate still equilibrates.
     */
    @Test
    void armedRegularFactorizationNeedsNoEquilibrationAndOneRefinedSolve() {
        double[][] a = {{1e-4, 1}, {1, 1}};
        try (LuFactorization f = factorize(a)) {
            FactorizationReport report = f.report();
            assertTrue(report.refinementArmed());
            assertEquals(0, report.perturbedPivots());
            assertEquals(1, f.counters().getConditionEstimates());
            assertEquals(0, f.lastEquilibrationPasses);
            assertEquals(1, f.counters().getRefinedSolves(), "refined solves of the estimate");
            // cond_1 of the matrix: ||A||_1 ||A^-1||_1 = 2 x 2 / (1 - 1e-4), the estimate is exact on a 2x2 matrix
            assertTrue(report.conditionEstimate() >= 3 && report.conditionEstimate() <= 1e2, "estimate " + report.conditionEstimate());
            double[] b = {1, 2};
            double[] x = b.clone();
            f.solve(x);
            assertTrue(Accuracy.backwardError(a, x, b, false) <= 1e-15);

            double estimate = f.conditionEstimate(LuFactorizationTest.matrix(a).values());
            assertTrue(f.lastEquilibrationPasses > 0, "the public estimate equilibrates");
            assertTrue(estimate <= report.conditionEstimate() * (1 + 1e-12), "public " + estimate + " verdict " + report.conditionEstimate());
        }
    }

    /**
     * A zero static pivot, perturbed and corrected: the solves of the estimate are those of the corrected factorization,
     * all refined.
     */
    @Test
    void perturbedFactorizationKeepsRefinedEstimateSolves() {
        double[][] a = {{0, 1}, {1, 1}};
        try (LuFactorization f = factorize(a)) {
            assertEquals(1, f.report().perturbedPivots());
            assertTrue(f.report().refinementArmed());
            assertEquals(1, f.counters().getConditionEstimates());
            // Hager-Higham: at least 2 pairs of solves, each refined
            assertTrue(f.counters().getRefinedSolves() >= 4, "refined solves " + f.counters().getRefinedSolves());
            double[] b = {1, 2};
            double[] x = b.clone();
            f.solve(x);
            assertTrue(Accuracy.backwardError(a, x, b, false) <= 1e-15);
        }
    }

    /**
     * The block triangular matrix with rows and columns scaled by 2^-20..2^20: its estimate with the power-of-2 max-norm
     * scaling is several times the equilibrated one (7 times). With the singularity threshold
     * between both, the equilibration rescues the matrix (regular verdict, the equilibrated estimate reported); below
     * both, it confirms the singular verdict. Refinement is armed on every factorization (reciprocal growth threshold 2)
     * so that the verdict runs.
     */
    @Test
    void equilibrationRescuesWhatThePowerOfTwoScalingCannotDecide() {
        int n = B.length;
        int[] rowExponents = {20, -20, 7, -13};
        int[] columnExponents = {-17, 20, -5, 11};
        double[][] a = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                a[i][j] = Math.scalb(B[i][j], rowExponents[i] + columnExponents[j]);
            }
        }
        int[] identity = {0, 1, 2, 3};
        CscMatrix m = LuFactorizationTest.matrix(a);
        LuOptions armed = LuOptions.builder().rgrowthThreshold(2).build();
        double powerOfTwoEstimate;
        double equilibratedEstimate;
        LuAnalysis analysis = LuAnalysis.analyze(m.pattern(), BlockStructure.of(identity, identity), armed);
        try (LuFactorization f = analysis.newFactorization()) {
            f.factorize(analysis.entryMap(), m.values());
            assertTrue(f.report().refinementArmed());
            assertEquals(0, f.lastEquilibrationPasses);
            powerOfTwoEstimate = f.report().conditionEstimate();
            equilibratedEstimate = f.conditionEstimate(m.values());
            assertTrue(f.lastEquilibrationPasses > 0);
        }
        assertTrue(powerOfTwoEstimate > 2 * equilibratedEstimate, "power of 2 " + powerOfTwoEstimate + " equilibrated " + equilibratedEstimate);

        double between = Math.sqrt(powerOfTwoEstimate * equilibratedEstimate);
        LuAnalysis rescuing = LuAnalysis.analyze(m.pattern(), BlockStructure.of(identity, identity), armed.toBuilder().singularConditionThreshold(between).build());
        try (LuFactorization f = rescuing.newFactorization()) {
            f.factorize(rescuing.entryMap(), m.values());
            assertTrue(f.lastEquilibrationPasses > 0);
            assertEquals(equilibratedEstimate, f.report().conditionEstimate(), 1e-12 * equilibratedEstimate);
            double[] rhs = {1, 2, 3, 4};
            double[] x = rhs.clone();
            f.solve(x);
            assertTrue(Accuracy.backwardError(a, x, rhs, false) <= 1e-12);
        }

        LuAnalysis singular = LuAnalysis.analyze(m.pattern(), BlockStructure.of(identity, identity),
                armed.toBuilder().singularConditionThreshold(equilibratedEstimate / 2).build());
        try (LuFactorization f = singular.newFactorization()) {
            assertThrows(SingularMatrixException.class, () -> f.factorize(singular.entryMap(), m.values()));
            assertTrue(f.lastEquilibrationPasses > 0);
        }
    }
}
