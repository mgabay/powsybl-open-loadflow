/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

import org.junit.jupiter.api.Test;

import java.lang.management.ManagementFactory;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Allocation-free steady state (requirement R20) and thread model (requirements R17, R21).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class LuResourcesTest {

    private static long allocatedBytes() {
        return ((com.sun.management.ThreadMXBean) ManagementFactory.getThreadMXBean()).getCurrentThreadAllocatedBytes();
    }

    /** A grid-like system of a few hundred unknowns whose factorization needs no perturbation. */
    private static RandomSystems.Case plainSystem() {
        return RandomSystems.generate(new Random(1), RandomSystems.Params.DEFAULT.withScale(2).withMaxItems(150).withItemSize(2));
    }

    /**
     * A system with scale factors over 16 orders of magnitude whose factorization perturbs a pivot: corrected solves,
     * refinement, value snapshot and condition estimate on every factorization (the first such seed).
     */
    private static RandomSystems.Case perturbedSystem() {
        for (long seed = 0; seed < 1000; seed++) {
            RandomSystems.Case c = RandomSystems.generate(new Random(seed), RandomSystems.Params.DEFAULT.withMaxItems(150).withItemSize(2));
            LuAnalysis a = LuAnalysis.analyze(c.matrix().pattern(), c.blocks(), LuOptions.DEFAULT);
            try (LuFactorization f = a.newFactorization()) {
                f.factorize(a.entryMap(), c.matrix().values());
                if (f.report().perturbedPivots() > 0) {
                    return c;
                }
            }
        }
        throw new AssertionError("no perturbed system found");
    }

    /** Multiple right-hand sides: one full panel of the default width and a partial one. */
    private static final int MULTI_COLUMNS = 37;

    private static final int[] SPARSE_INDEX = new int[3];
    private static final double[] SPARSE_VALUE = {1, -2, 0.5};
    private static final double[] SPARSE_OUT = new double[6];
    private static final int[] SPARSE_START = {0, 1, 3};

    /** Sparse solves, single and batched, both orientations, on indices depending on k. */
    private static void sparseSolves(LuFactorization f, int k, int n) {
        for (int q = 0; q < 3; q++) {
            SPARSE_INDEX[q] = (k * 7 + 31 * q) % n;
        }
        f.solveSparse(SPARSE_INDEX, SPARSE_VALUE, 3, SPARSE_INDEX, 3, SPARSE_OUT, false);
        f.solveSparse(SPARSE_START, SPARSE_INDEX, SPARSE_VALUE, 2, SPARSE_INDEX, 3, SPARSE_OUT, true);
    }

    @Test
    void noAllocationInSteadyState() {
        com.sun.management.ThreadMXBean bean = (com.sun.management.ThreadMXBean) ManagementFactory.getThreadMXBean();
        assertTrue(bean.isThreadAllocatedMemorySupported() && bean.isThreadAllocatedMemoryEnabled());
        RandomSystems.Case plain = plainSystem();
        RandomSystems.Case perturbed = perturbedSystem();
        LuOptions strict = LuOptions.builder().accuracyPolicy(LuOptions.AccuracyPolicy.STRICT).build();
        Object[][] cases = {
            {plain, LuOptions.DEFAULT}, {plain, LuFactorizationTest.SCALAR}, {plain, strict}, {perturbed, LuOptions.DEFAULT}};
        for (Object[] tc : cases) {
            RandomSystems.Case c = (RandomSystems.Case) tc[0];
            LuOptions options = (LuOptions) tc[1];
            CscMatrix m = c.matrix();
            double[] values = m.values();
            LuAnalysis a = LuAnalysis.analyze(m.pattern(), c.blocks(), options);
            double[] b = new double[m.size()];
            double[] multi = new double[MULTI_COLUMNS * m.size()];
            String name = options.kernel() + " " + options.accuracyPolicy() + (c == perturbed ? " perturbed" : "");
            try (LuFactorization f = a.newFactorization()) {
                // warm-up: first use allocates the lazy workspaces, JIT compilation settles
                for (int k = 0; k < 2000; k++) {
                    f.factorize(a.entryMap(), values);
                    b[k % b.length] = 1;
                    f.solve(b);
                    f.solveTransposed(b);
                    sparseSolves(f, k, m.size());
                    f.solve(multi, MULTI_COLUMNS, LuFactorization.RhsLayout.COLUMN_MAJOR, k % 2 == 0);
                }
                // the paths under test did run
                if (c == perturbed) {
                    assertTrue(f.report().perturbedPivots() > 0, name);
                    assertTrue(f.counters().getConditionEstimates() > 0, name);
                }
                if (c == perturbed || options == strict) {
                    assertTrue(f.counters().getRefinedSolves() > 0, name);
                }
                // the measurement itself allocates (a few hundred bytes on recent JDKs): measured and subtracted
                long first = allocatedBytes();
                long second = allocatedBytes();
                long overhead = second - first;
                long before = allocatedBytes();
                for (int k = 0; k < 100; k++) {
                    f.factorize(a.entryMap(), values);
                    f.solve(b);
                    f.solveTransposed(b);
                    sparseSolves(f, k, m.size());
                    f.solve(multi, MULTI_COLUMNS, LuFactorization.RhsLayout.COLUMN_MAJOR, k % 2 == 0);
                }
                long allocated = allocatedBytes() - before - overhead;
                assertEquals(0, allocated, "allocated bytes with " + name);
            }
        }
    }

    @Test
    void concurrentFactorizationsOnSharedAnalysisAreBitIdentical() throws Exception {
        RandomSystems.Case c = perturbedSystem();
        CscMatrix m = c.matrix();
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), c.blocks(), LuOptions.DEFAULT);
        int n = m.size();
        // value sequences: the matrix with each value scaled by (1 + (e mod 7) k / 10) for step k
        int steps = 20;
        double[][] expected = new double[steps][];
        try (LuFactorization f = a.newFactorization()) {
            for (int k = 0; k < steps; k++) {
                expected[k] = solveStep(f, a, m.values(), k, n);
            }
            // the shared-analysis check covers the corrected and refined path too
            assertTrue(f.counters().getArmedFactorizations() > 0);
        }
        int threads = 4;
        CyclicBarrier start = new CyclicBarrier(threads);
        ExecutorService executor = Executors.newFixedThreadPool(threads);
        try {
            List<Future<double[][]>> futures = new ArrayList<>();
            for (int t = 0; t < threads; t++) {
                futures.add(executor.submit(() -> {
                    double[][] results = new double[steps][];
                    try (LuFactorization f = a.newFactorization()) {
                        start.await(); // all threads factorize on the shared analysis at the same time
                        for (int rep = 0; rep < 20; rep++) {
                            for (int k = 0; k < steps; k++) {
                                results[k] = solveStep(f, a, m.values(), k, n);
                            }
                        }
                    }
                    return results;
                }));
            }
            for (Future<double[][]> future : futures) {
                double[][] results = future.get();
                for (int k = 0; k < steps; k++) {
                    assertArrayEquals(expected[k], results[k]); // exact equality: bit-identical (R17)
                }
            }
        } finally {
            executor.shutdown();
        }
    }

    private static double[] solveStep(LuFactorization f, LuAnalysis a, double[] base, int k, int n) {
        double[] values = base.clone();
        for (int e = 0; e < values.length; e++) {
            values[e] *= 1 + (e % 7) * k / 10.0;
        }
        f.factorize(a.entryMap(), values);
        double[] b = new double[n];
        for (int i = 0; i < n; i++) {
            b[i] = Math.sin(i + k);
        }
        f.solveTransposed(b);
        return b;
    }
}
