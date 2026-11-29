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
import java.lang.management.ManagementFactory;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Reference factorization, partial refactorization and restore ({@link LuFactorization#factorizeReference},
 * {@link LuFactorization#factorizePartial}, {@link LuFactorization#restoreReference()}), requirements R7, R8 and R45:
 * a partial factorization is bitwise the full factorization with the same scale factors, the reference survives any
 * sequence, and every step is accurate.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class PartialRefactorizationTest {

    private static final int BUSES = 200;

    /** Numeric state of a factorization: factors, pivots, scale factors and per-column indicators. */
    private record State(double[] lx, double[] ux, double[] d, int[] dPiv, double[] rowScale, double[] colScale, double[] colMaxScaled,
                         double[] colMaxU, double[] colMaxL, double[] colMinPivot, double minPivot, double maxL, int swaps) {

        static State of(LuFactorization f) {
            Factors x = f.factors();
            return new State(x.lx.clone(), x.ux.clone(), x.d.clone(), x.dPiv.clone(), x.rowScale.clone(), x.colScale.clone(),
                    x.colMaxScaled.clone(), x.colMaxU.clone(), x.colMaxL.clone(), x.colMinPivot.clone(), x.minPivot, x.maxL, x.swaps);
        }

        void assertSame(State o, String context) {
            assertArrayEquals(lx, o.lx, 0.0, context + " L");
            assertArrayEquals(ux, o.ux, 0.0, context + " DU");
            assertArrayEquals(d, o.d, 0.0, context + " D");
            assertArrayEquals(dPiv, o.dPiv, context + " pivots");
            assertArrayEquals(rowScale, o.rowScale, 0.0, context + " row scale");
            assertArrayEquals(colScale, o.colScale, 0.0, context + " column scale");
            assertArrayEquals(colMaxScaled, o.colMaxScaled, 0.0, context + " column maxima");
            assertArrayEquals(colMaxU, o.colMaxU, 0.0, context + " U maxima");
            assertArrayEquals(colMaxL, o.colMaxL, 0.0, context + " L maxima");
            assertArrayEquals(colMinPivot, o.colMinPivot, 0.0, context + " pivots maxima");
            assertEquals(minPivot, o.minPivot, 0.0, context);
            assertEquals(maxL, o.maxL, 0.0, context);
            assertEquals(swaps, o.swaps, context);
        }
    }

    /** A synthetic AC Jacobian (2x2 bus blocks) and its sparse form. */
    private record Grid(double[][] dense, CscMatrix matrix) {

        static Grid of(SyntheticGrids.Grid grid, long seed, boolean[] pv) {
            double[][] d = SyntheticGrids.acJacobian(grid, new Random(seed), 0.5, 1, pv);
            return new Grid(d, SyntheticGrids.sparse(d));
        }

        /** Values of the pattern of this matrix taken from another dense matrix with the same or a smaller pattern. */
        double[] valuesOf(double[][] other) {
            CscPattern p = matrix.pattern();
            double[] v = new double[p.nonZeroCount()];
            for (int j = 0; j < p.size(); j++) {
                for (int e = p.columnStart(j); e < p.columnStart(j + 1); e++) {
                    v[e] = other[p.rowIndex(e)][j];
                }
            }
            return v;
        }
    }

    private static final SyntheticGrids.Grid NETWORK = SyntheticGrids.randomGrid(new Random(60), BUSES, 30);

    /** Contingency-like value changes on a copy of a dense Jacobian, keeping its pattern. */
    private static double[][] branchChange(double[][] base, int i, int k, double factor) {
        double[][] d = copy(base);
        for (int a = 0; a < 2; a++) {
            for (int b = 0; b < 2; b++) {
                d[2 * i + a][2 * k + b] *= factor;
                d[2 * k + a][2 * i + b] *= factor;
                d[2 * i + a][2 * i + b] *= 1 + (factor - 1) / 3;
                d[2 * k + a][2 * k + b] *= 1 + (factor - 1) / 5;
            }
        }
        return d;
    }

    private static double[][] busLoss(double[][] base, int lost) {
        double[][] d = copy(base);
        for (int i = 0; i < d.length; i++) {
            for (int t = 0; t < 2; t++) {
                if (i / 2 != lost) {
                    d[i][2 * lost + t] = 0;
                    d[2 * lost + t][i] = 0;
                }
            }
        }
        d[2 * lost][2 * lost] = 1;
        d[2 * lost][2 * lost + 1] = 0;
        d[2 * lost + 1][2 * lost] = 0;
        d[2 * lost + 1][2 * lost + 1] = 1;
        // the neighbours lose the branch flows in their diagonal blocks
        for (int i = 0; i < BUSES; i++) {
            if (i != lost && base[2 * i][2 * lost] != 0) {
                d[2 * i][2 * i] *= 0.9;
                d[2 * i + 1][2 * i + 1] *= 0.95;
            }
        }
        return d;
    }

    private static double[][] pvSwitch(double[][] base, int bus) {
        double[][] d = copy(base);
        Arrays.fill(d[2 * bus + 1], 0);
        d[2 * bus + 1][2 * bus + 1] = 1;
        return d;
    }

    private static double[][] copy(double[][] a) {
        double[][] c = new double[a.length][];
        for (int i = 0; i < a.length; i++) {
            c[i] = a[i].clone();
        }
        return c;
    }

    /** Solves both orientations and checks the backward error against the dense matrix (R41, double-double residual). */
    private static void assertAccurate(LuFactorization f, double[][] dense, String context) {
        Random random = new Random(3);
        for (boolean transposed : new boolean[] {false, true}) {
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
            double berr = Accuracy.backwardError(dense, x, b, transposed);
            assertTrue(berr <= 1e-12, context + " transposed " + transposed + " berr " + berr);
        }
    }

    @Test
    void partialFactorizationsAreBitwiseFullFactorizations() {
        Grid base = Grid.of(NETWORK, 1, new boolean[BUSES]);
        LuAnalysis a = LuAnalysis.analyze(base.matrix.pattern(), SyntheticGrids.acBlocks(BUSES), LuOptions.DEFAULT);
        EntryMap map = a.entryMap();
        Random random = new Random(11);
        try (LuFactorization f = a.newFactorization()) {
            f.factorizeReference(map, base.matrix.values());
            State reference = State.of(f);
            for (int trial = 0; trial < 60; trial++) {
                double[][] changed = switch (trial % 3) {
                    case 0 -> {
                        int[] branch = NETWORK.branches().get(random.nextInt(NETWORK.branches().size()));
                        yield branchChange(base.dense, branch[0], branch[1], random.nextDouble());
                    }
                    case 1 -> busLoss(base.dense, 2 + random.nextInt(BUSES - 2));
                    default -> pvSwitch(base.dense, 2 + random.nextInt(BUSES - 2));
                };
                String context = "trial " + trial;
                double[] values = base.valuesOf(changed);
                f.factorizePartial(map, values, null, 0);
                FactorizationReport report = f.report();
                assertEquals(FactorizationReport.Kind.PARTIAL, report.kind(), context);
                assertTrue(report.changedFraction() > 0 && report.changedFraction() <= LuFactorization.MAX_PARTIAL_WORK_FRACTION, context);
                assertAccurate(f, changed, context + " partial");
                State partial = State.of(f);
                // the full factorization with the same scale factors (kept by the next factorize of the same map)
                f.factorize(map, values);
                State.of(f).assertSame(partial, context);
                assertEquals(FactorizationReport.Kind.FULL, f.report().kind());
                // back to the reference values: nothing changed relative to the reference
                f.factorizePartial(map, base.matrix.values(), null, 0);
                assertEquals(0, f.report().changedFraction(), context);
                State.of(f).assertSame(reference, context + " reference values");
                if (trial % 10 == 0) {
                    f.restoreReference();
                    State.of(f).assertSame(reference, context + " restored");
                    assertAccurate(f, base.dense, context + " restored");
                }
            }
            LuCounters counters = f.counters();
            assertEquals(120, counters.getPartialFactorizations());
            assertEquals(0, counters.getPartialRequestedFullPerformed());
            assertEquals(6, counters.getRestores());
            assertEquals(1, counters.getReferenceFactorizations());
            assertTrue(counters.getPartialPathBlocks() > counters.getPartialChangedBlocks());
        }
    }

    /**
     * Values recomputed with rounding differences (a few ulps): bit for bit, every such entry counts as changed;
     * within {@link LuOptions#partialChangeTolerance()}, they count as unchanged and only the real change is
     * refactorized, the solves keeping the accuracy target (the factorized matrix is within the tolerance of the given
     * one). A change beyond the tolerance always counts.
     */
    @Test
    void roundingDifferencesWithinTheChangeTolerance() {
        Grid base = Grid.of(NETWORK, 3, new boolean[BUSES]);
        int[] branch = NETWORK.branches().get(0);
        double[][] changed = branchChange(base.dense, branch[0], branch[1], 0.5);
        double[] values = base.valuesOf(changed);
        // every value off by up to 4 ulps, except exact zeros
        Random random = new Random(5);
        for (int e = 0; e < values.length; e++) {
            for (int k = values[e] == 0 ? 0 : random.nextInt(5); k > 0; k--) {
                values[e] = Math.nextUp(values[e]);
            }
        }
        double changedFraction = Double.NaN;
        for (double tolerance : new double[] {0, 0x1.0p-48}) {
            LuOptions options = LuOptions.builder().partialChangeTolerance(tolerance).build();
            LuAnalysis a = LuAnalysis.analyze(base.matrix.pattern(), SyntheticGrids.acBlocks(BUSES), options);
            EntryMap map = a.entryMap();
            try (LuFactorization f = a.newFactorization()) {
                f.factorizeReference(map, base.matrix.values());
                f.factorizePartial(map, values, null, 0);
                if (tolerance == 0) {
                    assertEquals(FactorizationReport.Kind.PARTIAL_REQUESTED_FULL_PERFORMED, f.report().kind());
                } else {
                    assertEquals(FactorizationReport.Kind.PARTIAL, f.report().kind());
                    changedFraction = f.report().changedFraction();
                }
                double[][] perturbed = copy(changed);
                for (int j = 0; j < base.matrix.size(); j++) {
                    for (int e = base.matrix.pattern().columnStart(j); e < base.matrix.pattern().columnStart(j + 1); e++) {
                        perturbed[base.matrix.pattern().rowIndex(e)][j] = values[e];
                    }
                }
                assertAccurate(f, perturbed, "tolerance " + tolerance);
            }
        }
        // only the outage: the same fraction as without rounding differences
        LuOptions options = LuOptions.builder().partialChangeTolerance(0x1.0p-48).build();
        LuAnalysis a = LuAnalysis.analyze(base.matrix.pattern(), SyntheticGrids.acBlocks(BUSES), options);
        try (LuFactorization f = a.newFactorization()) {
            f.factorizeReference(a.entryMap(), base.matrix.values());
            f.factorizePartial(a.entryMap(), base.valuesOf(changed), null, 0);
            assertEquals(f.report().changedFraction(), changedFraction);
        }
    }

    /**
     * A partial factorization replaced by a full one (too many changes) does not depend on the contingencies factorized
     * before (decision 16), which rescaled their changed rows: it uses fresh scale factors.
     */
    @Test
    void fullInsteadOfPartialDoesNotDependOnPreviousContingencies() {
        Grid base = Grid.of(NETWORK, 4, new boolean[BUSES]);
        LuAnalysis a = LuAnalysis.analyze(base.matrix.pattern(), SyntheticGrids.acBlocks(BUSES), LuOptions.DEFAULT);
        EntryMap map = a.entryMap();
        int[] branch = NETWORK.branches().get(1);
        double[] contingencyA = base.valuesOf(branchChange(base.dense, branch[0], branch[1], 0.25));
        double[] contingencyB = base.matrix.values().clone();
        for (int e = 0; e < contingencyB.length; e++) {
            contingencyB[e] *= 1 + 0.1 * Math.sin(e); // every entry changed: more than the partial work limit
        }
        State afterA;
        try (LuFactorization f = a.newFactorization()) {
            f.factorizeReference(map, base.matrix.values());
            f.factorizePartial(map, contingencyA, null, 0);
            assertEquals(FactorizationReport.Kind.PARTIAL, f.report().kind());
            f.factorizePartial(map, contingencyB, null, 0);
            assertEquals(FactorizationReport.Kind.PARTIAL_REQUESTED_FULL_PERFORMED, f.report().kind());
            afterA = State.of(f);
        }
        try (LuFactorization f = a.newFactorization()) {
            f.factorizeReference(map, base.matrix.values());
            f.factorizePartial(map, contingencyB, null, 0);
            assertEquals(FactorizationReport.Kind.PARTIAL_REQUESTED_FULL_PERFORMED, f.report().kind());
            State.of(f).assertSame(afterA, "contingency B alone");
        }
    }

    /**
     * With a change tolerance, an infinite value always counts as changed (the factorization reports it), and the STRICT
     * verification of a caller change set ignores the differences within the tolerance, as the factorization does.
     */
    @Test
    void changeToleranceWithInfiniteValuesAndStrictVerification() {
        Grid base = Grid.of(NETWORK, 6, new boolean[BUSES]);
        LuOptions options = LuOptions.builder().partialChangeTolerance(0x1.0p-48).accuracyPolicy(LuOptions.AccuracyPolicy.STRICT).build();
        LuAnalysis a = LuAnalysis.analyze(base.matrix.pattern(), SyntheticGrids.acBlocks(BUSES), options);
        EntryMap map = a.entryMap();
        try (LuFactorization f = a.newFactorization()) {
            f.factorizeReference(map, base.matrix.values());
            for (double infinity : new double[] {Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY}) {
                for (int e : new int[] {0, base.matrix.values().length - 1}) {
                    double[] values = base.matrix.values().clone();
                    values[e] = infinity;
                    assertThrows(NonFiniteValueException.class, () -> f.factorizePartial(map, values, null, 0), "entry " + e + " " + infinity);
                }
            }
            // ulp noise everywhere, a real change in the columns of one branch: the change set of the branch is enough
            int[] branch = NETWORK.branches().get(2);
            double[] values = base.valuesOf(branchChange(base.dense, branch[0], branch[1], 0.5));
            for (int e = 0; e < values.length; e++) {
                values[e] = Math.nextUp(values[e]);
            }
            int[] changedColumns = {2 * branch[0], 2 * branch[0] + 1, 2 * branch[1], 2 * branch[1] + 1};
            assertDoesNotThrow(() -> f.factorizePartial(map, values, changedColumns, changedColumns.length));
            assertEquals(FactorizationReport.Kind.PARTIAL, f.report().kind());
        }
    }

    private static double[] solution(LuFactorization f, int n) {
        double[] x = new double[n];
        Arrays.setAll(x, i -> 1 + 0.1 * (i % 7));
        f.solveTransposed(x);
        return x;
    }

    /**
     * The factorizations of a contingency do not depend on the contingencies factorized before, whatever the
     * interleaving of partial factorizations, full Newton refactorizations (done in the second buffer), restores and
     * other entry maps: the partial factorization of contingency B after contingency A and its Newton iterations is
     * bitwise the one of B alone, and so are its full refactorizations; A again after B is A again.
     */
    @Test
    void interleavedContingenciesAreIndependent() {
        Grid base = Grid.of(NETWORK, 7, new boolean[BUSES]);
        LuAnalysis a = LuAnalysis.analyze(base.matrix.pattern(), SyntheticGrids.acBlocks(BUSES), LuOptions.DEFAULT);
        EntryMap map = a.entryMap();
        EntryMap otherMap = a.mapEntries(base.matrix.pattern());
        int n = base.matrix.size();
        Random random = new Random(17);
        for (int trial = 0; trial < 20; trial++) {
            int[] branchA = NETWORK.branches().get(random.nextInt(NETWORK.branches().size()));
            int[] branchB = NETWORK.branches().get(random.nextInt(NETWORK.branches().size()));
            double[][] denseA = branchChange(base.dense, branchA[0], branchA[1], 0.3);
            double[] valuesA = base.valuesOf(denseA);
            double[] newtonA = base.valuesOf(branchChange(denseA, branchA[0], branchA[0], 1.05));
            double[] valuesB = base.valuesOf(trial % 2 == 0 ? branchChange(base.dense, branchB[0], branchB[1], 0.6) : busLoss(base.dense, 2 + random.nextInt(BUSES - 2)));
            double[] newtonB = valuesB.clone();
            for (int e = 0; e < newtonB.length; e++) {
                newtonB[e] *= 1 + 1e-3 * Math.sin(e);
            }
            String context = "trial " + trial;
            State partialB;
            double[] xPartialB;
            State fullB;
            double[] xFullB;
            try (LuFactorization f = a.newFactorization()) {
                f.factorizeReference(map, base.matrix.values());
                f.factorizePartial(map, valuesB, null, 0);
                partialB = State.of(f);
                xPartialB = solution(f, n);
                f.factorize(map, newtonB);
                fullB = State.of(f);
                xFullB = solution(f, n);
            }
            try (LuFactorization f = a.newFactorization()) {
                f.factorizeReference(map, base.matrix.values());
                State reference = State.of(f);
                // contingency A, two Newton iterations, another entry map in between for odd trials, then B
                f.factorizePartial(map, valuesA, null, 0);
                State partialA = State.of(f);
                f.factorize(map, newtonA);
                if (trial % 2 == 1) {
                    f.factorize(otherMap, newtonA);
                }
                f.factorize(map, newtonA);
                if (trial % 3 == 0) {
                    f.restoreReference();
                    State.of(f).assertSame(reference, context + " restored");
                }
                f.factorizePartial(map, valuesB, null, 0);
                State.of(f).assertSame(partialB, context + " partial B");
                assertArrayEquals(xPartialB, solution(f, n), 0, context + " partial B solution");
                f.factorize(map, newtonB);
                State.of(f).assertSame(fullB, context + " Newton B");
                assertArrayEquals(xFullB, solution(f, n), 0, context + " Newton B solution");
                f.factorizePartial(map, valuesA, null, 0);
                State.of(f).assertSame(partialA, context + " partial A again");
            }
        }
    }

    /**
     * Two partial factorizations in a row (a contingency whose first iterate converged, then the next one): the second
     * one is bitwise the one done alone after the reference, its blocks of {@code D U} stored in the rows of the blocks
     * above the path of the first one included.
     */
    @Test
    void consecutivePartialFactorizationsAreIndependent() {
        Grid base = Grid.of(NETWORK, 8, new boolean[BUSES]);
        LuAnalysis a = LuAnalysis.analyze(base.matrix.pattern(), SyntheticGrids.acBlocks(BUSES), LuOptions.DEFAULT);
        EntryMap map = a.entryMap();
        int n = base.matrix.size();
        List<int[]> branches = NETWORK.branches();
        for (int trial = 0; trial < 40; trial++) {
            int[] branchA = branches.get((7 * trial) % branches.size());
            int[] branchB = branches.get((13 * trial + 5) % branches.size());
            // large changes: the scale factors of the changed rows change, and with them the blocks of U computed on
            // the paths, also those stored in the rows of off-path blocks
            double[] valuesA = base.valuesOf(branchChange(base.dense, branchA[0], branchA[1], trial % 2 == 0 ? 8 : 0.05));
            double[] valuesB = base.valuesOf(branchChange(base.dense, branchB[0], branchB[1], 0.6));
            State alone;
            double[] x;
            try (LuFactorization f = a.newFactorization()) {
                f.factorizeReference(map, base.matrix.values());
                f.factorizePartial(map, valuesB, null, 0);
                alone = State.of(f);
                x = solution(f, n);
            }
            try (LuFactorization f = a.newFactorization()) {
                f.factorizeReference(map, base.matrix.values());
                f.factorizePartial(map, valuesA, null, 0);
                f.factorizePartial(map, valuesB, null, 0);
                State.of(f).assertSame(alone, "trial " + trial);
                assertArrayEquals(x, solution(f, n), 0, "trial " + trial);
            }
        }
    }

    @Test
    void sequencesInsideAContingencyKeepTheReference() {
        // contingency A, Newton iterations on it (full factorizations), contingency B, back to A: the results of a
        // contingency do not depend on the ones before (R17), the reference is never altered
        Grid base = Grid.of(NETWORK, 2, new boolean[BUSES]);
        LuAnalysis a = LuAnalysis.analyze(base.matrix.pattern(), SyntheticGrids.acBlocks(BUSES), LuOptions.DEFAULT);
        EntryMap map = a.entryMap();
        double[] contingencyA = base.valuesOf(busLoss(base.dense, 17));
        double[] iterationA = base.valuesOf(busLoss(Grid.of(NETWORK, 3, new boolean[BUSES]).dense, 17));
        double[] contingencyB = base.valuesOf(branchChange(base.dense, 4, 9, 0.5));
        try (LuFactorization f = a.newFactorization(); LuFactorization g = a.newFactorization()) {
            f.factorizeReference(map, base.matrix.values());
            g.factorizeReference(map, base.matrix.values());
            f.factorizePartial(map, contingencyA, null, 0);
            State firstA = State.of(f);
            f.factorize(map, iterationA);
            f.factorize(map, iterationA);
            f.factorizePartial(map, contingencyB, null, 0);
            f.factorizePartial(map, contingencyA, null, 0);
            State.of(f).assertSame(firstA, "A after B");
            g.factorizePartial(map, contingencyA, null, 0);
            State.of(g).assertSame(firstA, "A on a fresh object");
        }
    }

    @Test
    void callerChangeSetsAreVerifiedInStrictMode() {
        Grid base = Grid.of(NETWORK, 4, new boolean[BUSES]);
        LuOptions strict = LuOptions.builder().accuracyPolicy(LuOptions.AccuracyPolicy.STRICT).build();
        int[] branch = NETWORK.branches().get(3);
        double[] values = base.valuesOf(branchChange(base.dense, branch[0], branch[1], 0.3));
        int[] both = {2 * branch[0], 2 * branch[1] + 1};
        for (LuOptions options : new LuOptions[] {strict, LuOptions.DEFAULT}) {
            LuAnalysis a = LuAnalysis.analyze(base.matrix.pattern(), SyntheticGrids.acBlocks(BUSES), options);
            try (LuFactorization f = a.newFactorization()) {
                f.factorizeReference(a.entryMap(), base.matrix.values());
                f.factorizePartial(a.entryMap(), values, both, 2);
                assertEquals(FactorizationReport.Kind.PARTIAL, f.report().kind());
                if (options == strict) {
                    // a set with only the later of the two end buses in elimination order misses the changed block
                    boolean firstIsEarlier = a.slotOfColumn[2 * branch[0]] < a.slotOfColumn[2 * branch[1]];
                    int[] missing = {2 * (firstIsEarlier ? branch[1] : branch[0])};
                    IllegalStateException e = assertThrows(IllegalStateException.class, () -> f.factorizePartial(a.entryMap(), values, missing, 1));
                    assertTrue(e.getMessage().contains("misses"), e.getMessage());
                    // the rejected call left the current factorization valid
                    assertEquals(FactorizationReport.Kind.PARTIAL, f.report().kind());
                    assertAccurate(f, branchChange(base.dense, branch[0], branch[1], 0.3), "after a rejected change set");
                } else {
                    // without STRICT the set is not used: the comparison finds the changes anyway
                    f.factorizePartial(a.entryMap(), values, new int[] {0}, 1);
                    assertAccurate(f, branchChange(base.dense, branch[0], branch[1], 0.3), "unverified hint");
                }
                assertThrows(IllegalArgumentException.class, () -> f.factorizePartial(a.entryMap(), values, both, 3));
                assertThrows(IllegalArgumentException.class, () -> f.factorizePartial(a.entryMap(), values, both, -1));
                assertThrows(IllegalArgumentException.class, () -> f.factorizePartial(a.entryMap(), values, new int[] {2 * BUSES}, 1));
            }
        }
    }

    @Test
    void fullFactorizationsWhenPartialIsNotPossible() {
        Grid base = Grid.of(NETWORK, 5, new boolean[BUSES]);
        LuAnalysis a = LuAnalysis.analyze(base.matrix.pattern(), SyntheticGrids.acBlocks(BUSES), LuOptions.DEFAULT);
        double[] other = Grid.of(NETWORK, 6, new boolean[BUSES]).matrix.values();
        try (LuFactorization f = a.newFactorization()) {
            assertThrows(IllegalStateException.class, f::restoreReference);
            // no reference
            f.factorizePartial(a.entryMap(), base.matrix.values(), null, 0);
            assertEquals(FactorizationReport.Kind.PARTIAL_REQUESTED_FULL_PERFORMED, f.report().kind());
            f.factorizeReference(a.entryMap(), base.matrix.values());
            // another map of the same pattern
            f.factorizePartial(a.mapEntries(base.matrix.pattern()), base.matrix.values(), null, 0);
            assertEquals(FactorizationReport.Kind.PARTIAL_REQUESTED_FULL_PERFORMED, f.report().kind());
            // every value changed: the paths are the whole tree
            f.factorizePartial(a.entryMap(), other, null, 0);
            assertEquals(FactorizationReport.Kind.PARTIAL_REQUESTED_FULL_PERFORMED, f.report().kind());
            assertEquals(1, f.report().changedFraction());
            assertAccurate(f, Grid.of(NETWORK, 6, new boolean[BUSES]).dense, "full instead of partial");
            assertEquals(3, f.counters().getPartialRequestedFullPerformed());
            // and back to partial factorizations from the reference
            f.factorizePartial(a.entryMap(), base.valuesOf(pvSwitch(base.dense, 30)), null, 0);
            assertEquals(FactorizationReport.Kind.PARTIAL, f.report().kind());
            assertAccurate(f, pvSwitch(base.dense, 30), "partial after full");
        }
        LuFactorization closed = a.newFactorization();
        closed.close();
        assertThrows(IllegalStateException.class, () -> closed.factorizeReference(a.entryMap(), base.matrix.values()));
        assertThrows(IllegalStateException.class, () -> closed.factorizePartial(a.entryMap(), base.matrix.values(), null, 0));
        assertThrows(IllegalStateException.class, closed::restoreReference);
    }

    @Test
    void failuresLeaveAConsistentState() {
        Grid base = Grid.of(NETWORK, 8, new boolean[BUSES]);
        LuOptions strictNoPerturbation = LuOptions.builder().accuracyPolicy(LuOptions.AccuracyPolicy.STRICT).perturbation(false).build();
        LuAnalysis a = LuAnalysis.analyze(base.matrix.pattern(), SyntheticGrids.acBlocks(BUSES), strictNoPerturbation);
        EntryMap map = a.entryMap();
        int[] branch = NETWORK.branches().get(5);
        double[] contingency = base.valuesOf(branchChange(base.dense, branch[0], branch[1], 0.4));
        double[] nan = contingency.clone();
        int e = a.entryMap().pattern.columnStart(2 * branch[0]);
        nan[e] = Double.NaN;
        // a lost bus with a zero diagonal block: exactly singular, reported since perturbation is disabled
        double[][] lost = busLoss(base.dense, 40);
        lost[80][80] = 0;
        lost[81][81] = 0;
        double[] singular = base.valuesOf(lost);
        boolean firstIsEarlier = a.slotOfColumn[2 * branch[0]] < a.slotOfColumn[2 * branch[1]];
        int[] wrongHint = {2 * (firstIsEarlier ? branch[1] : branch[0])};
        try (LuFactorization f = a.newFactorization()) {
            f.factorizeReference(map, base.matrix.values());
            State reference = State.of(f);
            Runnable[] failures = {
                () -> assertThrows(NonFiniteValueException.class, () -> f.factorizePartial(map, nan, null, 0)),
                () -> assertThrows(SingularMatrixException.class, () -> f.factorizePartial(map, singular, null, 0)),
                () -> assertThrows(IllegalStateException.class, () -> f.factorizePartial(map, contingency, wrongHint, 1))};
            for (int k = 0; k < failures.length; k++) {
                f.factorizePartial(map, contingency, null, 0);
                failures[k].run();
                if (k < 2) {
                    // no valid factorization after a failed factorization
                    double[] b = new double[base.dense.length];
                    assertThrows(IllegalStateException.class, () -> f.solve(b), "failure " + k);
                } else {
                    // a rejected change set is detected before any change: the previous factorization is still valid
                    assertAccurate(f, branchChange(base.dense, branch[0], branch[1], 0.4), "after a rejected change set");
                }
                // back to the reference, bitwise, by a partial factorization of its values or by a restore
                if (k % 2 == 0) {
                    f.restoreReference();
                } else {
                    f.factorizePartial(map, base.matrix.values(), null, 0);
                }
                State.of(f).assertSame(reference, "after failure " + k);
                assertAccurate(f, base.dense, "after failure " + k);
                f.factorizePartial(map, contingency, null, 0);
                assertEquals(FactorizationReport.Kind.PARTIAL, f.report().kind());
                assertAccurate(f, branchChange(base.dense, branch[0], branch[1], 0.4), "partial after failure " + k);
            }
            // the non-finite and singular cases (a rejected change set is a misuse, not a failed factorization)
            assertEquals(2, f.counters().getFailedFactorizations());

            // failed Newton refactorizations after a partial factorization (second set of factors): the restore and the
            // next partial factorization give the same states as without them
            f.factorizePartial(map, contingency, null, 0);
            State partial = State.of(f);
            Runnable[] newtonFailures = {
                () -> assertThrows(NonFiniteValueException.class, () -> f.factorize(map, nan)),
                () -> assertThrows(SingularMatrixException.class, () -> f.factorize(map, singular))};
            for (int k = 0; k < newtonFailures.length; k++) {
                newtonFailures[k].run();
                f.restoreReference();
                State.of(f).assertSame(reference, "after Newton failure " + k);
                f.factorizePartial(map, contingency, null, 0);
                State.of(f).assertSame(partial, "partial after Newton failure " + k);
            }
            assertEquals(4, f.counters().getFailedFactorizations());
        }
        // a reference that cannot be factorized: no reference
        try (LuFactorization f = a.newFactorization()) {
            assertThrows(SingularMatrixException.class, () -> f.factorizeReference(map, singular));
            assertThrows(IllegalStateException.class, f::restoreReference);
            f.factorizePartial(map, contingency, null, 0);
            assertEquals(FactorizationReport.Kind.PARTIAL_REQUESTED_FULL_PERFORMED, f.report().kind());
        }
    }

    @Test
    void restoredStateIncludesTheRefinementState() {
        Grid base = Grid.of(NETWORK, 9, new boolean[BUSES]);
        LuOptions strict = LuOptions.builder().accuracyPolicy(LuOptions.AccuracyPolicy.STRICT).build();
        LuAnalysis a = LuAnalysis.analyze(base.matrix.pattern(), SyntheticGrids.acBlocks(BUSES), strict);
        try (LuFactorization f = a.newFactorization()) {
            f.factorizeReference(a.entryMap(), base.matrix.values());
            FactorizationReport reference = f.report();
            f.factorizePartial(a.entryMap(), base.valuesOf(busLoss(base.dense, 70)), null, 0);
            f.restoreReference();
            FactorizationReport restored = f.report();
            assertEquals(FactorizationReport.Kind.FULL, restored.kind());
            assertEquals(1, restored.changedFraction());
            assertEquals(reference.refinementArmed(), restored.refinementArmed());
            assertEquals(reference.conditionEstimate(), restored.conditionEstimate());
            assertEquals(reference.maxScaledL(), restored.maxScaledL(), 0.0);
            assertEquals(reference.minScaledPivot(), restored.minScaledPivot(), 0.0);
            // STRICT: the solve is refined with the reference values (snapshot restored)
            double[] b = new double[base.dense.length];
            b[7] = 1;
            double[] x = b.clone();
            f.solve(x);
            assertTrue(f.lastRefinementSteps() >= 0 && f.lastBackwardError() <= 4 * Math.ulp(1.0), "berr " + f.lastBackwardError());
            assertTrue(Accuracy.backwardError(base.dense, x, b, false) <= 1e-15);
        }
    }

    /**
     * The threshold-pivoting fallback of a factorization inside a contingency (a Newton refactorization, or a partial
     * factorization performed in full) recomputes the scale factors: the restore still gives the reference state
     * bitwise, and the next partial factorization the same state as without the fallback.
     */
    @Test
    void restoreAfterAFallback() {
        // 9 blocks [0 a; b 1e-300] with the diagonal pairing (see FallbackTest): perturbed beyond the correction's rank
        // and no refinement step allowed, the fallback takes over; with a dominant diagonal, a regular reference
        int blocks = LowRankCorrection.MAX_RANK + 1;
        int n = 2 * blocks;
        double[][] swapped = new double[n][n];
        double[][] dominant = new double[n][n];
        for (int k = 0; k < blocks; k++) {
            swapped[2 * k][2 * k + 1] = 1 + k;
            swapped[2 * k + 1][2 * k] = 2 + k;
            swapped[2 * k + 1][2 * k + 1] = 1e-300;
            dominant[2 * k][2 * k] = 10;
            dominant[2 * k][2 * k + 1] = 1 + k;
            dominant[2 * k + 1][2 * k] = 2 + k;
            dominant[2 * k + 1][2 * k + 1] = 10;
        }
        double[][] contingency = copy(dominant);
        contingency[n - 1][n - 1] = 12;
        CscMatrix m = LuFactorizationTest.matrix(dominant);
        int[] diagonal = new int[n];
        Arrays.setAll(diagonal, i -> i);
        LuOptions options = LuOptions.builder().kernel(LuOptions.KernelSelection.SCALAR).refinementMaxStepsPerturbed(0).build();
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.of(diagonal, diagonal), options);
        EntryMap map = a.entryMap();
        double[] contingencyValues = LuFactorizationTest.matrix(contingency).values();
        double[] swappedValues = LuFactorizationTest.matrix(swapped).values();
        try (LuFactorization f = a.newFactorization()) {
            f.factorizeReference(map, m.values());
            State reference = State.of(f);
            Factors primary = f.factors();
            f.factorizePartial(map, contingencyValues, null, 0);
            assertEquals(FactorizationReport.Kind.PARTIAL, f.report().kind());
            State partial = State.of(f);
            for (boolean newton : new boolean[] {true, false}) {
                String context = newton ? "fallback of a Newton refactorization" : "fallback of a partial factorization";
                long fallbacks = f.counters().getFallbacks();
                if (newton) {
                    f.factorize(map, swappedValues);
                    // the Newton refactorization goes to the second set of factors, the partial state is kept
                    assertNotSame(primary, f.factors(), context);
                } else {
                    f.factorizePartial(map, swappedValues, null, 0);
                }
                assertEquals(fallbacks + 1, f.counters().getFallbacks(), context);
                assertAccurate(f, swapped, context);
                f.restoreReference();
                assertSame(primary, f.factors(), context);
                State.of(f).assertSame(reference, context + ", restored");
                assertAccurate(f, dominant, context + ", restored");
                f.factorizePartial(map, contingencyValues, null, 0);
                assertEquals(FactorizationReport.Kind.PARTIAL, f.report().kind(), context);
                State.of(f).assertSame(partial, context + ", next partial");
                assertAccurate(f, contingency, context + ", next partial");
            }
        }
    }

    private static State refactorized(LuAnalysis a, double[] reference, double[] values, FactorizationReport.Kind expectedKind) {
        try (LuFactorization f = a.newFactorization()) {
            f.factorizeReference(a.entryMap(), reference);
            f.refactorize(a.entryMap(), values);
            assertEquals(expectedKind, f.report().kind());
            return State.of(f);
        }
    }

    /**
     * {@link LuFactorization#refactorize} (Newton-Raphson iterations, contingencies that do not change the zeros):
     * values within the change tolerance of the reference, or changing few blocks, are factorized partially (as
     * {@link LuFactorization#factorizePartial}); values changing many blocks in full with the scale factors of the
     * reference. In both cases bitwise the same as on a fresh object, whatever was factorized before (other
     * contingencies, Newton iterations, fresh scale factors of a full factorization instead of a partial one).
     */
    @Test
    void refactorizationsDependOnlyOnTheValues() {
        Grid base = Grid.of(NETWORK, 21, new boolean[BUSES]);
        LuAnalysis a = LuAnalysis.analyze(base.matrix.pattern(), SyntheticGrids.acBlocks(BUSES), LuOptions.builder().partialChangeTolerance(0x1.0p-48).build());
        double[] reference = base.matrix.values();
        // the reference with rounding differences (kV round trip of restored voltages)
        double[] near = reference.clone();
        for (int e = 0; e < near.length; e += 3) {
            near[e] = Math.nextUp(near[e]);
        }
        int[] branch = NETWORK.branches().get(7);
        double[] contingency = base.valuesOf(branchChange(base.dense, branch[0], branch[1], 0.3));
        Random random = new Random(22);
        double[] iterate = reference.clone();
        for (int e = 0; e < iterate.length; e++) {
            iterate[e] *= 1 + 1e-3 * random.nextGaussian();
        }
        // a large change: a full factorization instead of a partial one, with fresh scale factors
        double[] large = reference.clone();
        for (int e = 0; e < large.length; e++) {
            large[e] *= e % 2 == 0 ? 8 : 0.25;
        }
        State nearState = refactorized(a, reference, near, FactorizationReport.Kind.PARTIAL);
        State contingencyState = refactorized(a, reference, contingency, FactorizationReport.Kind.PARTIAL);
        State iterateState = refactorized(a, reference, iterate, FactorizationReport.Kind.FULL);
        try (LuFactorization f = a.newFactorization()) {
            f.factorizeReference(a.entryMap(), reference);
            State referenceState = State.of(f);
            nearState.assertSame(referenceState, "near the reference");
            for (int round = 0; round < 2; round++) {
                f.factorizePartial(a.entryMap(), large, null, 0);
                assertEquals(FactorizationReport.Kind.PARTIAL_REQUESTED_FULL_PERFORMED, f.report().kind());
                f.refactorize(a.entryMap(), iterate);
                State.of(f).assertSame(iterateState, "iterate after a large change, round " + round);
                f.factorize(a.entryMap(), large);
                f.refactorize(a.entryMap(), contingency);
                State.of(f).assertSame(contingencyState, "contingency after a full factorization, round " + round);
                f.refactorize(a.entryMap(), iterate);
                State.of(f).assertSame(iterateState, "iterate after the contingency, round " + round);
                f.refactorize(a.entryMap(), near);
                State.of(f).assertSame(referenceState, "near the reference, round " + round);
            }
        }
    }

    /**
     * The bound of {@link LuFactorization#refactorize} on the number of changed blocks: up to it, the partial path (a
     * partial factorization, or a full one instead if its work is too large); beyond, a full factorization with the
     * scale factors of the reference. Without reference, a full factorization.
     */
    @Test
    void refactorizationBound() {
        Grid base = Grid.of(NETWORK, 23, new boolean[BUSES]);
        LuAnalysis a = LuAnalysis.analyze(base.matrix.pattern(), SyntheticGrids.acBlocks(BUSES), LuOptions.DEFAULT);
        int cap;
        try (LuFactorization f = a.newFactorization()) {
            cap = f.partialScanCap();
        }
        for (int changed : new int[] {cap, cap + 1}) {
            double[][] dense = copy(base.dense);
            for (int bus = 0; bus < changed; bus++) {
                // diagonal blocks of distinct buses: one changed block each
                dense[2 * bus][2 * bus] *= 1.5;
            }
            double[] values = base.valuesOf(dense);
            try (LuFactorization f = a.newFactorization()) {
                f.refactorize(a.entryMap(), values);
                assertEquals(FactorizationReport.Kind.FULL, f.report().kind(), "without reference");
                f.factorizeReference(a.entryMap(), base.matrix.values());
                f.refactorize(a.entryMap(), values);
                long partialRequests = f.counters().getPartialFactorizations() + f.counters().getPartialRequestedFullPerformed();
                assertEquals(changed <= cap ? 1 : 0, partialRequests, changed + " changed blocks");
                assertAccurate(f, dense, changed + " changed blocks");
            }
        }
    }

    /**
     * A reference with a perturbed pivot is not restorable: {@link LuFactorization#refactorize} factorizes in full with
     * its scale factors, so that the factorization of a contingency does not depend on the one before it.
     */
    @Test
    void refactorizationsWithANonRestorableReference() {
        double[][] tiny = {{1e-20, 1, 0, 0}, {1, 1, 1, 0}, {0, 1, 3, 1}, {0, 0, 1, 2}};
        CscMatrix m = LuFactorizationTest.matrix(tiny);
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.of(new int[] {0, 1, 2, 3}, new int[] {0, 1, 2, 3}), LuFactorizationTest.SCALAR);
        // contingencies with other scale factors than the reference: a row or a column scaled by 16
        double[][] firstDense = copy(tiny);
        double[][] secondDense = copy(tiny);
        for (int j = 0; j < 4; j++) {
            firstDense[3][j] *= 16;
            secondDense[j][2] *= 16;
        }
        double[] first = LuFactorizationTest.matrix(firstDense).values();
        double[] second = LuFactorizationTest.matrix(secondDense).values();
        State[] alone = new State[2];
        double[][] contingencies = {first, second};
        for (int k = 0; k < 2; k++) {
            try (LuFactorization f = a.newFactorization()) {
                f.factorizeReference(a.entryMap(), m.values());
                assertTrue(f.report().perturbedPivots() > 0);
                f.refactorize(a.entryMap(), contingencies[k]);
                alone[k] = State.of(f);
            }
        }
        try (LuFactorization f = a.newFactorization()) {
            f.factorizeReference(a.entryMap(), m.values());
            for (int round = 0; round < 2; round++) {
                for (int k = 0; k < 2; k++) {
                    // a full factorization with fresh scale factors in between
                    f.factorizePartial(a.entryMap(), contingencies[1 - k], null, 0);
                    f.refactorize(a.entryMap(), contingencies[k]);
                    State.of(f).assertSame(alone[k], "contingency " + k + ", round " + round);
                }
            }
        }
    }

    @Test
    void perturbedPivotsGiveFullFactorizations() {
        // a tiny leading pivot (regular matrix): the reference has a perturbed pivot
        double[][] tiny = {{1e-20, 1, 0, 0}, {1, 1, 1, 0}, {0, 1, 3, 1}, {0, 0, 1, 2}};
        CscMatrix m = LuFactorizationTest.matrix(tiny);
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), BlockStructure.of(new int[] {0, 1, 2, 3}, new int[] {0, 1, 2, 3}), LuFactorizationTest.SCALAR);
        double[] changed = m.values().clone();
        changed[changed.length - 1] = 3;
        try (LuFactorization f = a.newFactorization()) {
            f.factorizeReference(a.entryMap(), m.values());
            assertTrue(f.report().perturbedPivots() > 0);
            f.factorizePartial(a.entryMap(), changed, null, 0);
            assertEquals(FactorizationReport.Kind.PARTIAL_REQUESTED_FULL_PERFORMED, f.report().kind());
            // the reference is factorized again on restore (its correction is not kept)
            long factorizations = f.counters().getFactorizations();
            f.restoreReference();
            assertEquals(factorizations + 1, f.counters().getFactorizations());
            double[] x = {1, 0, 0, 0};
            f.solve(x);
            assertTrue(Accuracy.backwardError(tiny, x, new double[] {1, 0, 0, 0}, false) <= 1e-15);
        }
        // a regular reference, and a change making the leading pivot tiny: the partial result is perturbed
        double[][] regular = {{2, 1, 0, 0}, {1, 1, 1, 0}, {0, 1, 3, 1}, {0, 0, 1, 2}};
        CscMatrix r = LuFactorizationTest.matrix(regular);
        LuAnalysis b = LuAnalysis.analyze(r.pattern(), BlockStructure.of(new int[] {0, 1, 2, 3}, new int[] {0, 1, 2, 3}), LuFactorizationTest.SCALAR);
        double[] tinyValues = r.values().clone();
        tinyValues[0] = 1e-20;
        try (LuFactorization f = b.newFactorization()) {
            f.factorizeReference(b.entryMap(), r.values());
            State reference = State.of(f);
            f.factorizePartial(b.entryMap(), tinyValues, null, 0);
            assertEquals(FactorizationReport.Kind.PARTIAL_REQUESTED_FULL_PERFORMED, f.report().kind());
            assertTrue(f.report().perturbedPivots() > 0);
            double[] x = {1, 0, 0, 0};
            f.solve(x);
            assertTrue(Accuracy.backwardError(tiny, x, new double[] {1, 0, 0, 0}, false) <= 1e-15);
            // then partial again from the (regular) reference: the primary factors, left different from the reference on
            // the blocks of the interrupted partial factorization only, are fully back to the reference
            f.factorizePartial(b.entryMap(), r.values(), null, 0);
            assertEquals(FactorizationReport.Kind.PARTIAL, f.report().kind());
            State.of(f).assertSame(reference, "partial after a perturbed partial factorization");
        }
    }

    @Test
    void noAllocationInSteadyState() {
        Grid base = Grid.of(NETWORK, 7, new boolean[BUSES]);
        LuAnalysis a = LuAnalysis.analyze(base.matrix.pattern(), SyntheticGrids.acBlocks(BUSES), LuOptions.DEFAULT);
        double[] contingency = base.valuesOf(busLoss(base.dense, 22));
        double[][] newton = busLoss(base.dense, 22);
        newton[3][3] *= 1.1;
        double[] newtonValues = base.valuesOf(newton);
        double[] b = new double[base.dense.length];
        try (LuFactorization f = a.newFactorization()) {
            f.factorizeReference(a.entryMap(), base.matrix.values());
            // a contingency: its partial factorization, a Newton refactorization (second set of factors) and the restore
            for (int k = 0; k < 2000; k++) {
                f.factorizePartial(a.entryMap(), contingency, null, 0);
                f.solveTransposed(b);
                f.factorize(a.entryMap(), newtonValues);
                f.solveTransposed(b);
                f.restoreReference();
            }
            com.sun.management.ThreadMXBean bean = (com.sun.management.ThreadMXBean) ManagementFactory.getThreadMXBean();
            // the measuring call itself allocates on some JDKs: measured and subtracted
            long first = bean.getCurrentThreadAllocatedBytes();
            long overhead = bean.getCurrentThreadAllocatedBytes() - first;
            long before = bean.getCurrentThreadAllocatedBytes();
            for (int k = 0; k < 100; k++) {
                f.factorizePartial(a.entryMap(), contingency, null, 0);
                f.solveTransposed(b);
                f.factorize(a.entryMap(), newtonValues);
                f.solveTransposed(b);
                f.restoreReference();
            }
            assertEquals(0, bean.getCurrentThreadAllocatedBytes() - before - overhead);
        }
    }

    /**
     * The IEEE 14-bus Jacobian sequence of powsybl-math-native's RefactorizationAccuracyTest (after the loss of bus
     * 4, where KLU refactorizations collapse), with 50 random symmetric permutations: every step of the sequence,
     * partial from the first matrix as reference, and full, solved to R41 (requirement R44.3).
     */
    @Test
    void ieee14JacobianSequences() throws IOException {
        Jacobians jacobians = Jacobians.read();
        Random random = new Random(0);
        List<String> errors = new ArrayList<>();
        for (int trial = 0; trial <= 50; trial++) {
            int n = jacobians.size();
            int[] p = RandomSystems.permutation(random, n);
            if (trial == 0) {
                Arrays.setAll(p, i -> i);
            }
            Jacobians permuted = jacobians.permute(p);
            CscPattern pattern = new CscPattern(n, permuted.ap(), permuted.ai());
            LuAnalysis a = LuAnalysis.analyze(pattern, BlockStructure.none(n), LuOptions.DEFAULT);
            try (LuFactorization partial = a.newFactorization(); LuFactorization full = a.newFactorization()) {
                partial.factorizeReference(a.entryMap(), permuted.values().get(0));
                for (int k = 0; k < permuted.values().size(); k++) {
                    double[] values = permuted.values().get(k);
                    partial.factorizePartial(a.entryMap(), values, null, 0);
                    full.factorize(a.entryMap(), values);
                    double[][] dense = new CscMatrix(pattern, values).toDense();
                    for (LuFactorization f : new LuFactorization[] {partial, full}) {
                        for (boolean transposed : new boolean[] {false, true}) {
                            double[] b = new double[n];
                            Arrays.setAll(b, i -> 1.0 + i);
                            double[] x = b.clone();
                            if (transposed) {
                                f.solveTransposed(x);
                            } else {
                                f.solve(x);
                            }
                            double berr = Accuracy.backwardError(dense, x, b, transposed);
                            if (!(berr <= 1e-12)) {
                                errors.add("trial " + trial + " ax" + k + (f == partial ? " partial" : " full") + " transposed " + transposed + ": berr " + berr);
                            }
                        }
                    }
                }
            }
        }
        assertTrue(errors.isEmpty(), String.join("; ", errors));
    }

    /** Matrices of the resource file: pattern {@code ap}, {@code ai} and the values {@code ax0}, {@code ax1}... */
    private record Jacobians(int[] ap, int[] ai, List<double[]> values) {

        int size() {
            return ap.length - 1;
        }

        static Jacobians read() throws IOException {
            Map<String, List<String>> arrays = new HashMap<>();
            try (BufferedReader reader = new BufferedReader(new InputStreamReader(
                    Objects.requireNonNull(PartialRefactorizationTest.class.getResourceAsStream("ieee14-bus4-loss-jacobians.txt")), StandardCharsets.UTF_8))) {
                List<String> current = null;
                String line;
                while ((line = reader.readLine()) != null) {
                    if (line.startsWith("#") || line.isBlank()) {
                        continue;
                    }
                    for (String token : line.trim().split("\\s+")) {
                        if (Character.isLetter(token.charAt(0))) {
                            current = new ArrayList<>();
                            arrays.put(token, current);
                        } else {
                            Objects.requireNonNull(current).add(token);
                        }
                    }
                }
            }
            List<double[]> values = new ArrayList<>();
            for (int k = 0; arrays.containsKey("ax" + k); k++) {
                values.add(arrays.get("ax" + k).stream().mapToDouble(Double::parseDouble).toArray());
            }
            return new Jacobians(arrays.get("ap").stream().mapToInt(Integer::parseInt).toArray(),
                    arrays.get("ai").stream().mapToInt(Integer::parseInt).toArray(), values);
        }

        /** Symmetric permutation {@code B = P A P^T}, {@code B(i, j) = A(p[i], p[j])} (rows left unsorted). */
        Jacobians permute(int[] p) {
            int n = size();
            int[] inverse = new int[n];
            for (int i = 0; i < n; i++) {
                inverse[p[i]] = i;
            }
            int[] bp = new int[n + 1];
            int[] bi = new int[ai.length];
            List<double[]> bx = new ArrayList<>();
            values.forEach(v -> bx.add(new double[ai.length]));
            int q = 0;
            for (int j = 0; j < n; j++) {
                for (int e = ap[p[j]]; e < ap[p[j] + 1]; e++) {
                    bi[q] = inverse[ai[e]];
                    for (int v = 0; v < values.size(); v++) {
                        bx.get(v)[q] = values.get(v)[e];
                    }
                    q++;
                }
                bp[j + 1] = q;
            }
            return new Jacobians(bp, bi, bx);
        }
    }

    /**
     * A change set holding exactly the column of the changed entry is accepted when the entry lies above the diagonal
     * blocks, in the row of an earlier block (found by the adversarial review of phase 1: the verification asked for
     * the block of its row).
     */
    @Test
    void exactChangeSetOfAnUpperEntryIsAccepted() {
        // [[4, 1], [1, 3]], identity pairing, scalar kernel: two blocks
        CscPattern pattern = new CscPattern(2, new int[] {0, 2, 4}, new int[] {0, 1, 0, 1});
        LuOptions options = LuOptions.builder()
                .kernel(LuOptions.KernelSelection.SCALAR)
                .accuracyPolicy(LuOptions.AccuracyPolicy.STRICT)
                .build();
        LuAnalysis analysis = LuAnalysis.analyze(pattern, BlockStructure.of(new int[] {0, 1}, new int[] {0, 1}), options);
        double[] reference = {4, 1, 1, 3};
        try (LuFactorization f = analysis.newFactorization()) {
            f.factorizeReference(analysis.entryMap(), reference);
            // the entry in the row of the first block and the column of the second block
            int row = analysis.rowOfSlot[0];
            int column = analysis.columnOfSlot[1];
            double[] values = reference.clone();
            int changedEntry = -1;
            for (int e = pattern.colStart[column]; e < pattern.colStart[column + 1]; e++) {
                if (pattern.rowIndex[e] == row) {
                    changedEntry = e;
                }
            }
            values[changedEntry] = 2;
            // only this column has changed entries
            int[] changedColumns = {column};
            assertDoesNotThrow(() -> f.factorizePartial(analysis.entryMap(), values, changedColumns, 1));
            double[] x = {1, 1};
            f.solve(x);
            double[][] dense = new double[2][2];
            for (int j = 0; j < 2; j++) {
                for (int e = pattern.colStart[j]; e < pattern.colStart[j + 1]; e++) {
                    dense[pattern.rowIndex[e]][j] += values[e];
                }
            }
            assertTrue(Accuracy.backwardError(dense, x, new double[] {1, 1}, false) <= 1e-15);
        }
    }
}
