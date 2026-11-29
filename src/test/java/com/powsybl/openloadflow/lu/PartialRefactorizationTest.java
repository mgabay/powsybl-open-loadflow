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
            f.factorizePartial(b.entryMap(), tinyValues, null, 0);
            assertEquals(FactorizationReport.Kind.PARTIAL_REQUESTED_FULL_PERFORMED, f.report().kind());
            assertTrue(f.report().perturbedPivots() > 0);
            double[] x = {1, 0, 0, 0};
            f.solve(x);
            assertTrue(Accuracy.backwardError(tiny, x, new double[] {1, 0, 0, 0}, false) <= 1e-15);
            // then partial again from the (regular) reference
            f.factorizePartial(b.entryMap(), r.values(), null, 0);
            assertEquals(FactorizationReport.Kind.PARTIAL, f.report().kind());
        }
    }

    @Test
    void noAllocationInSteadyState() {
        Grid base = Grid.of(NETWORK, 7, new boolean[BUSES]);
        LuAnalysis a = LuAnalysis.analyze(base.matrix.pattern(), SyntheticGrids.acBlocks(BUSES), LuOptions.DEFAULT);
        double[] contingency = base.valuesOf(busLoss(base.dense, 22));
        double[] b = new double[base.dense.length];
        try (LuFactorization f = a.newFactorization()) {
            f.factorizeReference(a.entryMap(), base.matrix.values());
            for (int k = 0; k < 2000; k++) {
                f.factorizePartial(a.entryMap(), contingency, null, 0);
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
