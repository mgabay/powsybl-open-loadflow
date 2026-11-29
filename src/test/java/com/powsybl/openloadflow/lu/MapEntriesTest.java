/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Entry remapping ({@link LuAnalysis#mapEntries(CscPattern)}): value-level structure changes of an AC Jacobian (PV/PQ
 * switches, lost bus, removed entries) factorized without a new analysis, to the accuracy of a fresh analysis.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class MapEntriesTest {

    private static final int BUSES = 40;

    private static final SyntheticGrids.Grid GRID = SyntheticGrids.randomGrid(new Random(41), BUSES, 25);

    private static double[][] jacobian(long seed, boolean[] pv) {
        return SyntheticGrids.acJacobian(GRID, new Random(seed), 0.5, 1, pv);
    }

    private static boolean[] pvBuses(int... buses) {
        boolean[] pv = new boolean[BUSES];
        for (int bus : buses) {
            pv[bus] = true;
        }
        return pv;
    }

    /**
     * Factorizes {@code dense} through {@code map} of the analysis {@code a} and checks both orientations against the
     * dense matrix (backward error, double-double residual) and against a fresh analysis of its own pattern.
     */
    private static void checkFactorization(LuAnalysis a, EntryMap map, double[][] dense, String context) {
        CscMatrix m = SyntheticGrids.sparse(dense);
        int n = dense.length;
        Random random = new Random(7);
        LuAnalysis fresh = LuAnalysis.analyze(m.pattern(), SyntheticGrids.acBlocks(BUSES), a.options());
        try (LuFactorization f = a.newFactorization(); LuFactorization g = fresh.newFactorization()) {
            f.factorize(map, m.values());
            g.factorize(fresh.entryMap(), m.values());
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
                // requirement R41 (1e-12 on every solve), double-double residual on the dense matrix; the fresh analysis
                // has the same accuracy, so both solutions agree to about cond * 1e-12 (the grids are well conditioned)
                double berr = Accuracy.backwardError(dense, x, b, transposed);
                assertTrue(berr <= 1e-12, context + " transposed " + transposed + " berr " + berr);
                assertTrue(Accuracy.forwardError(x, y) <= 1e-10, context + " transposed " + transposed + " vs fresh analysis");
            }
        }
    }

    @Test
    void pvPqSwitchesNeedNoAnalysis() {
        // analysed with all buses PQ: voltage target rows (PV) have a subset of the entries
        double[][] pq = jacobian(1, new boolean[BUSES]);
        LuAnalysis a = LuAnalysis.analyze(SyntheticGrids.sparse(pq).pattern(), SyntheticGrids.acBlocks(BUSES), LuOptions.DEFAULT);
        double[][] pv = jacobian(2, pvBuses(3, 7, 19, 33));
        checkFactorization(a, a.mapEntries(SyntheticGrids.sparse(pv).pattern()), pv, "PQ analysis, PV values");
        // analysed with PV buses: the reactive balance rows of these buses use the blocks of their active power rows
        LuAnalysis b = LuAnalysis.analyze(SyntheticGrids.sparse(pv).pattern(), SyntheticGrids.acBlocks(BUSES), LuOptions.DEFAULT);
        checkFactorization(b, b.mapEntries(SyntheticGrids.sparse(pq).pattern()), pq, "PV analysis, PQ values");
    }

    @Test
    void lostBusBecomesAnIdentityBlock() {
        double[][] base = jacobian(3, pvBuses(5));
        LuAnalysis a = LuAnalysis.analyze(SyntheticGrids.sparse(base).pattern(), SyntheticGrids.acBlocks(BUSES), LuOptions.DEFAULT);
        int lost = 12;
        double[][] d = jacobian(4, pvBuses(5));
        for (int i = 0; i < d.length; i++) {
            for (int t = 0; t < 2; t++) {
                d[i][2 * lost + t] = 0;
                d[2 * lost + t][i] = 0;
            }
        }
        d[2 * lost][2 * lost] = 1;
        d[2 * lost + 1][2 * lost + 1] = 1;
        CscMatrix m = SyntheticGrids.sparse(d);
        assertTrue(m.pattern().nonZeroCount() < SyntheticGrids.sparse(base).pattern().nonZeroCount());
        EntryMap map = a.mapEntries(m.pattern());
        checkFactorization(a, map, d, "lost bus");
        try (LuFactorization f = a.newFactorization()) {
            f.factorize(map, m.values());
            double[] b = new double[d.length];
            b[2 * lost] = 3;
            b[2 * lost + 1] = -2;
            b[0] = 1;
            f.solve(b);
            assertEquals(3, b[2 * lost], 1e-14);
            assertEquals(-2, b[2 * lost + 1], 1e-14);
        }
    }

    @Test
    void fillBlocksCanHoldEntriesAndMapsCanAlternate() {
        double[][] base = jacobian(5, new boolean[BUSES]);
        CscMatrix baseMatrix = SyntheticGrids.sparse(base);
        LuOptions strict = LuOptions.builder().accuracyPolicy(LuOptions.AccuracyPolicy.STRICT).build();
        LuAnalysis a = LuAnalysis.analyze(baseMatrix.pattern(), SyntheticGrids.acBlocks(BUSES), strict);
        // values in fill blocks of the factors (no entry of the analysed pattern there): more entries than analysed
        double[][] filled = jacobian(6, new boolean[BUSES]);
        Symbolic sym = a.symbolic;
        int added = 0;
        for (int k = 0; k < sym.blockCount && added < 10; k++) {
            for (int q = sym.lColStart[k]; q < sym.lColStart[k + 1] && added < 10; q++) {
                int i = sym.lBlockRow[q];
                int row = a.rowOfSlot[2 * i];
                int col = a.columnOfSlot[2 * k];
                if (filled[row][col] == 0) {
                    filled[row][col] = 0.01 * (1 + added);
                    added++;
                }
            }
        }
        assertEquals(10, added);
        CscMatrix filledMatrix = SyntheticGrids.sparse(filled);
        assertTrue(filledMatrix.pattern().nonZeroCount() > baseMatrix.pattern().nonZeroCount());
        EntryMap filledMap = a.mapEntries(filledMatrix.pattern());
        checkFactorization(a, filledMap, filled, "fill blocks, strict");
        // one factorization object alternating between the maps: after each switch, the scale factors and the
        // refinement snapshot are those of the current pattern, and the solutions those of a fresh object
        try (LuFactorization f = a.newFactorization(); LuFactorization g = a.newFactorization()) {
            f.factorize(a.entryMap(), baseMatrix.values());
            f.factorize(filledMap, filledMatrix.values());
            double[] x = new double[base.length];
            x[3] = 1;
            double[] b = x.clone();
            f.solve(x);
            assertTrue(Accuracy.backwardError(filled, x, b, false) <= 1e-15);
            // the same as a fresh object factorizing the mapped pattern: the scale factors were recomputed for it
            try (LuFactorization h = a.newFactorization()) {
                h.factorize(filledMap, filledMatrix.values());
                double[] xh = b.clone();
                h.solve(xh);
                assertArrayEquals(xh, x, 0.0);
                // diagnostics on the mapped pattern, which has more entries than the analysed one
                assertEquals(h.backwardError(filledMatrix.values(), xh, b, false), f.backwardError(filledMatrix.values(), x, b, false), 0.0);
                assertTrue(f.backwardError(filledMatrix.values(), x, b, false) <= 1e-15);
                double cond = f.conditionEstimate(filledMatrix.values());
                assertTrue(cond > 1 && Double.isFinite(cond), "condition estimate " + cond);
                assertEquals(h.conditionEstimate(filledMatrix.values()), cond, 0.0);
                double[] shortValues = baseMatrix.values();
                assertThrows(IllegalArgumentException.class, () -> f.backwardError(shortValues, x, b, false));
                assertThrows(IllegalArgumentException.class, () -> f.conditionEstimate(shortValues));
            }
            f.factorize(a.entryMap(), baseMatrix.values());
            g.factorize(a.entryMap(), baseMatrix.values());
            double[] y = b.clone();
            double[] z = b.clone();
            f.solve(y);
            g.solve(z);
            assertArrayEquals(z, y, 0.0);
            assertEquals(f.backwardError(baseMatrix.values(), y, b, false), g.backwardError(baseMatrix.values(), z, b, false), 0.0);
        }
    }

    @Test
    void entriesOutsideTheBlockPatternAreRejected() {
        double[][] base = jacobian(7, new boolean[BUSES]);
        CscMatrix m = SyntheticGrids.sparse(base);
        LuAnalysis a = LuAnalysis.analyze(m.pattern(), SyntheticGrids.acBlocks(BUSES), LuOptions.DEFAULT);
        // first pair of blocks k < i with no factor block between them
        Symbolic sym = a.symbolic;
        int row = -1;
        int col = -1;
        for (int k = 0; k < sym.blockCount && row < 0; k++) {
            for (int i = k + 1; i < sym.blockCount && row < 0; i++) {
                if (Arrays.binarySearch(sym.lBlockRow, sym.lColStart[k], sym.lColStart[k + 1], i) < 0) {
                    row = a.rowOfSlot[2 * i + 1];
                    col = a.columnOfSlot[2 * k];
                }
            }
        }
        assertTrue(row >= 0);
        double[][] outside = jacobian(7, new boolean[BUSES]);
        outside[row][col] = 1;
        CscPattern pattern = SyntheticGrids.sparse(outside).pattern();
        PatternOutsideAnalysisException e = assertThrows(PatternOutsideAnalysisException.class, () -> a.mapEntries(pattern));
        assertEquals(row, e.getRow());
        assertEquals(col, e.getColumn());
        // and in the upper triangle (the transposed position)
        double[][] outsideUpper = jacobian(7, new boolean[BUSES]);
        outsideUpper[a.rowOfSlot[a.slotOfColumn[col]]][a.columnOfSlot[a.slotOfRow[row]]] = 1;
        CscPattern upper = SyntheticGrids.sparse(outsideUpper).pattern();
        assertThrows(PatternOutsideAnalysisException.class, () -> a.mapEntries(upper));
        // other order, map of another analysis
        assertThrows(IllegalArgumentException.class, () -> a.mapEntries(PairingTest.pattern(1, 0, 0)));
        assertThrows(NullPointerException.class, () -> a.mapEntries(null));
        LuAnalysis other = LuAnalysis.analyze(m.pattern(), SyntheticGrids.acBlocks(BUSES), LuOptions.DEFAULT);
        try (LuFactorization f = a.newFactorization()) {
            assertThrows(IllegalArgumentException.class, () -> f.factorize(other.entryMap(), m.values()));
            assertThrows(IllegalArgumentException.class, () -> f.factorize(other.mapEntries(m.pattern()), m.values()));
            f.factorize(a.mapEntries(m.pattern()), m.values());
        }
    }
}
