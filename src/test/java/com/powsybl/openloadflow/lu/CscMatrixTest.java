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
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class CscMatrixTest {

    /** [[1 0 2], [0 3 0], [4 -5 6]] with a duplicate (row 2 of column 1 given as -2 and -3) and an explicit zero. */
    private static CscMatrix example() {
        CscMatrix.Builder b = CscMatrix.builder(3);
        assertEquals(0, b.add(2, 0, 4));
        assertEquals(1, b.add(0, 0, 1));
        assertEquals(2, b.add(2, 1, -2));
        assertEquals(3, b.add(1, 1, 3));
        assertEquals(4, b.add(2, 1, -3));
        assertEquals(5, b.add(1, 2, 0));
        assertEquals(6, b.add(0, 2, 2));
        assertEquals(7, b.add(2, 2, 6));
        return b.build();
    }

    @Test
    void builderAndDense() {
        CscMatrix a = example();
        assertEquals(3, a.size());
        assertEquals(8, a.pattern().nonZeroCount());
        assertArrayEquals(new double[] {1, 0, 2}, a.toDense()[0]);
        assertArrayEquals(new double[] {0, 3, 0}, a.toDense()[1]);
        assertArrayEquals(new double[] {4, -5, 6}, a.toDense()[2]);
    }

    @Test
    void builderEmptyColumnsAndErrors() {
        CscMatrix.Builder b = CscMatrix.builder(4);
        b.add(1, 1, 1);
        CscMatrix a = b.build();
        assertEquals(0, a.pattern().columnStart(1));
        assertEquals(1, a.pattern().columnStart(2));
        assertEquals(1, a.pattern().columnStart(4));
        assertThrows(IllegalArgumentException.class, () -> b.add(0, 0, 1));
        assertThrows(IllegalArgumentException.class, () -> b.add(4, 1, 1));
        assertThrows(IllegalArgumentException.class, () -> b.add(1, 4, 1));
        assertThrows(IllegalArgumentException.class, () -> b.add(-1, 1, 1));
        assertThrows(IllegalArgumentException.class, () -> b.add(1, -1, 1));
        assertThrows(IllegalArgumentException.class, () -> CscMatrix.builder(-1));
        assertEquals(0, CscMatrix.builder(0).build().size());
    }

    @Test
    void builderGrowsBeyondInitialCapacity() {
        int n = 50;
        CscMatrix.Builder b = CscMatrix.builder(n);
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < n; i++) {
                assertEquals(j * n + i, b.add(i, j, i + 0.5 * j));
            }
        }
        double[][] d = b.build().toDense();
        assertEquals(3 + 0.5 * 7, d[3][7]);
    }

    @Test
    void valuesAndSetValues() {
        CscMatrix a = example();
        a.values()[1] = 10;
        assertEquals(10, a.toDense()[0][0]);
        double[] v = new double[9];
        v[7] = 1;
        a.setValues(v);
        assertEquals(1, a.toDense()[2][2]);
        assertEquals(0, a.toDense()[0][0]);
        assertThrows(IllegalArgumentException.class, () -> a.setValues(new double[7]));
        CscPattern p = a.pattern();
        assertThrows(IllegalArgumentException.class, () -> new CscMatrix(p, new double[7]));
        double[] values = new double[8];
        CscMatrix copy = new CscMatrix(p, values);
        values[0] = 1;
        assertEquals(0, copy.values()[0]);
    }

    @Test
    void productsMatchDense() {
        Random random = new Random(1);
        for (int trial = 0; trial < 20; trial++) {
            int n = 1 + random.nextInt(12);
            CscMatrix.Builder b = CscMatrix.builder(n);
            for (int j = 0; j < n; j++) {
                int count = random.nextInt(n + 2);
                for (int k = 0; k < count; k++) {
                    b.add(random.nextInt(n), j, random.nextBoolean() ? 0 : random.nextGaussian());
                }
            }
            CscMatrix a = b.build();
            double[][] d = a.toDense();
            double[] x = new double[n];
            double[] bb = new double[n];
            for (int i = 0; i < n; i++) {
                x[i] = random.nextGaussian();
                bb[i] = random.nextGaussian();
            }
            double[] y = new double[n];
            double[] yt = new double[n];
            double[] r = new double[n];
            double[] rt = new double[n];
            double[] ya = new double[n];
            double[] yat = new double[n];
            a.multiply(x, y);
            a.multiplyTransposed(x, yt);
            a.residual(x, bb, r, false);
            a.residual(x, bb, rt, true);
            a.absMultiply(x, ya, false);
            a.absMultiply(x, yat, true);
            for (int i = 0; i < n; i++) {
                double s = 0;
                double st = 0;
                double sa = 0;
                double sat = 0;
                for (int j = 0; j < n; j++) {
                    s += d[i][j] * x[j];
                    st += d[j][i] * x[j];
                    sa += Math.abs(d[i][j]) * Math.abs(x[j]);
                    sat += Math.abs(d[j][i]) * Math.abs(x[j]);
                }
                // different summation orders (and duplicates summed before or after the product): rounding only
                double tol = 1e-13 * (1 + sa + sat);
                assertEquals(s, y[i], tol);
                assertEquals(st, yt[i], tol);
                assertEquals(bb[i] - s, r[i], tol);
                assertEquals(bb[i] - st, rt[i], tol);
                assertTrue(ya[i] >= Math.abs(s) - tol);
                assertTrue(yat[i] >= Math.abs(st) - tol);
            }
        }
    }

    @Test
    void absMultiplyExample() {
        CscMatrix a = example();
        double[] x = {1, -1, 2};
        double[] y = new double[3];
        a.absMultiply(x, y, false);
        // duplicates enter |A| one by one: |-2| + |-3| = 5 = |-5|, equal here since they have the same sign
        assertArrayEquals(new double[] {5, 3, 4 + 5 + 12}, y);
        a.absMultiply(x, y, true);
        assertArrayEquals(new double[] {1 + 8, 3 + 2 * 5, 2 + 12}, y);
    }

    @Test
    void vectorLengthsChecked() {
        CscMatrix a = example();
        double[] shortVector = new double[2];
        double[] ok = new double[3];
        assertThrows(IllegalArgumentException.class, () -> a.multiply(shortVector, ok));
        assertThrows(IllegalArgumentException.class, () -> a.multiply(ok, shortVector));
        assertThrows(IllegalArgumentException.class, () -> a.multiplyTransposed(shortVector, ok));
        assertThrows(IllegalArgumentException.class, () -> a.residual(ok, shortVector, ok, false));
        assertThrows(IllegalArgumentException.class, () -> a.absMultiply(shortVector, ok, true));
    }
}
