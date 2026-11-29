/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

import java.util.Arrays;
import java.util.Objects;

/**
 * Square sparse matrix: a {@link CscPattern} and one value per entry, in entry order.
 * <p>
 * Duplicate entries are summed and explicit zeros are kept, as defined by {@link CscPattern}. The values can be
 * changed in bulk ({@link #setValues}) or in place through the array returned by {@link #values()}; the pattern never
 * changes. Products and residuals are computed in plain double precision, in entry order. Vectors are arrays of at
 * least {@code n} values (extra values are ignored); input and output vectors must be distinct arrays, except
 * {@code b} and {@code r} in {@link #residual}.
 * <p>
 * Not thread-safe when values are modified.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public final class CscMatrix {

    private final CscPattern pattern;

    private final double[] values;

    /**
     * Creates a matrix from a pattern and values, which are copied.
     *
     * @param pattern the pattern
     * @param values one value per entry: at least {@code pattern.nonZeroCount()} values, extra values ignored
     */
    public CscMatrix(CscPattern pattern, double[] values) {
        this.pattern = Objects.requireNonNull(pattern);
        Objects.requireNonNull(values);
        checkLength("Value", values.length, pattern.nonZeroCount());
        this.values = Arrays.copyOf(values, pattern.nonZeroCount());
    }

    /**
     * Returns a builder adding entries column after column.
     *
     * @param n order of the matrix
     */
    public static Builder builder(int n) {
        return new Builder(n);
    }

    /**
     * Returns the pattern.
     */
    public CscPattern pattern() {
        return pattern;
    }

    /**
     * Returns the order of the matrix.
     */
    public int size() {
        return pattern.n;
    }

    /**
     * Returns the value array itself (not a copy), in entry order: writing into it changes the matrix.
     */
    public double[] values() {
        return values;
    }

    /**
     * Replaces all values.
     *
     * @param newValues one value per entry: at least {@code nonZeroCount()} values, extra values ignored
     */
    public void setValues(double[] newValues) {
        checkLength("Value", newValues.length, values.length);
        System.arraycopy(newValues, 0, values, 0, values.length);
    }

    /**
     * Computes {@code y = A x}.
     */
    public void multiply(double[] x, double[] y) {
        checkVectors(x, y);
        Arrays.fill(y, 0, pattern.n, 0.0);
        int[] colStart = pattern.colStart;
        int[] rowIndex = pattern.rowIndex;
        for (int j = 0; j < pattern.n; j++) {
            double xj = x[j];
            for (int e = colStart[j]; e < colStart[j + 1]; e++) {
                y[rowIndex[e]] += values[e] * xj;
            }
        }
    }

    /**
     * Computes {@code y = A^T x}.
     */
    public void multiplyTransposed(double[] x, double[] y) {
        checkVectors(x, y);
        int[] colStart = pattern.colStart;
        int[] rowIndex = pattern.rowIndex;
        for (int j = 0; j < pattern.n; j++) {
            double s = 0;
            for (int e = colStart[j]; e < colStart[j + 1]; e++) {
                s += values[e] * x[rowIndex[e]];
            }
            y[j] = s;
        }
    }

    /**
     * Computes the residual {@code r = b - A x}, or {@code r = b - A^T x} if {@code transposed}.
     */
    public void residual(double[] x, double[] b, double[] r, boolean transposed) {
        checkVectors(x, r);
        checkLength("Right-hand side", b.length, pattern.n);
        if (transposed) {
            multiplyTransposed(x, r);
        } else {
            multiply(x, r);
        }
        for (int i = 0; i < pattern.n; i++) {
            r[i] = b[i] - r[i];
        }
    }

    /**
     * Computes {@code y = |A| |x|}, or {@code y = |A^T| |x|} if {@code transposed}, the denominator term of the
     * componentwise backward error. Duplicate entries contribute one by one, which gives an upper bound of the exact
     * value when duplicates have opposite signs ({@link LuFactorization} sums duplicates before computing its own backward
     * errors).
     */
    public void absMultiply(double[] x, double[] y, boolean transposed) {
        checkVectors(x, y);
        int[] colStart = pattern.colStart;
        int[] rowIndex = pattern.rowIndex;
        if (transposed) {
            for (int j = 0; j < pattern.n; j++) {
                double s = 0;
                for (int e = colStart[j]; e < colStart[j + 1]; e++) {
                    s += Math.abs(values[e]) * Math.abs(x[rowIndex[e]]);
                }
                y[j] = s;
            }
        } else {
            Arrays.fill(y, 0, pattern.n, 0.0);
            for (int j = 0; j < pattern.n; j++) {
                double xj = Math.abs(x[j]);
                for (int e = colStart[j]; e < colStart[j + 1]; e++) {
                    y[rowIndex[e]] += Math.abs(values[e]) * xj;
                }
            }
        }
    }

    /**
     * Returns a dense copy, {@code dense[row][column]}, duplicates summed (intended for tests and small matrices).
     */
    public double[][] toDense() {
        double[][] dense = new double[pattern.n][pattern.n];
        for (int j = 0; j < pattern.n; j++) {
            for (int e = pattern.colStart[j]; e < pattern.colStart[j + 1]; e++) {
                dense[pattern.rowIndex[e]][j] += values[e];
            }
        }
        return dense;
    }

    private void checkVectors(double[] x, double[] y) {
        checkLength("Input vector", x.length, pattern.n);
        checkLength("Output vector", y.length, pattern.n);
    }

    private static void checkLength(String what, int length, int expected) {
        if (length < expected) {
            throw new IllegalArgumentException(what + " array too short: " + length + " < " + expected);
        }
    }

    /**
     * Builds a {@link CscMatrix} entry by entry, in non-decreasing column order (rows in any order within a column).
     * Each added entry gets the next entry index, which the caller can keep to update its value later in
     * {@link CscMatrix#values()}.
     */
    public static final class Builder {

        private final int n;

        private final int[] colStart;

        private int[] rowIndex = new int[16];

        private double[] values = new double[16];

        private int nnz;

        private int currentColumn;

        private Builder(int n) {
            if (n < 0) {
                throw new IllegalArgumentException("Negative matrix order: " + n);
            }
            this.n = n;
            this.colStart = new int[n + 1];
        }

        /**
         * Adds an entry and returns its entry index.
         *
         * @param row row in {@code [0, n)}
         * @param column column in {@code [0, n)}, not smaller than the column of the previous entry
         * @param value the value
         * @return the index of the new entry in entry order
         * @throws IllegalArgumentException if an index is out of bounds or the column decreases
         */
        public int add(int row, int column, double value) {
            if (row < 0 || row >= n || column < 0 || column >= n) {
                throw new IllegalArgumentException("Entry (" + row + ", " + column + ") out of bounds for order " + n);
            }
            if (column < currentColumn) {
                throw new IllegalArgumentException("Columns must be added in non-decreasing order: " + column + " < " + currentColumn);
            }
            while (currentColumn < column) {
                colStart[++currentColumn] = nnz;
            }
            if (nnz == rowIndex.length) {
                rowIndex = Arrays.copyOf(rowIndex, 2 * nnz);
                values = Arrays.copyOf(values, 2 * nnz);
            }
            rowIndex[nnz] = row;
            values[nnz] = value;
            return nnz++;
        }

        /**
         * Builds the matrix; the builder can still be used afterwards to add entries to later columns.
         */
        public CscMatrix build() {
            int[] starts = Arrays.copyOf(colStart, n + 1);
            for (int j = currentColumn + 1; j <= n; j++) {
                starts[j] = nnz;
            }
            return new CscMatrix(new CscPattern(n, starts, rowIndex), values);
        }
    }
}
