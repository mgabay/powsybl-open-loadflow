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
 * Pattern of a square sparse matrix in compressed sparse column (CSC) form.
 * <p>
 * The entries of column {@code j} are the indices {@code e} in {@code [columnStart(j), columnStart(j + 1))}, with row
 * {@link #rowIndex(int) rowIndex(e)}. The pattern is defined by the structure only, never by values:
 * <ul>
 *     <li>rows may appear in any order within a column;</li>
 *     <li>the same (row, column) position may appear several times: the values of such duplicates are summed;</li>
 *     <li>an entry whose value is zero is kept in the pattern (explicit zero), so that a value becoming zero or
 *     non-zero again never needs a new analysis.</li>
 * </ul>
 * Values are given separately, as an array in entry order (see {@link CscMatrix}).
 * <p>
 * Instances are immutable: the caller arrays are validated and copied at construction.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public final class CscPattern {

    /** Order of the matrix. */
    final int n;

    /** Column pointers, {@code n + 1} values, {@code colStart[0] == 0}, non-decreasing. */
    final int[] colStart;

    /** Row of each entry, {@code colStart[n]} values in {@code [0, n)}. */
    final int[] rowIndex;

    /**
     * Creates a pattern from caller arrays, which are validated and copied.
     *
     * @param n order of the matrix, {@code >= 0}
     * @param colStart column pointers: at least {@code n + 1} values, {@code colStart[0] == 0}, non-decreasing; values
     *                 after index {@code n} are ignored
     * @param rowIndex row of each entry: at least {@code colStart[n]} values in {@code [0, n)}; values after index
     *                 {@code colStart[n] - 1} are ignored
     * @throws IllegalArgumentException if the arrays do not describe a valid pattern
     */
    public CscPattern(int n, int[] colStart, int[] rowIndex) {
        Objects.requireNonNull(colStart);
        Objects.requireNonNull(rowIndex);
        if (n < 0) {
            throw new IllegalArgumentException("Negative matrix order: " + n);
        }
        if (colStart.length < n + 1) {
            throw new IllegalArgumentException("Column pointer array too short: " + colStart.length + " < " + (n + 1));
        }
        if (colStart[0] != 0) {
            throw new IllegalArgumentException("First column pointer must be 0: " + colStart[0]);
        }
        for (int j = 0; j < n; j++) {
            if (colStart[j + 1] < colStart[j]) {
                throw new IllegalArgumentException("Column pointers decrease at column " + j);
            }
        }
        int nnz = colStart[n];
        if (rowIndex.length < nnz) {
            throw new IllegalArgumentException("Row index array too short: " + rowIndex.length + " < " + nnz);
        }
        for (int e = 0; e < nnz; e++) {
            if (rowIndex[e] < 0 || rowIndex[e] >= n) {
                throw new IllegalArgumentException("Row index out of bounds at entry " + e + ": " + rowIndex[e]);
            }
        }
        this.n = n;
        this.colStart = Arrays.copyOf(colStart, n + 1);
        this.rowIndex = Arrays.copyOf(rowIndex, nnz);
    }

    /**
     * Returns the order of the matrix.
     */
    public int size() {
        return n;
    }

    /**
     * Returns the number of entries, duplicates and explicit zeros included.
     */
    public int nonZeroCount() {
        return rowIndex.length;
    }

    /**
     * Returns the index of the first entry of a column; {@code columnStart(n)} is the number of entries.
     *
     * @param column a column in {@code [0, n]}
     */
    public int columnStart(int column) {
        return colStart[column];
    }

    /**
     * Returns the row of an entry.
     *
     * @param entry an entry index in {@code [0, nonZeroCount())}
     */
    public int rowIndex(int entry) {
        return rowIndex[entry];
    }
}
