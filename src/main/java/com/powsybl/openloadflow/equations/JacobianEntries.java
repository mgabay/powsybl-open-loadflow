/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.equations;

import java.util.Arrays;

/**
 * Jacobian entries (derivatives) as emitted by the equations when a Jacobian matrix is built, in column order. An
 * entry is numbered by its emission order; several entries may share the same (row, column), their values add up.
 * <p>
 * Each entry also records whether at least one of the terms of its derivative is active: equations emit an entry for
 * each of their variables, even when all the terms depending on it are inactive (zero value, kept to allow a later
 * reactivation without structure change), but such an entry is not part of the current structure of the equation.
 * <p>
 * Whether rows are strictly increasing in each column (the usual case: no duplicated entry, rows sorted as solvers
 * require) is checked while entries are added, so that the solver layout can skip sorting.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
final class JacobianEntries {

    private final int[] columnStart;

    private int[] rows;

    private double[] values;

    private boolean[] active;

    private int count = 0;

    private int lastColumn = -1;

    private boolean sortedRows = true;

    private boolean allActive = true;

    /**
     * @param columnCount number of columns
     * @param estimatedEntryCount initial capacity
     */
    JacobianEntries(int columnCount, int estimatedEntryCount) {
        columnStart = new int[columnCount + 1];
        int capacity = Math.max(estimatedEntryCount, 16);
        rows = new int[capacity];
        values = new double[capacity];
        active = new boolean[capacity];
    }

    /**
     * Add an entry. Columns must be given in non-decreasing order.
     *
     * @return the entry number
     */
    int add(int row, int column, double value, boolean hasActiveTerm) {
        if (column < 0 || column < lastColumn || column >= getColumnCount()) {
            throw new IllegalArgumentException("Entries must be added in column order, within the column count");
        }
        if (count == rows.length) {
            int capacity = 2 * count;
            rows = Arrays.copyOf(rows, capacity);
            values = Arrays.copyOf(values, capacity);
            active = Arrays.copyOf(active, capacity);
        }
        if (column == lastColumn) {
            sortedRows &= row > rows[count - 1];
        } else {
            // close the columns since the last one, possibly empty
            for (int c = lastColumn + 1; c <= column; c++) {
                columnStart[c] = count;
            }
            lastColumn = column;
        }
        rows[count] = row;
        values[count] = value;
        active[count] = hasActiveTerm;
        allActive &= hasActiveTerm;
        return count++;
    }

    int getColumnCount() {
        return columnStart.length - 1;
    }

    int getCount() {
        return count;
    }

    /**
     * @return the start of each column in entry numbers, with a last value equal to the entry count
     */
    int[] getColumnStart() {
        // close the trailing columns, possibly empty
        for (int c = lastColumn + 1; c < columnStart.length; c++) {
            columnStart[c] = count;
        }
        return columnStart;
    }

    int getRow(int entry) {
        return rows[entry];
    }

    double getValue(int entry) {
        return values[entry];
    }

    void setValue(int entry, double value) {
        values[entry] = value;
    }

    boolean hasActiveTerm(int entry) {
        return active[entry];
    }

    /**
     * @return true if every entry has at least one active term
     */
    boolean isAllActive() {
        return allActive;
    }

    /**
     * @return the rows of the entries, by entry number (the array may be longer than the entry count): not a copy,
     * must not be modified
     */
    int[] getRows() {
        return rows;
    }

    /**
     * @return true if rows are strictly increasing in each column: no duplicated entry, rows sorted
     */
    boolean hasSortedRows() {
        return sortedRows;
    }
}
