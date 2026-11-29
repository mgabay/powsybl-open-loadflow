/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.equations;

import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.stream.IntStream;

/**
 * Pairing of the columns (equations) of a Jacobian with its rows (variables), computed for one structure.
 * <p>
 * The pairs come first from the {@link EquationVariablePairing} of the model, if any, in its priority order. Then
 * the columns left unpaired get a structural pairing, which needs no knowledge of the model:
 * <ol>
 *     <li>S1: a column with a single structural entry is paired with its row. Such a pair belongs to every perfect
 *     matching of the structure, so it can never be wrong. All S1 pairs are proposed before any S2 pair.</li>
 *     <li>S2: otherwise, a column whose structural entries contain exactly one variable of the equation's own
 *     element (same element type and number) is paired with it. With zero or several candidates, the choice would
 *     need domain knowledge or a numerical criterion, so the column is left unpaired.</li>
 *     <li>S3: finally, each column still unpaired is paired through a shortest augmenting path of the structure
 *     (breadth first search, no values): the column takes the row of a paired column, which takes the row of another
 *     one, and so on until an unpaired row is reached, so that few pairs are moved. Paths that keep the
 *     variable type of each moved column (e.g. an active power balance moving from one angle to another, never to a
 *     voltage magnitude, which would mix the two halves of the decoupled load flow) are searched first, and any path
 *     only if there is none. For instance, when the angle reference bus is not the slack bus, the active power
 *     balance of the reference bus (its angle is taken by the reference) is connected through the active power
 *     balances of the buses in between to the angle of the slack bus (which has no balance equation). This completes
 *     the pairing cheaply where the model gives no rule; without it, the solver's own structural matching (e.g. KLU's
 *     depth first search) may move many more pairs. A column with no augmenting path (structurally singular system)
 *     is left unpaired.</li>
 * </ol>
 * The remaining columns and rows, if any, are left to the solver. Every pair is checked: a row and a column are paired
 * at most once and only on a structural entry, i.e. an entry with at least one active term (an entry whose terms are
 * all inactive is exactly zero: pairing it would give the solver a zero pivot). The result is deterministic: it
 * depends only on the structure, the column and row numbering and the model pairing.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
final class JacobianPairing<V extends Enum<V> & Quantity, E extends Enum<E> & Quantity>
        implements EquationVariablePairing.Context<V, E> {

    /**
     * Mark of the rows skipped by the augmenting path searches, see {@link #completeWithAugmentingPaths(boolean)}.
     */
    private static final int DEAD_ROW = -1;

    private final List<E> columnTypes;

    private final int[] columnElementNums;

    private final List<V> rowTypes;

    private final int[] rowElementNums;

    private final int[] columnStart;

    private final int[] rowIndices;

    private final int[] columnToRow;

    private final int[] rowToColumn;

    private final JacobianEntries entries;

    private int pairCount = 0;

    // columns whose pair was set or moved by an augmenting path (S3), null if none
    private boolean[] completedColumns;

    // lazily built lookup tables: [type ordinal][element num] -> column or row, -1 if absent
    private int[][] columnsByType;

    private int[][] rowsByType;

    /**
     * @param columnTypes equation type of each column
     * @param columnElementNums equation element number of each column
     * @param rowTypes variable type of each row
     * @param rowElementNums variable element number of each row
     * @param columnStart start of each column in {@code rowIndices} (compressed sparse column structure), with a
     *                    last value equal to the number of entries
     * @param rowIndices row indices of the structural entries (with at least one active term), strictly increasing in
     *                   each column (no duplicate); the array may extend beyond the last column
     */
    JacobianPairing(List<E> columnTypes, int[] columnElementNums, List<V> rowTypes, int[] rowElementNums,
                    int[] columnStart, int[] rowIndices) {
        this(columnTypes, columnElementNums, rowTypes, rowElementNums, columnStart, rowIndices, null);
    }

    /**
     * @param entries the Jacobian entries, giving the values of {@link #getValue}, or null if values are not available
     * @see #JacobianPairing(List, int[], List, int[], int[], int[])
     */
    JacobianPairing(List<E> columnTypes, int[] columnElementNums, List<V> rowTypes, int[] rowElementNums,
                    int[] columnStart, int[] rowIndices, JacobianEntries entries) {
        this.columnTypes = Objects.requireNonNull(columnTypes);
        this.columnElementNums = Objects.requireNonNull(columnElementNums);
        this.rowTypes = Objects.requireNonNull(rowTypes);
        this.rowElementNums = Objects.requireNonNull(rowElementNums);
        this.columnStart = Objects.requireNonNull(columnStart);
        this.rowIndices = Objects.requireNonNull(rowIndices);
        this.entries = entries;
        if (columnElementNums.length != columnTypes.size() || columnStart.length != columnTypes.size() + 1
                || rowElementNums.length != rowTypes.size()) {
            throw new IllegalArgumentException("Inconsistent Jacobian structure sizes");
        }
        columnToRow = new int[columnTypes.size()];
        Arrays.fill(columnToRow, -1);
        rowToColumn = new int[rowTypes.size()];
        Arrays.fill(rowToColumn, -1);
    }

    /**
     * Pair with the model pairing (if not null), then with the structural rules S1 and S2.
     */
    void compute(EquationVariablePairing<V, E> modelPairing) {
        if (modelPairing != null) {
            modelPairing.pair(this);
        }
        // S1: forced pairs first, so that S2 can never take a variable that a single-variable equation needs
        for (int column = 0; column < getColumnCount(); column++) {
            if (columnToRow[column] == -1 && columnStart[column + 1] - columnStart[column] == 1) {
                pair(column, rowIndices[columnStart[column]]);
            }
        }
        // S2: the unique variable of the equation's own element
        for (int column = 0; column < getColumnCount(); column++) {
            if (columnToRow[column] == -1) {
                int ownRow = findUniqueOwnElementRow(column);
                if (ownRow != -1) {
                    pair(column, ownRow);
                }
            }
        }
        // S3: shortest augmenting paths for the columns still unpaired, keeping the variable type of moved columns first
        if (pairCount < Math.min(getColumnCount(), getRowCount())) {
            completeWithAugmentingPaths(true);
        }
        if (pairCount < Math.min(getColumnCount(), getRowCount())) {
            completeWithAugmentingPaths(false);
        }
    }

    /**
     * Pair each unpaired column, in column order, through a shortest augmenting path: a breadth first search from the
     * column alternates structural entries (column to row) and pairs (row to its paired column) until it reaches an
     * unpaired row; the pairs along the path are then shifted by one. Pairs of single-entry columns (S1 and the
     * single-variable targets of the model) can never be moved this way.
     * <p>
     * The rows visited by a search that fails can be skipped by all later searches: from such a row, alternating paths
     * only reach paired rows, and a later augmenting path cannot go through any of them (it would then have been found
     * from that row), so their pairs never change. Each failed search therefore costs only its new rows, and the
     * usual case (few unpaired columns, short paths) costs far less than the Jacobian construction.
     * <p>
     * When the variable type is kept, a paired column can only move to a row of the same variable type as its current
     * row, so the restriction of an already paired column never changes; the start column becomes paired, so its own
     * moves only get more restricted afterwards. The rows skipped after a failed search thus stay unreachable, and the
     * argument above still holds within each pass (the skipped rows are not carried over to the second pass).
     *
     * @param keepVariableTypes true to only move paired columns to rows of the same variable type
     */
    private void completeWithAugmentingPaths(boolean keepVariableTypes) {
        int columnCount = getColumnCount();
        int rowCount = getRowCount();
        int[] rowStamp = new int[rowCount]; // stamp of the last search that visited the row, DEAD_ROW if skipped
        int[] rowParentColumn = new int[rowCount]; // column through which the row was reached by the current search
        int[] columnQueue = new int[columnCount];
        int[] visitedRows = new int[rowCount];
        int stamp = 0;
        for (int startColumn = 0; startColumn < columnCount; startColumn++) {
            if (columnToRow[startColumn] != -1) {
                continue;
            }
            stamp++;
            int queueHead = 0;
            int queueTail = 0;
            int visitedRowCount = 0;
            int freeRow = -1;
            columnQueue[queueTail++] = startColumn;
            while (queueHead < queueTail && freeRow == -1) {
                int column = columnQueue[queueHead++];
                V pairedRowType = keepVariableTypes && columnToRow[column] != -1 ? rowTypes.get(columnToRow[column]) : null;
                for (int i = columnStart[column]; i < columnStart[column + 1]; i++) {
                    int row = rowIndices[i];
                    if (rowStamp[row] == stamp || rowStamp[row] == DEAD_ROW
                            || pairedRowType != null && rowTypes.get(row) != pairedRowType) {
                        continue;
                    }
                    rowStamp[row] = stamp;
                    rowParentColumn[row] = column;
                    visitedRows[visitedRowCount++] = row;
                    if (rowToColumn[row] == -1) {
                        freeRow = row;
                        break;
                    }
                    // each paired column is reached through its own row only, so it is queued at most once
                    columnQueue[queueTail++] = rowToColumn[row];
                }
            }
            if (freeRow != -1) {
                // shift the pairs along the path, from the unpaired row back to the start column
                int row = freeRow;
                while (row != -1) {
                    int column = rowParentColumn[row];
                    int previousRow = columnToRow[column]; // -1 for the start column
                    columnToRow[column] = row;
                    rowToColumn[row] = column;
                    if (completedColumns == null) {
                        completedColumns = new boolean[columnCount];
                    }
                    completedColumns[column] = true;
                    row = previousRow;
                }
                pairCount++;
            } else {
                for (int i = 0; i < visitedRowCount; i++) {
                    rowStamp[visitedRows[i]] = DEAD_ROW;
                }
            }
        }
    }

    private int findUniqueOwnElementRow(int column) {
        E type = columnTypes.get(column);
        int elementNum = columnElementNums[column];
        int ownRow = -1;
        for (int i = columnStart[column]; i < columnStart[column + 1]; i++) {
            int row = rowIndices[i];
            if (rowElementNums[row] == elementNum
                    && rowTypes.get(row).getElementType() == type.getElementType()) {
                if (ownRow != -1) {
                    return -1; // several candidates
                }
                ownRow = row;
            }
        }
        return ownRow;
    }

    int getColumnCount() {
        return columnTypes.size();
    }

    int getRowCount() {
        return rowTypes.size();
    }

    int getPairCount() {
        return pairCount;
    }

    /**
     * @return true if the pair of the column was set or moved by an augmenting path (S3), the other pairs being those
     * of the model and of the structural rules S1 and S2
     */
    boolean isCompleted(int column) {
        return completedColumns != null && completedColumns[column];
    }

    /**
     * @return the columns for which {@link #isCompleted} is true, in increasing order
     */
    int[] getCompletedColumns() {
        if (completedColumns == null) {
            return new int[0];
        }
        return IntStream.range(0, getColumnCount()).filter(column -> completedColumns[column]).toArray();
    }

    /**
     * @return the row paired with the column, or -1 if unpaired
     */
    int getPairedRow(int column) {
        return columnToRow[column];
    }

    /**
     * @return the column paired with the row, or -1 if unpaired
     */
    int getPairedColumn(int row) {
        return rowToColumn[row];
    }

    /**
     * Build a lookup table of the items by type and element number. Element numbers of OLF elements are non negative,
     * and an equation system has at most one equation (or variable) per type and element. Items with a negative
     * element number (which a custom equation system could create) cannot be looked up: they are left out of the table
     * (a lookup of a negative element number finds nothing), and the structural rules can still pair them.
     */
    private static <Q extends Enum<Q>> int[][] buildLookup(List<Q> types, int[] elementNums) {
        if (types.isEmpty()) {
            return new int[0][];
        }
        int typeCount = types.get(0).getDeclaringClass().getEnumConstants().length;
        int[] maxElementNum = new int[typeCount];
        Arrays.fill(maxElementNum, -1);
        for (int i = 0; i < types.size(); i++) {
            int ordinal = types.get(i).ordinal();
            maxElementNum[ordinal] = Math.max(maxElementNum[ordinal], elementNums[i]);
        }
        int[][] lookup = new int[typeCount][];
        for (int ordinal = 0; ordinal < typeCount; ordinal++) {
            lookup[ordinal] = new int[maxElementNum[ordinal] + 1];
            Arrays.fill(lookup[ordinal], -1);
        }
        for (int i = 0; i < types.size(); i++) {
            if (elementNums[i] >= 0) {
                lookup[types.get(i).ordinal()][elementNums[i]] = i;
            }
        }
        return lookup;
    }

    private static int lookup(int[][] lookup, Enum<?> type, int elementNum) {
        if (type.ordinal() >= lookup.length) {
            return -1;
        }
        int[] byElementNum = lookup[type.ordinal()];
        return elementNum >= 0 && elementNum < byElementNum.length ? byElementNum[elementNum] : -1;
    }

    @Override
    public int getColumn(E type, int elementNum) {
        Objects.requireNonNull(type);
        if (columnsByType == null) {
            columnsByType = buildLookup(columnTypes, columnElementNums);
        }
        return lookup(columnsByType, type, elementNum);
    }

    @Override
    public int[] getEquationElementNums(E type) {
        Objects.requireNonNull(type);
        if (columnsByType == null) {
            columnsByType = buildLookup(columnTypes, columnElementNums);
        }
        if (type.ordinal() >= columnsByType.length) {
            return new int[0];
        }
        int[] columnByElementNum = columnsByType[type.ordinal()];
        int count = 0;
        for (int column : columnByElementNum) {
            if (column != -1) {
                count++;
            }
        }
        int[] elementNums = new int[count];
        int i = 0;
        for (int elementNum = 0; elementNum < columnByElementNum.length; elementNum++) {
            if (columnByElementNum[elementNum] != -1) {
                elementNums[i++] = elementNum;
            }
        }
        return elementNums;
    }

    @Override
    public int getRow(V type, int elementNum) {
        Objects.requireNonNull(type);
        if (rowsByType == null) {
            rowsByType = buildLookup(rowTypes, rowElementNums);
        }
        return lookup(rowsByType, type, elementNum);
    }

    @Override
    public boolean hasDerivative(int column, int row) {
        if (column < 0 || column >= getColumnCount() || row < 0 || row >= getRowCount()) {
            return false;
        }
        return Arrays.binarySearch(rowIndices, columnStart[column], columnStart[column + 1], row) >= 0;
    }

    @Override
    public double getValue(int column, int row) {
        if (entries == null) {
            throw new IllegalStateException("Jacobian values are not available");
        }
        if (column < 0 || column >= getColumnCount() || row < 0 || row >= getRowCount()) {
            return 0;
        }
        int[] entryColumnStart = entries.getColumnStart();
        double value = 0;
        // duplicated entries (equation arrays) add up, as in the matrix
        for (int entry = entryColumnStart[column]; entry < entryColumnStart[column + 1]; entry++) {
            if (entries.getRow(entry) == row) {
                value += entries.getValue(entry);
            }
        }
        return value;
    }

    @Override
    public boolean pair(int column, int row) {
        // hasDerivative also checks the bounds: a pair without a structural entry would put a structural zero on
        // the diagonal, that the solver would have to repair by taking the row of another pair
        if (!hasDerivative(column, row) || columnToRow[column] != -1 || rowToColumn[row] != -1) {
            return false;
        }
        columnToRow[column] = row;
        rowToColumn[row] = column;
        pairCount++;
        return true;
    }
}
