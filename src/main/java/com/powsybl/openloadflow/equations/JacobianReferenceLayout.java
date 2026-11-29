/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.equations;

import gnu.trove.list.array.TIntArrayList;
import gnu.trove.map.hash.TLongIntHashMap;

import java.util.Arrays;

/**
 * Layout of the reference structure of a {@link JacobianMatrix} preserving its structure: column and row of each
 * equation and variable key, elements of each column sorted by row, and pairing of the dead columns and rows of a
 * structure mapped onto it.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
final class JacobianReferenceLayout {

    static final long NO_KEY = -1;

    private final int size;

    private final TLongIntHashMap columnByKey;

    private final TLongIntHashMap rowByKey;

    private final long[] pairedRowKeys;

    private final TLongIntHashMap slotByPairedRowKey;

    private final int[] columnStarts;

    private final int[] elementRows;

    private final int[] elementIndexes;

    /**
     * @param size size of the square reference structure
     * @param columnKeys key of the equation of each column
     * @param pairedRowKeys key of the variable naturally paired with the equation of each column, or {@link #NO_KEY}
     * @param rowKeys key of the variable of each row
     * @param rows row of each element of the reference matrix
     * @param columns column of each element
     * @param indexes element index of each element in the reference matrix
     */
    JacobianReferenceLayout(int size, long[] columnKeys, long[] pairedRowKeys, long[] rowKeys,
                            TIntArrayList rows, TIntArrayList columns, TIntArrayList indexes) {
        this.size = size;
        columnByKey = new TLongIntHashMap(2 * size, 0.5f, NO_KEY, -1);
        for (int column = 0; column < size; column++) {
            columnByKey.put(columnKeys[column], column);
        }
        rowByKey = new TLongIntHashMap(2 * size, 0.5f, NO_KEY, -1);
        for (int row = 0; row < size; row++) {
            rowByKey.put(rowKeys[row], row);
        }
        this.pairedRowKeys = pairedRowKeys;
        // slots: the columns paired on the diagonal with their variable (the pairs of a solver layout), whose pivot is
        // the derivative with respect to that variable whatever the equation of the column
        slotByPairedRowKey = new TLongIntHashMap(2 * size, 0.5f, NO_KEY, -1);
        for (int column = 0; column < size; column++) {
            if (pairedRowKeys[column] != NO_KEY && pairedRowKeys[column] == rowKeys[column]) {
                slotByPairedRowKey.put(pairedRowKeys[column], column);
            }
        }

        // elements grouped by column (counting sort), then sorted by row within each column for binary searches
        int elementCount = rows.size();
        columnStarts = new int[size + 1];
        for (int k = 0; k < elementCount; k++) {
            columnStarts[columns.getQuick(k) + 1]++;
        }
        for (int column = 0; column < size; column++) {
            columnStarts[column + 1] += columnStarts[column];
        }
        elementRows = new int[elementCount];
        elementIndexes = new int[elementCount];
        int[] next = Arrays.copyOf(columnStarts, size);
        for (int k = 0; k < elementCount; k++) {
            int position = next[columns.getQuick(k)]++;
            elementRows[position] = rows.getQuick(k);
            elementIndexes[position] = indexes.getQuick(k);
        }
        for (int column = 0; column < size; column++) {
            sortColumnByRow(columnStarts[column], columnStarts[column + 1]);
        }
    }

    int getSize() {
        return size;
    }

    /**
     * @return the column of the equation of the given key, or -1 if it is not in the reference structure
     */
    int getColumn(long equationKey) {
        return columnByKey.get(equationKey);
    }

    /**
     * @return the row of the variable of the given key, or -1 if it is not in the reference structure
     */
    int getRow(long variableKey) {
        return rowByKey.get(variableKey);
    }

    /**
     * @return the column (slot) whose equation is paired on the diagonal with the variable of the given key (row and
     * column of the slot are the same), or -1 if none: the column an equation absent from the reference structure can
     * take when its own equation is not in the current structure (e.g. the reactive power balance of a bus in the slot
     * of its voltage target, both paired with its voltage magnitude)
     */
    int getSlotColumn(long pairedRowKey) {
        return pairedRowKey == NO_KEY ? -1 : slotByPairedRowKey.get(pairedRowKey);
    }

    /**
     * Insertion sort: a column has a few elements, usually already sorted by row.
     */
    private void sortColumnByRow(int start, int end) {
        for (int i = start + 1; i < end; i++) {
            int row = elementRows[i];
            int elementIndex = elementIndexes[i];
            int j = i - 1;
            while (j >= start && elementRows[j] > row) {
                elementRows[j + 1] = elementRows[j];
                elementIndexes[j + 1] = elementIndexes[j];
                j--;
            }
            elementRows[j + 1] = row;
            elementIndexes[j + 1] = elementIndex;
        }
    }

    /**
     * @return the element index of (row, column) in the reference matrix, or -1 if it is not an element of it
     */
    int findElementIndex(int row, int column) {
        int position = Arrays.binarySearch(elementRows, columnStarts[column], columnStarts[column + 1], row);
        return position >= 0 ? elementIndexes[position] : -1;
    }

    /**
     * Pairs each dead column with a dead row on an element of the reference structure: a perfect bipartite matching
     * between dead columns and dead rows, whose edges are the elements of the reference structure. Any perfect
     * matching gives a correct physical matrix; natural pairs (an equation with the variable it naturally
     * determines, such as the active power balance of a bus with its voltage angle) are tried first, as the most
     * likely pivots of the reference LU decomposition. Unmatched columns are then matched along augmenting paths
     * (Kuhn's algorithm, iterative). Dead slots are few (two per lost bus), so the cost is negligible.
     *
     * @param deadColumns the dead columns
     * @param deadRowPositions for each row, its position among the dead rows, or -1 if it is not dead
     * @param deadRowCount number of dead rows, equal to the number of dead columns
     * @param pairedDeadRows if not null, receives the position among the dead rows of the pair of each dead column
     * @return for each dead column, the element index of its pair, or null if no perfect matching exists
     */
    int[] pairDeadSlots(int[] deadColumns, int[] deadRowPositions, int deadRowCount, int[] pairedDeadRows) {
        int deadCount = deadColumns.length;
        // candidate dead rows of each dead column (elements of the reference structure), natural pair first
        int[] candidateStarts = new int[deadCount + 1];
        TIntArrayList candidateRows = new TIntArrayList();
        TIntArrayList candidateElementIndexes = new TIntArrayList();
        for (int c = 0; c < deadCount; c++) {
            int column = deadColumns[c];
            candidateStarts[c] = candidateRows.size();
            int naturalRow = pairedRowKeys[column] == NO_KEY ? -1 : rowByKey.get(pairedRowKeys[column]);
            for (int k = columnStarts[column]; k < columnStarts[column + 1]; k++) {
                int deadRow = deadRowPositions[elementRows[k]];
                if (deadRow != -1) {
                    candidateRows.add(deadRow);
                    candidateElementIndexes.add(elementIndexes[k]);
                    if (elementRows[k] == naturalRow) {
                        swapCandidates(candidateRows, candidateElementIndexes, candidateStarts[c], candidateRows.size() - 1);
                    }
                }
            }
        }
        candidateStarts[deadCount] = candidateRows.size();

        int[] columnOfRow = new int[deadRowCount];
        Arrays.fill(columnOfRow, -1);
        int[] candidateOfColumn = new int[deadCount];
        Arrays.fill(candidateOfColumn, -1);
        // greedy pass, natural pairs first
        for (int c = 0; c < deadCount; c++) {
            for (int k = candidateStarts[c]; k < candidateStarts[c + 1]; k++) {
                if (columnOfRow[candidateRows.getQuick(k)] == -1) {
                    columnOfRow[candidateRows.getQuick(k)] = c;
                    candidateOfColumn[c] = k;
                    break;
                }
            }
        }
        // augmenting paths for the columns left unmatched
        int[] rowVisit = new int[deadRowCount];
        int[] stackColumns = new int[deadCount];
        int[] stackCandidates = new int[deadCount];
        int[] stackNext = new int[deadCount];
        for (int c = 0; c < deadCount; c++) {
            if (candidateOfColumn[c] == -1
                    && !augment(c, c + 1, candidateStarts, candidateRows, columnOfRow, candidateOfColumn, rowVisit, stackColumns, stackCandidates, stackNext)) {
                return null;
            }
        }
        int[] pairElementIndexes = new int[deadCount];
        for (int c = 0; c < deadCount; c++) {
            pairElementIndexes[c] = candidateElementIndexes.getQuick(candidateOfColumn[c]);
            if (pairedDeadRows != null) {
                pairedDeadRows[c] = candidateRows.getQuick(candidateOfColumn[c]);
            }
        }
        return pairElementIndexes;
    }

    private static void swapCandidates(TIntArrayList rows, TIntArrayList elementIndexes, int i, int j) {
        int row = rows.getQuick(i);
        rows.setQuick(i, rows.getQuick(j));
        rows.setQuick(j, row);
        int elementIndex = elementIndexes.getQuick(i);
        elementIndexes.setQuick(i, elementIndexes.getQuick(j));
        elementIndexes.setQuick(j, elementIndex);
    }

    /**
     * Depth first search of an augmenting path from an unmatched column (each row visited at most once per search,
     * hence each column at most once on the stack), and inversion of the matching along it.
     */
    private static boolean augment(int root, int visitStamp, int[] candidateStarts, TIntArrayList candidateRows, int[] columnOfRow,
                                   int[] candidateOfColumn, int[] rowVisit, int[] stackColumns, int[] stackCandidates, int[] stackNext) {
        int top = 0;
        stackColumns[0] = root;
        stackNext[0] = candidateStarts[root];
        while (top >= 0) {
            int column = stackColumns[top];
            if (stackNext[top] == candidateStarts[column + 1]) {
                top--; // no augmenting path through this column
                continue;
            }
            int candidate = stackNext[top]++;
            int row = candidateRows.getQuick(candidate);
            if (rowVisit[row] == visitStamp) {
                continue;
            }
            rowVisit[row] = visitStamp;
            stackCandidates[top] = candidate;
            int matchedColumn = columnOfRow[row];
            if (matchedColumn == -1) {
                // free row: each column of the path takes the row of its candidate
                for (int t = top; t >= 0; t--) {
                    columnOfRow[candidateRows.getQuick(stackCandidates[t])] = stackColumns[t];
                    candidateOfColumn[stackColumns[t]] = stackCandidates[t];
                }
                return true;
            }
            top++;
            stackColumns[top] = matchedColumn;
            stackNext[top] = candidateStarts[matchedColumn];
        }
        return false;
    }
}
