/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

import java.util.Arrays;

/**
 * Completion of the caller's pairing of columns with rows into a perfect matching (decision D11 of the design).
 * <ol>
 *     <li>Pairs given by the caller are kept as they are (they need not be structural entries).</li>
 *     <li>Every remaining column whose diagonal entry is structural and whose diagonal row is still free is paired with
 *     it: when the diagonal of the remainder is complete, the result is the diagonal.</li>
 *     <li>The other columns are matched by augmenting paths among the structural entries of the remaining rows and
 *     columns (maximum transversal, I. S. Duff, ACM TOMS 7(3), 1981: depth-first search with a cheap assignment
 *     look-ahead), which may move the pairs of step 2 but never the caller's.</li>
 * </ol>
 * When the analysis has values, steps 2 and 3 are replaced by a maximum product matching of the remainder
 * ({@link WeightedMatching}): an unweighted matching picks arbitrary structural entries, which caused most of KLU's
 * inaccuracy on Open Load Flow Jacobians without pairing, and even a structurally complete diagonal may hold explicit
 * zeros or tiny values.
 * <p>
 * If some column cannot be matched, the pattern is structurally singular (given the caller's pairs) and a
 * {@link StructurallySingularException} reports the deficiency. The result only depends on the inputs (columns are
 * processed in increasing order, entries in entry order).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
final class Pairing {

    private Pairing() {
    }

    /**
     * Returns the paired row of every column: a permutation of {@code [0, n)}.
     *
     * @throws StructurallySingularException if no perfect matching extends the caller's pairs
     */
    static int[] complete(CscPattern pattern, BlockStructure blocks) {
        return complete(pattern, blocks, null);
    }

    /**
     * Returns the paired row of every column, the remainder by a maximum product matching of the values
     * ({@link WeightedMatching}); without values, as {@link #complete(CscPattern, BlockStructure)}.
     *
     * @param values values in entry order, or null
     * @throws StructurallySingularException if no perfect matching extends the caller's pairs
     */
    static int[] complete(CscPattern pattern, BlockStructure blocks, double[] values) {
        int n = pattern.n;
        if (blocks.n != n) {
            throw new IllegalArgumentException("Block structure order " + blocks.n + " differs from the matrix order " + n);
        }
        int[] colStart = pattern.colStart;
        int[] rowIndex = pattern.rowIndex;
        int[] rowOfCol = new int[n];
        int[] colOfRow = new int[n];
        Arrays.fill(colOfRow, -1);
        // 1. caller pairs; their rows are marked -2 so that the search never moves them
        for (int j = 0; j < n; j++) {
            int r = blocks.pairedRow[j];
            rowOfCol[j] = r;
            if (r >= 0) {
                colOfRow[r] = -2;
            }
        }
        // with values: maximum product matching of the remainder (it picks the diagonal when the diagonal is the best
        // choice; a structurally complete diagonal of explicit zeros or tiny values would give tiny static pivots)
        if (values != null) {
            // on the summed values: cancelling duplicates must not look like a large entry (see EntryMap)
            int[] summedEntry = EntryMap.sumDuplicates(pattern);
            CscPattern matched = pattern;
            double[] matchedValues = values;
            if (summedEntry != null) {
                matched = EntryMap.summedPattern(pattern, summedEntry);
                matchedValues = new double[matched.nonZeroCount()];
                EntryMap.sumValues(summedEntry, values, matchedValues);
            }
            int unmatched = WeightedMatching.complete(matched, matchedValues, rowOfCol);
            if (unmatched > 0) {
                int first = 0;
                while (rowOfCol[first] >= 0) {
                    first++;
                }
                throw new StructurallySingularException(unmatched, first);
            }
            return rowOfCol;
        }
        // 2. structural diagonal of the remainder
        for (int j = 0; j < n; j++) {
            if (rowOfCol[j] < 0 && colOfRow[j] == -1 && hasEntry(colStart, rowIndex, j, j)) {
                rowOfCol[j] = j;
                colOfRow[j] = j;
            }
        }
        // 3. augmenting paths for the other columns
        int[] lookAhead = Arrays.copyOf(colStart, n); // next entry to try for a cheap assignment, never reset
        int[] next = new int[n]; // next entry to explore in the current search
        int[] visited = new int[n]; // search stamp of each row
        int[] stackCol = new int[n];
        int[] stackRow = new int[n]; // stackRow[k]: row through which column stackCol[k] was reached
        int deficiency = 0;
        int firstUnmatched = -1;
        for (int j0 = 0; j0 < n; j0++) {
            if (rowOfCol[j0] >= 0) {
                continue;
            }
            int stamp = j0 + 1;
            int top = 0;
            stackCol[0] = j0;
            next[j0] = colStart[j0];
            int freeRow = -1;
            while (top >= 0) {
                int j = stackCol[top];
                // cheap assignment: a free row in column j ends the search (rows passed over are matched for good)
                while (lookAhead[j] < colStart[j + 1]) {
                    int r = rowIndex[lookAhead[j]++];
                    if (colOfRow[r] == -1) {
                        freeRow = r;
                        break;
                    }
                }
                if (freeRow >= 0) {
                    break;
                }
                // depth-first step through a row matched to a column that may move (not a caller pair)
                boolean pushed = false;
                while (next[j] < colStart[j + 1]) {
                    int r = rowIndex[next[j]++];
                    if (colOfRow[r] >= 0 && visited[r] != stamp) {
                        visited[r] = stamp;
                        int j2 = colOfRow[r];
                        top++;
                        stackCol[top] = j2;
                        stackRow[top] = r;
                        next[j2] = colStart[j2];
                        pushed = true;
                        break;
                    }
                }
                if (!pushed) {
                    top--;
                }
            }
            if (freeRow < 0) {
                deficiency++;
                if (firstUnmatched < 0) {
                    firstUnmatched = j0;
                }
                continue;
            }
            // augment: the last column takes the free row, each column of the path takes the row of the next one
            int r = freeRow;
            for (int k = top; k >= 0; k--) {
                int j = stackCol[k];
                rowOfCol[j] = r;
                colOfRow[r] = j;
                r = stackRow[k];
            }
        }
        if (deficiency > 0) {
            throw new StructurallySingularException(deficiency, firstUnmatched);
        }
        return rowOfCol;
    }

    private static boolean hasEntry(int[] colStart, int[] rowIndex, int row, int column) {
        for (int e = colStart[column]; e < colStart[column + 1]; e++) {
            if (rowIndex[e] == row) {
                return true;
            }
        }
        return false;
    }
}
