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
 * Destination of each entry of a caller pattern in the factorization (decision D9 of the design).
 * <p>
 * The numeric kernel builds each block column in a dense work vector indexed by block row. Before eliminating block
 * column {@code J}, it adds the values of the caller entries of that block column at their destination,
 * {@code x[dest] += values[entry]}: there is no intermediate copy of the values and explicit zeros take part like any
 * value. Padded unknowns of a 2x2 block get a unit diagonal.
 * <p>
 * Duplicate entries (the same position given several times, see {@link CscPattern}) are summed before anything else
 * reads the values: the scaling, the comparison with a reference, the norms of the condition estimate and the
 * residuals are those of the summed matrix, not of each duplicate (cancelling duplicates would otherwise distort them).
 * A pattern with duplicates is mapped through its summed pattern ({@link #summedPattern}, one entry per position):
 * the factorization sums the caller values into it ({@link #summedEntry}) at each call, a pass over the entries. A
 * pattern without duplicates, the usual case, is its own summed pattern and costs nothing more.
 * <p>
 * An analysis has the map of its own pattern ({@link LuAnalysis#entryMap()}) and can map other patterns whose entries
 * fall inside its block pattern ({@link LuAnalysis#mapEntries(CscPattern)}).
 * <p>
 * Immutable and shareable between threads.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public final class EntryMap {

    /** Identity of the analysis this map belongs to: its symbolic factorization. */
    final Symbolic owner;

    /** The caller pattern this map is for. */
    final CscPattern pattern;

    /**
     * The caller pattern with its duplicates summed into one entry, at the place of the first one: the pattern of the
     * values the factorization works on. The caller pattern itself when it has no duplicates.
     */
    final CscPattern summedPattern;

    /**
     * Entry of {@link #summedPattern} of each caller entry, or null when the caller pattern has no duplicates. Summed
     * entries are numbered in the order of their first caller entry, so that a caller entry {@code e} is the first one
     * of its position if and only if {@code summedEntry[e]} exceeds those of all the entries before it.
     */
    final int[] summedEntry;

    /** Start of the entries of each block column, {@code blockCount + 1} values. */
    final int[] colEntryStart;

    /** Caller entry index of each mapped entry, grouped by block column. */
    final int[] entry;

    /** Offset of each mapped entry in the work vector, {@code (s * s) * blockRow + s * columnInBlock + rowInBlock}. */
    final int[] dest;

    /** Start of the padded diagonal positions of each block column, {@code blockCount + 1} values. */
    final int[] padStart;

    /** Work vector offsets of the unit diagonal of the padded unknowns. */
    final int[] padDest;

    EntryMap(Symbolic owner, CscPattern pattern, int s, int blockCount, int[] slotOfColumn, int[] slotOfRow, int[] columnOfSlot) {
        this.owner = owner;
        this.pattern = pattern;
        summedEntry = sumDuplicates(pattern);
        summedPattern = summedEntry == null ? pattern : summedPattern(pattern, summedEntry);
        int[] colStart = summedPattern.colStart;
        int[] rowIndex = summedPattern.rowIndex;
        int ss = s * s;
        // s is 1 or 2: block of a slot = slot >> shift, position in the block = slot & (s - 1) (no integer division)
        int shift = s - 1;
        int inBlock = s - 1;
        colEntryStart = new int[blockCount + 1];
        for (int c = 0; c < pattern.n; c++) {
            colEntryStart[(slotOfColumn[c] >> shift) + 1] += colStart[c + 1] - colStart[c];
        }
        for (int b = 0; b < blockCount; b++) {
            colEntryStart[b + 1] += colEntryStart[b];
        }
        int nnz = summedPattern.nonZeroCount();
        entry = new int[nnz];
        dest = new int[nnz];
        int[] fill = Arrays.copyOf(colEntryStart, blockCount);
        // slots are visited in increasing order, so that entries are grouped by block column, then by column in the
        // block, then in caller entry order
        for (int slot = 0; slot < s * blockCount; slot++) {
            int c = columnOfSlot[slot];
            if (c < 0) {
                continue;
            }
            int block = slot >> shift;
            int columnInBlock = slot & inBlock;
            for (int e = colStart[c]; e < colStart[c + 1]; e++) {
                int rowSlot = slotOfRow[rowIndex[e]];
                int q = fill[block]++;
                entry[q] = e;
                dest[q] = ss * (rowSlot >> shift) + s * columnInBlock + (rowSlot & inBlock);
            }
        }
        padStart = new int[blockCount + 1];
        int padCount = 0;
        for (int slot = 0; slot < s * blockCount; slot++) {
            if (columnOfSlot[slot] < 0) {
                padCount++;
            }
        }
        padDest = new int[padCount];
        int p = 0;
        for (int b = 0; b < blockCount; b++) {
            padStart[b] = p;
            for (int t = 0; t < s; t++) {
                if (columnOfSlot[s * b + t] < 0) {
                    padDest[p++] = ss * b + s * t + t;
                }
            }
        }
        padStart[blockCount] = p;
    }

    /**
     * Returns the summed entry of each caller entry (see {@link #summedEntry}), or null if the pattern has no duplicates.
     */
    static int[] sumDuplicates(CscPattern pattern) {
        int n = pattern.n;
        int[] colStart = pattern.colStart;
        int[] rowIndex = pattern.rowIndex;
        // summed entry of each row in the current column, marked valid by the column
        int[] position = new int[n];
        int[] markColumn = new int[n];
        Arrays.fill(markColumn, -1);
        int[] summed = null;
        int count = 0;
        for (int c = 0; c < n; c++) {
            for (int e = colStart[c]; e < colStart[c + 1]; e++) {
                int r = rowIndex[e];
                if (markColumn[r] == c) {
                    if (summed == null) {
                        // first duplicate: entries before it are all distinct, numbered in order
                        summed = new int[pattern.nonZeroCount()];
                        Arrays.setAll(summed, k -> k);
                    }
                    summed[e] = position[r];
                } else {
                    markColumn[r] = c;
                    position[r] = count;
                    if (summed != null) {
                        summed[e] = count;
                    }
                    count++;
                }
            }
        }
        return summed;
    }

    /** The pattern of the distinct positions of a pattern with duplicates, in the order of their first entry. */
    static CscPattern summedPattern(CscPattern pattern, int[] summedEntry) {
        int n = pattern.n;
        int[] colStart = new int[n + 1];
        int[] rowIndex = new int[pattern.nonZeroCount()];
        int count = 0;
        for (int c = 0; c < n; c++) {
            for (int e = pattern.colStart[c]; e < pattern.colStart[c + 1]; e++) {
                if (summedEntry[e] == count) {
                    rowIndex[count++] = pattern.rowIndex[e];
                }
            }
            colStart[c + 1] = count;
        }
        return new CscPattern(n, colStart, rowIndex);
    }

    /**
     * Sums caller values into {@code target}, values of the summed pattern (see {@link #summedEntry}), in caller entry
     * order: the first entry of a position is copied (a lone -0.0 stays as it is), the next ones are added.
     */
    static void sumValues(int[] summedEntry, double[] values, double[] target) {
        int next = 0;
        for (int e = 0; e < summedEntry.length; e++) {
            int t = summedEntry[e];
            if (t == next) {
                target[next++] = values[e];
            } else {
                target[t] += values[e];
            }
        }
    }

    /**
     * Returns the caller pattern this map is for.
     */
    public CscPattern pattern() {
        return pattern;
    }
}
