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
 * Optional pairing of columns with rows and partition of the columns into small blocks, given by the caller to the
 * analysis.
 * <p>
 * The <b>pairing</b> gives, for some columns, the row that should provide the pivot of that column (in Open Load Flow
 * terms: the variable an equation mainly determines, e.g. the active power balance of a bus with the bus voltage
 * angle). The analysis completes it for unpaired columns. A given pair is trusted as is: it need not be a structural
 * entry, since pivoting inside a block may use the other entries of the block.
 * <p>
 * The <b>partition</b> groups columns into items of 1 to {@value #MAX_ITEM_SIZE} columns (e.g. the two equations of an
 * AC bus); the rows of an item are the rows paired with its columns. Each item is eliminated as a whole, and pivots
 * are chosen inside its diagonal block at each factorization, from the values. The partition defines which unknowns
 * are solved together: it does not need to match the pattern.
 * <p>
 * Instances are immutable: the caller arrays are validated and copied at construction.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public final class BlockStructure {

    /** Largest number of columns in an item (6: an asymmetrical three-phase bus with its sequence unknowns). */
    public static final int MAX_ITEM_SIZE = 6;

    /** Order of the matrix. */
    final int n;

    /** Paired row of each column, or -1. */
    final int[] pairedRow;

    /** Item of each column, items numbered {@code 0..itemCount-1} in increasing order of the caller block ids. */
    final int[] itemOfColumn;

    /** Number of items. */
    final int itemCount;

    private BlockStructure(int n, int[] pairedRow, int[] itemOfColumn, int itemCount) {
        this.n = n;
        this.pairedRow = pairedRow;
        this.itemOfColumn = itemOfColumn;
        this.itemCount = itemCount;
    }

    /**
     * Returns a structure without pairing where every column is its own item.
     *
     * @param n order of the matrix
     */
    public static BlockStructure none(int n) {
        if (n < 0) {
            throw new IllegalArgumentException("Negative matrix order: " + n);
        }
        int[] pairedRow = new int[n];
        int[] items = new int[n];
        Arrays.fill(pairedRow, -1);
        Arrays.setAll(items, j -> j);
        return new BlockStructure(n, pairedRow, items, n);
    }

    /**
     * Returns a structure from a pairing and a partition, both indexed by column.
     *
     * @param pairedRow paired row of each column in {@code [0, n)}, or -1 if unpaired; no row may be paired twice
     * @param blockOfColumn block id of each column, in {@code [0, n)}; columns with the same id form an item of at
     *                      most {@value #MAX_ITEM_SIZE} columns (ids need not be contiguous)
     * @throws IllegalArgumentException if the arrays have different lengths, a row is out of bounds or paired twice, a
     *                                  block id is out of bounds or an item is too large
     */
    public static BlockStructure of(int[] pairedRow, int[] blockOfColumn) {
        Objects.requireNonNull(pairedRow);
        Objects.requireNonNull(blockOfColumn);
        int n = pairedRow.length;
        if (blockOfColumn.length != n) {
            throw new IllegalArgumentException("Pairing and block arrays have different lengths: " + n + " != " + blockOfColumn.length);
        }
        boolean[] rowTaken = new boolean[n];
        int[] itemSize = new int[n];
        for (int j = 0; j < n; j++) {
            int r = pairedRow[j];
            if (r < -1 || r >= n) {
                throw new IllegalArgumentException("Paired row out of bounds for column " + j + ": " + r);
            }
            if (r >= 0) {
                if (rowTaken[r]) {
                    throw new IllegalArgumentException("Row " + r + " paired with several columns");
                }
                rowTaken[r] = true;
            }
            int b = blockOfColumn[j];
            if (b < 0 || b >= n) {
                throw new IllegalArgumentException("Block id out of bounds for column " + j + ": " + b);
            }
            if (++itemSize[b] > MAX_ITEM_SIZE) {
                throw new IllegalArgumentException("Block " + b + " has more than " + MAX_ITEM_SIZE + " columns");
            }
        }
        // number the items by increasing block id, so that the numbering (and the ordering tie-breaks) follow the caller's
        int[] itemOfId = new int[n];
        int itemCount = 0;
        for (int b = 0; b < n; b++) {
            itemOfId[b] = itemSize[b] > 0 ? itemCount++ : -1;
        }
        int[] items = new int[n];
        for (int j = 0; j < n; j++) {
            items[j] = itemOfId[blockOfColumn[j]];
        }
        return new BlockStructure(n, pairedRow.clone(), items, itemCount);
    }

    /**
     * Returns the order of the matrix.
     */
    public int size() {
        return n;
    }

    /**
     * Returns the paired row of a column, or -1 if the caller did not pair it.
     */
    public int pairedRow(int column) {
        return pairedRow[column];
    }

    /**
     * Returns the item of a column, items being numbered from 0 in increasing order of the caller block ids.
     */
    public int item(int column) {
        return itemOfColumn[column];
    }

    /**
     * Returns the number of items.
     */
    public int itemCount() {
        return itemCount;
    }
}
