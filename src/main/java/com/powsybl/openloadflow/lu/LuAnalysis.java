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
 * Analysis of a sparse matrix pattern: pairing, blocks, ordering, symbolic factorization and entry map. Computed once
 * per structure, then used by any number of numeric factorizations.
 * <p>
 * Steps:
 * <ol>
 *     <li>the caller's pairing is completed into a perfect matching of columns with rows ({@link Pairing}), with a
 *     maximum product matching when values are given; a structurally singular pattern is reported here; with
 *     {@link LuOptions#supervariables()}, indistinguishable single-column items are grouped by pairs
 *     ({@link Supervariables});</li>
 *     <li>the kernel block size {@code s} is chosen (decision D6): 2 when the items of the {@link BlockStructure}
 *     can be laid out as 2x2 blocks with at most {@link LuOptions#maxPaddingFraction()} padded unknowns, 1 otherwise.
 *     With {@code s = 2}, an item of size 1 is padded with a dummy unknown (unit diagonal, solution discarded), and an
 *     item of size 3 to 6 is split into consecutive 2x2 blocks, coupled with each other and kept adjacent;</li>
 *     <li>the items are ordered by minimum degree on their graph ({@link MinimumDegreeOrdering}) and expanded into
 *     kernel blocks in that order;</li>
 *     <li>the symbolic factorization of the symmetrized kernel-block pattern gives the elimination tree and the
 *     pattern of the factors ({@link Symbolic}), and each caller entry gets its destination ({@link EntryMap}).</li>
 * </ol>
 * The internal numbering is the elimination order of the blocks: block {@code b} holds the slots
 * {@code s * b .. s * b + s - 1}; each slot is a (paired column, row) couple of the caller, or padding.
 * <p>
 * Immutable and shareable between threads: numeric factorizations created from it keep their own workspaces.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public final class LuAnalysis {

    /** Order of the matrix. */
    final int n;

    final LuOptions options;

    /** Kernel block size, 1 or 2. */
    final int s;

    /** Number of kernel blocks. */
    final int blockCount;

    /** Caller column of each slot, -1 for padding. */
    final int[] columnOfSlot;

    /** Caller row of each slot (the row paired with its column), -1 for padding. */
    final int[] rowOfSlot;

    /** Slot of each caller column. */
    final int[] slotOfColumn;

    /** Slot of each caller row (the slot of its paired column). */
    final int[] slotOfRow;

    final Symbolic symbolic;

    final EntryMap entryMap;

    private final int denseBlockCount;

    private final boolean orderingGaveUp;

    private LuAnalysis(CscPattern pattern, BlockStructure callerBlocks, LuOptions options, double[] values) {
        this.n = pattern.n;
        this.options = options;
        int[] rowOfColumn = Pairing.complete(pattern, callerBlocks, values);
        BlockStructure blocks = options.supervariables() ? Supervariables.group(pattern, rowOfColumn, callerBlocks) : callerBlocks;
        int itemCount = blocks.itemCount;
        int[] itemSize = new int[itemCount];
        for (int c = 0; c < n; c++) {
            itemSize[blocks.itemOfColumn[c]]++;
        }
        int padding = 0;
        for (int size : itemSize) {
            padding += size % 2;
        }
        s = switch (options.kernel()) {
            case SCALAR -> 1;
            case BLOCK_2X2 -> 2;
            case AUTO -> padding <= options.maxPaddingFraction() * n ? 2 : 1;
        };
        // order the items, weighted by their number of kernel blocks
        int[] weight = new int[itemCount];
        for (int item = 0; item < itemCount; item++) {
            weight[item] = (itemSize[item] + s - 1) / s;
        }
        int[] itemOfRow = new int[n];
        for (int c = 0; c < n; c++) {
            itemOfRow[rowOfColumn[c]] = blocks.itemOfColumn[c];
        }
        BlockGraph itemGraph = BlockGraph.of(pattern, itemOfRow, blocks.itemOfColumn, weight);
        BlockOrdering.Result ordering = new MinimumDegreeOrdering().order(itemGraph, options);
        denseBlockCount = ordering.denseNodeCount();
        orderingGaveUp = ordering.workCapReached();
        // expand the items into kernel blocks, columns of an item in increasing order, padding at the end
        int[] itemStart = new int[itemCount + 1];
        for (int item = 0; item < itemCount; item++) {
            itemStart[item + 1] = itemStart[item] + itemSize[item];
        }
        int[] columnsByItem = new int[n];
        int[] fill = Arrays.copyOf(itemStart, itemCount);
        for (int c = 0; c < n; c++) {
            columnsByItem[fill[blocks.itemOfColumn[c]]++] = c;
        }
        int nb = 0;
        for (int w : weight) {
            nb += w;
        }
        blockCount = nb;
        columnOfSlot = new int[s * nb];
        rowOfSlot = new int[s * nb];
        slotOfColumn = new int[n];
        slotOfRow = new int[n];
        int[] firstBlockOfItem = new int[itemCount];
        int slot = 0;
        for (int item : ordering.order()) {
            firstBlockOfItem[item] = slot / s;
            int end = slot + s * weight[item];
            for (int p = itemStart[item]; p < itemStart[item + 1]; p++) {
                int c = columnsByItem[p];
                columnOfSlot[slot] = c;
                rowOfSlot[slot] = rowOfColumn[c];
                slotOfColumn[c] = slot;
                slotOfRow[rowOfColumn[c]] = slot;
                slot++;
            }
            for (; slot < end; slot++) {
                columnOfSlot[slot] = -1;
                rowOfSlot[slot] = -1;
            }
        }
        if (ordering.filledColumns() != null && nb == itemCount) {
            // one kernel block per item, in the order of the ordering: its factor pattern is the kernel one
            symbolic = Symbolic.ofColumns(ordering.filledColumnStart(), ordering.filledColumns());
        } else {
            symbolic = Symbolic.of(kernelBlockGraph(pattern, itemGraph, firstBlockOfItem, weight, blocks.itemOfColumn));
        }
        entryMap = new EntryMap(symbolic, pattern, s, nb, slotOfColumn, slotOfRow, columnOfSlot);
    }

    /**
     * Graph of the kernel blocks: the symmetrized pattern, plus edges between the blocks of each split item. Without
     * split items, each item is one kernel block and the graph is the item graph renumbered.
     */
    private BlockGraph kernelBlockGraph(CscPattern pattern, BlockGraph itemGraph, int[] firstBlockOfItem, int[] weight, int[] itemOfColumn) {
        int[] ones = new int[blockCount];
        Arrays.fill(ones, 1);
        boolean split = false;
        for (int w : weight) {
            split |= w > 1;
        }
        if (!split) {
            return itemGraph.relabel(firstBlockOfItem, ones);
        }
        int[] blockOfRow = new int[n];
        int[] blockOfColumn = new int[n];
        for (int c = 0; c < n; c++) {
            blockOfColumn[c] = slotOfColumn[c] / s;
        }
        for (int r = 0; r < n; r++) {
            blockOfRow[r] = slotOfRow[r] / s;
        }
        BlockGraph graph = BlockGraph.of(pattern, blockOfRow, blockOfColumn, ones);
        // add a dense pattern between the blocks of each split item, through an auxiliary pattern
        CscMatrix.Builder builder = CscMatrix.builder(blockCount);
        int[] itemOfBlock = new int[blockCount];
        Arrays.fill(itemOfBlock, -1);
        for (int c = 0; c < n; c++) {
            itemOfBlock[blockOfColumn[c]] = itemOfColumn[c];
        }
        for (int b = 0; b < blockCount; b++) {
            for (int p = graph.adjStart[b]; p < graph.adjStart[b + 1]; p++) {
                builder.add(graph.adjacency[p], b, 1);
            }
            int item = itemOfBlock[b];
            for (int b2 = firstBlockOfItem[item]; b2 < firstBlockOfItem[item] + weight[item]; b2++) {
                if (b2 != b) {
                    builder.add(b2, b, 1);
                }
            }
        }
        int[] identity = new int[blockCount];
        Arrays.setAll(identity, k -> k);
        return BlockGraph.of(builder.build().pattern(), identity, identity, ones);
    }

    /**
     * Analyses a pattern.
     *
     * @param pattern the matrix pattern
     * @param blocks the pairing and item partition (see {@link BlockStructure#none(int)} when there is none)
     * @param options the options
     * @return the analysis
     * @throws StructurallySingularException if no perfect matching extends the caller's pairing
     * @throws IllegalArgumentException if the block structure has another order than the pattern
     */
    public static LuAnalysis analyze(CscPattern pattern, BlockStructure blocks, LuOptions options) {
        Objects.requireNonNull(pattern);
        Objects.requireNonNull(blocks);
        Objects.requireNonNull(options);
        return new LuAnalysis(pattern, blocks, options, null);
    }

    /**
     * Analyses a pattern with values: the columns the caller did not pair are paired by a maximum product matching
     * of the values (decision D11 of the design, generic path for matrices without a known pairing; the matching is
     * used even when the diagonal is structurally complete, since it may hold zeros), so that the static pivots are
     * large. The values are only read.
     *
     * @param values values of the pattern in entry order
     * @throws StructurallySingularException if no perfect matching extends the caller's pairing
     * @throws IllegalArgumentException if the block structure has another order than the pattern, or the value array
     *                                  is too short
     */
    public static LuAnalysis analyze(CscPattern pattern, BlockStructure blocks, LuOptions options, double[] values) {
        Objects.requireNonNull(pattern);
        Objects.requireNonNull(blocks);
        Objects.requireNonNull(options);
        Objects.requireNonNull(values);
        if (values.length < pattern.nonZeroCount()) {
            throw new IllegalArgumentException("Value array too short: " + values.length + " < " + pattern.nonZeroCount());
        }
        return new LuAnalysis(pattern, blocks, options, values);
    }

    /**
     * Creates a numeric factorization object for the matrices of this analysis, with its own workspaces.
     */
    public LuFactorization newFactorization() {
        return new LuFactorization(this);
    }

    /**
     * Returns the entry map of the analysed pattern.
     */
    public EntryMap entryMap() {
        return entryMap;
    }

    /**
     * Maps another pattern of the same order onto this analysis (decision D10 of the design), without a new analysis:
     * the pairing, the order and the factor pattern are kept, and the factorization only needs the destination of the
     * new entries. Every entry must fall inside the block pattern of the factors: a diagonal block, or a block of
     * {@code L} or {@code U} (fill included). This covers the value-level structure changes of Open Load Flow (C3): a
     * bus row switching between a voltage target and a reactive power balance (its blocks are those of the active
     * power row of the same bus), a lost bus turned into an identity block, removed entries.
     * <p>
     * Costs one pass over the entries with a binary search in a factor column each (about the cost of the entry map
     * of the analysis). Factorizations created from this analysis accept the returned map; their next factorization
     * recomputes the scale factors (they depend on the pattern).
     *
     * @param pattern the new pattern
     * @return its entry map
     * @throws PatternOutsideAnalysisException if an entry falls outside the block pattern (a new analysis is needed)
     * @throws IllegalArgumentException if the order differs
     */
    public EntryMap mapEntries(CscPattern pattern) {
        Objects.requireNonNull(pattern);
        if (pattern.n != n) {
            throw new IllegalArgumentException("Pattern order " + pattern.n + " differs from the analysed order " + n);
        }
        int shift = s - 1; // block of a slot: slot >> shift (s is 1 or 2)
        int[] lColStart = symbolic.lColStart;
        int[] lBlockRow = symbolic.lBlockRow;
        for (int c = 0; c < n; c++) {
            int bj = slotOfColumn[c] >> shift;
            for (int e = pattern.colStart[c]; e < pattern.colStart[c + 1]; e++) {
                int r = pattern.rowIndex[e];
                int bi = slotOfRow[r] >> shift;
                // L(bi, bj) if bi > bj, U(bi, bj) (stored at the position of L(bj, bi)) if bi < bj
                int column = Math.min(bi, bj);
                int row = Math.max(bi, bj);
                if (bi != bj && Arrays.binarySearch(lBlockRow, lColStart[column], lColStart[column + 1], row) < 0) {
                    throw new PatternOutsideAnalysisException(r, c);
                }
            }
        }
        return new EntryMap(symbolic, pattern, s, blockCount, slotOfColumn, slotOfRow, columnOfSlot);
    }

    /**
     * Returns the options.
     */
    public LuOptions options() {
        return options;
    }

    /**
     * Returns the order of the matrix.
     */
    public int size() {
        return n;
    }

    /**
     * Returns the kernel block size: 2 (2x2 block kernel) or 1 (scalar kernel).
     */
    public int kernelBlockSize() {
        return s;
    }

    /**
     * Returns the number of kernel blocks (diagonal blocks of the factorization).
     */
    public int blockCount() {
        return blockCount;
    }

    /**
     * Returns the number of strict lower blocks of {@code L}, equal to the number of strict upper blocks of {@code U}.
     */
    public int factorBlockCount() {
        return symbolic.factorBlockCount();
    }

    /**
     * Returns the number of block updates of one numeric factorization ({@code sum_k c_k^2}, with {@code c_k} the
     * number of strict lower blocks of block column {@code k}).
     */
    public long blockUpdateCount() {
        return symbolic.blockUpdateCount();
    }

    /**
     * Returns the height of the elimination tree, in blocks.
     */
    public int eliminationTreeHeight() {
        return symbolic.treeHeight();
    }

    /**
     * Returns the number of padded unknowns (dummy unknowns completing 2x2 blocks).
     */
    public int paddingCount() {
        return s * blockCount - n;
    }

    /**
     * Returns the number of items ordered last as dense nodes.
     */
    public int denseBlockCount() {
        return denseBlockCount;
    }

    /**
     * Returns whether the minimum degree ordering exceeded its work cap and the natural order was used instead.
     */
    public boolean orderingGaveUp() {
        return orderingGaveUp;
    }
}
