/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.equations;

import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.LUDecomposition;
import com.powsybl.math.matrix.Matrix;
import com.powsybl.math.matrix.MatrixException;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.openloadflow.lu.BlockStructure;
import com.powsybl.openloadflow.util.lu.BlockLuMatrixFactory;
import gnu.trove.map.hash.TLongIntHashMap;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Layout of the Jacobian given to the LU decomposition, built from a {@link JacobianPairing}: a row and column
 * permuted copy of the Jacobian where
 * <ul>
 *     <li>the paired (equation, variable) items come first, each pair on the diagonal, ordered by variable row (so
 *     the pairs of the variables of an element, e.g. (P, phi) and (Q, V) of a bus, are adjacent);</li>
 *     <li>the unpaired equations (in column order) and variables (in row order) come last;</li>
 *     <li>row indices are sorted in each column.</li>
 * </ul>
 * Both properties matter for solvers that compute a structural matching, like KLU (BTF maximum transversal, SuiteSparse
 * {@code btf_maxtrans}): its first, greedy pass takes in each column the first unmatched row in storage order, so it
 * returns the identity on a matrix with sorted rows and a zero-free diagonal, and it can only re-match paired columns
 * when the unpaired tail cannot be matched within itself. With unsorted rows, or unpaired items interleaved with
 * paired ones, the greedy pass steals the rows of later pairs.
 * <p>
 * The model numbering (equation columns, variable rows) is unchanged: right-hand sides are scattered into the solver
 * numbering before a solve and solutions gathered back after it. With {@code S[rowPos[i], colPos[c]] = A[i, c]}:
 * {@code A^T x = b} is solved as {@code S^T y = b'} with {@code b'[colPos[c]] = b[c]} and {@code x[i] = y[rowPos[i]]},
 * and {@code A x = b} as {@code S y = b'} with {@code b'[rowPos[i]] = b[i]} and {@code x[c] = y[colPos[c]]}.
 * <p>
 * Solves go through a buffer of the layout: like the LU decomposition itself, a layout is not meant for concurrent
 * solves.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
final class JacobianSolverLayout {

    /**
     * Solver position of each model column.
     */
    private final int[] columnPositions;

    /**
     * Solver position of each model row, or null if the row permutation is the identity (full pairing).
     */
    private final int[] rowPositions;

    private final Matrix solverMatrix;

    /**
     * Element index in the solver matrix of each recorded Jacobian entry.
     */
    private final int[] solverElementIndexes;

    /**
     * Model columns whose solver position differs from their number, if the row permutation is the identity (null
     * otherwise). With a full pairing and a model numbering that already pairs most items (e.g. DC systems, where only
     * zero impedance tree pairs and reference to slack paths move), right-hand sides are permuted in place on these
     * positions only.
     */
    private final int[] displacedColumns;

    /**
     * Buffer of the permutations: n-sized with a row permutation, else sized as {@link #displacedColumns}.
     */
    private final double[] buffer;

    private final int pairCount;

    /**
     * Model columns whose pair comes from an augmenting path of the structural completion (see
     * {@link JacobianPairing}), in increasing order.
     */
    private final int[] completedColumns;

    private JacobianSolverLayout(int pairCount, int[] completedColumns, int[] columnPositions, int[] rowPositions, Matrix solverMatrix,
                                 int[] solverElementIndexes) {
        this.pairCount = pairCount;
        this.completedColumns = completedColumns;
        this.columnPositions = columnPositions;
        this.rowPositions = rowPositions;
        this.solverMatrix = solverMatrix;
        this.solverElementIndexes = solverElementIndexes;
        if (rowPositions == null) {
            displacedColumns = findDisplaced(columnPositions);
            buffer = new double[displacedColumns.length];
        } else {
            displacedColumns = null;
            buffer = new double[columnPositions.length];
        }
    }

    private static int[] findDisplaced(int[] positions) {
        int count = 0;
        for (int i = 0; i < positions.length; i++) {
            if (positions[i] != i) {
                count++;
            }
        }
        int[] displaced = new int[count];
        int j = 0;
        for (int i = 0; i < positions.length; i++) {
            if (positions[i] != i) {
                displaced[j++] = i;
            }
        }
        return displaced;
    }

    /**
     * Compute the pairing of the current structure of an equation system and the corresponding solver layout.
     *
     * @param equationSystem the equation system, whose index gives the column and row of each equation and variable
     * @param entries the Jacobian entries, as emitted by the equations; only the entries with at least one active term
     *                are structurally present for the pairing
     * @param matrixFactory factory of the solver matrix
     * @return the layout, or null if the solver can use the model matrix as it is: non square or empty system, no
     * accepted pair, or a layout equal to the identity on a matrix whose rows are already sorted (except for the block
     * LU solver, which gets the blocks of the model through the layout)
     */
    static <V extends Enum<V> & Quantity, E extends Enum<E> & Quantity> JacobianSolverLayout create(EquationSystem<V, E> equationSystem,
                                                                                                    JacobianEntries entries,
                                                                                                    MatrixFactory matrixFactory) {
        return create(equationSystem, entries, matrixFactory, null);
    }

    /**
     * Same as {@link #create(EquationSystem, JacobianEntries, MatrixFactory)}, but returns {@code reusableLayout} itself,
     * without building a solver matrix, if it is the layout that would be built: a layout built for the same entries
     * (same rows in the same columns, in the same order), with the same pairing.
     *
     * @param reusableLayout a layout built for entries with the same rows in the same columns, in the same order, or null
     */
    static <V extends Enum<V> & Quantity, E extends Enum<E> & Quantity> JacobianSolverLayout create(EquationSystem<V, E> equationSystem,
                                                                                                    JacobianEntries entries,
                                                                                                    MatrixFactory matrixFactory,
                                                                                                    JacobianSolverLayout reusableLayout) {
        EquationSystemIndex<V, E> index = equationSystem.getIndex();
        int n = index.getColumnCount();
        if (n == 0 || index.getRowCount() != n || entries.getColumnCount() != n) {
            return null;
        }

        JacobianPairing<V, E> pairing = createPairing(index, entries);
        pairing.compute(equationSystem.getVariablePairing());
        if (pairing.getPairCount() == 0) {
            return null;
        }

        int[] columnPositions = new int[n];
        int[] rowPositions = new int[n];
        computePositions(pairing, columnPositions, rowPositions);
        boolean identityColumns = isIdentity(columnPositions);
        boolean identityRows = isIdentity(rowPositions);
        if (identityColumns && identityRows && entries.hasSortedRows() && !(matrixFactory instanceof BlockLuMatrixFactory)) {
            // the model matrix is the solver matrix; a block LU solver matrix is built anyway, for its block structure
            return null;
        }
        if (reusableLayout != null && reusableLayout.hasLayout(pairing, columnPositions, identityRows ? null : rowPositions)) {
            return reusableLayout;
        }

        int entryCount = entries.getCount();
        int[] solverElementIndexes = new int[entryCount];
        Matrix solverMatrix;
        if (matrixFactory instanceof BlockLuMatrixFactory blockLuMatrixFactory) {
            BlockStructure blocks = createBlockStructure(index, equationSystem.getVariablePairing(), pairing.getPairCount(), rowPositions);
            solverMatrix = createBlockLuMatrix(blockLuMatrixFactory, entries, rowPositions, columnPositions, blocks, solverElementIndexes);
        } else if (identityRows && entries.hasSortedRows()) {
            solverMatrix = matrixFactory.create(n, n, entryCount);
            // usual case of a full pairing: only the columns move, and the rows of each column are already sorted
            int[] columnStart = entries.getColumnStart();
            int[] columnAtPosition = new int[n];
            for (int column = 0; column < n; column++) {
                columnAtPosition[columnPositions[column]] = column;
            }
            for (int position = 0; position < n; position++) {
                int column = columnAtPosition[position];
                for (int entry = columnStart[column]; entry < columnStart[column + 1]; entry++) {
                    solverElementIndexes[entry] = solverMatrix.addAndGetIndex(entries.getRow(entry), position, entries.getValue(entry));
                }
            }
        } else {
            solverMatrix = matrixFactory.create(n, n, entryCount);
            int[] solverColumnStart = new int[n + 1];
            int[] solverOrder = sortEntries(entries, rowPositions, columnPositions, solverColumnStart);
            for (int column = 0; column < n; column++) {
                for (int i = solverColumnStart[column]; i < solverColumnStart[column + 1]; i++) {
                    int entry = solverOrder[i];
                    // duplicated (row, column) entries are adjacent here and merged by the matrix
                    solverElementIndexes[entry] = solverMatrix.addAndGetIndex(rowPositions[entries.getRow(entry)], column, entries.getValue(entry));
                }
            }
        }
        return new JacobianSolverLayout(pairing.getPairCount(), pairing.getCompletedColumns(), columnPositions, identityRows ? null : rowPositions,
                solverMatrix, solverElementIndexes);
    }

    /**
     * Block LU solver matrix, built at once from arrays rather than entry by entry: the same entries in the same order
     * as {@link Matrix#addAndGetIndex} calls in solver column order would give (rows sorted in each column, repeated
     * entries merged), so that the matrix, and the element index of each Jacobian entry, do not depend on how it is
     * built.
     */
    private static Matrix createBlockLuMatrix(BlockLuMatrixFactory factory, JacobianEntries entries, int[] rowPositions,
                                              int[] columnPositions, BlockStructure blocks, int[] solverElementIndexes) {
        int n = columnPositions.length;
        int[] solverColumnStart = new int[n + 1];
        int[] solverOrder = sortEntries(entries, rowPositions, columnPositions, solverColumnStart);
        int[] columnStart = new int[n + 1];
        int[] rowIndices = new int[solverOrder.length];
        double[] values = new double[solverOrder.length];
        int count = 0;
        for (int column = 0; column < n; column++) {
            columnStart[column] = count;
            for (int i = solverColumnStart[column]; i < solverColumnStart[column + 1]; i++) {
                int entry = solverOrder[i];
                int row = rowPositions[entries.getRow(entry)];
                if (count > columnStart[column] && rowIndices[count - 1] == row) {
                    // repeated (row, column) entries are adjacent here: merged
                    values[count - 1] += entries.getValue(entry);
                } else {
                    rowIndices[count] = row;
                    values[count++] = entries.getValue(entry);
                }
                solverElementIndexes[entry] = count - 1;
            }
        }
        columnStart[n] = count;
        return factory.create(columnStart, rowIndices, values, blocks);
    }

    /**
     * Pairing and blocks of the solver matrix: each pair on the diagonal, unpaired columns (the last ones) left to the
     * solver, and the block of each pair given by the variable of its row (see
     * {@link EquationVariablePairing#getBlockGroup}), so that the two pairs of a bus form one block whatever its
     * equations. Blocks are numbered in solver position order.
     */
    private static <V extends Enum<V> & Quantity, E extends Enum<E> & Quantity> BlockStructure createBlockStructure(EquationSystemIndex<V, E> index,
                                                                                                                 EquationVariablePairing<V, E> variablePairing,
                                                                                                                 int pairCount, int[] rowPositions) {
        int n = rowPositions.length;
        final long noKey = -1;
        long[] keyAtPosition = new long[n];
        Arrays.fill(keyAtPosition, noKey);
        if (variablePairing != null) {
            for (Variable<V> variable : index.getSortedVariablesToFind()) {
                int position = rowPositions[variable.getRow()];
                int group = variablePairing.getBlockGroup(variable.getType());
                if (position < pairCount && group >= 0) {
                    keyAtPosition[position] = ((long) group << 32) | (variable.getElementNum() & 0xFFFFFFFFL);
                }
            }
        }
        int[] pairedRow = new int[n];
        int[] blockOfColumn = new int[n];
        TLongIntHashMap blockByKey = new TLongIntHashMap(n, 0.5f, noKey, -1);
        int blockCount = 0;
        for (int position = 0; position < n; position++) {
            pairedRow[position] = position < pairCount ? position : -1;
            long key = keyAtPosition[position];
            int block = key == noKey ? -1 : blockByKey.get(key);
            if (block == -1) {
                block = blockCount++;
                if (key != noKey) {
                    blockByKey.put(key, block);
                }
            }
            blockOfColumn[position] = block;
        }
        return BlockStructure.of(pairedRow, blockOfColumn);
    }

    /**
     * @return true if this layout has the given pairs and positions (the solver matrix then only depends on the entries)
     */
    private boolean hasLayout(JacobianPairing<?, ?> pairing, int[] otherColumnPositions, int[] otherRowPositions) {
        return pairCount == pairing.getPairCount()
                && Arrays.equals(completedColumns, pairing.getCompletedColumns())
                && Arrays.equals(columnPositions, otherColumnPositions)
                && Arrays.equals(rowPositions, otherRowPositions);
    }

    private static <V extends Enum<V> & Quantity, E extends Enum<E> & Quantity> JacobianPairing<V, E> createPairing(EquationSystemIndex<V, E> index,
                                                                                                                  JacobianEntries entries) {
        int n = index.getColumnCount();
        List<E> columnTypes = new ArrayList<>(Collections.nCopies(n, null));
        int[] columnElementNums = new int[n];
        for (SingleEquation<V, E> equation : index.getSortedSingleEquationsToSolve()) {
            columnTypes.set(equation.getColumn(), equation.getType());
            columnElementNums[equation.getColumn()] = equation.getElementNum();
        }
        for (EquationArray<V, E> equationArray : index.getSortedEquationArraysToSolve()) {
            for (int elementNum = 0; elementNum < equationArray.getElementCount(); elementNum++) {
                if (equationArray.isElementActive(elementNum)) {
                    int column = equationArray.getElementNumToColumn(elementNum);
                    columnTypes.set(column, equationArray.getType());
                    columnElementNums[column] = elementNum;
                }
            }
        }
        List<V> rowTypes = new ArrayList<>(Collections.nCopies(n, null));
        int[] rowElementNums = new int[n];
        for (Variable<V> variable : index.getSortedVariablesToFind()) {
            rowTypes.set(variable.getRow(), variable.getType());
            rowElementNums[variable.getRow()] = variable.getElementNum();
        }

        // structure of the pairing: rows of the entries with an active term, sorted and unique in each column
        int[] columnStart = entries.getColumnStart();
        if (entries.hasSortedRows() && entries.isAllActive()) {
            return new JacobianPairing<>(columnTypes, columnElementNums, rowTypes, rowElementNums, columnStart, entries.getRows(), entries);
        }
        int[] structureColumnStart = new int[n + 1];
        int[] structureRows = new int[entries.getCount()];
        int count = 0;
        for (int column = 0; column < n; column++) {
            structureColumnStart[column] = count;
            for (int entry = columnStart[column]; entry < columnStart[column + 1]; entry++) {
                if (entries.hasActiveTerm(entry)) {
                    structureRows[count++] = entries.getRow(entry);
                }
            }
            if (!entries.hasSortedRows()) {
                count = sortUnique(structureRows, structureColumnStart[column], count);
            }
        }
        structureColumnStart[n] = count;
        return new JacobianPairing<>(columnTypes, columnElementNums, rowTypes, rowElementNums, structureColumnStart,
                Arrays.copyOf(structureRows, count), entries);
    }

    /**
     * Sort a range of values and remove duplicates.
     *
     * @return the new end of the range
     */
    private static int sortUnique(int[] values, int start, int end) {
        Arrays.sort(values, start, end);
        int newEnd = start;
        for (int i = start; i < end; i++) {
            if (newEnd == start || values[newEnd - 1] != values[i]) {
                values[newEnd++] = values[i];
            }
        }
        return newEnd;
    }

    private static boolean isIdentity(int[] positions) {
        for (int i = 0; i < positions.length; i++) {
            if (positions[i] != i) {
                return false;
            }
        }
        return true;
    }

    /**
     * Paired items first, ordered by variable row, then unpaired columns in column order and unpaired rows in row
     * order.
     */
    private static void computePositions(JacobianPairing<?, ?> pairing, int[] columnPositions, int[] rowPositions) {
        int n = columnPositions.length;
        int position = 0;
        for (int row = 0; row < n; row++) {
            int column = pairing.getPairedColumn(row);
            if (column != -1) {
                rowPositions[row] = position;
                columnPositions[column] = position;
                position++;
            }
        }
        int columnPosition = position;
        for (int column = 0; column < n; column++) {
            if (pairing.getPairedRow(column) == -1) {
                columnPositions[column] = columnPosition++;
            }
        }
        int rowPosition = position;
        for (int row = 0; row < n; row++) {
            if (pairing.getPairedColumn(row) == -1) {
                rowPositions[row] = rowPosition++;
            }
        }
    }

    /**
     * Sort entries by permuted column (counting sort), then by permuted row within each column (stable insertion
     * sort, keeping the emission order of duplicates). Insertion sort is linear here in the usual case: model rows are
     * sorted in each column and the row permutation keeps the order of the paired rows, so only unpaired rows move.
     *
     * @return the entry numbers in sorted order, and the start of each column in {@code solverColumnStart}
     */
    private static int[] sortEntries(JacobianEntries entries, int[] rowPositions, int[] columnPositions, int[] solverColumnStart) {
        int n = solverColumnStart.length - 1;
        int[] columnStart = entries.getColumnStart();
        for (int column = 0; column < n; column++) {
            solverColumnStart[columnPositions[column] + 1] = columnStart[column + 1] - columnStart[column];
        }
        for (int position = 0; position < n; position++) {
            solverColumnStart[position + 1] += solverColumnStart[position];
        }
        int[] order = new int[entries.getCount()];
        for (int column = 0; column < n; column++) {
            int start = solverColumnStart[columnPositions[column]];
            int end = start;
            for (int entry = columnStart[column]; entry < columnStart[column + 1]; entry++) {
                int rowPosition = rowPositions[entries.getRow(entry)];
                int i = end++;
                while (i > start && rowPositions[entries.getRow(order[i - 1])] > rowPosition) {
                    order[i] = order[i - 1];
                    i--;
                }
                order[i] = entry;
            }
        }
        return order;
    }

    Matrix getSolverMatrix() {
        return solverMatrix;
    }

    /**
     * @return the element index in the solver matrix of a Jacobian entry
     */
    int getSolverElementIndex(int entry) {
        return solverElementIndexes[entry];
    }

    /**
     * Add a value to the solver matrix element of a Jacobian entry.
     */
    void addValue(int entry, double value) {
        solverMatrix.addAtIndex(solverElementIndexes[entry], value);
    }

    private static void scatter(double[] b, int[] positions, double[] buffer) {
        for (int i = 0; i < b.length; i++) {
            buffer[positions[i]] = b[i];
        }
    }

    private static void gather(double[] buffer, int[] positions, double[] b) {
        for (int i = 0; i < b.length; i++) {
            b[i] = buffer[positions[i]];
        }
    }

    /**
     * Scatter the displaced columns in place: {@code b[columnPositions[c]] = b[c]}. A permutation maps its displaced
     * items onto displaced items, so every value is read (into the buffer) before its position is overwritten.
     */
    private void scatterDisplaced(double[] b) {
        for (int k = 0; k < displacedColumns.length; k++) {
            buffer[k] = b[displacedColumns[k]];
        }
        for (int k = 0; k < displacedColumns.length; k++) {
            b[columnPositions[displacedColumns[k]]] = buffer[k];
        }
    }

    /**
     * Gather the displaced columns in place: {@code b[c] = b[columnPositions[c]]}.
     */
    private void gatherDisplaced(double[] b) {
        for (int k = 0; k < displacedColumns.length; k++) {
            buffer[k] = b[columnPositions[displacedColumns[k]]];
        }
        for (int k = 0; k < displacedColumns.length; k++) {
            b[displacedColumns[k]] = buffer[k];
        }
    }

    private int[] rowPositionsOrIdentity() {
        if (rowPositions != null) {
            return rowPositions;
        }
        int[] identity = new int[columnPositions.length];
        Arrays.setAll(identity, i -> i);
        return identity;
    }

    /**
     * Solve {@code A^T x = b} in place, b indexed by model column and x by model row.
     */
    void solveTransposed(LUDecomposition lu, double[] b) {
        checkSize(b.length);
        if (rowPositions == null) {
            scatterDisplaced(b);
            lu.solveTransposed(b);
        } else {
            scatter(b, columnPositions, buffer);
            lu.solveTransposed(buffer);
            gather(buffer, rowPositions, b);
        }
    }

    /**
     * Solve {@code A x = b} in place, b indexed by model row and x by model column.
     */
    void solve(LUDecomposition lu, double[] b) {
        checkSize(b.length);
        if (rowPositions == null) {
            lu.solve(b);
            gatherDisplaced(b);
        } else {
            scatter(b, rowPositions, buffer);
            lu.solve(buffer);
            gather(buffer, columnPositions, b);
        }
    }

    /**
     * Solve {@code A^T X = B} in place, for each column of B. Columns are permuted in place, one at a time, through
     * the buffer of the layout (n-sized, or sized as the displaced columns if the row permutation is the identity): no
     * copy of B, which can be large in sensitivity analysis.
     */
    void solveTransposed(LUDecomposition lu, DenseMatrix b) {
        checkSize(b.getRowCount());
        if (rowPositions == null) {
            permuteDisplacedRows(b, true);
            lu.solveTransposed(b);
        } else {
            permuteRows(b, columnPositions, true);
            lu.solveTransposed(b);
            permuteRows(b, rowPositions, false);
        }
    }

    /**
     * Solve {@code A X = B} in place, for each column of B.
     */
    void solve(LUDecomposition lu, DenseMatrix b) {
        checkSize(b.getRowCount());
        if (rowPositions == null) {
            lu.solve(b);
            permuteDisplacedRows(b, false);
        } else {
            permuteRows(b, rowPositions, true);
            lu.solve(b);
            permuteRows(b, columnPositions, false);
        }
    }

    /**
     * Permute the rows of each column of b: scatter ({@code b[positions[i]] = b[i]}) or gather
     * ({@code b[i] = b[positions[i]]}).
     * <p>
     * DenseMatrix gives no public bulk access to its columns: each element of b is read once and written once, through
     * the n-sized buffer.
     */
    private void permuteRows(DenseMatrix b, int[] positions, boolean scatter) {
        int n = positions.length;
        for (int j = 0; j < b.getColumnCount(); j++) {
            if (scatter) {
                for (int i = 0; i < n; i++) {
                    buffer[positions[i]] = b.get(i, j);
                }
            } else {
                for (int i = 0; i < n; i++) {
                    buffer[i] = b.get(positions[i], j);
                }
            }
            for (int i = 0; i < n; i++) {
                b.set(i, j, buffer[i]);
            }
        }
    }

    /**
     * Permute the displaced rows of each column of b in place, see {@link #scatterDisplaced} and
     * {@link #gatherDisplaced}: only the displaced elements are read and written.
     */
    private void permuteDisplacedRows(DenseMatrix b, boolean scatter) {
        for (int j = 0; j < b.getColumnCount(); j++) {
            for (int k = 0; k < displacedColumns.length; k++) {
                int c = displacedColumns[k];
                buffer[k] = b.get(scatter ? c : columnPositions[c], j);
            }
            for (int k = 0; k < displacedColumns.length; k++) {
                int c = displacedColumns[k];
                b.set(scatter ? columnPositions[c] : c, j, buffer[k]);
            }
        }
    }

    private void checkSize(int size) {
        if (size != columnPositions.length) {
            throw new MatrixException("Right-hand side size (" + size + ") differs from the system size ("
                    + columnPositions.length + ")");
        }
    }

    /**
     * @return the number of pairs, which take the first positions of the solver matrix
     */
    int getPairCount() {
        return pairCount;
    }

    /**
     * @return the model columns paired by the structural completion (augmenting paths), in increasing order: not a
     * copy, must not be modified
     */
    int[] getCompletedColumns() {
        return completedColumns;
    }

    int[] getColumnPositions() {
        return columnPositions;
    }

    int[] getRowPositions() {
        return rowPositionsOrIdentity();
    }

    /**
     * @return the solver position of each model row, or null if the row permutation is the identity: not a copy, must
     * not be modified
     */
    int[] getRowPositionsOrNull() {
        return rowPositions;
    }
}
