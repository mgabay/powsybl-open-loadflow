/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.util.lu;

import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.LUDecomposition;
import com.powsybl.math.matrix.Matrix;
import com.powsybl.math.matrix.MatrixException;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.PrintConfig;
import com.powsybl.math.matrix.SparseMatrix;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.lu.BlockStructure;
import com.powsybl.openloadflow.lu.CscPattern;
import com.powsybl.openloadflow.lu.LuOptions;

import java.io.PrintStream;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;

/**
 * Sparse matrix in compressed sparse column form whose LU decomposition is the pure Java block LU solver of
 * {@link com.powsybl.openloadflow.lu}. Created by {@link BlockLuMatrixFactory}.
 * <p>
 * Filling follows the contract of {@link SparseMatrix}, so that any code filling a matrix through {@link Matrix}
 * works unchanged:
 * <ul>
 *     <li>columns are filled in non-decreasing order; within a column, rows are in any order;</li>
 *     <li>{@link #set} always appends an entry; {@link #add} adds to the last entry if it has the same row in the same
 *     column, and appends one otherwise; duplicated entries are summed by the decomposition;</li>
 *     <li>{@link #addAndGetIndex} returns the index of the entry in entry order, for later updates through
 *     {@link #setAtIndex}, {@link #addAtIndex} and their quick variants;</li>
 *     <li>no entry can be added after {@link #decomposeLU()} without making the decomposition invalid
 *     ({@link LUDecomposition#update(boolean)} then throws {@link MatrixException}).</li>
 * </ul>
 * It implements {@link Matrix} directly rather than extending the matrices of powsybl-core
 * ({@code AbstractMatrix}), whose initialization loads the native library of the KLU solver: creating, filling,
 * multiplying, adding, printing and decomposing it never load that library. Only the conversions to the other matrix
 * implementations ({@link #toDense()}, {@link #toSparse()}, {@link #to}, {@link #copy}) create matrices that do.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public final class BlockLuMatrix implements Matrix {

    private final int rowCount;

    private final int columnCount;

    private final LuOptions options;

    /** Start of each column in entry order, valid up to {@link #currentColumn} (later columns start at {@link #valueCount}). */
    private final int[] columnStart;

    private int[] rowIndices;

    private double[] values;

    private int valueCount;

    /** Last column an entry was added to, -1 before the first entry. */
    private int currentColumn = -1;

    /** Pairing and blocks of the columns given by the creator of the matrix, or null (see {@link #getBlockStructure()}). */
    private final BlockStructure blockStructure;

    private final class BlockLuElement implements Element {

        private final int index;

        private BlockLuElement(int index) {
            this.index = index;
        }

        @Override
        public void set(double value) {
            values[index] = value;
        }

        @Override
        public void add(double value) {
            values[index] += value;
        }
    }

    BlockLuMatrix(int rowCount, int columnCount, int estimatedValueCount, LuOptions options) {
        if (rowCount < 1) {
            throw new MatrixException("row count has to be strictly positive");
        }
        if (columnCount < 1) {
            throw new MatrixException("column count has to be strictly positive");
        }
        this.rowCount = rowCount;
        this.columnCount = columnCount;
        this.options = Objects.requireNonNull(options);
        columnStart = new int[columnCount + 1];
        int capacity = Math.max(estimatedValueCount, 4);
        rowIndices = new int[capacity];
        values = new double[capacity];
        blockStructure = null;
    }

    /**
     * A square matrix built at once from compressed sparse column arrays, which it keeps without copy, with the
     * pairing and blocks of its columns (see {@link BlockLuMatrixFactory#create(int[], int[], double[], BlockStructure)}).
     * It is complete: entries may still be appended to its last column, as to any matrix filled up to its last column,
     * but it is not meant to be extended entry by entry.
     */
    BlockLuMatrix(int[] columnStart, int[] rowIndices, double[] values, BlockStructure blockStructure, LuOptions options) {
        this.blockStructure = Objects.requireNonNull(blockStructure);
        this.options = Objects.requireNonNull(options);
        int n = blockStructure.size();
        if (n < 1) {
            throw new MatrixException("row count has to be strictly positive");
        }
        if (columnStart.length != n + 1 || columnStart[0] != 0) {
            throw new MatrixException("Column starts of length " + columnStart.length + " for a matrix of order " + n);
        }
        int count = columnStart[n];
        if (rowIndices.length < count || values.length < count) {
            throw new MatrixException("Row index or value array shorter than the " + count + " entries");
        }
        for (int j = 0; j < n; j++) {
            if (columnStart[j + 1] < columnStart[j]) {
                throw new MatrixException("Decreasing column starts at column " + j);
            }
        }
        for (int e = 0; e < count; e++) {
            if (rowIndices[e] < 0 || rowIndices[e] >= n) {
                throw new MatrixException("Row index out of bounds: " + rowIndices[e]);
            }
        }
        rowCount = n;
        columnCount = n;
        this.columnStart = columnStart;
        this.rowIndices = rowIndices;
        this.values = values;
        valueCount = count;
        currentColumn = n - 1;
    }

    @Override
    public int getRowCount() {
        return rowCount;
    }

    @Override
    public int getColumnCount() {
        return columnCount;
    }

    /**
     * Returns the number of entries added so far (duplicates included).
     */
    public int getValueCount() {
        return valueCount;
    }

    private void checkBounds(int i, int j) {
        if (i < 0 || i >= rowCount) {
            throw new MatrixException("Row index out of bound [0, " + (rowCount - 1) + "]");
        }
        if (j < 0 || j >= columnCount) {
            throw new MatrixException("Column index out of bound [0, " + (columnCount - 1) + "]");
        }
    }

    LuOptions getOptions() {
        return options;
    }

    /**
     * Returns the pairing and blocks of the columns given by the creator of the matrix, which the decomposition uses
     * instead of finding its own (see {@link BlockLuDecomposition}), or null if none was given.
     */
    public BlockStructure getBlockStructure() {
        return blockStructure;
    }

    /**
     * Returns the value array in entry order (only the first {@link #getValueCount()} values are meaningful). The
     * decomposition reads it directly, without copy.
     */
    double[] getValues() {
        return values;
    }

    private int start(int column) {
        return column <= currentColumn ? columnStart[column] : valueCount;
    }

    private int end(int column) {
        return column < currentColumn ? columnStart[column + 1] : valueCount;
    }

    /**
     * Returns the pattern of the entries added so far (a copy, square matrices only).
     */
    CscPattern toPattern() {
        int[] starts = new int[columnCount + 1];
        for (int j = 0; j <= columnCount; j++) {
            starts[j] = j < columnCount ? start(j) : valueCount;
        }
        return new CscPattern(columnCount, starts, rowIndices);
    }

    /**
     * Moves to column {@code j} for a new entry.
     *
     * @return true if column {@code j} is the column of the previous entry
     */
    private boolean moveToColumn(int i, int j) {
        checkBounds(i, j);
        if (j < currentColumn) {
            throw new MatrixException("Columns have to be filled in the right order");
        }
        if (j == currentColumn) {
            return true;
        }
        for (int k = currentColumn + 1; k <= j; k++) {
            columnStart[k] = valueCount;
        }
        currentColumn = j;
        return false;
    }

    private int append(int i, double value) {
        if (valueCount == values.length) {
            int capacity = Math.max(2 * valueCount, 4);
            rowIndices = Arrays.copyOf(rowIndices, capacity);
            values = Arrays.copyOf(values, capacity);
        }
        rowIndices[valueCount] = i;
        values[valueCount] = value;
        return valueCount++;
    }

    @Override
    public void set(int i, int j, double value) {
        moveToColumn(i, j);
        append(i, value);
    }

    @Override
    public void add(int i, int j, double value) {
        addAndGetIndex(i, j, value);
    }

    @Override
    public Element addAndGetElement(int i, int j, double value) {
        return new BlockLuElement(addAndGetIndex(i, j, value));
    }

    @Override
    public int addAndGetIndex(int i, int j, double value) {
        // in the column of the previous entry, the last entry belongs to column j
        boolean sameColumn = moveToColumn(i, j);
        int last = valueCount - 1;
        if (sameColumn && rowIndices[last] == i) {
            values[last] += value;
            return last;
        }
        return append(i, value);
    }

    private void checkElementIndex(int index) {
        if (index < 0 || index >= valueCount) {
            throw new MatrixException("Element index out of bound [0, " + (valueCount - 1) + "]");
        }
    }

    @Override
    public void setAtIndex(int index, double value) {
        checkElementIndex(index);
        values[index] = value;
    }

    @Override
    public void setQuickAtIndex(int index, double value) {
        values[index] = value;
    }

    @Override
    public void addAtIndex(int index, double value) {
        checkElementIndex(index);
        values[index] += value;
    }

    @Override
    public void addQuickAtIndex(int index, double value) {
        values[index] += value;
    }

    @Override
    public void reset() {
        Arrays.fill(values, 0, valueCount, 0d);
    }

    /**
     * {@inheritDoc}
     * <p>
     * Analyses the pattern and factorizes the current values (see {@link BlockLuDecomposition}).
     *
     * @throws MatrixException if the matrix is not square, or is structurally or numerically singular, or has a
     *                         non-finite value
     */
    @Override
    public LUDecomposition decomposeLU() {
        return new BlockLuDecomposition(this);
    }

    /**
     * {@inheritDoc}
     * <p>
     * Returns a block LU matrix (with the options of this one), column by column: the entries of column {@code j} of
     * the product are the rows reached by the columns of this matrix that column {@code j} of {@code other} selects,
     * in the order they are first reached.
     *
     * @throws MatrixException if the row count of {@code other} is not the column count of this matrix
     */
    @Override
    public Matrix times(Matrix other, double scalar) {
        Objects.requireNonNull(other);
        if (other.getRowCount() != columnCount) {
            throw new MatrixException("Matrix product of a " + rowCount + "x" + columnCount + " matrix by a "
                    + other.getRowCount() + "x" + other.getColumnCount() + " matrix");
        }
        BlockLuMatrix result = new BlockLuMatrix(rowCount, other.getColumnCount(), valueCount, options);
        ColumnAccumulator accumulator = new ColumnAccumulator(rowCount);
        for (int j = 0; j < other.getColumnCount(); j++) {
            // each entry (k, j) of other selects column k of this matrix
            other.iterateNonZeroValueOfColumn(j, (k, ignoredColumn, value) -> {
                for (int e = start(k); e < end(k); e++) {
                    accumulator.add(rowIndices[e], scalar * value * values[e]);
                }
            });
            accumulator.flushInto(result, j);
        }
        return result;
    }

    /**
     * {@inheritDoc}
     * <p>
     * Returns a block LU matrix (with the options of this one) whose column {@code j} has the rows of column {@code j}
     * of this matrix, then those of {@code other} not in it, in the order they first appear.
     *
     * @throws MatrixException if the matrices do not have the same dimensions
     */
    @Override
    public Matrix add(Matrix other, double alpha, double beta) {
        Objects.requireNonNull(other);
        if (other.getRowCount() != rowCount || other.getColumnCount() != columnCount) {
            throw new MatrixException("Sum of a " + rowCount + "x" + columnCount + " matrix and a "
                    + other.getRowCount() + "x" + other.getColumnCount() + " matrix");
        }
        BlockLuMatrix result = new BlockLuMatrix(rowCount, columnCount, valueCount, options);
        ColumnAccumulator accumulator = new ColumnAccumulator(rowCount);
        for (int j = 0; j < columnCount; j++) {
            for (int e = start(j); e < end(j); e++) {
                accumulator.add(rowIndices[e], alpha * values[e]);
            }
            other.iterateNonZeroValueOfColumn(j, (i, ignoredColumn, value) -> accumulator.add(i, beta * value));
            accumulator.flushInto(result, j);
        }
        return result;
    }

    @Override
    public Matrix add(Matrix other) {
        return add(other, 1d, 1d);
    }

    @Override
    public Matrix times(Matrix other) {
        return times(other, 1d);
    }

    /** Sums of the values of one column by row, in the order the rows are first added. */
    private static final class ColumnAccumulator {

        private final double[] sums;

        private final boolean[] used;

        private final int[] rows;

        private int count;

        private ColumnAccumulator(int rowCount) {
            sums = new double[rowCount];
            used = new boolean[rowCount];
            rows = new int[rowCount];
        }

        private void add(int row, double value) {
            if (!used[row]) {
                used[row] = true;
                rows[count++] = row;
            }
            sums[row] += value;
        }

        /** Appends the sums to column {@code j} of {@code matrix} and clears them. */
        private void flushInto(BlockLuMatrix matrix, int j) {
            for (int k = 0; k < count; k++) {
                int row = rows[k];
                matrix.set(row, j, sums[row]);
                sums[row] = 0;
                used[row] = false;
            }
            count = 0;
        }
    }

    @Override
    public void iterateNonZeroValue(ElementHandler handler) {
        for (int j = 0; j < columnCount; j++) {
            iterateNonZeroValueOfColumn(j, handler);
        }
    }

    @Override
    public void iterateNonZeroValueOfColumn(int j, ElementHandler handler) {
        for (int e = start(j); e < end(j); e++) {
            handler.onElement(rowIndices[e], j, values[e]);
        }
    }

    @Override
    public DenseMatrix toDense() {
        return (DenseMatrix) to(new DenseMatrixFactory());
    }

    @Override
    public SparseMatrix toSparse() {
        return (SparseMatrix) to(new SparseMatrixFactory());
    }

    @Override
    public Matrix to(MatrixFactory factory) {
        Objects.requireNonNull(factory);
        if (factory instanceof BlockLuMatrixFactory) {
            return this;
        }
        return copy(factory);
    }

    /**
     * {@inheritDoc}
     * <p>
     * Duplicated entries of a column are summed into one entry (at the place of the first one), so that the copy
     * represents the same matrix whatever the target implementation: {@link Matrix#set} overwrites in a dense matrix.
     * Without duplicates, the entries are copied in the same order, explicit zeros included.
     */
    @Override
    public Matrix copy(MatrixFactory factory) {
        Objects.requireNonNull(factory);
        Matrix matrix = factory.create(rowCount, columnCount, valueCount);
        int[] position = new int[rowCount];
        Arrays.fill(position, -1);
        int[] columnRows = new int[rowCount];
        double[] columnValues = new double[rowCount];
        for (int j = 0; j < columnCount; j++) {
            int count = 0;
            for (int e = start(j); e < end(j); e++) {
                int i = rowIndices[e];
                if (position[i] < 0) {
                    position[i] = count;
                    columnRows[count] = i;
                    columnValues[count++] = values[e];
                } else {
                    columnValues[position[i]] += values[e];
                }
            }
            for (int k = 0; k < count; k++) {
                matrix.set(columnRows[k], j, columnValues[k]);
                position[columnRows[k]] = -1;
            }
        }
        return matrix;
    }

    @Override
    public BlockLuMatrix transpose() {
        // counting sort of the entries by row: the rows of the transposed matrix come out in increasing order
        int[] count = new int[rowCount + 1];
        for (int e = 0; e < valueCount; e++) {
            count[rowIndices[e] + 1]++;
        }
        for (int i = 0; i < rowCount; i++) {
            count[i + 1] += count[i];
        }
        int[] transposedRows = new int[valueCount];
        double[] transposedValues = new double[valueCount];
        for (int j = 0; j < columnCount; j++) {
            for (int e = start(j); e < end(j); e++) {
                int p = count[rowIndices[e]]++;
                transposedRows[p] = j;
                transposedValues[p] = values[e];
            }
        }
        BlockLuMatrix transposed = new BlockLuMatrix(columnCount, rowCount, valueCount, options);
        int e = 0;
        for (int i = 0; i < rowCount; i++) {
            for (; e < count[i]; e++) {
                transposed.set(transposedRows[e], i, transposedValues[e]);
            }
        }
        return transposed;
    }

    /**
     * {@inheritDoc}
     * <p>
     * Prints the compressed sparse column arrays, one per line ({@code rowCount}, {@code columnCount},
     * {@code columnStart}, {@code rowIndices}, {@code values}, as lists {@code [a, b]}), a layout similar to the one of
     * {@link SparseMatrix} but not identical. The row and column names are not used.
     */
    @Override
    public void print(PrintStream out, List<String> rowNames, List<String> columnNames, PrintConfig config) {
        out.println("rowCount=" + rowCount);
        out.println("columnCount=" + columnCount);
        int[] starts = new int[columnCount + 1];
        for (int j = 0; j <= columnCount; j++) {
            starts[j] = j < columnCount ? start(j) : valueCount;
        }
        out.println("columnStart=" + Arrays.toString(starts));
        out.println("rowIndices=" + Arrays.toString(Arrays.copyOf(rowIndices, valueCount)));
        double[] printed = Arrays.copyOf(values, valueCount);
        PrintConfig.getFormatter(config).ifPresentOrElse(
            format -> out.println("values=" + Arrays.stream(printed).mapToObj(format::format).toList()),
            () -> out.println("values=" + Arrays.toString(printed)));
    }

    @Override
    public void print(PrintStream out) {
        print(out, null, null, PrintConfig.load());
    }

    @Override
    public void print(PrintStream out, List<String> rowNames, List<String> columnNames) {
        print(out, rowNames, columnNames, PrintConfig.load());
    }

    @Override
    public void print(PrintStream out, PrintConfig config) {
        print(out, null, null, config);
    }

    @Override
    public boolean equals(Object obj) {
        if (!(obj instanceof BlockLuMatrix other) || rowCount != other.rowCount || columnCount != other.columnCount
                || valueCount != other.valueCount) {
            return false;
        }
        for (int j = 0; j < columnCount; j++) {
            if (start(j) != other.start(j)) {
                return false;
            }
        }
        return Arrays.equals(rowIndices, 0, valueCount, other.rowIndices, 0, valueCount)
                && Arrays.equals(values, 0, valueCount, other.values, 0, valueCount);
    }

    @Override
    public int hashCode() {
        int hash = 31 * rowCount + columnCount;
        for (int e = 0; e < valueCount; e++) {
            hash = 31 * hash + rowIndices[e];
            hash = 31 * hash + Double.hashCode(values[e]);
        }
        return hash;
    }
}
