/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.util.lu;

import com.powsybl.math.matrix.AbstractMatrix;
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
 * Operations that Open Load Flow does not use on its Jacobians ({@link #times}, {@link #add(Matrix, double, double)})
 * go through a {@link SparseMatrix} conversion.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public final class BlockLuMatrix extends AbstractMatrix {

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

    @Override
    public int getValueCount() {
        return valueCount;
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

    @Override
    public Matrix times(Matrix other, double scalar) {
        return toSparse().times(Objects.requireNonNull(other).toSparse(), scalar).to(new BlockLuMatrixFactory(options));
    }

    @Override
    public Matrix add(Matrix other, double alpha, double beta) {
        return toSparse().add(Objects.requireNonNull(other).toSparse(), alpha, beta).to(new BlockLuMatrixFactory(options));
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

    @Override
    public void print(PrintStream out, List<String> rowNames, List<String> columnNames, PrintConfig config) {
        toSparse().print(out, rowNames, columnNames, config);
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
