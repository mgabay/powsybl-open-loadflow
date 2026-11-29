/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.util.lu;

import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.LUDecomposition;
import com.powsybl.math.matrix.MatrixException;
import com.powsybl.openloadflow.lu.BlockStructure;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Block LU matrices created at once from compressed sparse column arrays with the pairing and blocks of their columns
 * ({@link BlockLuMatrixFactory#create(int[], int[], double[], BlockStructure)}): the arrays are the matrix (element
 * index = position), and the decomposition uses the given blocks.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class BlockLuMatrixFromArraysTest {

    /**
     * Solutions agree with a dense LU with partial pivoting of the same 4x4 matrix (condition number about 30) to a
     * few ulps.
     */
    private static final double TOLERANCE = 1e-14;

    // 4x4 matrix, two 2x2 blocks {0, 1} and {2, 3} paired on the diagonal; the first block has a zero diagonal entry
    // (an in-block pivot swap is needed), column 2 has unsorted rows and a repeated row (4 + 1 at row 2)
    private static final int[] COLUMN_START = {0, 3, 5, 9, 12};
    private static final int[] ROWS = {1, 0, 2, 0, 1, 2, 3, 2, 0, 3, 2, 1};
    private static final double[] VALUES = {2, 0, 0.5, 3, 1, 4, 1, 1, 0.25, 2, -1, 0.1};

    private static BlockStructure blocks() {
        return BlockStructure.of(new int[] {0, 1, 2, 3}, new int[] {0, 0, 1, 1});
    }

    private static BlockLuMatrix create() {
        return new BlockLuMatrixFactory().create(COLUMN_START.clone(), ROWS.clone(), VALUES.clone(), blocks());
    }

    private static DenseMatrix dense(double[] values) {
        DenseMatrix a = new DenseMatrix(4, 4);
        for (int j = 0; j < 4; j++) {
            for (int e = COLUMN_START[j]; e < COLUMN_START[j + 1]; e++) {
                a.add(ROWS[e], j, values[e]);
            }
        }
        return a;
    }

    private static void assertSolves(BlockLuMatrix matrix, LUDecomposition lu, double[] values) {
        try (LUDecomposition reference = dense(values).decomposeLU()) {
            for (boolean transposed : new boolean[] {false, true}) {
                double[] expected = {1, -2, 0.5, 3};
                double[] actual = expected.clone();
                if (transposed) {
                    reference.solveTransposed(expected);
                    lu.solveTransposed(actual);
                } else {
                    reference.solve(expected);
                    lu.solve(actual);
                }
                assertArrayEquals(expected, actual, TOLERANCE);
            }
        }
        assertEquals(12, matrix.getValueCount());
    }

    @Test
    void testDecompositionWithGivenBlocks() {
        BlockLuMatrix matrix = create();
        assertEquals(4, matrix.getRowCount());
        assertEquals(4, matrix.getColumnCount());
        assertNotNull(matrix.getBlockStructure());
        assertEquals(5, matrix.toDense().get(2, 2), 0); // repeated entries are summed
        try (LUDecomposition lu = matrix.decomposeLU()) {
            BlockLuDecomposition decomposition = (BlockLuDecomposition) lu;
            assertFalse(decomposition.isDiagonalPairing());
            assertEquals(2, decomposition.getFactorization().analysis().kernelBlockSize());
            assertEquals(2, decomposition.getFactorization().analysis().blockCount());
            assertEquals(0, decomposition.getFactorization().analysis().paddingCount());
            assertSolves(matrix, lu, VALUES);

            // the element index of an entry is its position in the arrays
            double[] newValues = VALUES.clone();
            newValues[8] = -0.75;
            newValues[11] = 0.3;
            matrix.setAtIndex(8, -0.75);
            matrix.addAtIndex(11, 0.2);
            lu.update(true);
            assertSolves(matrix, lu, newValues);
        }
    }

    /**
     * {@link StructuredLuDecomposition#useMatrix}: another pattern inside the blocks of the analysis is factorized
     * without a new analysis; a pattern outside them is refused, the decomposition keeping its matrix; the analysed
     * matrix can be given back.
     */
    @Test
    void testUseMatrix() {
        BlockLuMatrix matrix = create();
        // column 0 now only has its diagonal block entries (rows 0 and 1, both of the first block): fits
        int[] fittingStart = {0, 2, 4, 8, 11};
        int[] fittingRows = {0, 1, 0, 1, 2, 3, 2, 0, 3, 2, 1};
        double[] fittingValues = {1, 2, 3, 1, 4, 1, 1, 0.25, 2, -1, 0.1};
        BlockLuMatrix fitting = new BlockLuMatrixFactory().create(fittingStart, fittingRows, fittingValues, blocks());
        try (LUDecomposition lu = matrix.decomposeLU()) {
            StructuredLuDecomposition structured = (StructuredLuDecomposition) lu;
            assertTrue(structured.useMatrix(matrix));
            assertTrue(structured.useMatrix(fitting));
            assertThrows(MatrixException.class, () -> lu.solve(new double[4])); // not factorized yet
            lu.update(false);
            try (LUDecomposition reference = fitting.toDense().decomposeLU()) {
                double[] expected = {1, 2, 3, 4};
                double[] actual = expected.clone();
                reference.solve(expected);
                lu.solve(actual);
                assertArrayEquals(expected, actual, TOLERANCE);
            }
            assertTrue(structured.useMatrix(matrix));
            lu.update(true);
            assertSolves(matrix, lu, VALUES);

            assertThrows(MatrixException.class, () -> structured.useMatrix(new DenseMatrix(4, 4)));
            BlockLuMatrix other = new BlockLuMatrixFactory().create(new int[] {0, 1, 2}, new int[] {0, 1}, new double[] {1, 1},
                    BlockStructure.of(new int[] {0, 1}, new int[] {0, 1}));
            assertThrows(MatrixException.class, () -> structured.useMatrix(other));
        }
    }

    /**
     * A pattern linking two blocks that the factors do not link is refused.
     */
    @Test
    void testUseMatrixOutsideTheAnalysis() {
        // three 1x1 blocks, coupling 0-1 only
        BlockStructure blocks = BlockStructure.of(new int[] {0, 1, 2}, new int[] {0, 1, 2});
        BlockLuMatrixFactory factory = new BlockLuMatrixFactory();
        BlockLuMatrix matrix = factory.create(new int[] {0, 2, 4, 5}, new int[] {0, 1, 0, 1, 2}, new double[] {2, 1, 1, 3, 4}, blocks);
        BlockLuMatrix outside = factory.create(new int[] {0, 3, 5, 6}, new int[] {0, 1, 2, 0, 1, 2}, new double[] {2, 1, 1, 1, 3, 4}, blocks);
        try (LUDecomposition lu = matrix.decomposeLU()) {
            StructuredLuDecomposition structured = (StructuredLuDecomposition) lu;
            assertFalse(structured.useMatrix(outside));
            double[] b = {1, 1, 1};
            lu.solve(b); // still the factors of the analysed matrix
            assertEquals(0.25, b[2], 1e-15);
        }
        LUDecomposition closed = matrix.decomposeLU();
        closed.close();
        assertThrows(MatrixException.class, () -> ((StructuredLuDecomposition) closed).useMatrix(matrix));
    }

    /**
     * A given partial pairing that no perfect matching extends (column 0 paired with row 0, the only row of column 1),
     * on a regular matrix: the matrix is paired from its values instead of being reported structurally singular.
     */
    @Test
    void testGivenPairingThatCannotBeCompleted() {
        // [1 1]
        // [1 0]
        BlockLuMatrix matrix = new BlockLuMatrixFactory().create(new int[] {0, 2, 3}, new int[] {0, 1, 0}, new double[] {1, 1, 1},
                BlockStructure.of(new int[] {0, -1}, new int[] {0, 1}));
        try (LUDecomposition lu = matrix.decomposeLU()) {
            double[] b = {3, 2};
            lu.solve(b);
            assertArrayEquals(new double[] {2, 1}, b, 1e-15);
        }
    }

    @Test
    void testInvalidArrays() {
        BlockLuMatrixFactory factory = new BlockLuMatrixFactory();
        BlockStructure blocks = blocks();
        int[] rows = ROWS.clone();
        double[] values = VALUES.clone();
        assertThrows(MatrixException.class, () -> factory.create(new int[] {0, 3, 5, 9}, rows, values, blocks));
        assertThrows(MatrixException.class, () -> factory.create(new int[] {1, 3, 5, 9, 12}, rows, values, blocks));
        assertThrows(MatrixException.class, () -> factory.create(new int[] {0, 5, 3, 9, 12}, rows, values, blocks));
        assertThrows(MatrixException.class, () -> factory.create(new int[] {0, 3, 5, 9, 13}, rows, values, blocks));
        assertThrows(MatrixException.class, () -> factory.create(COLUMN_START, rows, new double[11], blocks));
        int[] outOfBounds = ROWS.clone();
        outOfBounds[3] = 4;
        assertThrows(MatrixException.class, () -> factory.create(COLUMN_START, outOfBounds, values, blocks));
        outOfBounds[3] = -1;
        assertThrows(MatrixException.class, () -> factory.create(COLUMN_START, outOfBounds, values, blocks));
        BlockStructure empty = BlockStructure.none(0);
        assertThrows(MatrixException.class, () -> factory.create(new int[] {0}, new int[0], new double[0], empty));
        assertThrows(NullPointerException.class, () -> factory.create(COLUMN_START, rows, values, null));
    }
}
