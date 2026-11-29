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
import com.powsybl.openloadflow.lu.FactorizationReport;
import com.powsybl.openloadflow.lu.LuFactorization;
import org.junit.jupiter.api.Test;

import java.util.Arrays;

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

    /**
     * Tridiagonal matrix of order n, each unknown its own block, diagonal dominant: 4 on the diagonal, -1 around it.
     */
    private static BlockLuMatrix tridiagonal(int n) {
        int[] columnStart = new int[n + 1];
        int[] rows = new int[3 * n];
        double[] values = new double[3 * n];
        int count = 0;
        for (int j = 0; j < n; j++) {
            columnStart[j] = count;
            for (int i = Math.max(0, j - 1); i <= Math.min(n - 1, j + 1); i++) {
                rows[count] = i;
                values[count++] = i == j ? 4 : -1;
            }
        }
        columnStart[n] = count;
        int[] identity = new int[n];
        Arrays.setAll(identity, k -> k);
        return new BlockLuMatrixFactory().create(columnStart, rows, values, BlockStructure.of(identity, identity));
    }

    private static void assertSolvesAsDense(BlockLuMatrix matrix, LUDecomposition lu) {
        int n = matrix.getRowCount();
        try (LUDecomposition reference = matrix.toDense().decomposeLU()) {
            double[] expected = new double[n];
            Arrays.setAll(expected, i -> 1 + i % 3);
            double[] actual = expected.clone();
            reference.solve(expected);
            lu.solve(actual);
            assertArrayEquals(expected, actual, 1e-15);
        }
    }

    /**
     * After {@link StructuredLuDecomposition#factorizeReference()}, {@code update(false)} of the same matrix is a
     * partial factorization relative to the reference (for a change whose elimination tree paths are short), and
     * {@code update(true)} a full one; another matrix has no reference.
     */
    @Test
    void testReferenceAndPartialUpdates() {
        int n = 12;
        BlockLuMatrix matrix = tridiagonal(n);
        try (LUDecomposition lu = matrix.decomposeLU()) {
            StructuredLuDecomposition structured = (StructuredLuDecomposition) lu;
            LuFactorization factorization = ((BlockLuDecomposition) lu).getFactorization();
            lu.update(false); // no reference yet: full, not a failed partial attempt
            assertEquals(0, structured.getCounters().getPartialRequestedFullPerformed());
            structured.factorizeReference();
            assertEquals(1, structured.getCounters().getReferenceFactorizations());
            int partials = 0;
            for (int k = 0; k < n; k++) {
                // diagonal entry of column k: the second entry of the column (the first for column 0), columns starting at 3k - 1
                int diagonal = k == 0 ? 0 : 3 * k;
                matrix.setAtIndex(diagonal, 5);
                lu.update(false);
                FactorizationReport.Kind kind = factorization.report().kind();
                assertTrue(kind == FactorizationReport.Kind.PARTIAL || kind == FactorizationReport.Kind.PARTIAL_REQUESTED_FULL_PERFORMED, kind.name());
                if (kind == FactorizationReport.Kind.PARTIAL) {
                    partials++;
                }
                assertSolvesAsDense(matrix, lu);
                // new values of the same matrix (Newton-Raphson iteration, contingency without change of zeros): with a
                // reference, a factorization depending only on the values, the same as a change of values and zeros
                lu.update(true);
                assertEquals(kind, factorization.report().kind());
                assertSolvesAsDense(matrix, lu);
                matrix.setAtIndex(diagonal, 4);
            }
            assertTrue(partials > 0);
            assertEquals(2L * partials, structured.getCounters().getPartialFactorizations());
            // back to the reference values: a partial factorization without any change
            lu.update(false);
            assertEquals(FactorizationReport.Kind.PARTIAL, factorization.report().kind());
            assertSolvesAsDense(matrix, lu);

            // another matrix of the same pattern: no reference for it, full; the reference matrix keeps its reference
            BlockLuMatrix other = tridiagonal(n);
            long partialRequestedFullPerformed = structured.getCounters().getPartialRequestedFullPerformed();
            assertTrue(structured.useMatrix(other));
            lu.update(false);
            assertEquals(FactorizationReport.Kind.FULL, factorization.report().kind());
            assertEquals(partialRequestedFullPerformed, structured.getCounters().getPartialRequestedFullPerformed());
            assertTrue(structured.useMatrix(matrix));
            lu.update(false);
            assertEquals(FactorizationReport.Kind.PARTIAL, factorization.report().kind());
            assertSolvesAsDense(matrix, lu);
        }
    }

    /**
     * A failed reference factorization (non-finite value) leaves no reference: later factorizations are full; a matrix
     * with added entries or a closed decomposition cannot be factorized as the reference.
     */
    @Test
    void testFailedReferenceFactorization() {
        int n = 12;
        BlockLuMatrix matrix = tridiagonal(n);
        try (LUDecomposition lu = matrix.decomposeLU()) {
            StructuredLuDecomposition structured = (StructuredLuDecomposition) lu;
            matrix.setAtIndex(3, Double.NaN);
            assertThrows(MatrixException.class, structured::factorizeReference);
            assertEquals(0, structured.getCounters().getReferenceFactorizations());
            matrix.setAtIndex(3, 4);
            lu.update(false); // no reference: full, not a failed partial attempt
            assertEquals(0, structured.getCounters().getPartialRequestedFullPerformed());
            assertEquals(0, structured.getCounters().getPartialFactorizations());
            assertSolvesAsDense(matrix, lu);

            matrix.add(n - 2, n - 1, 0.5); // an entry added in the last column
            assertThrows(MatrixException.class, structured::factorizeReference);
        }
        LUDecomposition closed = tridiagonal(n).decomposeLU();
        closed.close();
        assertThrows(MatrixException.class, ((StructuredLuDecomposition) closed)::factorizeReference);
    }

    /**
     * {@code update(false)} of a matrix without reference factorization uses fresh scale factors: its result does not
     * depend on a factorization of the same matrix before it with very different values (decision 16 of the solver
     * design: a contingency does not depend on the previous ones).
     */
    @Test
    void testUpdateWithoutReferenceDoesNotDependOnPreviousFactorizations() {
        // one 2x2 block [a b; c d] (values in column order a, c, b, d): the in-block pivot is chosen on scaled values
        BlockStructure block = BlockStructure.of(new int[] {0, 1}, new int[] {0, 0});
        double[][] results = new double[2][];
        for (int run = 0; run < 2; run++) {
            BlockLuMatrixFactory factory = new BlockLuMatrixFactory();
            BlockLuMatrix reference = factory.create(new int[] {0, 2, 4}, new int[] {0, 1, 0, 1}, new double[] {1, 0.5, 0.25, 1}, block);
            BlockLuMatrix other = factory.create(new int[] {0, 2, 4}, new int[] {0, 1, 0, 1}, new double[] {1, 0.9, 1e6, 1}, block);
            try (LUDecomposition lu = reference.decomposeLU()) {
                StructuredLuDecomposition structured = (StructuredLuDecomposition) lu;
                structured.factorizeReference();
                assertTrue(structured.useMatrix(other));
                if (run == 0) {
                    lu.update(true); // the other matrix with its first row dominated by b first
                }
                double[] v3 = {0.6, 1, 0.5, 1};
                for (int e = 0; e < 4; e++) {
                    other.setAtIndex(e, v3[e]);
                }
                lu.update(false);
                double[] b = {1, 1};
                lu.solve(b);
                results[run] = b;
            }
        }
        assertArrayEquals(results[1], results[0], 0);
    }

    /**
     * Multiple right-hand sides in an array and sparse selected solves: the results of the dense solves; invalid
     * arguments reported as {@link MatrixException}.
     */
    @Test
    void testArrayAndSparseSolves() {
        BlockLuMatrix matrix = create();
        try (LUDecomposition lu = matrix.decomposeLU()) {
            StructuredLuDecomposition structured = (StructuredLuDecomposition) lu;
            double[] columns = {1, 0, 0, 0, 0, 2, 0, -1};
            double[] first = {1, 0, 0, 0};
            double[] second = {0, 2, 0, -1};
            lu.solveTransposed(first);
            lu.solveTransposed(second);
            structured.solve(columns, 2, true);
            assertArrayEquals(first, Arrays.copyOfRange(columns, 0, 4), 0);
            assertArrayEquals(second, Arrays.copyOfRange(columns, 4, 8), 0);
            structured.solve(new double[0], 0, true);
            assertThrows(MatrixException.class, () -> structured.solve(new double[7], 2, false));
            assertThrows(MatrixException.class, () -> structured.solve(new double[4], -1, false));

            double[] out = new double[4];
            structured.solveSparse(new int[] {0, 1, 3}, new int[] {0, 1, 3}, new double[] {1, 2, -1}, 2, new int[] {0, 3}, 2, out, true);
            assertArrayEquals(new double[] {first[0], first[3], second[0], second[3]}, out, 0);
            assertThrows(MatrixException.class, () -> structured.solveSparse(new int[] {0, 1}, new int[] {4}, new double[] {1}, 1, new int[] {0}, 1,
                    new double[1], true));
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
