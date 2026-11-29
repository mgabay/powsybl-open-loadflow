/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.util.lu;

import com.google.common.testing.EqualsTester;
import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.LUDecomposition;
import com.powsybl.math.matrix.Matrix;
import com.powsybl.math.matrix.MatrixException;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.PrintConfig;
import com.powsybl.math.matrix.SparseMatrix;
import com.powsybl.math.matrix.SparseMatrixFactory;
import org.junit.jupiter.api.Test;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Contract of {@link BlockLuMatrix} and of its decomposition, mirroring the powsybl-core tests of the sparse and dense
 * matrices ({@code AbstractMatrixTest}, {@code SparseMatrixTest}), with the same expected values, plus the cases where
 * the fill contract of {@link SparseMatrix} has to be reproduced exactly (merging of {@link Matrix#add}, empty columns,
 * duplicated entries).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class BlockLuMatrixTest {

    private static final double EPSILON = 1e-15;

    private final MatrixFactory matrixFactory = new BlockLuMatrixFactory();

    private static Matrix createA(MatrixFactory matrixFactory) {
        // 1 0
        // 0 3
        // 2 0
        Matrix a = matrixFactory.create(3, 2, 3);
        a.set(0, 0, 1);
        a.set(2, 0, 2);
        a.set(1, 1, 3);
        return a;
    }

    @Test
    void testFactory() {
        assertInstanceOf(BlockLuMatrix.class, matrixFactory.create(2, 2, 0));
        assertTrue(new BlockLuMatrixFactory().getOptions().supervariables());
        assertThrows(NullPointerException.class, () -> new BlockLuMatrixFactory(null));
    }

    @Test
    void checkBoundsTest() {
        assertThrows(MatrixException.class, () -> matrixFactory.create(-1, 1, 1));
        assertThrows(MatrixException.class, () -> matrixFactory.create(1, -1, 1));
        assertThrows(MatrixException.class, () -> matrixFactory.create(0, 1, 1));

        Matrix a = matrixFactory.create(1, 1, 1);
        assertThrows(MatrixException.class, () -> a.set(-1, 0, 0));
        assertThrows(MatrixException.class, () -> a.set(0, -1, 0));
        assertThrows(MatrixException.class, () -> a.set(2, 0, 0));
        assertThrows(MatrixException.class, () -> a.set(0, 1, 0));
        assertThrows(MatrixException.class, () -> a.add(2, 0, 0));
        assertThrows(MatrixException.class, () -> a.add(0, 1, 0));
    }

    @Test
    void testWrongColumnOrder() {
        Matrix a = matrixFactory.create(2, 2, 2);
        a.set(0, 0, 1d);
        a.set(0, 1, 1d);
        assertThrows(MatrixException.class, () -> a.set(1, 0, 1d));
        assertThrows(MatrixException.class, () -> a.add(1, 0, 1d));
        assertThrows(MatrixException.class, () -> a.addAndGetIndex(1, 0, 1d));
    }

    @Test
    void testMultiplication() {
        Matrix a = createA(matrixFactory);
        Matrix b = matrixFactory.create(2, 1, 2);
        b.set(0, 0, 4);
        b.set(1, 0, 5);

        Matrix cs = a.times(b);
        assertInstanceOf(BlockLuMatrix.class, cs);
        DenseMatrix c = cs.toDense();
        assertEquals(3, c.getRowCount());
        assertEquals(1, c.getColumnCount());
        assertEquals(4, c.get(0, 0), EPSILON);
        assertEquals(15, c.get(1, 0), EPSILON);
        assertEquals(8, c.get(2, 0), EPSILON);

        DenseMatrix c2 = a.times(b, 2).toDense();
        assertEquals(8, c2.get(0, 0), EPSILON);
        assertEquals(30, c2.get(1, 0), EPSILON);
        assertEquals(16, c2.get(2, 0), EPSILON);
    }

    @Test
    void testAddition() {
        Matrix a = createA(matrixFactory);
        // 4 0
        // 5 0
        // 0 0
        Matrix b = matrixFactory.create(3, 2, 3);
        b.set(0, 0, 4);
        b.set(1, 0, 5);

        Matrix cs = a.add(b);
        assertInstanceOf(BlockLuMatrix.class, cs);
        DenseMatrix c = cs.toDense();
        assertEquals(3, c.getRowCount());
        assertEquals(2, c.getColumnCount());
        assertEquals(5, c.get(0, 0), EPSILON);
        assertEquals(5, c.get(1, 0), EPSILON);
        assertEquals(2, c.get(2, 0), EPSILON);
        assertEquals(0, c.get(0, 1), EPSILON);
        assertEquals(3, c.get(1, 1), EPSILON);
        assertEquals(0, c.get(2, 1), EPSILON);
        assertEquals(4, ((BlockLuMatrix) cs).getValueCount());

        DenseMatrix c2 = a.add(b, 2, -1).toDense();
        assertEquals(-2, c2.get(0, 0), EPSILON);
        assertEquals(-5, c2.get(1, 0), EPSILON);
        assertEquals(4, c2.get(2, 0), EPSILON);
        assertEquals(6, c2.get(1, 1), EPSILON);
    }

    @Test
    void testAdditionWithEmptyColumnInTheMiddle() {
        // 1 0 0     4 0 6
        // 0 0 3  +  5 0 0
        // 2 0 0     0 0 0
        Matrix a = matrixFactory.create(3, 3, 3);
        a.set(0, 0, 1);
        a.set(2, 0, 2);
        a.set(1, 2, 3);
        Matrix b = matrixFactory.create(3, 3, 3);
        b.set(0, 0, 4);
        b.set(1, 0, 5);
        b.set(0, 2, 6);

        DenseMatrix c = a.add(b).toDense();
        double[][] expected = {{5, 0, 6}, {5, 0, 3}, {2, 0, 0}};
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                assertEquals(expected[i][j], c.get(i, j), EPSILON);
            }
        }
    }

    @Test
    void testIterateNonZeroValue() {
        Matrix a = createA(matrixFactory);
        List<String> elements = new ArrayList<>();
        a.iterateNonZeroValue((i, j, value) -> elements.add(i + "," + j + "=" + value));
        assertEquals(List.of("0,0=1.0", "2,0=2.0", "1,1=3.0"), elements);
    }

    @Test
    void testIterateNonZeroValueOfColumn() {
        Matrix a = createA(matrixFactory);
        List<Double> nonZeroValues = new ArrayList<>();
        a.iterateNonZeroValueOfColumn(0, (i, j, value) -> nonZeroValues.add(value));
        assertEquals(List.of(1d, 2d), nonZeroValues);
        // columns after the last filled one are empty
        Matrix b = matrixFactory.create(3, 3, 3);
        b.set(0, 0, 1);
        List<Double> empty = new ArrayList<>();
        b.iterateNonZeroValueOfColumn(2, (i, j, value) -> empty.add(value));
        assertTrue(empty.isEmpty());
    }

    @Test
    void testDecompose() {
        // 2  3  0  0  0
        // 3  0  4  0  6
        // 0 -1 -3  2  0
        // 0  0  1  0  0
        // 0  4  2  0  1
        Matrix matrix = matrixFactory.create(5, 5, 12);
        matrix.set(0, 0, 2);
        matrix.set(1, 0, 3);
        matrix.set(0, 1, 3);
        matrix.set(2, 1, -1);
        matrix.set(4, 1, 4);
        matrix.set(1, 2, 4);
        matrix.set(2, 2, -3);
        Matrix.Element e = matrix.addAndGetElement(3, 2, 1);
        matrix.set(4, 2, 2);
        matrix.set(2, 3, 2);
        matrix.set(1, 4, 6);
        matrix.set(4, 4, 1);

        try (LUDecomposition decomposition = matrix.decomposeLU()) {
            double[] x = {8, 45, -3, 3, 19};
            decomposition.solve(x);
            assertArrayEquals(new double[] {1, 2, 3, 4, 5}, x, EPSILON);

            DenseMatrix x2 = new DenseMatrix(5, 2);
            double[] b = {8, 45, -3, 3, 19};
            for (int i = 0; i < 5; i++) {
                x2.set(i, 0, b[i]);
                x2.set(i, 1, b[i]);
            }
            decomposition.solve(x2);
            for (int i = 0; i < 5; i++) {
                assertEquals(i + 1d, x2.get(i, 0), EPSILON);
                assertEquals(i + 1d, x2.get(i, 1), EPSILON);
            }

            e.set(4);
            e.add(1);
            decomposition.update();
            double[] x3 = {8, 45, -3, 3, 19};
            decomposition.solve(x3);
            // reference values of the powsybl-core test (KLU and dense LU)
            assertArrayEquals(new double[] {-0.010526315789474902, 2.673684210526316, 0.6, 0.7368421052631579, 7.105263157894737}, x3, 1e-14);
        }
    }

    @Test
    void testDecompositionFailure() {
        Matrix matrix = matrixFactory.create(5, 5, 12);
        assertThrows(MatrixException.class, () -> {
            try (LUDecomposition decomposition = matrix.decomposeLU()) {
                double[] x = {0, 0, 0, 0, 0};
                decomposition.solve(x);
            }
        });
    }

    @Test
    void testTransposedDecompose() {
        // 2  3  0  0  0
        // 3  0 -1  0  4
        // 0  4 -3  1  2
        // 0  0  2  0  0
        // 0  6  0  0  1
        Matrix matrix = matrixFactory.create(5, 5, 12);
        matrix.set(0, 0, 2);
        matrix.set(1, 0, 3);
        matrix.set(0, 1, 3);
        matrix.set(2, 1, 4);
        matrix.set(4, 1, 6);
        matrix.set(1, 2, -1);
        matrix.set(2, 2, -3);
        matrix.set(3, 2, 2);
        matrix.set(2, 3, 1);
        matrix.set(1, 4, 4);
        matrix.set(2, 4, 2);
        matrix.set(4, 4, 1);

        try (LUDecomposition decomposition = matrix.decomposeLU()) {
            double[] x = {8, 45, -3, 3, 19};
            decomposition.solveTransposed(x);
            assertArrayEquals(new double[] {1, 2, 3, 4, 5}, x, EPSILON);

            DenseMatrix x2 = new DenseMatrix(5, 2);
            double[] b = {8, 45, -3, 3, 19};
            for (int i = 0; i < 5; i++) {
                x2.set(i, 0, b[i]);
                x2.set(i, 1, b[i]);
            }
            decomposition.solveTransposed(x2);
            for (int i = 0; i < 5; i++) {
                assertEquals(i + 1d, x2.get(i, 0), EPSILON);
                assertEquals(i + 1d, x2.get(i, 1), EPSILON);
            }
        }
    }

    @Test
    void testDecomposeNonSquare() {
        Matrix matrix = matrixFactory.create(1, 2, 4);
        assertThrows(MatrixException.class, matrix::decomposeLU);
    }

    @Test
    void testRedecompose() {
        Matrix matrix = matrixFactory.create(2, 2, 2);
        matrix.set(0, 0, 3);
        matrix.set(1, 0, 4);
        matrix.set(0, 1, 1);
        try (LUDecomposition decomposition = matrix.decomposeLU()) {
            decomposition.update();
            // error as an element has been added
            matrix.set(1, 1, 2);
            assertThrows(MatrixException.class, decomposition::update);
        }
    }

    @Test
    void initFromArrayIssue() {
        // 1 1
        // 1 0: no structural diagonal entry in the second column, paired by matching
        Matrix a = matrixFactory.create(2, 2, 2);
        a.add(0, 0, 1d);
        a.add(1, 0, 1d);
        a.add(0, 1, 1d);
        try (LUDecomposition decomposition = a.decomposeLU()) {
            double[] x = {1, 0};
            decomposition.solve(x);
            assertArrayEquals(new double[] {0, 1}, x);
        }
    }

    @Test
    void testDenseEquals() {
        Matrix a1 = createA(matrixFactory);
        Matrix a2 = createA(matrixFactory);
        Matrix b1 = matrixFactory.create(5, 5, 0);
        Matrix b2 = matrixFactory.create(5, 5, 0);
        Matrix c = matrixFactory.create(5, 5, 0);
        c.set(1, 0, 1);
        Matrix d = matrixFactory.create(5, 5, 0);
        d.set(1, 1, 1);
        Matrix e = matrixFactory.create(5, 5, 0);
        e.set(1, 0, 2);
        Matrix f = matrixFactory.create(5, 5, 0);
        f.set(2, 0, 1);
        new EqualsTester()
                .addEqualityGroup(a1, a2)
                .addEqualityGroup(b1, b2)
                .addEqualityGroup(c)
                .addEqualityGroup(d)
                .addEqualityGroup(e)
                .addEqualityGroup(f)
                .addEqualityGroup(matrixFactory.create(5, 4, 0))
                .addEqualityGroup(matrixFactory.create(4, 5, 0))
                .testEquals();
    }

    @Test
    void toTest() {
        for (MatrixFactory other : List.of(new DenseMatrixFactory(), new SparseMatrixFactory())) {
            Matrix a = createA(matrixFactory);
            Matrix a2 = a.to(other);
            Matrix a3 = a2.to(matrixFactory);
            assertEquals(a, a3);
            assertSame(a, a.to(matrixFactory));
            assertNotSame(a, a.copy(matrixFactory));
            assertEquals(a, a.copy(matrixFactory));
        }
        Matrix a = createA(matrixFactory);
        assertEquals(createA(new SparseMatrixFactory()), a.toSparse());
        assertEquals(createA(new DenseMatrixFactory()), a.toDense());
    }

    @Test
    void testAddValue() {
        Matrix a = matrixFactory.create(2, 2, 2);
        a.add(0, 0, 1d);
        a.add(0, 0, 1d);
        a.add(1, 1, 1d);
        a.add(1, 1, 2d);
        DenseMatrix b = a.toDense();
        assertEquals(2d, b.get(0, 0), 0d);
        assertEquals(0d, b.get(1, 0), 0d);
        assertEquals(0d, b.get(0, 1), 0d);
        assertEquals(3d, b.get(1, 1), 0d);
        // consecutive additions at the same position are merged, as in a sparse matrix
        assertEquals(2, ((BlockLuMatrix) a).getValueCount());
    }

    @Test
    void testAddValue2() {
        Matrix a = matrixFactory.create(2, 2, 2);
        a.add(0, 0, 1d);
        a.add(0, 1, 1d);
        DenseMatrix b = a.toDense();
        assertEquals(1d, b.get(0, 0), 0d);
        assertEquals(0d, b.get(1, 0), 0d);
        assertEquals(1d, b.get(0, 1), 0d);
        assertEquals(0d, b.get(1, 1), 0d);
    }

    @Test
    void testAddMergesWithLastEntryOnly() {
        // same merging rule as SparseMatrix.add: with the last entry of the current column only
        Matrix a = matrixFactory.create(3, 2, 2);
        Matrix sparse = new SparseMatrixFactory().create(3, 2, 2);
        for (Matrix m : List.of(a, sparse)) {
            assertEquals(0, m.addAndGetIndex(0, 0, 1d));
            assertEquals(1, m.addAndGetIndex(1, 0, 2d));
            assertEquals(1, m.addAndGetIndex(1, 0, 3d));
            assertEquals(2, m.addAndGetIndex(0, 0, 4d)); // not merged with entry 0: a duplicate
            assertEquals(3, m.addAndGetIndex(0, 1, 5d)); // new column, even with the same row as the last entry
        }
        assertEquals(a, sparse.to(matrixFactory));
        // duplicated entries are summed by conversions
        DenseMatrix dense = a.toDense();
        assertEquals(5d, dense.get(0, 0), 0d);
        assertEquals(5d, dense.get(1, 0), 0d);
        assertEquals(5d, dense.get(0, 1), 0d);
        // set always appends
        Matrix b = matrixFactory.create(2, 2, 2);
        b.set(0, 0, 1d);
        b.set(0, 0, 2d);
        assertEquals(2, ((BlockLuMatrix) b).getValueCount());
        assertEquals(3d, b.toDense().get(0, 0), 0d);
    }

    @Test
    void testIssueWithEmptyColumns() {
        Matrix a = matrixFactory.create(2, 2, 2);
        a.set(0, 0, 1d);
        // second column is empty
        assertEquals(1, a.toDense().get(0, 0), 0d);
        // first column empty, filled later
        Matrix b = matrixFactory.create(3, 3, 2);
        b.set(2, 1, 1d);
        b.set(0, 2, 2d);
        DenseMatrix d = b.toDense();
        assertEquals(1d, d.get(2, 1), 0d);
        assertEquals(2d, d.get(0, 2), 0d);
        assertEquals(b, b.toSparse().to(matrixFactory));
    }

    @Test
    void testReset() {
        // 1 0 4
        // 0 2 0
        // 0 3 0
        Matrix a = matrixFactory.create(3, 3, 3);
        Matrix.Element e1 = a.addAndGetElement(0, 0, 1d);
        Matrix.Element e2 = a.addAndGetElement(1, 1, 2d);
        Matrix.Element e3 = a.addAndGetElement(2, 1, 3d);
        Matrix.Element e4 = a.addAndGetElement(0, 2, 4d);

        a.reset();
        assertEquals(0d, a.toDense().get(0, 0), 0d);
        assertEquals(0d, a.toDense().get(1, 1), 0d);
        assertEquals(0d, a.toDense().get(2, 1), 0d);
        assertEquals(0d, a.toDense().get(0, 2), 0d);

        e1.set(5d);
        e2.set(6d);
        e3.set(7d);
        e4.set(8d);
        e4.add(1d);
        assertEquals(5d, a.toDense().get(0, 0), 0d);
        assertEquals(6d, a.toDense().get(1, 1), 0d);
        assertEquals(7d, a.toDense().get(2, 1), 0d);
        assertEquals(9d, a.toDense().get(0, 2), 0d);
    }

    @Test
    void testAddAndGetIndex() {
        // 1 0 4
        // 0 2 0
        // 0 3 0
        Matrix a = matrixFactory.create(3, 3, 1); // capacity grows
        int index1 = a.addAndGetIndex(0, 0, 1d);
        int index2 = a.addAndGetIndex(1, 1, 2d);
        int index3 = a.addAndGetIndex(2, 1, 3d);
        int index4 = a.addAndGetIndex(0, 2, 4d);
        double[][] expected = {{1, 0, 4}, {0, 2, 0}, {0, 3, 0}};
        DenseMatrix d = a.toDense();
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                assertEquals(expected[i][j], d.get(i, j), 0d);
            }
        }

        a.setAtIndex(index1, 9);
        a.addAtIndex(index2, 1);
        a.setAtIndex(index3, 10);
        a.addAtIndex(index4, 1);
        assertEquals(9d, a.toDense().get(0, 0), 0d);
        assertEquals(3d, a.toDense().get(1, 1), 0d);
        assertEquals(10d, a.toDense().get(2, 1), 0d);
        assertEquals(5d, a.toDense().get(0, 2), 0d);

        a.setQuickAtIndex(index1, 11);
        a.addQuickAtIndex(index2, 1);
        assertEquals(11d, a.toDense().get(0, 0), 0d);
        assertEquals(4d, a.toDense().get(1, 1), 0d);

        assertThrows(MatrixException.class, () -> a.setAtIndex(10, 0));
        assertThrows(MatrixException.class, () -> a.setAtIndex(-1, 0));
        assertThrows(MatrixException.class, () -> a.addAtIndex(4, 0));
    }

    @Test
    void testTranspose() {
        Matrix a = createA(matrixFactory);
        Matrix t = a.transpose();
        assertInstanceOf(BlockLuMatrix.class, t);
        DenseMatrix at = t.toDense();
        assertEquals(2, at.getRowCount());
        assertEquals(3, at.getColumnCount());
        assertEquals(1d, at.get(0, 0), 0d);
        assertEquals(0d, at.get(0, 1), 0d);
        assertEquals(2d, at.get(0, 2), 0d);
        assertEquals(0d, at.get(1, 0), 0d);
        assertEquals(3d, at.get(1, 1), 0d);
        assertEquals(0d, at.get(1, 2), 0d);
        assertEquals(a, t.transpose());
    }

    @Test
    void testPrint() {
        Matrix a = createA(matrixFactory);
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        a.print(new PrintStream(bos, true, StandardCharsets.UTF_8));
        String nl = System.lineSeparator();
        assertEquals("rowCount=3" + nl + "columnCount=2" + nl + "columnStart=[0, 2, 3]" + nl + "rowIndices=[0, 2, 1]" + nl
                + "values=[1.0, 2.0, 3.0]" + nl, bos.toString(StandardCharsets.UTF_8));
        // with a number of decimal places, and row and column names (not used)
        Matrix b = matrixFactory.create(1, 1, 1);
        b.set(0, 0, 1.23456);
        ByteArrayOutputStream formatted = new ByteArrayOutputStream();
        b.print(new PrintStream(formatted, true, StandardCharsets.UTF_8), List.of("r0"), List.of("c0"), new PrintConfig(2));
        assertTrue(formatted.toString(StandardCharsets.UTF_8).endsWith("values=[1.23]" + nl), formatted.toString(StandardCharsets.UTF_8));
        ByteArrayOutputStream named = new ByteArrayOutputStream();
        a.print(new PrintStream(named, true, StandardCharsets.UTF_8), List.of("r0", "r1", "r2"), List.of("c0", "c1"));
        assertTrue(named.toString(StandardCharsets.UTF_8).startsWith("rowCount=3"));
        ByteArrayOutputStream configured = new ByteArrayOutputStream();
        a.print(new PrintStream(configured, true, StandardCharsets.UTF_8), new PrintConfig(null));
        assertEquals(bos.toString(StandardCharsets.UTF_8), configured.toString(StandardCharsets.UTF_8));
    }

    /**
     * Products and sums computed by the block LU matrix itself: duplicated entries summed, empty columns, operands of
     * every matrix implementation, results equal to those of the dense matrices, dimension checks.
     */
    @Test
    void testArithmeticWithDuplicatesAndOtherMatrices() {
        // A = [1 2; 0 3] with the (0, 0) entry given in two parts
        Matrix a = matrixFactory.create(2, 2, 4);
        a.set(0, 0, 0.5);
        a.set(0, 0, 0.5);
        a.set(0, 1, 2);
        a.set(1, 1, 3);
        DenseMatrix b = new DenseMatrix(2, 3);
        b.set(0, 0, 1);
        b.set(1, 0, -1);
        b.set(1, 2, 2);
        DenseMatrix expected = a.toDense().times(b, 0.5).toDense();
        Matrix product = a.times(b, 0.5);
        assertInstanceOf(BlockLuMatrix.class, product);
        assertEquals(2, product.getRowCount());
        assertEquals(3, product.getColumnCount());
        DenseMatrix denseProduct = product.toDense();
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 3; j++) {
                assertEquals(expected.get(i, j), denseProduct.get(i, j), EPSILON);
            }
        }
        DenseMatrix c = new DenseMatrix(2, 2);
        c.set(1, 0, 4);
        c.set(0, 0, -1);
        DenseMatrix sum = a.add(c, 2, 3).toDense();
        assertEquals(2 * 1 - 3, sum.get(0, 0), EPSILON);
        assertEquals(12, sum.get(1, 0), EPSILON);
        assertEquals(4, sum.get(0, 1), EPSILON);
        assertEquals(6, sum.get(1, 1), EPSILON);
        assertInstanceOf(BlockLuMatrix.class, a.add(c, 2, 3));

        // empty columns in the middle and at the end, operands of every implementation (block LU with duplicates)
        // [1 0 2 0; 0 0 3 0] times and plus
        Matrix e = matrixFactory.create(2, 4, 3);
        e.set(0, 0, 1);
        e.set(0, 2, 2);
        e.set(1, 2, 3);
        Matrix f = matrixFactory.create(4, 2, 4);
        f.set(0, 0, 1);
        f.set(2, 0, 0.5);
        f.set(2, 0, 0.5);
        f.set(2, 1, -1);
        Matrix g = matrixFactory.create(2, 4, 2);
        g.set(1, 1, 7);
        g.set(1, 3, 8);
        for (Matrix fOperand : List.of(f, f.toDense(), f.toSparse())) {
            DenseMatrix ef = e.times(fOperand).toDense();
            double[][] expectedEf = {{3, -2}, {3, -3}};
            for (int i = 0; i < 2; i++) {
                for (int j = 0; j < 2; j++) {
                    assertEquals(expectedEf[i][j], ef.get(i, j), EPSILON, fOperand.getClass().getSimpleName());
                }
            }
        }
        for (Matrix gOperand : List.of(g, g.toDense(), g.toSparse())) {
            DenseMatrix eg = e.add(gOperand).toDense();
            double[][] expectedEg = {{1, 0, 2, 0}, {0, 7, 3, 8}};
            for (int i = 0; i < 2; i++) {
                for (int j = 0; j < 4; j++) {
                    assertEquals(expectedEg[i][j], eg.get(i, j), EPSILON, gOperand.getClass().getSimpleName());
                }
            }
        }
        assertThrows(MatrixException.class, () -> a.times(new DenseMatrix(3, 1)));
        assertThrows(MatrixException.class, () -> a.add(new DenseMatrix(2, 3)));
        assertThrows(MatrixException.class, () -> a.add(new DenseMatrix(3, 2)));
    }
}
