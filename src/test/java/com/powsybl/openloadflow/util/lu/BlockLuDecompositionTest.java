/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.util.lu;

import ch.qos.logback.classic.Level;
import ch.qos.logback.classic.Logger;
import ch.qos.logback.classic.spi.ILoggingEvent;
import ch.qos.logback.core.read.ListAppender;
import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.LUDecomposition;
import com.powsybl.math.matrix.Matrix;
import com.powsybl.math.matrix.MatrixException;
import com.powsybl.openloadflow.lu.FactorizationReport;
import com.powsybl.openloadflow.lu.LuOptions;
import com.powsybl.openloadflow.lu.NonFiniteValueException;
import com.powsybl.openloadflow.lu.SingularMatrixException;
import com.powsybl.openloadflow.lu.StructurallySingularException;
import org.junit.jupiter.api.Test;
import org.slf4j.LoggerFactory;

import java.util.List;
import java.util.Random;
import java.util.stream.IntStream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * {@link BlockLuDecomposition}: solutions against the dense LU decomposition of powsybl-core (partial pivoting, an
 * independent reference) on random systems, pairing choice, value updates, failure mapping to {@link MatrixException}
 * and logging.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class BlockLuDecompositionTest {

    /**
     * Random sparse matrices dominated by one entry per column, at the diagonal or, without structural diagonal, at a
     * cyclically shifted row. Strictly column diagonally dominant up to that permutation: condition numbers are small
     * (below 10), so both decompositions must agree to about the machine precision.
     */
    private static double[][] randomMatrix(Random random, int n, boolean diagonal) {
        double[][] a = new double[n][n];
        for (int j = 0; j < n; j++) {
            int dominantRow = diagonal ? j : (j + 1) % n;
            double sum = 0;
            for (int k = 0; k < 3; k++) {
                int i = random.nextInt(n);
                if (i != dominantRow && (diagonal || i != j)) {
                    double v = random.nextDouble() * 2 - 1;
                    sum += Math.abs(v) - Math.abs(a[i][j]);
                    a[i][j] = v;
                }
            }
            // scaled columns: the dominance is relative to each column
            double scale = Math.pow(10, random.nextInt(7) - 3);
            a[dominantRow][j] = (random.nextBoolean() ? 1 : -1) * (2 * sum + 1);
            for (int i = 0; i < n; i++) {
                a[i][j] *= scale;
            }
        }
        return a;
    }

    private static Matrix fill(double[][] a, Matrix m) {
        int n = a.length;
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < n; i++) {
                if (a[i][j] != 0) {
                    m.set(i, j, a[i][j]);
                }
            }
        }
        return m;
    }

    private static void assertClose(double[] expected, double[] actual) {
        double max = 1;
        for (double v : expected) {
            max = Math.max(max, Math.abs(v));
        }
        assertArrayEquals(expected, actual, 1e-12 * max);
    }

    @Test
    void testRandomSystemsAgainstDenseLu() {
        Random random = new Random(20261129L);
        int diagonalCount = 0;
        for (int test = 0; test < 200; test++) {
            int n = 2 + random.nextInt(60);
            boolean diagonal = test % 2 == 0;
            double[][] a = randomMatrix(random, n, diagonal);
            BlockLuMatrix m = (BlockLuMatrix) fill(a, new BlockLuMatrixFactory().create(n, n, 4 * n));
            DenseMatrix dense = (DenseMatrix) fill(a, new DenseMatrixFactory().create(n, n, 0));
            try (BlockLuDecomposition lu = (BlockLuDecomposition) m.decomposeLU();
                 LUDecomposition denseLu = dense.decomposeLU()) {
                assertEquals(diagonal, lu.isDiagonalPairing(), "test " + test);
                diagonalCount += lu.isDiagonalPairing() ? 1 : 0;
                for (boolean transposed : new boolean[] {false, true}) {
                    double[] b = random.doubles(n, -1, 1).toArray();
                    double[] x = b.clone();
                    double[] expected = b.clone();
                    if (transposed) {
                        lu.solveTransposed(x);
                        denseLu.solveTransposed(expected);
                    } else {
                        lu.solve(x);
                        denseLu.solve(expected);
                    }
                    assertClose(expected, x);
                }
            }
        }
        assertEquals(100, diagonalCount);
    }

    @Test
    void testDenseMatrixSolvesAreColumnSolves() {
        // more right-hand sides than a panel of the solver (32 by default), in both orientations
        Random random = new Random(7);
        int n = 50;
        int columns = 70;
        double[][] a = randomMatrix(random, n, true);
        Matrix m = fill(a, new BlockLuMatrixFactory().create(n, n, 4 * n));
        try (LUDecomposition lu = m.decomposeLU()) {
            for (boolean transposed : new boolean[] {false, true}) {
                DenseMatrix b = new DenseMatrix(n, columns);
                double[][] expected = new double[columns][];
                for (int j = 0; j < columns; j++) {
                    expected[j] = random.doubles(n, -1, 1).toArray();
                    for (int i = 0; i < n; i++) {
                        b.set(i, j, expected[j][i]);
                    }
                    if (transposed) {
                        lu.solveTransposed(expected[j]);
                    } else {
                        lu.solve(expected[j]);
                    }
                }
                if (transposed) {
                    lu.solveTransposed(b);
                } else {
                    lu.solve(b);
                }
                for (int j = 0; j < columns; j++) {
                    for (int i = 0; i < n; i++) {
                        // the multiple right-hand side solves of the solver are bitwise its single solves
                        assertEquals(expected[j][i], b.get(i, j), 0d);
                    }
                }
            }
            // a smaller matrix after a larger one reuses the buffer
            DenseMatrix small = new DenseMatrix(n, 1);
            small.set(0, 0, 1);
            lu.solve(small);
            double[] e0 = new double[n];
            e0[0] = 1;
            lu.solve(e0);
            for (int i = 0; i < n; i++) {
                assertEquals(e0[i], small.get(i, 0), 0d);
            }
        }
    }

    @Test
    void testUpdateIgnoresIncrementalFlag() {
        Random random = new Random(3);
        int n = 30;
        double[][] a = randomMatrix(random, n, false);
        BlockLuMatrix m = (BlockLuMatrix) fill(a, new BlockLuMatrixFactory().create(n, n, 4 * n));
        double[] b = random.doubles(n, -1, 1).toArray();
        try (LUDecomposition lu = m.decomposeLU()) {
            // new values on the same pattern: the pairing computed from the first values is kept
            for (int index = 0; index < m.getValueCount(); index++) {
                m.setAtIndex(index, m.getValues()[index] * (1 + 0.1 * random.nextDouble()));
            }
            lu.update(true);
            double[] x1 = b.clone();
            lu.solve(x1);
            lu.update(false);
            double[] x2 = b.clone();
            lu.solve(x2);
            assertArrayEquals(x1, x2, 0d);
            // against a fresh decomposition of the new values
            try (LUDecomposition dense = m.toDense().decomposeLU()) {
                double[] expected = b.clone();
                dense.solve(expected);
                assertClose(expected, x1);
            }
        }
    }

    @Test
    void testDuplicatedEntriesAreSummed() {
        // [4 1; 1 3] with the (0, 0) entry given as 1 + 3 and the (1, 1) entry as 2 + 1 (non-consecutive duplicate)
        Matrix m = new BlockLuMatrixFactory().create(2, 2, 6);
        m.set(0, 0, 1);
        m.set(1, 0, 1);
        m.set(0, 0, 3);
        m.set(1, 1, 2);
        m.set(0, 1, 1);
        m.set(1, 1, 1);
        try (LUDecomposition lu = m.decomposeLU()) {
            double[] x = {5, 4};
            lu.solve(x);
            assertArrayEquals(new double[] {1, 1}, x, 1e-15);
        }
    }

    @Test
    void testSingularMatrix() {
        // rank 2 with a full pattern: numerically singular
        Matrix m = new BlockLuMatrixFactory().create(3, 3, 9);
        int[][] index = new int[3][3];
        double[][] singular = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};
        for (int j = 0; j < 3; j++) {
            for (int i = 0; i < 3; i++) {
                index[i][j] = m.addAndGetIndex(i, j, singular[i][j]);
            }
        }
        MatrixException e = assertThrows(MatrixException.class, m::decomposeLU);
        assertInstanceOf(SingularMatrixException.class, e.getCause());
        // same without structural diagonal (paired by a matching of these values)
        Matrix noDiagonal = new BlockLuMatrixFactory().create(3, 3, 6);
        double[][] singularNoDiagonal = {{0, 1, 1}, {1, 0, 1}, {1, -1, 0}};
        for (int j = 0; j < 3; j++) {
            for (int i = 0; i < 3; i++) {
                if (i != j) {
                    noDiagonal.set(i, j, singularNoDiagonal[i][j]);
                }
            }
        }
        MatrixException e2 = assertThrows(MatrixException.class, noDiagonal::decomposeLU);
        assertInstanceOf(SingularMatrixException.class, e2.getCause());

        // regular at the decomposition, singular at an update, regular again at the next one (Newton-Raphson retries
        // a failed update(true) with update(false), and later iterations go on with the same decomposition)
        double[][] regular = {{4, 2, 3}, {4, 9, 6}, {7, 8, 19}};
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                m.setAtIndex(index[i][j], regular[i][j]);
            }
        }
        try (LUDecomposition lu = m.decomposeLU()) {
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    m.setAtIndex(index[i][j], singular[i][j]);
                }
            }
            assertThrows(MatrixException.class, () -> lu.update(true));
            assertThrows(MatrixException.class, () -> lu.update(false));
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    m.setAtIndex(index[i][j], regular[i][j]);
                }
            }
            lu.update(true);
            double[] x = {9, 19, 34};
            lu.solve(x);
            assertArrayEquals(new double[] {1, 1, 1}, x, 1e-14);
            // all values zero: singular (threshold pivoting finds no pivot either)
            m.reset();
            assertThrows(MatrixException.class, lu::update);
        }
    }

    /**
     * Matrices whose entry at row {@code (j + 1) % n} dominates column {@code j} at the decomposition, so that the
     * columns are matched with these rows, then vanishes (as the entries of a structure mapped onto a reference
     * structure), leaving the regular permutation matrix of the entries at rows {@code (j + 2) % n}, whose static pivots
     * on the matched pairing are all zero. The static singularity verdict of some of them was singular (orders 5, 8 and 9:
     * the correction of the perturbed pivots computed from factors with a growth of 1e8); the solver arbitrates it with
     * its threshold-pivoting fallback (decision D57), with the pairing of the analysis kept.
     */
    @Test
    void testUpdateWithPivotsVanishingFromTheMatchedPairing() {
        for (int n = 3; n <= 12; n++) {
            Matrix m = new BlockLuMatrixFactory().create(n, n, 2 * n);
            int[] matched = new int[n];
            int[] other = new int[n];
            for (int j = 0; j < n; j++) {
                int matchedRow = (j + 1) % n;
                int otherRow = (j + 2) % n;
                if (matchedRow < otherRow) {
                    matched[j] = m.addAndGetIndex(matchedRow, j, 10);
                    other[j] = m.addAndGetIndex(otherRow, j, 1);
                } else {
                    other[j] = m.addAndGetIndex(otherRow, j, 1);
                    matched[j] = m.addAndGetIndex(matchedRow, j, 10);
                }
            }
            try (BlockLuDecomposition lu = (BlockLuDecomposition) m.decomposeLU()) {
                assertFalse(lu.isDiagonalPairing());
                for (int j = 0; j < n; j++) {
                    m.setAtIndex(matched[j], 0);
                    m.setAtIndex(other[j], j + 1d);
                }
                lu.update(false);
                // x = 1: b_i = A(i, j) with i = (j + 2) % n
                double[] x = new double[n];
                for (int j = 0; j < n; j++) {
                    x[(j + 2) % n] = j + 1d;
                }
                lu.solve(x);
                for (int i = 0; i < n; i++) {
                    assertEquals(1, x[i], 1e-14, "order " + n);
                }
            }
        }
    }

    /**
     * Full structural diagonal holding zeros, regular through the off-diagonal entries (a cyclic permutation): every static
     * pivot of the diagonal pairing is zero, and the solver's threshold-pivoting fallback decides (decision D57).
     */
    @Test
    void testDecompositionWithZeroDiagonalValues() {
        for (int n = 3; n <= 12; n++) {
            Matrix m = new BlockLuMatrixFactory().create(n, n, 2 * n);
            for (int j = 0; j < n; j++) {
                int row = (j + 1) % n;
                if (row < j) {
                    m.set(row, j, j + 1d);
                    m.set(j, j, 0);
                } else {
                    m.set(j, j, 0);
                    m.set(row, j, j + 1d);
                }
            }
            try (LUDecomposition lu = m.decomposeLU()) {
                double[] x = new double[n];
                for (int j = 0; j < n; j++) {
                    x[(j + 1) % n] = j + 1d;
                }
                lu.solve(x);
                for (int i = 0; i < n; i++) {
                    assertEquals(1, x[i], 1e-14, "order " + n);
                }
            }
        }
    }

    @Test
    void testStructurallySingularMatrix() {
        // second column empty
        Matrix m = new BlockLuMatrixFactory().create(2, 2, 1);
        m.set(0, 0, 1);
        MatrixException e = assertThrows(MatrixException.class, m::decomposeLU);
        assertInstanceOf(StructurallySingularException.class, e.getCause());
    }

    @Test
    void testNonFiniteValue() {
        Matrix m = new BlockLuMatrixFactory().create(2, 2, 2);
        m.set(0, 0, 1);
        int index = m.addAndGetIndex(1, 1, Double.NaN);
        MatrixException e = assertThrows(MatrixException.class, m::decomposeLU);
        assertInstanceOf(NonFiniteValueException.class, e.getCause());
        m.setAtIndex(index, 2);
        try (LUDecomposition lu = m.decomposeLU()) {
            m.setAtIndex(index, Double.POSITIVE_INFINITY);
            assertThrows(MatrixException.class, lu::update);
        }
        // without structural diagonal: the values go through the weighted matching first
        Matrix offDiagonal = new BlockLuMatrixFactory().create(2, 2, 2);
        offDiagonal.set(1, 0, Double.NaN);
        offDiagonal.set(0, 1, 1);
        assertThrows(MatrixException.class, offDiagonal::decomposeLU);
    }

    @Test
    void testRightHandSideSize() {
        Matrix m = new BlockLuMatrixFactory().create(2, 2, 2);
        m.set(0, 0, 1);
        m.set(1, 1, 2);
        try (LUDecomposition lu = m.decomposeLU()) {
            assertThrows(MatrixException.class, () -> lu.solve(new double[3]));
            assertThrows(MatrixException.class, () -> lu.solveTransposed(new double[1]));
            assertThrows(MatrixException.class, () -> lu.solve(new DenseMatrix(3, 1)));
            assertThrows(MatrixException.class, () -> lu.solveTransposed(new DenseMatrix(1, 2)));
            // no right-hand side
            DenseMatrix empty = new DenseMatrix(2, 0);
            lu.solve(empty);
            assertEquals(0, empty.getColumnCount());
        }
    }

    /** Use after close fails with {@link MatrixException}, as with the other decompositions of powsybl-core. */
    @Test
    void testClosed() {
        Matrix m = new BlockLuMatrixFactory().create(1, 1, 1);
        m.set(0, 0, 2);
        LUDecomposition lu = m.decomposeLU();
        lu.close();
        double[] b = {1};
        assertThrows(MatrixException.class, () -> lu.solve(b));
        assertThrows(MatrixException.class, () -> lu.solveTransposed(b));
        assertThrows(MatrixException.class, () -> lu.solve(new DenseMatrix(1, 1, new double[1])));
        assertThrows(MatrixException.class, lu::update);
        assertThrows(MatrixException.class, () -> lu.update(true));
    }

    /**
     * Solves after a failed update fail with {@link MatrixException} (found by the adversarial review of phase 1: the
     * solver's {@link IllegalStateException} leaked), until a successful update.
     */
    @Test
    void testSolveAfterFailedUpdate() {
        Matrix m = new BlockLuMatrixFactory().create(2, 2, 4);
        int i00 = m.addAndGetIndex(0, 0, 4);
        int i10 = m.addAndGetIndex(1, 0, 2);
        int i01 = m.addAndGetIndex(0, 1, 1);
        int i11 = m.addAndGetIndex(1, 1, 3);
        try (LUDecomposition lu = m.decomposeLU()) {
            // singular values
            m.setAtIndex(i11, 1);
            m.setAtIndex(i01, 2);
            assertThrows(MatrixException.class, () -> lu.update(false));
            assertThrows(MatrixException.class, () -> lu.solve(new double[2]));
            assertThrows(MatrixException.class, () -> lu.solveTransposed(new double[2]));
            assertThrows(MatrixException.class, () -> lu.solve(new DenseMatrix(2, 1, new double[2])));
            assertThrows(MatrixException.class, () -> lu.solveTransposed(new DenseMatrix(2, 1, new double[2])));
            // regular again: [[4, 1], [2, 3]] x = [5, 5] gives x = [1, 1]
            m.setAtIndex(i11, 3);
            m.setAtIndex(i01, 1);
            m.setAtIndex(i00, 4);
            m.setAtIndex(i10, 2);
            lu.update(false);
            double[] x = {5, 5};
            lu.solve(x);
            assertArrayEquals(new double[] {1, 1}, x, 1e-15);
        }
    }

    @Test
    void testFallback() {
        // every factorization replaced by the threshold-pivoting fallback: same solutions
        Random random = new Random(11);
        int n = 40;
        double[][] a = randomMatrix(random, n, false);
        Matrix m = fill(a, new BlockLuMatrixFactory(LuOptions.builder().supervariables(true).forceFallback(true).build()).create(n, n, 4 * n));
        try (LUDecomposition lu = m.decomposeLU(); LUDecomposition dense = m.toDense().decomposeLU()) {
            double[] x = random.doubles(n, -1, 1).toArray();
            double[] expected = x.clone();
            lu.solveTransposed(x);
            dense.solveTransposed(expected);
            assertClose(expected, x);
            assertEquals(FactorizationReport.Kind.FALLBACK, ((BlockLuDecomposition) lu).getFactorization().report().kind());
        }
    }

    @Test
    void testLogging() {
        Logger logger = (Logger) LoggerFactory.getLogger(BlockLuDecomposition.class);
        Level level = logger.getLevel();
        ListAppender<ILoggingEvent> appender = new ListAppender<>();
        appender.start();
        logger.addAppender(appender);
        logger.setLevel(Level.DEBUG);
        try {
            // checked solves (STRICT policy): a non-finite right-hand side misses the accuracy target, which is
            // logged once per factorization
            Matrix m = new BlockLuMatrixFactory(LuOptions.builder().accuracyPolicy(LuOptions.AccuracyPolicy.STRICT).build()).create(2, 2, 3);
            m.set(0, 0, 1);
            m.set(1, 0, 1);
            m.set(1, 1, 1);
            try (LUDecomposition lu = m.decomposeLU()) {
                double[] b = {Double.NaN, 1};
                lu.solve(b);
                assertTrue(Double.isNaN(b[0]));
                lu.solve(new double[] {Double.NaN, 1});
                assertEquals(1, countWarnings(appender));
                lu.update();
                lu.solve(new double[] {Double.NaN, 1});
                assertEquals(2, countWarnings(appender));
            }
            // refinement armed by element growth (pivot 2e-3 on scaled entries of 1, still usable for the diagonal
            // pairing, then a U entry of about 500: reciprocal pivot growth 2e-3; not grouped into a 2x2 block since the
            // three columns have different couplings), logged at debug level
            double eps = 2e-3;
            Matrix armed = new BlockLuMatrixFactory().create(3, 3, 7);
            armed.set(0, 0, eps);
            armed.set(1, 0, 1);
            armed.set(0, 1, 1);
            armed.set(1, 1, 1);
            armed.set(2, 1, 1);
            armed.set(1, 2, 1);
            armed.set(2, 2, 2);
            try (BlockLuDecomposition lu = (BlockLuDecomposition) armed.decomposeLU()) {
                assertTrue(lu.getFactorization().report().refinementArmed());
                double[] x = {1 + eps, 3, 3};
                lu.solve(x);
                assertArrayEquals(new double[] {1, 1, 1}, x, 1e-15);
            }
            List<String> messages = appender.list.stream().map(ILoggingEvent::getFormattedMessage).toList();
            assertTrue(messages.stream().anyMatch(s -> s.startsWith("Block LU decomposition of a matrix of order 2 with 3 entries (diagonal pairing")), messages::toString);
            assertTrue(messages.stream().anyMatch(s -> s.startsWith("Block LU factorization armed refinement")), messages::toString);
            assertTrue(messages.stream().anyMatch(s -> s.startsWith("Block LU solve missed the accuracy target")), messages::toString);
        } finally {
            logger.detachAppender(appender);
            logger.setLevel(level);
        }
    }

    private static long countWarnings(ListAppender<ILoggingEvent> appender) {
        return appender.list.stream().filter(event -> event.getLevel() == Level.WARN).count();
    }

    @Test
    void testNoDiagonalPairingWithZeroDiagonalValue() {
        // structural diagonal present but a zero value at decomposition time (as in a reused reference structure): not
        // paired on the diagonal, the weighted matching pairs on the values, without perturbation
        Matrix m = new BlockLuMatrixFactory().create(2, 2, 4);
        m.set(0, 0, 0);
        m.set(1, 0, 2);
        m.set(0, 1, 3);
        m.set(1, 1, 1);
        try (BlockLuDecomposition lu = (BlockLuDecomposition) m.decomposeLU()) {
            assertFalse(lu.isDiagonalPairing());
            double[] x = {3, 3};
            lu.solve(x);
            assertArrayEquals(new double[] {1, 1}, x, 1e-15);
            assertEquals(0, lu.getFactorization().report().perturbedPivots());
            double[] y = {2, 4};
            lu.solveTransposed(y);
            assertArrayEquals(new double[] {1, 1}, y, 1e-15);
        }
    }

    /**
     * Matrices with a full structural diagonal holding explicit zeros or tiny values (as a Jacobian numbered by model,
     * whose diagonal couples arbitrary equations and variables): the diagonal pairing would make them static pivots,
     * perturbed at every factorization. The weighted matching pairs on the values instead: no perturbed pivot, accurate
     * solves.
     */
    @Test
    void testUnusableDiagonalIsPairedOnTheValues() {
        Random random = new Random(11);
        int diagonalPairings = 0;
        int tests = 60;
        for (int test = 0; test < tests; test++) {
            int n = 3 + random.nextInt(30);
            // one test in three with the dominant entries on the diagonal: a usable diagonal
            int[] permutation = test % 3 == 0 ? IntStream.range(0, n).toArray() : random.ints(0, n).distinct().limit(n).toArray();
            double[][] a = new double[n][n];
            for (int j = 0; j < n; j++) {
                a[permutation[j]][j] = 4 + random.nextDouble();
                int i = random.nextInt(n);
                if (a[i][j] == 0) {
                    a[i][j] = random.nextDouble() - 0.5;
                }
            }
            Matrix m = new BlockLuMatrixFactory().create(n, n, 3 * n);
            DenseMatrix dense = new DenseMatrix(n, n);
            for (int j = 0; j < n; j++) {
                for (int i = 0; i < n; i++) {
                    // every diagonal entry present: explicit zeros, tiny values or the values of the matrix
                    double value = i == j && a[i][j] == 0 && random.nextBoolean() ? 1e-9 * a[permutation[j]][j] : a[i][j];
                    a[i][j] = value;
                    if (value != 0 || i == j) {
                        m.set(i, j, value);
                        dense.set(i, j, value);
                    }
                }
            }
            // relative threshold of the adapter (KLU default pivot tolerance), the dominant entry being the column maximum
            boolean unusable = false;
            for (int j = 0; j < n; j++) {
                unusable |= Math.abs(a[j][j]) <= 1e-3 * a[permutation[j]][j];
            }
            if (!unusable) {
                diagonalPairings++;
            }
            try (BlockLuDecomposition lu = (BlockLuDecomposition) m.decomposeLU();
                 LUDecomposition denseLu = dense.decomposeLU()) {
                assertEquals(!unusable, lu.isDiagonalPairing(), "test " + test);
                assertEquals(0, lu.getFactorization().report().perturbedPivots(), "test " + test);
                double[] b = random.doubles(n, -1, 1).toArray();
                double[] x = b.clone();
                double[] expected = b.clone();
                lu.solve(x);
                denseLu.solve(expected);
                assertClose(expected, x);
            }
        }
        // both outcomes exercised
        assertTrue(diagonalPairings > 0 && diagonalPairings < tests, "diagonal pairings " + diagonalPairings);
    }

    /**
     * Threshold of the diagonal check, relative to the largest entry of the column (1e-3, the KLU default pivot
     * tolerance), and duplicate diagonal entries, summed before the check.
     */
    @Test
    void testUsableDiagonalThresholdAndDuplicates() {
        assertDiagonalPairing(true, 2e-3);
        assertDiagonalPairing(false, 5e-4);
        assertDiagonalPairing(false, 0);
        assertDiagonalPairing(true, -2e-3);
        // duplicate diagonal entries (not consecutive, so not merged by the matrix): 1 + 1 usable, 1 - 1 cancels
        assertDuplicateDiagonalPairing(true, 1);
        assertDuplicateDiagonalPairing(false, -1);
    }

    /** Matrix [[d, 1], [1, 4]]: diagonal pairing expected or not, solution against the dense LU. */
    private static void assertDiagonalPairing(boolean expected, double d) {
        Matrix m = new BlockLuMatrixFactory().create(2, 2, 4);
        m.set(0, 0, d);
        m.set(1, 0, 1);
        m.set(0, 1, 1);
        m.set(1, 1, 4);
        assertSolvesAsDense(expected, m, new double[][] {{d, 1}, {1, 4}}, "d = " + d);
    }

    /** Matrix [[1 + second, 1], [1, 4]] with the diagonal entry of column 0 given as two duplicates. */
    private static void assertDuplicateDiagonalPairing(boolean expected, double second) {
        Matrix m = new BlockLuMatrixFactory().create(2, 2, 5);
        m.add(0, 0, 1);
        m.add(1, 0, 1);
        m.add(0, 0, second);
        m.add(0, 1, 1);
        m.add(1, 1, 4);
        assertSolvesAsDense(expected, m, new double[][] {{1 + second, 1}, {1, 4}}, "second duplicate " + second);
    }

    private static void assertSolvesAsDense(boolean expectedDiagonalPairing, Matrix m, double[][] a, String message) {
        try (BlockLuDecomposition lu = (BlockLuDecomposition) m.decomposeLU();
             LUDecomposition denseLu = fill(a, new DenseMatrixFactory().create(2, 2, 0)).decomposeLU()) {
            assertEquals(expectedDiagonalPairing, lu.isDiagonalPairing(), message);
            assertEquals(0, lu.getFactorization().report().perturbedPivots(), message);
            double[] x = {1, 2};
            double[] expected = x.clone();
            lu.solve(x);
            denseLu.solve(expected);
            assertClose(expected, x);
        }
    }
}
