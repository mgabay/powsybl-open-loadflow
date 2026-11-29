/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.util;

import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.LUDecomposition;
import com.powsybl.math.matrix.MatrixException;
import com.powsybl.math.matrix.SparseMatrixFactory;
import org.junit.jupiter.api.Test;

import java.nio.DoubleBuffer;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Values of a {@link BufferedDenseMatrix}: column-major, shared with the matrix, and usable by native solves as any
 * dense matrix.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class BufferedDenseMatrixTest {

    @Test
    void testValues() {
        BufferedDenseMatrix m = new BufferedDenseMatrix(3, 2);
        m.set(2, 1, 5);
        m.set(1, 0, -1);
        DoubleBuffer values = m.getValues();
        assertEquals(6, values.capacity());
        assertEquals(5, values.get(5), 0);
        assertEquals(-1, values.get(1), 0);
        values.put(3, 7);
        assertEquals(7, m.get(0, 1), 0);
        assertEquals(0, new BufferedDenseMatrix(0, 4).getValues().capacity());
        assertThrows(MatrixException.class, () -> new BufferedDenseMatrix(-1, 2));
        assertThrows(MatrixException.class, () -> new BufferedDenseMatrix(2, -1));
    }

    @Test
    void testNativeSolve() {
        DenseMatrix a = new DenseMatrix(2, 2);
        a.set(0, 0, 2);
        a.set(1, 0, 1);
        a.set(0, 1, 1);
        a.set(1, 1, 3);
        BufferedDenseMatrix b = new BufferedDenseMatrix(2, 1);
        b.set(0, 0, 3);
        b.set(1, 0, 4);
        try (LUDecomposition lu = a.toSparse().to(new SparseMatrixFactory()).decomposeLU()) {
            lu.solve(b);
        }
        assertEquals(1, b.get(0, 0), 1e-15);
        assertEquals(1, b.get(1, 0), 1e-15);
    }
}
