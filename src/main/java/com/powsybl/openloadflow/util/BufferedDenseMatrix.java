/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.util;

import com.powsybl.math.matrix.DenseMatrix;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.DoubleBuffer;

/**
 * Dense matrix whose values are accessible in bulk, column-major: the same storage as a {@link DenseMatrix} (a direct,
 * little endian buffer, so that native LU decompositions use it as they use any dense matrix), created by Open Load Flow
 * for the right-hand sides of its multiple solves (e.g. sensitivity analysis), so that pure Java LU decompositions copy
 * them in bulk rather than element by element through {@link DenseMatrix#get} and {@link DenseMatrix#set}.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public class BufferedDenseMatrix extends DenseMatrix {

    private final ByteBuffer values;

    public BufferedDenseMatrix(int rowCount, int columnCount) {
        this(rowCount, columnCount, allocate(rowCount, columnCount));
    }

    private BufferedDenseMatrix(int rowCount, int columnCount, ByteBuffer values) {
        super(rowCount, columnCount, () -> values);
        this.values = values;
    }

    private static ByteBuffer allocate(int rowCount, int columnCount) {
        // the row and column counts are checked by the dense matrix
        return ByteBuffer.allocateDirect(Math.max(rowCount, 0) * Math.max(columnCount, 0) * Double.BYTES).order(ByteOrder.LITTLE_ENDIAN);
    }

    /**
     * Returns a view of the values, column-major (the value at row {@code i} and column {@code j} at index
     * {@code j * rowCount + i}), sharing the storage of the matrix.
     */
    public DoubleBuffer getValues() {
        return values.duplicate().order(ByteOrder.LITTLE_ENDIAN).asDoubleBuffer();
    }
}
