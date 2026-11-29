/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.util.lu;

import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.openloadflow.lu.BlockStructure;
import com.powsybl.openloadflow.lu.LuOptions;

import java.util.Objects;

/**
 * Factory of {@link BlockLuMatrix}: sparse matrices decomposed by the pure Java block LU solver of
 * {@link com.powsybl.openloadflow.lu} instead of the native KLU solver of
 * {@link com.powsybl.math.matrix.SparseMatrixFactory}. Can be injected wherever Open Load Flow takes a
 * {@link MatrixFactory} (providers, load flow parameters).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public class BlockLuMatrixFactory implements MatrixFactory {

    private final LuOptions options;

    /**
     * Relative tolerance of the change detection of partial factorizations ({@link LuOptions#partialChangeTolerance()}):
     * 2^-48, 16 to 32 ulps of the larger value. The Jacobian of each contingency of a security or sensitivity analysis starts from the base state
     * restored from the network, whose voltage magnitudes went through a per-unit to kV conversion and back: they
     * differ from those of the base state factorized as the reference by an ulp, and so do the derivatives of their
     * buses, by a few ulps. Compared bit for bit, every voltage controlled bus would count as changed and the
     * factorization would rarely be partial. The factorized matrix then differs from the given one by at most 2^-48
     * relatively, componentwise, which adds about as much to the backward error of the solves (3.6e-15, against a
     * target of 1e-13; measured on the real Jacobian dumps: at most 3.4e-15).
     */
    public static final double PARTIAL_CHANGE_TOLERANCE = 0x1.0p-48;

    /**
     * Creates a factory with the default solver options, plus the grouping of paired columns into 2x2 blocks
     * ({@link LuOptions#supervariables()}), since the generic path of the adapter does not get the blocks of the
     * matrix, and the change tolerance of partial factorizations {@link #PARTIAL_CHANGE_TOLERANCE}.
     */
    public BlockLuMatrixFactory() {
        this(LuOptions.builder().supervariables(true).partialChangeTolerance(PARTIAL_CHANGE_TOLERANCE).build());
    }

    /**
     * Creates a factory with the given solver options.
     */
    public BlockLuMatrixFactory(LuOptions options) {
        this.options = Objects.requireNonNull(options);
    }

    /**
     * Returns the solver options.
     */
    public LuOptions getOptions() {
        return options;
    }

    @Override
    public BlockLuMatrix create(int rowCount, int columnCount, int estimatedValueCount) {
        return new BlockLuMatrix(rowCount, columnCount, estimatedValueCount, options);
    }

    /**
     * Creates a square matrix at once from compressed sparse column arrays, kept without copy (the element index of
     * an entry, for {@link BlockLuMatrix#setAtIndex} and the like, is its position in the arrays), with the pairing and
     * blocks of its columns known by the creator: its LU decomposition uses them instead of grouping columns and
     * pairing them itself, and does not use {@link LuOptions#supervariables()}. Rows may be unsorted and repeated in a
     * column, repeated entries being summed. Open Load Flow uses it for the solver layout of its Jacobians with natural
     * pairing.
     *
     * @param columnStart start of each column in the entry arrays, of length {@code n + 1}, starting at 0
     * @param rowIndices row of each entry
     * @param values value of each entry
     * @param blockStructure pairing and blocks of the columns, whose order {@code n} is the matrix order
     * @throws com.powsybl.math.matrix.MatrixException if the arrays are inconsistent
     */
    public BlockLuMatrix create(int[] columnStart, int[] rowIndices, double[] values, BlockStructure blockStructure) {
        return new BlockLuMatrix(columnStart, rowIndices, values, blockStructure, options);
    }
}
