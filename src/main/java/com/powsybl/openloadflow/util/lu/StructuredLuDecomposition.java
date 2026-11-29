/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.util.lu;

import com.powsybl.math.matrix.LUDecomposition;
import com.powsybl.math.matrix.Matrix;

/**
 * LU decomposition with operations that use the structure of the matrix beyond the {@link LUDecomposition} contract,
 * implemented by the block LU decomposition (design decision D50). The Jacobian matrix of Open Load Flow uses them when
 * its decomposition implements this interface; other decompositions keep the plain contract.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public interface StructuredLuDecomposition extends LUDecomposition {

    /**
     * Makes the decomposition factorize another matrix of the same order from now on, without a new symbolic analysis,
     * if its pattern fits in the one analysed: every entry inside the block pattern of the factors (e.g. the reactive
     * power balance of a bus taking the place of its voltage target, whose derivatives are in the blocks of the active
     * power balance of the same bus). The next {@link #update(boolean)} factorizes its values; solves are not available
     * until then. The matrix the decomposition was created for can be given back at any time.
     *
     * @param matrix the matrix, created by the same factory with the same block structure
     * @return true if the decomposition now factorizes this matrix, false if its pattern does not fit (the decomposition
     * is then unchanged)
     */
    boolean useMatrix(Matrix matrix);
}
