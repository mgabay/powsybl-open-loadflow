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
import com.powsybl.openloadflow.lu.LuCounters;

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

    /**
     * Factorizes the current values of the current matrix, and keeps this factorization as the reference of the next
     * ones: from now on, {@link #update(boolean) update(false)} of this matrix (values and zeros changed, e.g. by a
     * contingency) recomputes only the parts of the factors that depend on changed values (design decision D52). Meant
     * for the base state of a security or sensitivity analysis, from which every contingency starts.
     *
     * @throws com.powsybl.math.matrix.MatrixException as {@link #update(boolean)}; there is then no reference
     */
    void factorizeReference();

    /**
     * Returns the operation counters of the decomposition (factorizations by kind, solves, refinements).
     */
    LuCounters getCounters();
}
