/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.ac;

import java.util.function.Supplier;

/**
 * Runs code (a load flow, a security or a sensitivity analysis through its provider) with or without preservation of
 * the Jacobian matrix structure, an internal AC load flow parameter that is not exposed in the load flow parameters.
 * The default value is static: tests using it must not run concurrently with other tests.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public final class JacobianStructurePreservationTestUtil {

    private JacobianStructurePreservationTestUtil() {
    }

    public static <T> T run(boolean preserveJacobianStructure, Supplier<T> supplier) {
        boolean previous = AcLoadFlowParameters.preserveJacobianStructureDefaultValue;
        AcLoadFlowParameters.preserveJacobianStructureDefaultValue = preserveJacobianStructure;
        try {
            return supplier.get();
        } finally {
            AcLoadFlowParameters.preserveJacobianStructureDefaultValue = previous;
        }
    }
}
