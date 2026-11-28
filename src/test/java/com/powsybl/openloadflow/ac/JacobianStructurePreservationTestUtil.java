/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.ac;

import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.openloadflow.OpenLoadFlowParameters;

/**
 * Sets the preservation of the Jacobian matrix structure in the load flow parameters of a load flow, a security or a
 * sensitivity analysis, keeping the other Open Load Flow parameters.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
public final class JacobianStructurePreservationTestUtil {

    private JacobianStructurePreservationTestUtil() {
    }

    public static void setPreserveJacobianStructure(LoadFlowParameters parameters, boolean preserveJacobianStructure) {
        // OpenLoadFlowParameters.create would replace an existing extension, with its other parameters
        OpenLoadFlowParameters parametersExt = parameters.getExtension(OpenLoadFlowParameters.class);
        if (parametersExt == null) {
            parametersExt = OpenLoadFlowParameters.create(parameters);
        }
        parametersExt.setPreserveJacobianStructure(preserveJacobianStructure);
    }
}
