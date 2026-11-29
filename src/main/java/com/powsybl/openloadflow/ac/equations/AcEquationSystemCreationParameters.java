/**
 * Copyright (c) 2020, RTE (http://www.rte-france.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.ac.equations;

/**
 * @author Geoffroy Jamgotchian {@literal <geoffroy.jamgotchian at rte-france.com>}
 */
public class AcEquationSystemCreationParameters {

    private final boolean forceA1Var;

    private boolean valueBasedSequencePairing;

    public AcEquationSystemCreationParameters() {
        this(false);
    }

    public AcEquationSystemCreationParameters(boolean forceA1Var) {
        this.forceA1Var = forceA1Var;
    }

    public boolean isForceA1Var() {
        return forceA1Var;
    }

    /**
     * @return true if the asymmetrical load flow orients the pairs of its sequence current balances with the
     * sequence voltages from the Jacobian values, false (default) for the fixed orientation (see
     * {@code AsymmetricalAcEquationVariablePairing})
     */
    public boolean isValueBasedSequencePairing() {
        return valueBasedSequencePairing;
    }

    /**
     * See the {@code asymmetricalValueBasedSequencePairing} load flow parameter.
     */
    public AcEquationSystemCreationParameters setValueBasedSequencePairing(boolean valueBasedSequencePairing) {
        this.valueBasedSequencePairing = valueBasedSequencePairing;
        return this;
    }

    @Override
    public String toString() {
        return "AcEquationSystemCreationParameters(" +
                "forceA1Var=" + forceA1Var +
                ", valueBasedSequencePairing=" + valueBasedSequencePairing +
                ')';
    }
}
