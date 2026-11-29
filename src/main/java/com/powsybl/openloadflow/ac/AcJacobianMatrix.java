/**
 * Copyright (c) 2023, RTE (http://www.rte-france.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.ac;

import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.openloadflow.ac.equations.AcEquationType;
import com.powsybl.openloadflow.ac.equations.AcVariableType;
import com.powsybl.openloadflow.equations.EquationSystem;
import com.powsybl.openloadflow.equations.JacobianMatrix;
import com.powsybl.openloadflow.network.AbstractLfNetworkListener;
import com.powsybl.openloadflow.network.LfLoad;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.LfNetworkListener;

import java.util.Objects;

/**
 * @author Geoffroy Jamgotchian {@literal <geoffroy.jamgotchian at rte-france.com>}
 */
public class AcJacobianMatrix extends JacobianMatrix<AcVariableType, AcEquationType> {

    private final LfNetwork network;

    private final LfNetworkListener networkListener = new AbstractLfNetworkListener() {

        private void onLoadTargetChange(LfLoad load) {
            load.getLoadModel().ifPresent(ignored -> updateStatus(Status.VALUES_INVALID));
        }

        @Override
        public void onLoadActivePowerTargetChange(LfLoad load, double oldTargetP, double newTargetP) {
            onLoadTargetChange(load);
        }

        @Override
        public void onLoadReactivePowerTargetChange(LfLoad load, double oldTargetQ, double newTargetQ) {
            onLoadTargetChange(load);
        }
    };

    /**
     * @param naturalPairing see {@link JacobianMatrix#JacobianMatrix(EquationSystem, MatrixFactory, boolean, boolean, boolean)}
     * @param preserveStructure whether the matrix preserves its structure, see
     *                          {@link JacobianMatrix#JacobianMatrix(EquationSystem, MatrixFactory, boolean, boolean, boolean)}
     */
    public AcJacobianMatrix(EquationSystem<AcVariableType, AcEquationType> equationSystem, MatrixFactory matrixFactory,
                            LfNetwork network, boolean naturalPairing, boolean preserveStructure) {
        super(equationSystem, matrixFactory, true, naturalPairing, preserveStructure);
        this.network = Objects.requireNonNull(network);
        network.addListener(networkListener);
    }

    /**
     * An AC Jacobian matrix that does not preserve its structure.
     *
     * @param naturalPairing see {@link JacobianMatrix#JacobianMatrix(EquationSystem, MatrixFactory, boolean, boolean, boolean)}
     */
    public AcJacobianMatrix(EquationSystem<AcVariableType, AcEquationType> equationSystem, MatrixFactory matrixFactory,
                            LfNetwork network, boolean naturalPairing) {
        this(equationSystem, matrixFactory, network, naturalPairing, false);
    }

    /**
     * An AC Jacobian matrix without natural pairing, that does not preserve its structure: the LU decomposition gets the
     * Jacobian in model numbering.
     */
    public AcJacobianMatrix(EquationSystem<AcVariableType, AcEquationType> equationSystem, MatrixFactory matrixFactory,
                            LfNetwork network) {
        this(equationSystem, matrixFactory, network, false);
    }

    /**
     * Pairs the equations of a lost bus with its variables as in the decoupled load flow: the active power balance
     * mainly determines the voltage angle, the reactive power balance the voltage magnitude (weak P-V and Q-phi
     * coupling), and the target equations their own variable.
     */
    @Override
    protected AcVariableType getPairedVariableType(AcEquationType equationType) {
        return switch (equationType) {
            case BUS_TARGET_P, BUS_TARGET_PHI -> AcVariableType.BUS_PHI;
            case BUS_TARGET_Q, BUS_TARGET_V -> AcVariableType.BUS_V;
            default -> null;
        };
    }

    /**
     * The voltage magnitude for the reactive power distribution of a controller as for its reactive power balance or
     * voltage target, and the voltage angle for the slack distribution of a bus as for its active power balance: the
     * equations a switch of control or of slack distribution puts in the place of one another.
     */
    @Override
    protected AcVariableType getSlotVariableType(AcEquationType equationType) {
        return switch (equationType) {
            case DISTR_Q -> AcVariableType.BUS_V;
            case BUS_DISTR_SLACK_P -> AcVariableType.BUS_PHI;
            default -> getPairedVariableType(equationType);
        };
    }

    @Override
    public void close() {
        super.close();
        network.removeListener(networkListener);
    }
}
