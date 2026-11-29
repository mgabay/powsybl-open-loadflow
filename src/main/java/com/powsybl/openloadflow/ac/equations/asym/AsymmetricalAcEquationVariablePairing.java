/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.ac.equations.asym;

import com.powsybl.openloadflow.ac.equations.AcEquationType;
import com.powsybl.openloadflow.ac.equations.AcVariableType;
import com.powsybl.openloadflow.equations.EquationVariablePairing;

import java.util.Objects;

/**
 * Natural pairing of the asymmetrical AC equations: the pairing of the balanced AC equations for the positive sequence
 * (power balances, targets and controls), and for each bus and each of the zero and negative sequences, the two
 * Cartesian parts of the sequence current balance {@code (Ix, Iy)} with the polar sequence voltage {@code (V, phi)}
 * of the same bus: {@code (Ix, phi)} and {@code (Iy, V)}.
 * <p>
 * The derivatives of a sequence current balance with respect to the sequence voltage of its own bus form the 2x2
 * block {@code |Y| R(angle(Y) + phi) diag(1, V)} (R a rotation, Y the self admittance of the bus in that sequence).
 * It is nonsingular whatever the sequence angle phi, as long as V is not zero, so the four items always belong
 * together. But which entry of each row dominates rotates with phi, i.e. with the absolute sequence angle, which is
 * physical (it depends on the phase and on the nature, active or reactive, of the unbalance) and can be anywhere on
 * the circle: unlike the power balances of the positive sequence, which depend only on angle differences, no fixed
 * scalar orientation inside the block is right in every state.
 * <p>
 * By default, the orientation is fixed: it is the dominant one at the initial state of every asymmetrical load flow
 * (sequence angles 0) on inductive networks, where {@code dIx/dV = G cos(phi) - B sin(phi)} is small, or exactly zero
 * without resistance, and it is the analog of the positive sequence pairs (active part with the angle, reactive part
 * with the magnitude). It can be wrong after a structure change at a state where the sequence angles have rotated by
 * about 90 degrees, which the pivoting of the solver repairs. Optionally, the orientation is chosen from the current
 * Jacobian values at each pairing computation: {@code (Ix, V), (Iy, phi)} if
 * {@code |dIx/dV dIy/dphi| > |dIx/dphi dIy/dV|}, else the default one. This compares the two diagonals of the 2x2
 * block by the product of their entries, which does not depend on the scaling of the equations and variables, and
 * follows the rotation.
 * <p>
 * Once every item of a bus is paired, the solver layout, which orders the pairs by variable, gives the six items of
 * the bus (three sequences) consecutive positions.
 * <p>
 * Rectangular sequence voltages {@code (Vx, Vy)} would make these derivatives constant ({@code |Y| R(angle(Y))}), with
 * fixed natural pairs and no singularity at a zero sequence voltage.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class AsymmetricalAcEquationVariablePairing implements EquationVariablePairing<AcVariableType, AcEquationType> {

    /**
     * Equations and variables of the zero and negative sequences.
     */
    private enum Sequence {
        ZERO(AcEquationType.BUS_TARGET_IX_ZERO, AcEquationType.BUS_TARGET_IY_ZERO, AcVariableType.BUS_V_ZERO, AcVariableType.BUS_PHI_ZERO),
        NEGATIVE(AcEquationType.BUS_TARGET_IX_NEGATIVE, AcEquationType.BUS_TARGET_IY_NEGATIVE, AcVariableType.BUS_V_NEGATIVE, AcVariableType.BUS_PHI_NEGATIVE);

        private final AcEquationType ix;

        private final AcEquationType iy;

        private final AcVariableType v;

        private final AcVariableType phi;

        Sequence(AcEquationType ix, AcEquationType iy, AcVariableType v, AcVariableType phi) {
            this.ix = ix;
            this.iy = iy;
            this.v = v;
            this.phi = phi;
        }
    }

    /**
     * Block groups of the zero and negative sequence voltages, distinct from the groups of the positive sequence pairing.
     */
    private static final int ZERO_SEQUENCE_BLOCK_GROUP = 100;
    private static final int NEGATIVE_SEQUENCE_BLOCK_GROUP = 101;

    private final EquationVariablePairing<AcVariableType, AcEquationType> positiveSequencePairing;

    private final boolean valueBased;

    /**
     * @param positiveSequencePairing the pairing of the balanced AC equations, applied first (it does not involve the
     *                                zero and negative sequence equations and variables)
     * @param valueBased true to orient the sequence pairs from the Jacobian values, false for the fixed orientation
     */
    AsymmetricalAcEquationVariablePairing(EquationVariablePairing<AcVariableType, AcEquationType> positiveSequencePairing,
                                          boolean valueBased) {
        this.positiveSequencePairing = Objects.requireNonNull(positiveSequencePairing);
        this.valueBased = valueBased;
    }

    @Override
    public void pair(Context<AcVariableType, AcEquationType> context) {
        positiveSequencePairing.pair(context);
        for (Sequence sequence : Sequence.values()) {
            for (int busNum : context.getEquationElementNums(sequence.ix)) {
                int ixColumn = context.getColumn(sequence.ix, busNum);
                int iyColumn = context.getColumn(sequence.iy, busNum);
                int vRow = context.getRow(sequence.v, busNum);
                int phiRow = context.getRow(sequence.phi, busNum);
                if (valueBased && isIxWithMagnitudeDominant(context, ixColumn, iyColumn, vRow, phiRow)) {
                    context.pair(ixColumn, vRow);
                    context.pair(iyColumn, phiRow);
                } else {
                    context.pair(ixColumn, phiRow);
                    context.pair(iyColumn, vRow);
                }
            }
        }
    }

    /**
     * The zero and negative sequence voltages of a bus are two more 2x2 blocks (decision D7 of the block LU solver
     * design: three sequence blocks per bus, rather than one 6x6 block), the other variables are grouped as by the
     * positive sequence pairing.
     */
    @Override
    public int getBlockGroup(AcVariableType variableType) {
        return switch (variableType) {
            case BUS_PHI_ZERO, BUS_V_ZERO -> ZERO_SEQUENCE_BLOCK_GROUP;
            case BUS_PHI_NEGATIVE, BUS_V_NEGATIVE -> NEGATIVE_SEQUENCE_BLOCK_GROUP;
            default -> positiveSequencePairing.getBlockGroup(variableType);
        };
    }

    /**
     * @return true if the diagonal (Ix, V), (Iy, phi) of the 2x2 block dominates the other one by the product of its
     * entries (a tie keeps the default orientation, e.g. for an incomplete block, whose missing entries are 0 and
     * whose pairs are rejected anyway)
     */
    private static boolean isIxWithMagnitudeDominant(Context<AcVariableType, AcEquationType> context, int ixColumn, int iyColumn,
                                                     int vRow, int phiRow) {
        return Math.abs(context.getValue(ixColumn, vRow) * context.getValue(iyColumn, phiRow))
                > Math.abs(context.getValue(ixColumn, phiRow) * context.getValue(iyColumn, vRow));
    }
}
