/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.ac.equations;

import com.powsybl.openloadflow.equations.EquationVariablePairing;
import com.powsybl.openloadflow.network.*;

import java.util.List;
import java.util.Objects;
import java.util.Optional;

import static com.powsybl.openloadflow.ac.equations.AcEquationType.*;
import static com.powsybl.openloadflow.ac.equations.AcVariableType.*;

/**
 * Natural pairing of the AC equations with the variables they mainly determine.
 * <p>
 * Every pair stays within one half of the decoupled load flow (active power with angles, reactive power with
 * voltages), where the derivatives dominate on transmission networks (the basis of the fast decoupled load flow,
 * Stott and Alsac 1974). Pairs are proposed in priority order, the first accepted proposal of an equation or a
 * variable wins:
 * <ol>
 *     <li>target equations with their own variable (angle reference, voltage targets, constant ratio, phase shift
 *     and susceptance, dummy flows of opened zero impedance branches, DC grounding, converter set points, the DC
 *     voltage of a converter in DC voltage mode). These are single-variable equations, apart from generator slopes,
 *     so any perfect matching contains them;</li>
 *     <li>balance and distribution equations with their element's own variable: active power with the angle,
 *     reactive power with the voltage (when not taken by a voltage target), reactive power, ratio and susceptance
 *     distribution with the controller's own variable, phase shifter flow with its phase shift, converter droop with
 *     the converter active power, DC current balance with the DC voltage;</li>
 *     <li>control cross pairs, for equations whose own variable is taken by a control: the reactive power balance of
 *     a remotely controlled bus (or its reactive power distribution, if the controlled bus is itself a controller
 *     other than the first one) with the free control variable of the controller that has no equation of its own
 *     (voltage of the first enabled generator bus, ratio of the first enabled transformer, susceptance of the first
 *     enabled shunt), the reactive power flow target of a branch with the voltage of its first enabled generator bus,
 *     the current balance of a DC bus whose voltage is set by a converter with the converter active power, and the
 *     reactive power balance of a bus whose voltage a converter controls with the converter reactive power. Such a
 *     pair is accepted only if the controller acts directly on the equation (structural entry), e.g. a generator
 *     connected to the controlled bus through its step-up transformer; otherwise both are left to the solver.</li>
 * </ol>
 * Anything left unpaired gets the structural pairing of the Jacobian layout, then is left to the solver.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class AcEquationVariablePairing implements EquationVariablePairing<AcVariableType, AcEquationType> {

    private final LfNetwork network;

    AcEquationVariablePairing(LfNetwork network) {
        this.network = Objects.requireNonNull(network);
    }

    @Override
    public void pair(Context<AcVariableType, AcEquationType> context) {
        pairTargets(context);
        pairOwnVariables(context);
        pairControls(context);
    }

    /**
     * Propose to pair each active equation of a type with the variable of the same element. Each equation only competes
     * for its own element's variable, so the order of such passes matters only between equation types sharing a
     * variable type.
     */
    private static void pairWithOwnVariable(Context<AcVariableType, AcEquationType> context, AcEquationType equationType,
                                            AcVariableType variableType) {
        for (int elementNum : context.getEquationElementNums(equationType)) {
            context.pair(equationType, elementNum, variableType, elementNum);
        }
    }

    private void pairTargets(Context<AcVariableType, AcEquationType> context) {
        pairWithOwnVariable(context, BUS_TARGET_PHI, BUS_PHI);
        pairWithOwnVariable(context, BUS_TARGET_V, BUS_V);
        pairWithOwnVariable(context, BRANCH_TARGET_ALPHA1, BRANCH_ALPHA1);
        pairWithOwnVariable(context, BRANCH_TARGET_RHO1, BRANCH_RHO1);
        pairWithOwnVariable(context, DUMMY_TARGET_P, DUMMY_P);
        pairWithOwnVariable(context, DUMMY_TARGET_Q, DUMMY_Q);
        pairWithOwnVariable(context, SHUNT_TARGET_B, SHUNT_B);
        // before the converters: the voltage of a grounded DC bus is not available for a DC voltage control
        pairWithOwnVariable(context, DC_BUS_GROUND, DC_BUS_V);
        for (LfVoltageSourceConverter converter : network.getVoltageSourceConverters()) {
            context.pair(AC_CONV_TARGET_P_REF, converter.getNum(), CONV_P_AC, converter.getNum());
            context.pair(AC_CONV_TARGET_Q_REF, converter.getNum(), CONV_Q_AC, converter.getNum());
            // v1 - v2 = target: the converter sets the voltage of its first DC bus, or of the second one if the first
            // is grounded
            if (!context.pair(DC_BUS_TARGET_V_REF, converter.getNum(), DC_BUS_V, converter.getDcBus1().getNum())) {
                context.pair(DC_BUS_TARGET_V_REF, converter.getNum(), DC_BUS_V, converter.getDcBus2().getNum());
            }
        }
    }

    private static void pairOwnVariables(Context<AcVariableType, AcEquationType> context) {
        // a balance equation before a distribution equation of the same bus, if both are active
        pairWithOwnVariable(context, BUS_TARGET_P, BUS_PHI);
        pairWithOwnVariable(context, BUS_DISTR_SLACK_P, BUS_PHI);
        pairWithOwnVariable(context, BUS_TARGET_Q, BUS_V);
        pairWithOwnVariable(context, DISTR_Q, BUS_V);
        pairWithOwnVariable(context, DISTR_RHO, BRANCH_RHO1);
        // accepted only if the controlled branch is the phase shifter itself (phase shift in the flow)
        pairWithOwnVariable(context, BRANCH_TARGET_P1, BRANCH_ALPHA1);
        pairWithOwnVariable(context, BRANCH_TARGET_P2, BRANCH_ALPHA1);
        pairWithOwnVariable(context, DISTR_SHUNT_B, SHUNT_B);
        pairWithOwnVariable(context, DC_BUS_TARGET_I, DC_BUS_V);
        pairWithOwnVariable(context, ACDC_CONV_DC_DROOP, CONV_P_AC);
    }

    private void pairControls(Context<AcVariableType, AcEquationType> context) {
        // remote voltage controls, from the controlled buses with an active voltage target equation
        for (int busNum : context.getEquationElementNums(BUS_TARGET_V)) {
            LfBus bus = network.getBus(busNum);
            // a generator voltage control is known by its controlled bus and by each of its controller buses: visited
            // once, from its controlled bus; transformer and shunt voltage controls are known by their controlled bus only
            bus.getGeneratorVoltageControl()
                    .filter(vc -> vc.getControlledBus() == bus)
                    .ifPresent(vc -> pairRemoteVoltageControl(context, vc, BUS_TARGET_Q, DISTR_Q, BUS_V));
            bus.getTransformerVoltageControl()
                    .ifPresent(vc -> pairRemoteVoltageControl(context, vc, BRANCH_TARGET_RHO1, DISTR_RHO, BRANCH_RHO1));
            bus.getShuntVoltageControl()
                    .ifPresent(vc -> pairRemoteVoltageControl(context, vc, SHUNT_TARGET_B, DISTR_SHUNT_B, SHUNT_B));
        }
        // branch reactive power controls (looked for only if a reactive power flow target is active)
        if (context.getEquationElementNums(BRANCH_TARGET_Q1).length > 0 || context.getEquationElementNums(BRANCH_TARGET_Q2).length > 0) {
            for (LfBranch branch : network.getBranches()) {
                branch.getGeneratorReactivePowerControl().ifPresent(rpc -> {
                    int column = context.getColumn(branchTargetQ(rpc.getControlledSide()), branch.getNum());
                    if (column != -1) {
                        findFreeController(context, rpc.getControllerBuses(), BUS_TARGET_Q, DISTR_Q)
                                .ifPresent(controllerBus -> context.pair(column, context.getRow(BUS_V, controllerBus.getNum())));
                    }
                });
            }
        }
        for (LfVoltageSourceConverter converter : network.getVoltageSourceConverters()) {
            // DC voltage control: the converter active power balances the current of the DC bus whose voltage it sets.
            // Proposed for both DC buses and whatever the control mode: the current balance of a DC bus whose voltage is
            // not set by a converter is already paired with that voltage, and the active power of a converter in active
            // power or droop mode is already paired with its own equation, so these proposals are then rejected
            int pAcRow = context.getRow(CONV_P_AC, converter.getNum());
            context.pair(context.getColumn(DC_BUS_TARGET_I, converter.getDcBus1().getNum()), pAcRow);
            context.pair(context.getColumn(DC_BUS_TARGET_I, converter.getDcBus2().getNum()), pAcRow);
            // AC voltage control: the converter is the reactive power source of its bus
            if (context.getColumn(AC_CONV_TARGET_Q_REF, converter.getNum()) == -1) {
                context.pair(BUS_TARGET_Q, converter.getBus1().getNum(), CONV_Q_AC, converter.getNum());
            }
        }
    }

    /**
     * Pair the reactive power balance of a controlled bus, whose voltage is taken by its voltage target, with the free
     * control variable of the controller that has neither a control equation nor a distribution equation (the first
     * enabled one). If the controlled bus is itself a controller other than the first one, its reactive power balance
     * is a distribution equation, which sums the reactive power of all the controllers: it pairs the same way. A
     * generator control whose first enabled controller is the controlled bus itself (local control, possibly shared
     * with remote controllers) gives no cross pair: the voltage target of that bus takes its own voltage.
     */
    private static <T extends LfElement> void pairRemoteVoltageControl(Context<AcVariableType, AcEquationType> context,
                                                                       VoltageControl<T> voltageControl,
                                                                       AcEquationType controlEquationType,
                                                                       AcEquationType distributionEquationType,
                                                                       AcVariableType controlVariableType) {
        if (voltageControl.getMergeStatus() != VoltageControl.MergeStatus.MAIN) {
            return;
        }
        int controlledBusNum = voltageControl.getControlledBus().getNum();
        int qColumn = context.getColumn(BUS_TARGET_Q, controlledBusNum);
        if (qColumn == -1) {
            qColumn = context.getColumn(DISTR_Q, controlledBusNum);
        }
        int column = qColumn;
        findFreeController(context, voltageControl.getMergedControllerElements(), controlEquationType, distributionEquationType)
                .filter(controller -> !(controller instanceof LfBus controllerBus && controllerBus.getNum() == controlledBusNum))
                .ifPresent(controller -> context.pair(column, context.getRow(controlVariableType, controller.getNum())));
    }

    private static <T extends LfElement> Optional<T> findFreeController(Context<AcVariableType, AcEquationType> context, List<T> controllers,
                                                                        AcEquationType controlEquationType,
                                                                        AcEquationType distributionEquationType) {
        for (T controller : controllers) {
            if (!controller.isDisabled()
                    && context.getColumn(controlEquationType, controller.getNum()) == -1
                    && context.getColumn(distributionEquationType, controller.getNum()) == -1) {
                return Optional.of(controller);
            }
        }
        return Optional.empty();
    }
}
