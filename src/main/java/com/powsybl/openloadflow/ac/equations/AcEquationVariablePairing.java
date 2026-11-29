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

import java.util.*;
import java.util.function.IntUnaryOperator;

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
 *     <li>zero impedance trees (connected buses through zero impedance branches of the spanning tree), seen as
 *     single electrical nodes: the angle (resp. voltage) is propagated from the reference (resp. voltage target) bus
 *     outward through the angle (resp. voltage) equality equations, and the dummy flow of each branch is fixed by the
 *     balance of the subtree behind it, toward the bus without balance equation (slack bus, first controller of a
 *     remote voltage control). A tree controlled from outside, or containing the controller of an outside bus, is
 *     closed through a control cross pair of the last step;</li>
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
        RemoteControls remoteControls = findRemoteControls(context);
        pairTargets(context);
        pairZeroImpedanceTrees(context, remoteControls);
        pairOwnVariables(context);
        pairControls(context, remoteControls);
    }

    /**
     * Blocks of a bus (voltage angle and magnitude), of a zero impedance branch (dummy active and reactive flows) and
     * of a converter (active and reactive power at the AC side): the 2x2 blocks of the coupled active and reactive
     * halves of the load flow. Ratios, phase shifts, susceptances and DC voltages are blocks of their own.
     */
    @Override
    public int getBlockGroup(AcVariableType variableType) {
        return switch (variableType) {
            case BUS_PHI, BUS_V -> 0;
            case DUMMY_P, DUMMY_Q -> 1;
            case CONV_P_AC, CONV_Q_AC -> 2;
            default -> -1;
        };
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

    private void pairControls(Context<AcVariableType, AcEquationType> context, RemoteControls remoteControls) {
        // remote voltage controls: the reactive power balance of the controlled bus, whose voltage is taken by its
        // voltage target, with the free control variable (inside a zero impedance tree, already done by the tree rule)
        for (RemoteControl control : remoteControls.controls) {
            context.pair(Half.REACTIVE.getBalanceColumn(context, control.controlledBusNum()), control.controlRow());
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
     * Remote voltage control: controlled bus, row of the free control variable (of the first enabled controller) and,
     * for a generator control, the bus of that controller (-1 otherwise).
     */
    private record RemoteControl(int controlledBusNum, int controlRow, int controllerBusNum) {
    }

    /**
     * The active remote voltage controls, indexed by controlled bus and by controller bus, so that the zero impedance
     * tree rule finds the controls of a tree in time linear in the tree size.
     */
    private static final class RemoteControls {

        private final List<RemoteControl> controls;

        private final BusIndex byControlledBus;

        private final BusIndex byControllerBus;

        private RemoteControls(List<RemoteControl> controls, int busCount) {
            this.controls = controls;
            byControlledBus = new BusIndex(busCount, controls.size(), i -> controls.get(i).controlledBusNum());
            byControllerBus = new BusIndex(busCount, controls.size(), i -> controls.get(i).controllerBusNum());
        }
    }

    /**
     * Items (numbered from 0) grouped by bus number, in item order (compressed storage: the items of bus b are
     * {@code items[start[b]]} to {@code items[start[b + 1] - 1]}).
     */
    private static final class BusIndex {

        private final int[] start;

        private final int[] items;

        private BusIndex(int busCount, int itemCount, IntUnaryOperator busOfItem) {
            start = new int[busCount + 1];
            for (int item = 0; item < itemCount; item++) {
                int busNum = busOfItem.applyAsInt(item);
                if (busNum >= 0) {
                    start[busNum + 1]++;
                }
            }
            for (int busNum = 0; busNum < busCount; busNum++) {
                start[busNum + 1] += start[busNum];
            }
            items = new int[start[busCount]];
            int[] next = Arrays.copyOf(start, busCount);
            for (int item = 0; item < itemCount; item++) {
                int busNum = busOfItem.applyAsInt(item);
                if (busNum >= 0) {
                    items[next[busNum]++] = item;
                }
            }
        }
    }

    /**
     * Find the active remote voltage controls and their free control variable, from the active equations only (before
     * any pair is proposed).
     */
    private RemoteControls findRemoteControls(Context<AcVariableType, AcEquationType> context) {
        List<RemoteControl> remoteControls = new ArrayList<>();
        // active controls only: controlled buses with an active voltage target equation
        for (int busNum : context.getEquationElementNums(BUS_TARGET_V)) {
            LfBus bus = network.getBus(busNum);
            // a generator voltage control is known by its controlled bus and by each of its controller buses: visited
            // once, from its controlled bus; transformer and shunt voltage controls are known by their controlled bus only
            bus.getGeneratorVoltageControl()
                    .filter(vc -> vc.getControlledBus() == bus)
                    .ifPresent(vc -> addRemoteControl(context, vc, BUS_TARGET_Q, DISTR_Q, BUS_V, remoteControls));
            bus.getTransformerVoltageControl()
                    .ifPresent(vc -> addRemoteControl(context, vc, BRANCH_TARGET_RHO1, DISTR_RHO, BRANCH_RHO1, remoteControls));
            bus.getShuntVoltageControl()
                    .ifPresent(vc -> addRemoteControl(context, vc, SHUNT_TARGET_B, DISTR_SHUNT_B, SHUNT_B, remoteControls));
        }
        return new RemoteControls(remoteControls, network.getBuses().size());
    }

    /**
     * Add an active voltage control with the free control variable of the controller that has neither a control
     * equation nor a distribution equation (the first enabled one). A generator control whose first enabled controller
     * is the controlled bus itself (local control, possibly shared with remote controllers) is not added: the voltage
     * target of that bus takes its own voltage, and no cross pair results from it.
     */
    private static <T extends LfElement> void addRemoteControl(Context<AcVariableType, AcEquationType> context,
                                                               VoltageControl<T> voltageControl,
                                                               AcEquationType controlEquationType,
                                                               AcEquationType distributionEquationType,
                                                               AcVariableType controlVariableType,
                                                               List<RemoteControl> remoteControls) {
        if (voltageControl.getMergeStatus() != VoltageControl.MergeStatus.MAIN) {
            return;
        }
        int controlledBusNum = voltageControl.getControlledBus().getNum();
        findFreeController(context, voltageControl.getMergedControllerElements(), controlEquationType, distributionEquationType)
                .filter(controller -> !(controller instanceof LfBus controllerBus && controllerBus.getNum() == controlledBusNum))
                .ifPresent(controller -> remoteControls.add(new RemoteControl(controlledBusNum,
                        context.getRow(controlVariableType, controller.getNum()),
                        controller instanceof LfBus controllerBus ? controllerBus.getNum() : -1)));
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

    /**
     * One half of the decoupled load flow, as seen by zero impedance branches.
     */
    private enum Half {
        ACTIVE(ZERO_PHI, BUS_PHI, DUMMY_P, BUS_TARGET_PHI, BUS_TARGET_P, BUS_DISTR_SLACK_P),
        REACTIVE(ZERO_V, BUS_V, DUMMY_Q, BUS_TARGET_V, BUS_TARGET_Q, DISTR_Q);

        private final AcEquationType edgeEquationType;
        private final AcVariableType busVariableType;
        private final AcVariableType dummyVariableType;
        private final AcEquationType targetEquationType;
        private final AcEquationType balanceEquationType;
        private final AcEquationType otherBalanceEquationType;

        Half(AcEquationType edgeEquationType, AcVariableType busVariableType, AcVariableType dummyVariableType,
             AcEquationType targetEquationType, AcEquationType balanceEquationType, AcEquationType otherBalanceEquationType) {
            this.edgeEquationType = edgeEquationType;
            this.busVariableType = busVariableType;
            this.dummyVariableType = dummyVariableType;
            this.targetEquationType = targetEquationType;
            this.balanceEquationType = balanceEquationType;
            this.otherBalanceEquationType = otherBalanceEquationType;
        }

        /**
         * @return the column of the balance equation of a bus in this half: the power balance, or the distribution
         * equation of a bus that is not the first controller (reactive power) or of a slack bus (active power), -1 if
         * none is active
         */
        int getBalanceColumn(Context<AcVariableType, AcEquationType> context, int busNum) {
            int column = context.getColumn(balanceEquationType, busNum);
            return column != -1 ? column : context.getColumn(otherBalanceEquationType, busNum);
        }
    }

    /**
     * The zero impedance trees of one half: buses connected through the branches whose edge equation (angle or
     * voltage equality) is active, i.e. the spanning tree edges.
     */
    private static final class ZeroImpedanceForest {

        // adjacency in compressed storage: the edges of bus b are edgeBranches/edgeBuses[edgeStart[b]..edgeStart[b + 1] - 1]
        private final int[] edgeStart;
        private final int[] edgeBranches;
        private final int[] edgeBuses;

        // tree number of each bus, -1 if not in a tree
        private final int[] treeOf;

        // visit marks of the breadth first traversals, one stamp per traversal
        private final int[] visitStamp;
        private int stamp = 0;

        /**
         * @param edgeBranchNums the branches whose edge equation is active
         */
        private ZeroImpedanceForest(LfNetwork network, int[] edgeBranchNums) {
            int busCount = network.getBuses().size();
            List<LfBranch> edges = new ArrayList<>();
            edgeStart = new int[busCount + 1];
            for (int branchNum : edgeBranchNums) {
                LfBranch branch = network.getBranch(branchNum);
                LfBus bus1 = branch.getBus1();
                LfBus bus2 = branch.getBus2();
                if (bus1 != null && bus2 != null) {
                    edges.add(branch);
                    edgeStart[bus1.getNum() + 1]++;
                    edgeStart[bus2.getNum() + 1]++;
                }
            }
            for (int busNum = 0; busNum < busCount; busNum++) {
                edgeStart[busNum + 1] += edgeStart[busNum];
            }
            edgeBranches = new int[edgeStart[busCount]];
            edgeBuses = new int[edgeStart[busCount]];
            int[] next = Arrays.copyOf(edgeStart, busCount);
            for (LfBranch branch : edges) {
                int busNum1 = branch.getBus1().getNum();
                int busNum2 = branch.getBus2().getNum();
                edgeBranches[next[busNum1]] = branch.getNum();
                edgeBuses[next[busNum1]++] = busNum2;
                edgeBranches[next[busNum2]] = branch.getNum();
                edgeBuses[next[busNum2]++] = busNum1;
            }
            treeOf = new int[busCount];
            Arrays.fill(treeOf, -1);
            visitStamp = new int[busCount];
        }

        private boolean isEmpty() {
            return edgeBranches.length == 0;
        }

        private boolean hasEdges(int busNum) {
            return edgeStart[busNum + 1] > edgeStart[busNum];
        }

        private boolean isInTree(int busNum, int tree) {
            return busNum >= 0 && treeOf[busNum] == tree;
        }

        /**
         * Collect the buses of the tree of a bus and number them as tree {@code tree}.
         *
         * @return the buses of the tree, sorted by number (deterministic choices)
         */
        private int[] collectTree(int firstBusNum, int tree) {
            int[] buses = new int[4];
            int size = 0;
            treeOf[firstBusNum] = tree;
            buses[size++] = firstBusNum;
            // the bus list doubles as the traversal queue
            for (int i = 0; i < size; i++) {
                int busNum = buses[i];
                for (int e = edgeStart[busNum]; e < edgeStart[busNum + 1]; e++) {
                    int otherBusNum = edgeBuses[e];
                    if (treeOf[otherBusNum] == -1) {
                        treeOf[otherBusNum] = tree;
                        if (size == buses.length) {
                            buses = Arrays.copyOf(buses, 2 * size);
                        }
                        buses[size++] = otherBusNum;
                    }
                }
            }
            int[] sorted = Arrays.copyOf(buses, size);
            Arrays.sort(sorted);
            return sorted;
        }

        /**
         * Breadth first traversal of a tree from a root, calling the handler for each edge with its end farther from
         * the root.
         */
        private void orient(int rootBusNum, int treeSize, EdgeHandler handler) {
            stamp++;
            visitStamp[rootBusNum] = stamp;
            int[] queue = new int[treeSize];
            int size = 0;
            queue[size++] = rootBusNum;
            for (int i = 0; i < size; i++) {
                int busNum = queue[i];
                for (int e = edgeStart[busNum]; e < edgeStart[busNum + 1]; e++) {
                    int childBusNum = edgeBuses[e];
                    if (visitStamp[childBusNum] != stamp) {
                        visitStamp[childBusNum] = stamp;
                        handler.onEdge(edgeBranches[e], childBusNum);
                        queue[size++] = childBusNum;
                    }
                }
            }
        }
    }

    private interface EdgeHandler {
        void onEdge(int branchNum, int childBusNum);
    }

    private void pairZeroImpedanceTrees(Context<AcVariableType, AcEquationType> context, RemoteControls remoteControls) {
        for (Half half : Half.values()) {
            int[] edgeBranchNums = context.getEquationElementNums(half.edgeEquationType);
            if (edgeBranchNums.length == 0) {
                continue; // usual case: no zero impedance branch, no forest to allocate
            }
            ZeroImpedanceForest forest = new ZeroImpedanceForest(network, edgeBranchNums);
            if (forest.isEmpty()) {
                continue;
            }
            int treeCount = 0;
            for (int busNum = 0; busNum < network.getBuses().size(); busNum++) { // by bus number: deterministic
                if (forest.hasEdges(busNum) && forest.treeOf[busNum] == -1) {
                    int tree = treeCount++;
                    pairTree(network, context, half, forest, tree, forest.collectTree(busNum, tree), remoteControls);
                }
            }
        }
    }

    /**
     * Orient one zero impedance tree of a half, seen as a single electrical node with two roots:
     * <ul>
     *     <li>the bus variable root (angle or voltage), from which each edge equation (phi1 - phi2 = 0 or
     *     v1 - rho v2 = 0) takes the bus variable of its end farther from the root: the reference angle or the
     *     voltage target is propagated from the root outward;</li>
     *     <li>the balance root (the bus without a balance equation, e.g. the slack bus or the first controller of a
     *     remote voltage control), toward which each dummy flow of an edge is paired with the balance equation of its
     *     end farther from the root: the dummy flow is fixed by the balance of the subtree behind it.</li>
     * </ul>
     */
    private static void pairTree(LfNetwork network, Context<AcVariableType, AcEquationType> context, Half half, ZeroImpedanceForest forest,
                                 int tree, int[] treeBuses, RemoteControls remoteControls) {
        int variableRoot = -1;
        int balanceRoot = -1;
        for (int busNum : treeBuses) {
            if (variableRoot == -1 && context.getColumn(half.targetEquationType, busNum) != -1) {
                variableRoot = busNum;
            }
            if (balanceRoot == -1 && half.getBalanceColumn(context, busNum) == -1) {
                balanceRoot = busNum;
            }
        }
        if (half == Half.REACTIVE) {
            if (balanceRoot == -1) {
                balanceRoot = findRemoteControllerRoot(context, half, forest, tree, treeBuses, remoteControls);
            }
            if (variableRoot == -1) {
                variableRoot = findRemoteControlledBusRoot(context, half, forest, tree, treeBuses, remoteControls);
            }
        }
        if (variableRoot == -1 && balanceRoot == -1) {
            // the tree is closed on one of its buses: its balance pairs with its own bus variable. That derivative is
            // only meaningful through the branches leaving the tree: those inside the tree cancel out once the tree is
            // contracted into a node (a bus whose only impedant branch is parallel to a zero impedance branch of its
            // tree has a structurally present but numerically zero pivot after elimination). So the root is the bus
            // most strongly connected to the rest of the network, the lowest number first in case of a tie
            for (int busNum : sortByExternalAdmittance(network, half, forest, tree, treeBuses)) {
                if (context.pair(half.getBalanceColumn(context, busNum), context.getRow(half.busVariableType, busNum))) {
                    variableRoot = busNum;
                    balanceRoot = busNum;
                    break;
                }
            }
        }
        // missing roots (e.g. reference bus different from the slack bus): the corresponding item is left unpaired
        if (variableRoot == -1) {
            variableRoot = balanceRoot != -1 ? balanceRoot : treeBuses[0];
        }
        if (balanceRoot == -1) {
            balanceRoot = variableRoot;
        }

        // edge equations, from the bus variable root outward
        forest.orient(variableRoot, treeBuses.length, (branchNum, childBusNum) ->
                context.pair(half.edgeEquationType, branchNum, half.busVariableType, childBusNum));
        // dummy flows, from the balance root outward
        forest.orient(balanceRoot, treeBuses.length, (branchNum, childBusNum) ->
                context.pair(half.getBalanceColumn(context, childBusNum), context.getRow(half.dummyVariableType, branchNum)));
    }

    /**
     * Sort the buses of a tree by decreasing admittance of their branches to buses outside the tree: susceptance
     * magnitude for the active half (angle derivatives), admittance magnitude for the reactive half. Ties keep the bus
     * number order (stable sort of the sorted tree buses).
     */
    private static int[] sortByExternalAdmittance(LfNetwork network, Half half, ZeroImpedanceForest forest, int tree, int[] treeBuses) {
        double[] admittances = new double[treeBuses.length];
        for (int i = 0; i < treeBuses.length; i++) {
            for (LfBranch branch : network.getBus(treeBuses[i]).getBranches()) {
                LfBus bus1 = branch.getBus1();
                LfBus bus2 = branch.getBus2();
                if (!branch.isDisabled() && bus1 != null && bus2 != null
                        && !(forest.isInTree(bus1.getNum(), tree) && forest.isInTree(bus2.getNum(), tree))) {
                    PiModel piModel = branch.getPiModel();
                    double z = piModel.getZ();
                    if (z > 0) {
                        admittances[i] += half == Half.ACTIVE ? Math.abs(piModel.getX()) / (z * z) : 1 / z;
                    }
                }
            }
        }
        Integer[] order = new Integer[treeBuses.length];
        for (int i = 0; i < order.length; i++) {
            order[i] = i;
        }
        Arrays.sort(order, (i1, i2) -> Double.compare(admittances[i2], admittances[i1]));
        int[] sorted = new int[treeBuses.length];
        for (int i = 0; i < order.length; i++) {
            sorted[i] = treeBuses[order[i]];
        }
        return sorted;
    }

    /**
     * A tree containing the controlled bus of a remote voltage control and not its first controller has one balance
     * equation too many: the balance of a tree bus on which the controller acts directly pairs with the free control
     * variable, and that bus is the balance root.
     */
    private static int findRemoteControllerRoot(Context<AcVariableType, AcEquationType> context, Half half, ZeroImpedanceForest forest,
                                                int tree, int[] treeBuses, RemoteControls remoteControls) {
        BusIndex index = remoteControls.byControlledBus;
        for (int controlledBusNum : treeBuses) {
            for (int i = index.start[controlledBusNum]; i < index.start[controlledBusNum + 1]; i++) {
                RemoteControl control = remoteControls.controls.get(index.items[i]);
                if (!forest.isInTree(control.controllerBusNum(), tree)) {
                    for (int busNum : treeBuses) {
                        if (context.pair(half.getBalanceColumn(context, busNum), control.controlRow())) {
                            return busNum;
                        }
                    }
                }
            }
        }
        return -1;
    }

    /**
     * A tree containing the first controller (generator) of a remote voltage control and not its controlled bus has
     * one bus variable too many: the balance of the controlled bus pairs with the voltage of a tree bus it is
     * connected to, which is the bus variable root.
     */
    private static int findRemoteControlledBusRoot(Context<AcVariableType, AcEquationType> context, Half half, ZeroImpedanceForest forest,
                                                   int tree, int[] treeBuses, RemoteControls remoteControls) {
        BusIndex index = remoteControls.byControllerBus;
        for (int controllerBusNum : treeBuses) {
            for (int i = index.start[controllerBusNum]; i < index.start[controllerBusNum + 1]; i++) {
                RemoteControl control = remoteControls.controls.get(index.items[i]);
                if (!forest.isInTree(control.controlledBusNum(), tree)) {
                    int balanceColumn = half.getBalanceColumn(context, control.controlledBusNum());
                    for (int busNum : treeBuses) {
                        if (context.pair(balanceColumn, context.getRow(half.busVariableType, busNum))) {
                            return busNum;
                        }
                    }
                }
            }
        }
        return -1;
    }
}
