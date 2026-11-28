/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.dc.equations;

import com.powsybl.openloadflow.equations.EquationSystemIndex;
import com.powsybl.openloadflow.equations.EquationVariablePairing;
import com.powsybl.openloadflow.equations.SingleEquation;
import com.powsybl.openloadflow.equations.Variable;
import com.powsybl.openloadflow.network.LfBranch;
import com.powsybl.openloadflow.network.LfBus;
import com.powsybl.openloadflow.network.LfNetwork;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;

import static com.powsybl.openloadflow.dc.equations.DcEquationType.*;
import static com.powsybl.openloadflow.dc.equations.DcVariableType.*;

/**
 * Natural pairing of the DC equations with the variables they determine.
 * <p>
 * The DC system is a susceptance Laplacian (active power balance of each bus with its angle) bordered by target
 * equations. On most networks its natural pairing is the identity of the model numbering: equations and variables
 * are both sorted by element number then type, and each element has exactly one equation per variable (the reference
 * bus has its angle target instead of the power balance it shares with the slack bus). {@link #isIdentity} detects
 * that case, in which the Jacobian is given to the solver as it is, at no cost. Two cases break it:
 * <ul>
 *     <li>zero impedance branches: the angle equality of a spanning tree branch determines the angle of one of its
 *     buses, whose power balance then determines the dummy flow of a branch of the tree (saddle point system with a
 *     structurally zero diagonal);</li>
 *     <li>a reference bus that is not the slack bus (e.g. reference generator priority): the reference bus has both a
 *     power balance and an angle target, and the slack bus none, so no bus-local pair exists for the power balance of
 *     the reference bus nor for the angle of the slack bus.</li>
 * </ul>
 * Pairs are proposed in this order, the first accepted proposal of an equation or a variable wins:
 * <ol>
 *     <li>target equations with their own variable: reference angle, constant phase shift, dummy flow of an opened or
 *     non spanning tree zero impedance branch;</li>
 *     <li>for a reference bus with a power balance, the shortest path to the slack bus, zero impedance tree branches
 *     counted as zero length (trees are electrical nodes): along each impedant branch (u, v) of the path, the power
 *     balance of u is paired with the angle of v (an augmenting path of the bus-local pairing). A tree crossed by the
 *     path is entered at the bus whose angle is taken, and left from the bus whose balance is taken, which become
 *     the roots of the tree below;</li>
 *     <li>zero impedance trees, seen as single electrical nodes: the angle is propagated from the angle root outward
 *     through the angle equalities, and the dummy flow of each branch is fixed by the balance of the subtree behind
 *     it, toward the balance root. The angle root is the bus where the path enters the tree, or else the reference
 *     bus; the balance root is the bus where the path leaves the tree, or else the bus without power balance (slack
 *     bus). A tree with neither is closed on the bus with the largest susceptance to buses outside the tree, whose
 *     balance is paired with its own angle (a bus connected only inside the tree would give a pivot that cancels when
 *     the tree is eliminated);</li>
 *     <li>power balance of every other bus with its own angle.</li>
 * </ol>
 * With a connected network, the result is a perfect pairing, on which a pivoting LU (e.g. KLU) keeps the diagonal:
 * Laplacian diagonals are column maxima, and zero impedance tree pairs eliminate the tree exactly (node contraction).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class DcEquationVariablePairing implements EquationVariablePairing<DcVariableType, DcEquationType> {

    private final LfNetwork network;

    private final DcEquationSystemCreationParameters creationParameters;

    DcEquationVariablePairing(LfNetwork network, DcEquationSystemCreationParameters creationParameters) {
        this.network = Objects.requireNonNull(network);
        this.creationParameters = Objects.requireNonNull(creationParameters);
    }

    /**
     * The variable each equation type is naturally paired with when they belong to the same element, or null if the
     * equation is paired with a variable of another element (zero impedance tree branch).
     */
    private static DcVariableType getOwnVariableType(DcEquationType equationType) {
        return switch (equationType) {
            case BUS_TARGET_P, BUS_TARGET_PHI -> BUS_PHI;
            case BRANCH_TARGET_ALPHA1 -> BRANCH_ALPHA1;
            case DUMMY_TARGET_P -> DUMMY_P;
            case ZERO_PHI -> null;
        };
    }

    /**
     * Linear in the size of the system and without allocation: the cost of the identity layout is negligible.
     */
    @Override
    public boolean isIdentity(EquationSystemIndex<DcVariableType, DcEquationType> index) {
        if (!index.getSortedEquationArraysToSolve().isEmpty()) {
            // the DC creator makes no equation array, but a post-processor could: their columns are not checked below
            return false;
        }
        List<SingleEquation<DcVariableType, DcEquationType>> equations = index.getSortedSingleEquationsToSolve();
        List<Variable<DcVariableType>> variables = index.getSortedVariablesToFind();
        if (equations.size() != variables.size()) {
            return false;
        }
        for (int i = 0; i < equations.size(); i++) {
            SingleEquation<DcVariableType, DcEquationType> equation = equations.get(i);
            Variable<DcVariableType> variable = variables.get(i);
            if (variable.getElementNum() != equation.getElementNum() || variable.getType() != getOwnVariableType(equation.getType())) {
                return false;
            }
        }
        return true;
    }

    @Override
    public void pair(Context<DcVariableType, DcEquationType> context) {
        pairWithOwnVariable(context, BUS_TARGET_PHI, BUS_PHI);
        pairWithOwnVariable(context, BRANCH_TARGET_ALPHA1, BRANCH_ALPHA1);
        pairWithOwnVariable(context, DUMMY_TARGET_P, DUMMY_P);
        ZeroImpedanceForest forest = new ZeroImpedanceForest(context);
        pairReferenceToSlackPaths(context, forest);
        pairZeroImpedanceTrees(context, forest);
        pairWithOwnVariable(context, BUS_TARGET_P, BUS_PHI);
    }

    private static void pairWithOwnVariable(Context<DcVariableType, DcEquationType> context, DcEquationType equationType,
                                            DcVariableType variableType) {
        for (int elementNum : context.getEquationElementNums(equationType)) {
            context.pair(equationType, elementNum, variableType, elementNum);
        }
    }

    /**
     * Zero impedance trees: buses connected through the branches whose angle equality is active (spanning tree
     * edges), with the roots chosen for each tree.
     */
    private final class ZeroImpedanceForest {

        // adjacency in compressed storage: the edges of bus b are edgeBranches/edgeBuses[edgeStart[b]..edgeStart[b + 1] - 1]
        private final int[] edgeStart;
        private final int[] edgeBranches;
        private final int[] edgeBuses;

        // tree number of each bus, -1 if not in a tree
        private final int[] treeOf;

        // buses of each tree, sorted by number (deterministic choices)
        private final List<int[]> treeBuses = new ArrayList<>();

        // roots of each tree set by a reference to slack path, -1 if none
        private final int[] angleRoots;
        private final int[] balanceRoots;

        // visit marks of the tree traversals, one stamp per traversal
        private final int[] visitStamp;
        private int stamp = 0;

        private ZeroImpedanceForest(Context<DcVariableType, DcEquationType> context) {
            int busCount = network.getBuses().size();
            int[] branchNums = context.getEquationElementNums(ZERO_PHI);
            edgeStart = new int[busCount + 1];
            edgeBranches = new int[2 * branchNums.length];
            edgeBuses = new int[2 * branchNums.length];
            treeOf = new int[busCount];
            Arrays.fill(treeOf, -1);
            // an active angle equality always has both buses (see DcEquationSystemCreator.createNonImpedantBranch)
            for (int branchNum : branchNums) {
                LfBranch branch = network.getBranch(branchNum);
                edgeStart[branch.getBus1().getNum() + 1]++;
                edgeStart[branch.getBus2().getNum() + 1]++;
            }
            for (int busNum = 0; busNum < busCount; busNum++) {
                edgeStart[busNum + 1] += edgeStart[busNum];
            }
            int[] next = Arrays.copyOf(edgeStart, busCount);
            for (int branchNum : branchNums) {
                LfBranch branch = network.getBranch(branchNum);
                int busNum1 = branch.getBus1().getNum();
                int busNum2 = branch.getBus2().getNum();
                edgeBranches[next[busNum1]] = branchNum;
                edgeBuses[next[busNum1]++] = busNum2;
                edgeBranches[next[busNum2]] = branchNum;
                edgeBuses[next[busNum2]++] = busNum1;
            }
            for (int busNum = 0; busNum < busCount; busNum++) { // by bus number: deterministic
                if (edgeStart[busNum + 1] > edgeStart[busNum] && treeOf[busNum] == -1) {
                    treeBuses.add(collectTree(busNum, treeBuses.size()));
                }
            }
            angleRoots = new int[treeBuses.size()];
            Arrays.fill(angleRoots, -1);
            balanceRoots = new int[treeBuses.size()];
            Arrays.fill(balanceRoots, -1);
            visitStamp = new int[busCount];
        }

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
            int[] queue = new int[treeSize];
            int size = 0;
            queue[size++] = rootBusNum;
            visitStamp[rootBusNum] = stamp;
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

    /**
     * Pair the power balance of each reference bus that is not a slack bus along a shortest path to the bus without
     * power balance of its synchronous component (the slack bus). Without these pairs, the solver must find an
     * augmenting path by itself: KLU's maximum transversal searches depth first and displaces about a thousand pairs on
     * a large network instead of the few of the shortest path (larger fill, off-diagonal pivots, numbering dependent
     * accuracy).
     */
    private void pairReferenceToSlackPaths(Context<DcVariableType, DcEquationType> context, ZeroImpedanceForest forest) {
        for (int referenceBusNum : context.getEquationElementNums(BUS_TARGET_PHI)) {
            if (context.getColumn(BUS_TARGET_P, referenceBusNum) != -1) {
                pairPath(context, forest, referenceBusNum);
            }
        }
    }

    /**
     * 0-1 breadth first search from the reference bus (zero impedance tree edges of length 0 at the front of the
     * deque, impedant branches with a structural derivative of length 1 at the back) to the first bus with an angle
     * and neither power balance nor angle target.
     */
    private void pairPath(Context<DcVariableType, DcEquationType> context, ZeroImpedanceForest forest, int referenceBusNum) {
        int busCount = network.getBuses().size();
        int[] distance = new int[busCount];
        Arrays.fill(distance, Integer.MAX_VALUE);
        int[] predecessor = new int[busCount];
        boolean[] impedantHop = new boolean[busCount]; // whether the bus is reached from its predecessor through an impedant branch
        int[] deque = new int[2 * busCount + 1]; // each bus enters at most twice (improved once from 1 to 0 hop)
        int head = busCount;
        int tail = busCount;
        distance[referenceBusNum] = 0;
        predecessor[referenceBusNum] = -1;
        deque[tail++] = referenceBusNum;
        int slackBusNum = -1;
        boolean[] done = new boolean[busCount];
        while (head < tail) {
            int busNum = deque[head++];
            if (done[busNum]) {
                continue;
            }
            done[busNum] = true;
            int balanceColumn = context.getColumn(BUS_TARGET_P, busNum);
            if (balanceColumn == -1) {
                if (context.getRow(BUS_PHI, busNum) != -1 && context.getColumn(BUS_TARGET_PHI, busNum) == -1) {
                    slackBusNum = busNum;
                    break;
                }
                continue; // e.g. another reference bus: not a path bus
            }
            for (int e = forest.edgeStart[busNum]; e < forest.edgeStart[busNum + 1]; e++) {
                int otherBusNum = forest.edgeBuses[e];
                if (distance[busNum] < distance[otherBusNum]) {
                    distance[otherBusNum] = distance[busNum];
                    predecessor[otherBusNum] = busNum;
                    impedantHop[otherBusNum] = false;
                    deque[--head] = otherBusNum;
                }
            }
            for (LfBranch branch : network.getBus(busNum).getBranches()) {
                LfBus otherBus = branch.getBus1() != null && branch.getBus1().getNum() == busNum ? branch.getBus2() : branch.getBus1();
                if (otherBus != null && distance[busNum] + 1 < distance[otherBus.getNum()]
                        && context.hasDerivative(balanceColumn, context.getRow(BUS_PHI, otherBus.getNum()))) {
                    distance[otherBus.getNum()] = distance[busNum] + 1;
                    predecessor[otherBus.getNum()] = busNum;
                    impedantHop[otherBus.getNum()] = true;
                    deque[tail++] = otherBus.getNum();
                }
            }
        }
        if (slackBusNum == -1) {
            return; // no slack bus reachable: left to the structural rules and the solver
        }
        for (int busNum = slackBusNum; predecessor[busNum] != -1; busNum = predecessor[busNum]) {
            if (impedantHop[busNum]) {
                int fromBusNum = predecessor[busNum];
                context.pair(context.getColumn(BUS_TARGET_P, fromBusNum), context.getRow(BUS_PHI, busNum));
                if (forest.treeOf[busNum] != -1) {
                    forest.angleRoots[forest.treeOf[busNum]] = busNum;
                }
                if (forest.treeOf[fromBusNum] != -1) {
                    forest.balanceRoots[forest.treeOf[fromBusNum]] = fromBusNum;
                }
            }
        }
    }

    private void pairZeroImpedanceTrees(Context<DcVariableType, DcEquationType> context, ZeroImpedanceForest forest) {
        for (int tree = 0; tree < forest.treeBuses.size(); tree++) {
            pairTree(context, forest, tree);
        }
    }

    private void pairTree(Context<DcVariableType, DcEquationType> context, ZeroImpedanceForest forest, int tree) {
        int[] buses = forest.treeBuses.get(tree);
        int angleRoot = forest.angleRoots[tree];
        int balanceRoot = forest.balanceRoots[tree];
        for (int busNum : buses) {
            if (angleRoot == -1 && context.getColumn(BUS_TARGET_PHI, busNum) != -1) {
                angleRoot = busNum;
            }
            if (balanceRoot == -1 && context.getColumn(BUS_TARGET_P, busNum) == -1) {
                balanceRoot = busNum;
            }
        }
        if (angleRoot == -1 && balanceRoot == -1) {
            // the tree is closed on one of its buses, whose balance pairs with its own angle. That derivative is only
            // meaningful through the branches leaving the tree: those inside the tree cancel out once the tree is
            // contracted into a node. So the root is the bus most strongly connected to the rest of the network
            for (int busNum : sortByExternalSusceptance(context, forest, tree, buses)) {
                if (context.pair(BUS_TARGET_P, busNum, BUS_PHI, busNum)) {
                    angleRoot = busNum;
                    balanceRoot = busNum;
                    break;
                }
            }
        }
        // a missing root (e.g. no path found to the slack bus) leaves one item to the structural rules and the solver
        if (angleRoot == -1) {
            angleRoot = balanceRoot != -1 ? balanceRoot : buses[0];
        }
        if (balanceRoot == -1) {
            balanceRoot = angleRoot;
        }
        forest.orient(angleRoot, buses.length, (branchNum, childBusNum) ->
                context.pair(ZERO_PHI, branchNum, BUS_PHI, childBusNum));
        forest.orient(balanceRoot, buses.length, (branchNum, childBusNum) ->
                context.pair(BUS_TARGET_P, childBusNum, DUMMY_P, branchNum));
    }

    /**
     * Sort the buses of a tree by decreasing DC susceptance of their branches to buses outside the tree, counting only
     * the branches with a structural derivative. Ties keep the bus number order (stable sort of the sorted tree buses).
     */
    private int[] sortByExternalSusceptance(Context<DcVariableType, DcEquationType> context, ZeroImpedanceForest forest,
                                            int tree, int[] buses) {
        double[] susceptances = new double[buses.length];
        for (int i = 0; i < buses.length; i++) {
            int busNum = buses[i];
            int balanceColumn = context.getColumn(BUS_TARGET_P, busNum);
            for (LfBranch branch : network.getBus(busNum).getBranches()) {
                LfBus otherBus = branch.getBus1() != null && branch.getBus1().getNum() == busNum ? branch.getBus2() : branch.getBus1();
                if (otherBus != null && forest.treeOf[otherBus.getNum()] != tree
                        && context.hasDerivative(balanceColumn, context.getRow(BUS_PHI, otherBus.getNum()))) {
                    susceptances[i] += Math.abs(AbstractClosedBranchDcFlowEquationTerm.computePower(creationParameters.isUseTransformerRatio(),
                            creationParameters.getDcApproximationType(), branch.getPiModel()));
                }
            }
        }
        Integer[] order = new Integer[buses.length];
        for (int i = 0; i < order.length; i++) {
            order[i] = i;
        }
        Arrays.sort(order, (i1, i2) -> Double.compare(susceptances[i2], susceptances[i1]));
        int[] sorted = new int[buses.length];
        for (int i = 0; i < order.length; i++) {
            sorted[i] = buses[order[i]];
        }
        return sorted;
    }
}
