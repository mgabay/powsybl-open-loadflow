/**
 * Copyright (c) 2024, RTE (http://www.rte-france.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.adm;

import com.powsybl.openloadflow.equations.Equation;
import com.powsybl.openloadflow.equations.EquationSystem;
import com.powsybl.openloadflow.equations.SingleEquationTerm;
import com.powsybl.openloadflow.equations.Variable;
import com.powsybl.openloadflow.equations.VariableEquationTerm;
import com.powsybl.openloadflow.equations.VariableSet;
import com.powsybl.openloadflow.network.LfBranch;
import com.powsybl.openloadflow.network.LfBus;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.LfShunt;
import org.apache.commons.math3.complex.Complex;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Deque;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * @author Jean-Baptiste Heyberger <jbheyberger at gmail.com>
 * @author Geoffroy Jamgotchian <geoffroy.jamgotchian at rte-france.com>
 */
public final class AdmittanceEquationSystem {

    private static final double B_EPSILON = 1e-8;

    /**
     * Relative residual below which vectors propagated through a connected component are null vectors of its admittance
     * matrix (see {@link #groundFloatingComponents()}). Rounding of the propagation is a few ulps per branch. A ground
     * admittance below this threshold relative to the series admittances is neglected: the impedances of the grounded
     * matrix then differ from the exact ones by about the threshold times the electrical size of the component (the
     * neglected admittances add up), whereas the inverse of such a nearly singular matrix would lose about as many
     * digits: the crossover is close to the square root of the rounding unit.
     */
    private static final double FLOATING_RESIDUAL_THRESHOLD = 1e-8;

    /** The current terms of a branch on both sides, in the order of {@link #createBranchEquation}. */
    private record BranchTerms(LfBus bus1, LfBus bus2, AbstractAdmittanceEquationTerm i1x, AbstractAdmittanceEquationTerm i1y,
                               AbstractAdmittanceEquationTerm i2x, AbstractAdmittanceEquationTerm i2y) {
    }

    private final EquationSystem<AdmittanceVariableType, AdmittanceEquationType> equationSystem;

    private final VariableSet<AdmittanceVariableType> variableSet;

    private final List<BranchTerms> branchTerms;

    /** Whether {@link #groundFloatingComponents()} has been called (it changes the equations of the ground buses). */
    private boolean grounded = false;

    private AdmittanceEquationSystem(EquationSystem<AdmittanceVariableType, AdmittanceEquationType> equationSystem,
                                     VariableSet<AdmittanceVariableType> variableSet, List<BranchTerms> branchTerms) {
        this.equationSystem = Objects.requireNonNull(equationSystem);
        this.variableSet = Objects.requireNonNull(variableSet);
        this.branchTerms = Objects.requireNonNull(branchTerms);
    }

    public EquationSystem<AdmittanceVariableType, AdmittanceEquationType> getEquationSystem() {
        return equationSystem;
    }

    //Equations are created based on the branches connections
    private static void createBranchEquation(VariableSet<AdmittanceVariableType> variableSet, EquationSystem<AdmittanceVariableType, AdmittanceEquationType> equationSystem,
                                             LfBranch branch, LfBus bus1, LfBus bus2, List<BranchTerms> branchTerms) {
        if (bus1 != null && bus2 != null) {
            // Equation system Y*V = I (expressed in cartesian coordinates x,y)
            var i1x = new AdmittanceEquationTermBranchI1x(branch, bus1, bus2, variableSet);
            equationSystem.createEquation(bus1.getNum(), AdmittanceEquationType.BUS_ADM_IX).addTerm(i1x);

            var i1y = new AdmittanceEquationTermBranchI1y(branch, bus1, bus2, variableSet);
            equationSystem.createEquation(bus1.getNum(), AdmittanceEquationType.BUS_ADM_IY).addTerm(i1y);

            var i2x = new AdmittanceEquationTermBranchI2x(branch, bus1, bus2, variableSet);
            equationSystem.createEquation(bus2.getNum(), AdmittanceEquationType.BUS_ADM_IX).addTerm(i2x);

            var i2y = new AdmittanceEquationTermBranchI2y(branch, bus1, bus2, variableSet);
            equationSystem.createEquation(bus2.getNum(), AdmittanceEquationType.BUS_ADM_IY).addTerm(i2y);

            branchTerms.add(new BranchTerms(bus1, bus2, i1x, i1y, i2x, i2y));
        }
    }

    private static void createBranchEquations(Collection<LfBranch> branches, VariableSet<AdmittanceVariableType> variableSet,
                                              EquationSystem<AdmittanceVariableType, AdmittanceEquationType> equationSystem,
                                              List<BranchTerms> branchTerms) {
        for (LfBranch branch : branches) {
            if (!branch.isDisabled()) {
                LfBus bus1 = branch.getBus1();
                LfBus bus2 = branch.getBus2();
                createBranchEquation(variableSet, equationSystem, branch, bus1, bus2, branchTerms);
            }
        }
    }

    private static double getShuntB(LfBus bus) {
        LfShunt shunt = bus.getShunt().orElse(null);
        double b = 0;
        if (shunt != null) {
            b += shunt.getB();
        }
        LfShunt controllerShunt = bus.getControllerShunt().orElse(null);
        if (controllerShunt != null) {
            b += controllerShunt.getB();
        }
        return b;
    }

    private static void createShuntEquations(Collection<LfBus> buses, VariableSet<AdmittanceVariableType> variableSet, EquationSystem<AdmittanceVariableType, AdmittanceEquationType> equationSystem) {
        for (LfBus bus : buses) {
            double b = getShuntB(bus);
            if (Math.abs(b) > B_EPSILON) {
                equationSystem.createEquation(bus.getNum(), AdmittanceEquationType.BUS_ADM_IX)
                        .addTerm(new AdmittanceEquationTermShunt(bus, variableSet, 0, b, true));
                equationSystem.createEquation(bus.getNum(), AdmittanceEquationType.BUS_ADM_IY)
                        .addTerm(new AdmittanceEquationTermShunt(bus, variableSet, 0, b, false));
            }
        }
    }

    public static AdmittanceEquationSystem create(LfNetwork network, VariableSet<AdmittanceVariableType> variableSet) {
        EquationSystem<AdmittanceVariableType, AdmittanceEquationType> equationSystem = new EquationSystem<>(AdmittanceEquationType.class, network);

        List<BranchTerms> branchTerms = new ArrayList<>();
        createBranchEquations(network.getBranches(), variableSet, equationSystem, branchTerms);
        createShuntEquations(network.getBuses(), variableSet, equationSystem);

        return new AdmittanceEquationSystem(equationSystem, variableSet, branchTerms);
    }

    /**
     * A bus of a floating component: the ground bus of the component, and the entries at this bus of the right null
     * vector of the admittance matrix (voltages for which every current is zero; 1 everywhere with nominal ratios) and
     * of its left null vector (equal to the right one when the matrix is symmetric, i.e. without phase shift).
     */
    record FloatingBus(LfBus ground, Complex rightNullVector, Complex leftNullVector) {
    }

    /**
     * Grounds one bus of each floating connected component: a component without any path to ground (no bus shunt, no
     * line charging or magnetizing admittance) whose transformer ratios are consistent around every loop (always true
     * in a radial component). Its admittance matrix is exactly singular (a voltage vector exists that makes every
     * current zero), so that its inverse does not exist and LU decompositions return rounding-dominated values or
     * report it singular. The equations of the ground bus become {@code Ix = Vx} and {@code Iy = Vy} (its voltage is
     * zero for zero injected currents): the matrix restricted to the other buses of the component is then regular.
     * <p>
     * Detection: candidate right and left null vectors are propagated from the first bus of the component along a
     * spanning tree (each tree branch carrying no current at the side of the bus already reached, respectively its
     * transposed counterpart), and the component is floating if they are right and left null vectors of the admittance
     * matrix of the component, relatively to the magnitude of the terms (a ground admittance or an inconsistent ratio
     * or phase shift around a loop gives non-zero currents). Both are needed because the matrix is not symmetric with
     * phase shifts: the left null vector then differs from the right one (see {@link AdmittanceMatrix#getZ}).
     * <p>
     * To be called once per system: it changes the equations of the ground buses.
     *
     * @return the buses of the floating components (the other buses are not in the map)
     * @throws IllegalStateException if the floating components of the system have already been grounded
     */
    Map<LfBus, FloatingBus> groundFloatingComponents() {
        if (grounded) {
            throw new IllegalStateException("Floating components already grounded");
        }
        grounded = true;
        Map<LfBus, List<BranchTerms>> adjacency = new HashMap<>();
        for (BranchTerms terms : branchTerms) {
            adjacency.computeIfAbsent(terms.bus1(), k -> new ArrayList<>()).add(terms);
            adjacency.computeIfAbsent(terms.bus2(), k -> new ArrayList<>()).add(terms);
        }
        Map<LfBus, FloatingBus> floatingBuses = new HashMap<>();
        // entries of the right and left null vector candidates by bus number
        Map<Integer, Complex> rightNullVector = new HashMap<>();
        Map<Integer, Complex> leftNullVector = new HashMap<>();
        for (BranchTerms first : branchTerms) {
            LfBus root = first.bus1();
            if (rightNullVector.containsKey(root.getNum())) {
                continue;
            }
            List<LfBus> component = propagateNullVectors(root, adjacency, rightNullVector, leftNullVector);
            if (component != null && isFloating(component, rightNullVector, leftNullVector)) {
                ground(root);
                component.forEach(bus -> floatingBuses.put(bus, new FloatingBus(root, rightNullVector.get(bus.getNum()), leftNullVector.get(bus.getNum()))));
            }
        }
        return floatingBuses;
    }

    /** Complex admittance {@code d(Ix + j Iy) / dVx} of a pair of current terms with respect to a voltage. */
    private static Complex admittance(SingleEquationTerm<AdmittanceVariableType, AdmittanceEquationType> ix,
                                      SingleEquationTerm<AdmittanceVariableType, AdmittanceEquationType> iy, Variable<AdmittanceVariableType> vx) {
        return new Complex(ix.der(vx), iy.der(vx));
    }

    /**
     * Propagates from {@code root} (entries 1) the right and left null vector candidates: for each spanning-tree branch
     * from a reached bus p to a new bus c, {@code Ypp vp + Ypc vc = 0} and {@code up Ypp + uc Ycp = 0} with the
     * admittances of the branch alone. Returns the buses of the component, or null if a branch has no transfer
     * admittance (the component is then not grounded).
     */
    private static List<LfBus> propagateNullVectors(LfBus root, Map<LfBus, List<BranchTerms>> adjacency,
                                                    Map<Integer, Complex> rightNullVector, Map<Integer, Complex> leftNullVector) {
        List<LfBus> component = new ArrayList<>();
        boolean propagated = true;
        Deque<LfBus> queue = new ArrayDeque<>();
        rightNullVector.put(root.getNum(), Complex.ONE);
        leftNullVector.put(root.getNum(), Complex.ONE);
        queue.add(root);
        while (!queue.isEmpty()) {
            LfBus bus = queue.poll();
            component.add(bus);
            for (BranchTerms terms : adjacency.get(bus)) {
                boolean side1 = terms.bus1() == bus;
                LfBus other = side1 ? terms.bus2() : terms.bus1();
                if (rightNullVector.containsKey(other.getNum())) {
                    continue;
                }
                // current terms at the reached bus p and at the new bus c, and voltage variables of p and c
                AbstractAdmittanceEquationTerm ixP = side1 ? terms.i1x() : terms.i2x();
                AbstractAdmittanceEquationTerm iyP = side1 ? terms.i1y() : terms.i2y();
                AbstractAdmittanceEquationTerm ixC = side1 ? terms.i2x() : terms.i1x();
                AbstractAdmittanceEquationTerm iyC = side1 ? terms.i2y() : terms.i1y();
                Variable<AdmittanceVariableType> vxP = side1 ? ixP.v1xVar : ixP.v2xVar;
                Variable<AdmittanceVariableType> vxC = side1 ? ixP.v2xVar : ixP.v1xVar;
                Complex ypp = admittance(ixP, iyP, vxP);
                Complex ypc = admittance(ixP, iyP, vxC);
                Complex ycp = admittance(ixC, iyC, vxP);
                if (ypc.abs() == 0 || ycp.abs() == 0) {
                    propagated = false;
                    rightNullVector.put(other.getNum(), Complex.ZERO);
                    leftNullVector.put(other.getNum(), Complex.ZERO);
                } else {
                    rightNullVector.put(other.getNum(), ypp.multiply(rightNullVector.get(bus.getNum())).divide(ypc).negate());
                    leftNullVector.put(other.getNum(), leftNullVector.get(bus.getNum()).multiply(ypp).divide(ycp).negate());
                }
                queue.add(other);
            }
        }
        return propagated ? component : null;
    }

    /**
     * Whether the candidates are right and left null vectors of the admittance matrix of the component: {@code Y v = 0}
     * and {@code u^T Y = 0} at every bus, relatively to the sums of the magnitudes of their terms.
     */
    private boolean isFloating(List<LfBus> component, Map<Integer, Complex> rightNullVector, Map<Integer, Complex> leftNullVector) {
        Map<Integer, Complex> rowSums = new HashMap<>();
        Map<Integer, Double> rowMagnitudes = new HashMap<>();
        Map<Integer, Complex> columnSums = new HashMap<>();
        Map<Integer, Double> columnMagnitudes = new HashMap<>();
        for (LfBus bus : component) {
            int row = bus.getNum();
            List<SingleEquationTerm<AdmittanceVariableType, AdmittanceEquationType>> ixTerms
                    = equationSystem.getEquation(row, AdmittanceEquationType.BUS_ADM_IX).orElseThrow().getTerms();
            List<SingleEquationTerm<AdmittanceVariableType, AdmittanceEquationType>> iyTerms
                    = equationSystem.getEquation(row, AdmittanceEquationType.BUS_ADM_IY).orElseThrow().getTerms();
            // the terms of both current equations of a bus come in pairs (same element, same variables)
            for (int t = 0; t < ixTerms.size(); t++) {
                var ix = ixTerms.get(t);
                var iy = iyTerms.get(t);
                for (Variable<AdmittanceVariableType> variable : ix.getVariables()) {
                    if (variable.getType() == AdmittanceVariableType.BUS_ADM_VX) {
                        int column = variable.getElementNum();
                        Complex y = admittance(ix, iy, variable);
                        Complex yv = y.multiply(rightNullVector.get(column));
                        rowSums.merge(row, yv, Complex::add);
                        rowMagnitudes.merge(row, yv.abs(), Double::sum);
                        Complex uy = leftNullVector.get(row).multiply(y);
                        columnSums.merge(column, uy, Complex::add);
                        columnMagnitudes.merge(column, uy.abs(), Double::sum);
                    }
                }
            }
        }
        return rowSums.entrySet().stream().allMatch(e -> e.getValue().abs() <= FLOATING_RESIDUAL_THRESHOLD * rowMagnitudes.get(e.getKey()))
                && columnSums.entrySet().stream().allMatch(e -> e.getValue().abs() <= FLOATING_RESIDUAL_THRESHOLD * columnMagnitudes.get(e.getKey()));
    }

    /** Replaces the current equations of the bus by its voltage: {@code Ix = Vx}, {@code Iy = Vy}. */
    private void ground(LfBus bus) {
        groundEquation(bus, AdmittanceEquationType.BUS_ADM_IX, AdmittanceVariableType.BUS_ADM_VX);
        groundEquation(bus, AdmittanceEquationType.BUS_ADM_IY, AdmittanceVariableType.BUS_ADM_VY);
    }

    private void groundEquation(LfBus bus, AdmittanceEquationType equationType, AdmittanceVariableType variableType) {
        Equation<AdmittanceVariableType, AdmittanceEquationType> equation = equationSystem.createEquation(bus.getNum(), equationType);
        equation.<SingleEquationTerm<AdmittanceVariableType, AdmittanceEquationType>>getTerms().forEach(term -> term.setActive(false));
        equation.addTerm(new VariableEquationTerm<>(variableSet.getVariable(bus.getNum(), variableType)));
    }
}
