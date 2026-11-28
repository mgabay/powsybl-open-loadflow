/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.ac;

import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.*;
import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.OpenLoadFlowParameters;
import com.powsybl.openloadflow.ac.equations.AcEquationType;
import com.powsybl.openloadflow.ac.equations.AcStateVectorUtil;
import com.powsybl.openloadflow.ac.equations.AcVariableType;
import com.powsybl.openloadflow.ac.solver.AcSolverStatus;
import com.powsybl.openloadflow.equations.JacobianSolverLayoutTestUtil;
import com.powsybl.openloadflow.equations.JacobianSolverLayoutTestUtil.Pairing;
import com.powsybl.openloadflow.graph.EvenShiloachGraphDecrementalConnectivityFactory;
import com.powsybl.openloadflow.network.*;
import com.powsybl.openloadflow.network.impl.Networks;
import com.powsybl.openloadflow.network.util.UniformValueVoltageInitializer;
import com.powsybl.openloadflow.test.networks.*;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.function.Consumer;

import static com.powsybl.openloadflow.ac.equations.AcEquationType.*;
import static com.powsybl.openloadflow.ac.equations.AcVariableType.*;
import static org.junit.jupiter.api.Assertions.*;

/**
 * Natural pairing of AC equation systems on physical scenarios: expected pairs, unpaired items, and load flow results
 * identical to those obtained with the structural pairing only.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class AcEquationVariablePairingTest {

    /**
     * Voltages (pu) and angles (rad) with and without the model pairing differ only by round-off of a different
     * elimination order in the dense LU: far below the Newton-Raphson stopping criterion, so that any larger
     * difference would mean that the pairing changed the computation.
     */
    private static final double STATE_TOLERANCE = 1e-9;

    private LoadFlowParameters parameters;

    private OpenLoadFlowParameters parametersExt;

    private record Run(Pairing pairing, AcLoadFlowResult result, LfNetwork network) {
    }

    @BeforeEach
    void setUp() {
        parameters = new LoadFlowParameters()
                .setUseReactiveLimits(false)
                .setDistributedSlack(false);
        // pairing enabled whatever the matrix factory (AUTO would leave the dense LU unpaired)
        parametersExt = OpenLoadFlowParameters.create(parameters)
                .setSlackBusSelectionMode(SlackBusSelectionMode.FIRST)
                .setJacobianNaturalPairing(OpenLoadFlowParameters.JacobianNaturalPairingMode.ENABLED);
    }

    private Run run(Network network, boolean modelPairing, boolean runLoadFlow) {
        return run(network, modelPairing, runLoadFlow, lfNetwork -> { });
    }

    /**
     * @param setup network changes applied once the equation system is created, before the load flow (e.g. control
     *              activations that outer loops would do)
     */
    private Run run(Network network, boolean modelPairing, boolean runLoadFlow, Consumer<LfNetwork> setup) {
        AcLoadFlowParameters acParameters = OpenLoadFlowParameters.createAcParameters(network, parameters, parametersExt,
                new DenseMatrixFactory(), new EvenShiloachGraphDecrementalConnectivityFactory<>());
        LfNetwork lfNetwork = Networks.load(network, acParameters.getNetworkParameters()).get(0);
        try (AcLoadFlowContext context = new AcLoadFlowContext(lfNetwork, acParameters)) {
            var equationSystem = context.getEquationSystem();
            if (!modelPairing) {
                equationSystem.setVariablePairing(null);
            }
            setup.accept(lfNetwork);
            AcLoadFlowResult result = null;
            if (runLoadFlow) {
                result = new AcloadFlowEngine(context).run();
            } else {
                AcStateVectorUtil.initStateVector(lfNetwork, equationSystem, new UniformValueVoltageInitializer());
            }
            // without the model pairing, the layout may be partial or absent: only the model pairing is inspected
            Pairing pairing = modelPairing ? JacobianSolverLayoutTestUtil.getPairing(context.getJacobianMatrix(), equationSystem) : null;
            return new Run(pairing, result, lfNetwork);
        }
    }

    /**
     * Pairing of the initial structure (flat start, before any outer loop).
     */
    private Pairing pairingAtStart(Network network) {
        return pairingAtStart(network, lfNetwork -> { });
    }

    private Pairing pairingAtStart(Network network, Consumer<LfNetwork> setup) {
        return run(network, true, false, setup).pairing();
    }

    /**
     * Run a load flow with and without the model pairing, check identical results (I5) and return the pairing of the
     * final structure.
     */
    private Pairing runLoadFlow(Network network) {
        Run paired = run(network, true, true);
        Run unpaired = run(network, false, true);
        assertEquals(unpaired.result().getSolverStatus(), paired.result().getSolverStatus());
        assertEquals(unpaired.result().getSolverIterations(), paired.result().getSolverIterations());
        assertEquals(unpaired.result().getOuterLoopIterations(), paired.result().getOuterLoopIterations());
        for (LfBus bus : paired.network().getBuses()) {
            LfBus otherBus = unpaired.network().getBusById(bus.getId());
            assertEquals(otherBus.getV(), bus.getV(), STATE_TOLERANCE, bus.getId());
            assertEquals(otherBus.getAngle(), bus.getAngle(), STATE_TOLERANCE, bus.getId());
        }
        return paired.pairing();
    }

    private static String bus(Terminal terminal) {
        return terminal.getBusView().getBus().getId();
    }

    private static String bus(Injection<?> injection) {
        return bus(injection.getTerminal());
    }

    private static String name(String elementId, AcEquationType type) {
        return elementId + "/" + type;
    }

    private static String name(String elementId, AcVariableType type) {
        return elementId + "/" + type;
    }

    private static void assertPair(Pairing pairing, String equationElementId, AcEquationType equationType,
                                   String variableElementId, AcVariableType variableType) {
        assertEquals(name(variableElementId, variableType), pairing.pairs().get(name(equationElementId, equationType)),
                () -> "pairing " + pairing);
    }

    /**
     * Check that the model pairing and the structural rules S1 and S2 pair everything, without structural completion.
     */
    private static void assertFullyPaired(Pairing pairing) {
        assertEquals(List.of(), pairing.unpairedEquations(), () -> "pairing " + pairing);
        assertEquals(List.of(), pairing.completedEquations(), () -> "pairing " + pairing);
    }

    /**
     * Check that the given equation is the only one the model pairing leaves unpaired, and that the structural
     * completion pairs it (possibly moving a few other pairs along its augmenting path) with nothing left over.
     */
    private static void assertCompletedFrom(Pairing pairing, String equationName) {
        assertEquals(List.of(), pairing.unpairedEquations(), () -> "pairing " + pairing);
        assertTrue(pairing.completedEquations().contains(equationName), () -> "pairing " + pairing);
    }

    /**
     * Check the bus-local pairs of every bus without control nor zero impedance branch: reference angle, voltage
     * target, P with phi, Q with V.
     */
    private static void assertLocalBusPairs(Pairing pairing, LfNetwork network) {
        for (LfBus bus : network.getBuses()) {
            if (bus.isReference()) {
                assertPair(pairing, bus.getId(), BUS_TARGET_PHI, bus.getId(), BUS_PHI);
            } else {
                assertPair(pairing, bus.getId(), BUS_TARGET_P, bus.getId(), BUS_PHI);
            }
            if (bus.isGeneratorVoltageControlled()) {
                assertPair(pairing, bus.getId(), BUS_TARGET_V, bus.getId(), BUS_V);
            } else {
                assertPair(pairing, bus.getId(), BUS_TARGET_Q, bus.getId(), BUS_V);
            }
        }
    }

    @Test
    void testLocalControls() {
        Network network = IeeeCdfNetworkFactory.create14();
        Pairing pairing = runLoadFlow(network);
        assertFullyPaired(pairing);
        assertLocalBusPairs(pairing, run(network, true, false).network());
    }

    @Test
    void testPvPqSwitch() {
        Network network = DistributedSlackNetworkFactory.createWithLossesAndPvPqTypeSwitch();
        parameters.setUseReactiveLimits(true);
        String b2 = bus(network.getGenerator("g2"));
        Pairing initialPairing = pairingAtStart(network);
        assertPair(initialPairing, b2, BUS_TARGET_V, b2, BUS_V);
        assertFullyPaired(initialPairing);
        // g2 reaches its reactive limit: its bus switches to PQ, and Q takes the voltage
        Pairing finalPairing = runLoadFlow(network);
        assertPair(finalPairing, b2, BUS_TARGET_Q, b2, BUS_V);
        assertFullyPaired(finalPairing);
    }

    @Test
    void testSharedRemoteVoltageControl() {
        Network network = VoltageControlNetworkFactory.createWithGeneratorRemoteControl();
        String b1 = bus(network.getGenerator("g1"));
        String b2 = bus(network.getGenerator("g2"));
        String b3 = bus(network.getGenerator("g3"));
        String b4 = bus(network.getLoad("l4"));
        Pairing pairing = runLoadFlow(network);
        assertPair(pairing, b4, BUS_TARGET_V, b4, BUS_V);
        // g1 is the first controller: no distribution equation, its voltage pairs with the controlled bus balance
        assertPair(pairing, b4, BUS_TARGET_Q, b1, BUS_V);
        assertPair(pairing, b2, DISTR_Q, b2, BUS_V);
        assertPair(pairing, b3, DISTR_Q, b3, BUS_V);
        assertFullyPaired(pairing);

        // g1 reaches its reactive limit: its bus becomes PQ and g2 becomes the first controller
        network.getGenerator("g1").newMinMaxReactiveLimits().setMinQ(-10).setMaxQ(10).add();
        parameters.setUseReactiveLimits(true);
        pairing = runLoadFlow(network);
        assertPair(pairing, b1, BUS_TARGET_Q, b1, BUS_V);
        assertPair(pairing, b4, BUS_TARGET_Q, b2, BUS_V);
        assertPair(pairing, b3, DISTR_Q, b3, BUS_V);
        assertFullyPaired(pairing);
    }

    @Test
    void testControlledBusIsNonFirstController() {
        // g4, at the controlled bus b4 with a local control, joins the shared remote control of g1, g2 and g3: b4 is a
        // controller after g1 (controllers ordered by bus), so its reactive power balance is a distribution equation
        Network network = VoltageControlNetworkFactory.createWithGeneratorRemoteControl();
        network.getVoltageLevel("vl4").newGenerator()
                .setId("g4")
                .setBus("b4")
                .setConnectableBus("b4")
                .setMinP(0)
                .setMaxP(200)
                .setTargetP(50)
                .setTargetV(network.getGenerator("g1").getTargetV())
                .setVoltageRegulatorOn(true)
                .add();
        String b1 = bus(network.getGenerator("g1"));
        String b4 = bus(network.getLoad("l4"));
        Pairing pairing = runLoadFlow(network);
        assertPair(pairing, b4, BUS_TARGET_V, b4, BUS_V);
        // the distribution equation of b4 sums the reactive power of all the controllers: it pairs with V(g1)
        assertPair(pairing, b4, DISTR_Q, b1, BUS_V);
        assertFullyPaired(pairing);
    }

    @Test
    void testStructureChangeAfterOutage() {
        // after the outage of tr1 (terms deactivated, no structure change), g1 stays connected to b2 by a line but no
        // longer acts on b4: the entry Q(b4) / V(b1) only has inactive terms. At the next structure change (PV to PQ
        // switch of g3), the cross pair must not be proposed again on that zero entry
        Network network = VoltageControlNetworkFactory.createWithGeneratorRemoteControl();
        network.newLine()
                .setId("l12")
                .setBus1("b1")
                .setConnectableBus1("b1")
                .setBus2("b2")
                .setConnectableBus2("b2")
                .setR(0.01)
                .setX(0.1)
                .add();
        String b1 = bus(network.getGenerator("g1"));
        String b3 = bus(network.getGenerator("g3"));
        String b4 = bus(network.getLoad("l4"));
        AcLoadFlowParameters acParameters = OpenLoadFlowParameters.createAcParameters(network, parameters, parametersExt,
                new SparseMatrixFactory(), new EvenShiloachGraphDecrementalConnectivityFactory<>());
        LfNetwork lfNetwork = Networks.load(network, acParameters.getNetworkParameters()).get(0);
        try (AcLoadFlowContext context = new AcLoadFlowContext(lfNetwork, acParameters)) {
            var equationSystem = context.getEquationSystem();
            assertEquals(AcSolverStatus.CONVERGED, new AcloadFlowEngine(context).run().getSolverStatus());
            assertPair(JacobianSolverLayoutTestUtil.getPairing(context.getJacobianMatrix(), equationSystem), b4, BUS_TARGET_Q, b1, BUS_V);
            lfNetwork.getBranchById("tr1").setDisabled(true);
            lfNetwork.getBusById(b3).setGeneratorVoltageControlEnabledAndRecomputeTargetQ(false);
            // getPairing fails if a paired diagonal entry is zero
            Pairing pairing = JacobianSolverLayoutTestUtil.getPairing(context.getJacobianMatrix(), equationSystem);
            assertNotEquals(name(b1, BUS_V), pairing.pairs().get(name(b4, BUS_TARGET_Q)), () -> "pairing " + pairing);
            assertEquals(AcSolverStatus.CONVERGED, new AcloadFlowEngine(context).run().getSolverStatus());
        }
    }

    @Test
    void testRemoteVoltageControlThroughTwoBranches() {
        Network network = VoltageControlNetworkFactory.createWithGeneratorRemoteControlAndSmallSeparatingImpedance();
        // as built, each generator controls the high voltage side of its own transformer: adjacent
        Pairing pairing = runLoadFlow(network);
        for (int i = 1; i <= 3; i++) {
            TwoWindingsTransformer tr = network.getTwoWindingsTransformer("tr" + i);
            String controlledBus = bus(tr.getTerminal2());
            assertPair(pairing, controlledBus, BUS_TARGET_V, controlledBus, BUS_V);
            assertPair(pairing, controlledBus, BUS_TARGET_Q, bus(network.getGenerator("g" + i)), BUS_V);
        }
        assertFullyPaired(pairing);

        // the three generators control b5, a transformer and a line away: no direct action, no model pair for the
        // reactive power balance of b5 nor for the voltage of the first controller, connected by the structural
        // completion through the buses in between
        String b5 = bus(network.getLoad("l5"));
        for (int i = 1; i <= 3; i++) {
            network.getGenerator("g" + i).getVoltageRegulation().setTerminal(network.getLoad("l5").getTerminal(), 413.4);
        }
        Pairing remotePairing = runLoadFlow(network);
        assertPair(remotePairing, b5, BUS_TARGET_V, b5, BUS_V);
        assertCompletedFrom(remotePairing, name(b5, BUS_TARGET_Q));
        assertTrue(remotePairing.pairs().containsValue(name(bus(network.getGenerator("g1")), BUS_V)), () -> "pairing " + remotePairing);
    }

    @Test
    void testTransformerVoltageControl() {
        Network network = VoltageControlNetworkFactory.createNetworkWithT2wt();
        parameters.setTransformerVoltageControlOn(true);
        parametersExt.setTransformerVoltageControlMode(OpenLoadFlowParameters.TransformerVoltageControlMode.WITH_GENERATOR_VOLTAGE_CONTROL);
        TwoWindingsTransformer t2wt = network.getTwoWindingsTransformer("T2wT");
        t2wt.getRatioTapChanger().getVoltageRegulation().setTargetDeadband(0).setRegulating(true);
        String b3 = bus(t2wt.getTerminal2());
        // continuous ratio (enabled by the outer loop): the controlled bus balance pairs with the ratio of its transformer
        Pairing pairing = pairingAtStart(network, lfNetwork -> lfNetwork.getBranchById("T2wT").setVoltageControlEnabled(true));
        assertPair(pairing, b3, BUS_TARGET_V, b3, BUS_V);
        assertPair(pairing, b3, BUS_TARGET_Q, "T2wT", BRANCH_RHO1);
        assertFullyPaired(pairing);
        // the outer loop rounds the ratio to a tap: constant ratio, Q pairs with V again
        pairing = runLoadFlow(network);
        assertPair(pairing, "T2wT", BRANCH_TARGET_RHO1, "T2wT", BRANCH_RHO1);
        assertPair(pairing, b3, BUS_TARGET_Q, b3, BUS_V);
        assertFullyPaired(pairing);
    }

    @Test
    void testSharedTransformerVoltageControl() {
        Network network = VoltageControlNetworkFactory.createWithTransformerSharedRemoteControl();
        parameters.setTransformerVoltageControlOn(true);
        parametersExt.setTransformerVoltageControlMode(OpenLoadFlowParameters.TransformerVoltageControlMode.WITH_GENERATOR_VOLTAGE_CONTROL);
        String b3 = bus(network.getTwoWindingsTransformer("T2wT2").getTerminal2());
        Pairing pairing = pairingAtStart(network, lfNetwork -> {
            lfNetwork.getBranchById("T2wT").setVoltageControlEnabled(true);
            lfNetwork.getBranchById("T2wT2").setVoltageControlEnabled(true);
        });
        assertPair(pairing, b3, BUS_TARGET_V, b3, BUS_V);
        assertPair(pairing, b3, BUS_TARGET_Q, "T2wT", BRANCH_RHO1);
        assertPair(pairing, "T2wT2", DISTR_RHO, "T2wT2", BRANCH_RHO1);
        assertFullyPaired(pairing);
        runLoadFlow(network);
    }

    @Test
    void testRemoteShuntVoltageControl() {
        Network network = VoltageControlNetworkFactory.createWithShuntSharedRemoteControl();
        parameters.setShuntCompensatorVoltageControlOn(true);
        Pairing pairing = pairingAtStart(network, lfNetwork -> lfNetwork.getShunts().forEach(shunt -> shunt.setVoltageControlEnabled(true)));
        // the shunts are behind transformers: no direct action on the controlled bus, no model pair for its reactive
        // power balance nor for the susceptance of the first shunt; the structural completion connects them
        assertEquals(List.of(), pairing.unpairedEquations(), () -> "pairing " + pairing);
        assertTrue(pairing.completedEquations().stream().anyMatch(name -> name.endsWith("/" + BUS_TARGET_Q)), () -> "pairing " + pairing);
        assertEquals(2, pairing.pairs().values().stream().filter(name -> name.endsWith("/" + SHUNT_B)).count(), () -> "pairing " + pairing);
        assertTrue(pairing.pairs().entrySet().stream()
                .anyMatch(e -> e.getKey().endsWith("/" + DISTR_SHUNT_B) && e.getValue().endsWith("/" + SHUNT_B)
                        && e.getKey().split("/")[0].equals(e.getValue().split("/")[0])), () -> "pairing " + pairing);
        runLoadFlow(network);
    }

    @Test
    void testGeneratorReactivePowerControl() {
        parametersExt.setGeneratorReactivePowerRemoteControl(true);
        // g4 controls the reactive flow of l34 at its own bus: direct action
        Network network = ReactivePowerControlNetworkFactory.createWithGeneratorRemoteControl();
        Pairing pairing = runLoadFlow(network);
        assertPair(pairing, "l34", BRANCH_TARGET_Q2, bus(network.getGenerator("g4")), BUS_V);
        assertFullyPaired(pairing);

        // g4 controls the reactive flow of l12, not connected to its bus: no model pair, the structural completion
        // connects the flow target to the voltage of g4's bus through the buses in between
        network = ReactivePowerControlNetworkFactory.createWithGeneratorRemoteControl2();
        pairing = runLoadFlow(network);
        assertCompletedFrom(pairing, name("l12", BRANCH_TARGET_Q2));
        assertTrue(pairing.pairs().containsValue(name(bus(network.getGenerator("g4")), BUS_V)), "pairing");
    }

    @Test
    void testPhaseControl() {
        Network network = PhaseControlFactory.createNetworkWithT2wt();
        parameters.setPhaseShifterRegulationOn(true);
        TwoWindingsTransformer ps1 = network.getTwoWindingsTransformer("PS1");
        ps1.getPhaseTapChanger()
                .setRegulationMode(PhaseTapChanger.RegulationMode.ACTIVE_POWER_CONTROL)
                .setTargetDeadband(1)
                .setRegulating(true)
                .setTapPosition(1)
                .setRegulationTerminal(ps1.getTerminal1())
                .setRegulationValue(83);
        Pairing pairing = pairingAtStart(network, lfNetwork -> lfNetwork.getBranchById("PS1").setPhaseControlEnabled(true));
        assertPair(pairing, "PS1", BRANCH_TARGET_P1, "PS1", BRANCH_ALPHA1);
        assertFullyPaired(pairing);
        runLoadFlow(network);

        // PS1 controls the flow of L1: the phase shift is not in the controlled flow, no model pair; the structural
        // completion connects the flow target to the phase shift through the angles in between
        ps1.getPhaseTapChanger().setRegulationTerminal(network.getLine("L1").getTerminal1());
        pairing = pairingAtStart(network, lfNetwork -> lfNetwork.getBranchById("PS1").setPhaseControlEnabled(true));
        assertCompletedFrom(pairing, name("L1", BRANCH_TARGET_P1));
        assertTrue(pairing.pairs().containsValue(name("PS1", BRANCH_ALPHA1)), "pairing");
    }

    @Test
    void testHvdcAcEmulation() {
        Network network = HvdcNetworkFactory.createWithHvdcInAcEmulation();
        parameters.setHvdcAcEmulation(true);
        Pairing pairing = runLoadFlow(network);
        assertFullyPaired(pairing);
        assertLocalBusPairs(pairing, run(network, true, false).network());
    }

    @Test
    void testMultipleSlackBuses() {
        Network network = IeeeCdfNetworkFactory.create14();
        parametersExt.setSlackBusSelectionMode(SlackBusSelectionMode.MOST_MESHED)
                .setMaxSlackBusCount(3);
        parameters.setDistributedSlack(true).setReadSlackBus(false);
        Run run = run(network, true, false);
        Pairing pairing = run.pairing();
        List<LfBus> slackBuses = run.network().getSynchronousNetworks().getFirst().getSlackBuses();
        assertEquals(3, slackBuses.size());
        for (LfBus slackBus : slackBuses.subList(1, 3)) {
            assertPair(pairing, slackBus.getId(), BUS_DISTR_SLACK_P, slackBus.getId(), BUS_PHI);
        }
        assertFullyPaired(pairing);
        runLoadFlow(network);
    }

    @Test
    void testReferenceBusDifferentFromSlackBus() {
        Network network = DistributedSlackNetworkFactory.create();
        com.powsybl.iidm.network.extensions.ReferencePriority.set(network.getGenerator("g3"), 1);
        parametersExt.setReferenceBusSelectionMode(ReferenceBusSelectionMode.GENERATOR_REFERENCE_PRIORITY);
        String reference = bus(network.getGenerator("g3"));
        Run run = run(network, true, false);
        Pairing pairing = run.pairing();
        LfBus slackBus = run.network().getSynchronousNetworks().getFirst().getSlackBuses().get(0);
        assertNotEquals(reference, slackBus.getId());
        // the reference bus balance and the slack bus angle have no model pair: the structural completion connects
        // them through the buses in between
        assertPair(pairing, reference, BUS_TARGET_PHI, reference, BUS_PHI);
        assertCompletedFrom(pairing, name(reference, BUS_TARGET_P));
        assertTrue(pairing.pairs().containsValue(name(slackBus.getId(), BUS_PHI)), () -> "pairing " + pairing);
        runLoadFlow(network);
    }

    @Test
    void testAreaInterchangeControl() {
        Network network = MultiAreaNetworkFactory.createTwoAreasBase();
        parametersExt.setAreaInterchangeControl(true);
        parameters.setDistributedSlack(true);
        Pairing pairing = runLoadFlow(network);
        assertFullyPaired(pairing);
    }

    /**
     * Check the pairs of the zero impedance branches of the final structure: each edge equation with a bus
     * variable of one of its ends, each dummy flow with a balance equation of one of its ends, in the same half.
     */
    private static void assertZeroImpedancePairs(Pairing pairing, LfNetwork network) {
        int edgeCount = 0;
        for (LfBranch branch : network.getBranches()) {
            if (branch.getBus1() == null || branch.getBus2() == null) {
                continue;
            }
            List<String> ends = List.of(branch.getBus1().getId(), branch.getBus2().getId());
            String phiEquation = pairing.pairs().get(name(branch.getId(), ZERO_PHI));
            if (phiEquation != null) {
                edgeCount++;
                assertTrue(ends.contains(phiEquation.split("/")[0]) && phiEquation.endsWith("/" + BUS_PHI), phiEquation);
            }
            String vEquation = pairing.pairs().get(name(branch.getId(), ZERO_V));
            if (vEquation != null) {
                edgeCount++;
                assertTrue(ends.contains(vEquation.split("/")[0]) && vEquation.endsWith("/" + BUS_V), vEquation);
            }
            pairing.pairs().forEach((equation, variable) -> {
                if (!equation.startsWith(branch.getId() + "/")
                        && (variable.equals(name(branch.getId(), DUMMY_P)) || variable.equals(name(branch.getId(), DUMMY_Q)))) {
                    assertTrue(ends.contains(equation.split("/")[0]), equation + " -> " + variable);
                    boolean active = variable.endsWith("/" + DUMMY_P);
                    assertTrue(active ? equation.endsWith("/" + BUS_TARGET_P) || equation.endsWith("/" + BUS_DISTR_SLACK_P)
                                      : equation.endsWith("/" + BUS_TARGET_Q) || equation.endsWith("/" + DISTR_Q),
                            equation + " -> " + variable);
                }
            });
        }
        assertTrue(edgeCount > 0, "no zero impedance edge");
    }

    @Test
    void testRemoteVoltageControlInZeroImpedanceNetwork() {
        // b1, b2, b3 linked by zero impedance lines: one merged voltage control (g2, g3 local, g4 remote on b1)
        Network network = VoltageControlNetworkFactory.createWithSimpleRemoteControl();
        Run run = run(network, true, false);
        assertFullyPaired(run.pairing());
        assertZeroImpedancePairs(run.pairing(), run.network());
        Pairing pairing = runLoadFlow(network);
        assertFullyPaired(pairing);
    }

    @Test
    void testZeroImpedanceLoopAndSwitchOpening() {
        // b2, b3, b5 linked by three zero impedance lines: a loop, the spanning tree has two edges
        Network network = ZeroImpedanceNetworkFactory.createWith3BusesNonImpedantSubNetwork();
        Run run = run(network, true, false);
        assertFullyPaired(run.pairing());
        assertZeroImpedancePairs(run.pairing(), run.network());
        // the zero impedance line out of the spanning tree keeps its dummy flows constant
        long dummyTargetCount = run.pairing().pairs().keySet().stream().filter(e -> e.endsWith("/" + DUMMY_TARGET_P)).count();
        assertEquals(1, dummyTargetCount, () -> "pairing " + run.pairing());
        assertFullyPaired(runLoadFlow(network));

        // slack bus inside the zero impedance network: its angle is the angle root
        String b2 = bus(network.getLine("l12").getTerminal2());
        parametersExt.setSlackBusSelectionMode(SlackBusSelectionMode.NAME).setSlackBusesIds(List.of(b2));
        Run slackRun = run(network, true, false);
        assertPair(slackRun.pairing(), b2, BUS_TARGET_PHI, b2, BUS_PHI);
        assertFullyPaired(slackRun.pairing());
        assertZeroImpedancePairs(slackRun.pairing(), slackRun.network());
        assertFullyPaired(runLoadFlow(network));

        // open a zero impedance line: new spanning tree, every pair recomputed
        network.getLine("l23").getTerminal1().disconnect();
        Run openedRun = run(network, true, false);
        assertFullyPaired(openedRun.pairing());
        assertZeroImpedancePairs(openedRun.pairing(), openedRun.network());
        assertFullyPaired(runLoadFlow(network));
    }

    @Test
    void testZeroImpedanceNetworkControlledFromOutside() {
        // g0 at b0 controls b1, in the zero impedance network b1 = b2 = b3; b0 is connected to b1 by l01
        Network network = ZeroImpedanceNetworkFactory.createWithVoltageControl();
        String b0 = bus(network.getGenerator("g0"));
        String b1 = bus(network.getLine("l01").getTerminal2());
        Run run = run(network, true, false);
        assertPair(run.pairing(), b1, BUS_TARGET_V, b1, BUS_V);
        // the tree bus connected to the controller is the reactive root: its balance takes the generator voltage
        assertPair(run.pairing(), b1, BUS_TARGET_Q, b0, BUS_V);
        assertFullyPaired(run.pairing());
        assertZeroImpedancePairs(run.pairing(), run.network());
        assertFullyPaired(runLoadFlow(network));

        parameters.setTransformerVoltageControlOn(true);
        Run transformerRun = run(network, true, false);
        assertFullyPaired(transformerRun.pairing());
        assertZeroImpedancePairs(transformerRun.pairing(), transformerRun.network());
        assertFullyPaired(runLoadFlow(network));
    }

    /**
     * Shared remote voltage control of b4 by g1, g2 and g3, with b1 (bus of g1) and b4 each extended by a zero
     * impedance line to an extra bus (b1x, b4x) carrying a load: two zero impedance trees, one holding the first
     * controller and the other the controlled bus.
     *
     * @param transformerOnExtraBuses connect tr1 (g1 to b4) to the extra buses instead of b1 and b4
     * @param localGeneratorAtControlledTree add a generator at b4x joining the control
     */
    private static Network createTwoTreesNetwork(boolean transformerOnExtraBuses, boolean localGeneratorAtControlledTree) {
        Network network = VoltageControlNetworkFactory.createWithGeneratorRemoteControl();
        for (String b : List.of("b1", "b4")) {
            VoltageLevel vl = network.getVoltageLevel("vl" + b.substring(1));
            vl.getBusBreakerView().newBus().setId(b + "x").add();
            vl.newLoad().setId("ld" + b + "x").setBus(b + "x").setConnectableBus(b + "x").setP0(5).setQ0(2).add();
            network.newLine().setId("z" + b).setBus1(b).setConnectableBus1(b).setBus2(b + "x").setConnectableBus2(b + "x")
                    .setR(0).setX(0).setVoltageLevel1(vl.getId()).setVoltageLevel2(vl.getId()).add();
        }
        if (transformerOnExtraBuses) {
            TwoWindingsTransformer tr1 = network.getTwoWindingsTransformer("tr1");
            tr1.getTerminal1().getBusBreakerView().setConnectableBus(tr1.getTerminal1().getBusBreakerView().getBus().getId() + "x");
            tr1.getTerminal2().getBusBreakerView().setConnectableBus(tr1.getTerminal2().getBusBreakerView().getBus().getId() + "x");
        }
        if (localGeneratorAtControlledTree) {
            network.getVoltageLevel("vl4").newGenerator().setId("g4").setBus("b4x").setConnectableBus("b4x")
                    .setMinP(0).setMaxP(200).setTargetP(50).setTargetV(network.getGenerator("g1").getTargetV())
                    .setVoltageRegulatorOn(true).add();
        }
        return network;
    }

    @Test
    void testRemoteVoltageControlBetweenTwoZeroImpedanceTrees() {
        for (boolean transformerOnExtraBuses : new boolean[] {false, true}) {
            for (boolean localGenerator : new boolean[] {false, true}) {
                Network network = createTwoTreesNetwork(transformerOnExtraBuses, localGenerator);
                Run run = run(network, true, false);
                assertFullyPaired(run.pairing());
                assertZeroImpedancePairs(run.pairing(), run.network());
                assertFullyPaired(runLoadFlow(network));
            }
        }
    }

    @Test
    void testReferenceBusDifferentFromSlackBusInZeroImpedanceTree() {
        Network network = createTwoTreesNetwork(false, false);
        com.powsybl.iidm.network.extensions.ReferencePriority.set(network.getGenerator("g1"), 1);
        parametersExt.setReferenceBusSelectionMode(ReferenceBusSelectionMode.GENERATOR_REFERENCE_PRIORITY);
        // reference bus b1 and slack bus b1x in the same tree: the reference angle and the missing balance are
        // two roots of the same node, everything is paired
        String b1 = bus(network.getGenerator("g1"));
        String b1x = network.getLoad("ldb1x").getTerminal().getBusView().getBus().getId();
        parametersExt.setSlackBusSelectionMode(SlackBusSelectionMode.NAME).setSlackBusesIds(List.of(b1x));
        Run run = run(network, true, false);
        assertPair(run.pairing(), b1, BUS_TARGET_PHI, b1, BUS_PHI);
        assertFullyPaired(run.pairing());
        assertZeroImpedancePairs(run.pairing(), run.network());
        runLoadFlow(network);

        // slack bus outside the tree: as without zero impedance branches, one active power balance and one angle have
        // no model pair; the structural completion connects them, moving only active power balances (variable types
        // kept: no balance paired with an angle of the other half)
        String b2 = bus(network.getGenerator("g2"));
        parametersExt.setSlackBusesIds(List.of(b2));
        Pairing pairing = run(network, true, false).pairing();
        assertEquals(List.of(), pairing.unpairedEquations(), () -> "pairing " + pairing);
        assertFalse(pairing.completedEquations().isEmpty(), () -> "pairing " + pairing);
        assertTrue(pairing.completedEquations().stream().allMatch(name -> name.endsWith("/" + BUS_TARGET_P)), () -> "pairing " + pairing);
        runLoadFlow(network);
    }

    @Test
    void testZeroImpedanceTreeRootConnectedOutside() {
        // b1 (slack, generator) - l12 - b2 = b3 (zero impedance line z23), with a line l23 parallel to z23: the only
        // impedant branch of b3 is inside its own tree, so its balance derivative with respect to its own variable
        // cancels once the tree is contracted. b3 has the lowest number of the tree (its voltage level comes first)
        Network network = Network.create("rootTest", "test");
        for (String id : List.of("b3", "b1", "b2")) {
            VoltageLevel vl = network.newVoltageLevel().setId("vl" + id.substring(1)).setNominalV(225).setTopologyKind(TopologyKind.BUS_BREAKER).add();
            vl.getBusBreakerView().newBus().setId(id).add();
        }
        network.getVoltageLevel("vl1").newGenerator().setId("g1").setBus("b1").setConnectableBus("b1")
                .setMinP(0).setMaxP(500).setTargetP(100).setTargetV(225).setVoltageRegulatorOn(true).add();
        network.getVoltageLevel("vl2").newLoad().setId("ld2").setBus("b2").setConnectableBus("b2").setP0(60).setQ0(10).add();
        network.getVoltageLevel("vl3").newLoad().setId("ld3").setBus("b3").setConnectableBus("b3").setP0(40).setQ0(5).add();
        network.newLine().setId("l12").setBus1("b1").setConnectableBus1("b1").setBus2("b2").setConnectableBus2("b2")
                .setR(1).setX(10).add();
        network.newLine().setId("z23").setBus1("b2").setConnectableBus1("b2").setBus2("b3").setConnectableBus2("b3")
                .setR(0).setX(0).add();
        network.newLine().setId("l23").setBus1("b2").setConnectableBus1("b2").setBus2("b3").setConnectableBus2("b3")
                .setR(1).setX(10).add();
        parametersExt.setSlackBusSelectionMode(SlackBusSelectionMode.NAME).setSlackBusesIds(List.of("vl1_0"));
        Run run = run(network, true, false);
        assertTrue(run.network().getBusById("vl3_0").getNum() < run.network().getBusById("vl2_0").getNum());
        // the tree is closed on b2, connected to the rest of the network by l12, in both halves
        assertPair(run.pairing(), "vl2_0", BUS_TARGET_P, "vl2_0", BUS_PHI);
        assertPair(run.pairing(), "vl2_0", BUS_TARGET_Q, "vl2_0", BUS_V);
        assertFullyPaired(run.pairing());
        assertZeroImpedancePairs(run.pairing(), run.network());
        assertFullyPaired(runLoadFlow(network));
    }

    /**
     * Run a load flow, trip a branch (terms deactivated, same structure) and run again, returning the voltage
     * magnitudes after the outage.
     */
    private Map<String, Double> runWithOutage(Network network, String branchId, MatrixFactory matrixFactory, boolean modelPairing,
                                              Consumer<Pairing> pairingCheck) {
        AcLoadFlowParameters acParameters = OpenLoadFlowParameters.createAcParameters(network, parameters, parametersExt,
                matrixFactory, new EvenShiloachGraphDecrementalConnectivityFactory<>());
        LfNetwork lfNetwork = Networks.load(network, acParameters.getNetworkParameters()).get(0);
        try (AcLoadFlowContext context = new AcLoadFlowContext(lfNetwork, acParameters)) {
            if (!modelPairing) {
                context.getEquationSystem().setVariablePairing(null);
            }
            assertEquals(AcSolverStatus.CONVERGED, new AcloadFlowEngine(context).run().getSolverStatus());
            Pairing before = modelPairing ? JacobianSolverLayoutTestUtil.getPairing(context.getJacobianMatrix(), context.getEquationSystem()) : null;
            lfNetwork.getBranchById(branchId).setDisabled(true);
            assertEquals(AcSolverStatus.CONVERGED, new AcloadFlowEngine(context).run().getSolverStatus());
            if (modelPairing) {
                pairingCheck.accept(before);
            }
            Map<String, Double> voltages = new TreeMap<>();
            for (LfBus bus : lfNetwork.getBuses()) {
                voltages.put(bus.getId(), bus.getV());
            }
            return voltages;
        }
    }

    @Test
    void testOutageRemovingCrossPairEntry() {
        // shared remote control of b4, and g1 connected to b2 by a line: after the outage of tr1, g1 stays connected
        // but no longer acts directly on b4, and the derivative of the cross pair Q(b4) -> V(b1) becomes zero without
        // any structure change: KLU must repair the pivot
        Network network = VoltageControlNetworkFactory.createWithGeneratorRemoteControl();
        network.newLine()
                .setId("l12")
                .setBus1("b1")
                .setConnectableBus1("b1")
                .setBus2("b2")
                .setConnectableBus2("b2")
                .setR(0.01)
                .setX(0.1)
                .add();
        String b1 = bus(network.getGenerator("g1"));
        String b4 = bus(network.getLoad("l4"));
        Map<String, Double> pairedKlu = runWithOutage(network, "tr1", new SparseMatrixFactory(), true,
                pairing -> assertPair(pairing, b4, BUS_TARGET_Q, b1, BUS_V));
        Map<String, Double> reference = runWithOutage(network, "tr1", new DenseMatrixFactory(), false, pairing -> { });
        for (var e : reference.entrySet()) {
            // both converged within the Newton-Raphson stopping criterion, from different (equally valid) LU solves
            assertEquals(e.getValue(), pairedKlu.get(e.getKey()), 1e-6, e.getKey());
        }
    }

    @Test
    void testAcDcConverters() {
        parametersExt.setAcDcNetwork(true);
        // conv23 in active power mode, conv45 sets the DC voltage of dn4
        Network network = AcDcNetworkFactory.createAcDcNetwork1();
        Pairing pairing = runLoadFlow(network);
        assertPair(pairing, "conv23", AC_CONV_TARGET_P_REF, "conv23", CONV_P_AC);
        assertPair(pairing, "conv23", AC_CONV_TARGET_Q_REF, "conv23", CONV_Q_AC);
        assertPair(pairing, "conv45", DC_BUS_TARGET_V_REF, "dn4_dcBus", DC_BUS_V);
        // the converter setting the DC voltage balances the current of its DC bus
        assertPair(pairing, "dn4_dcBus", DC_BUS_TARGET_I, "conv45", CONV_P_AC);
        assertPair(pairing, "dn3_dcBus", DC_BUS_TARGET_I, "dn3_dcBus", DC_BUS_V);
        assertFullyPaired(pairing);

        // a converter controlling the AC voltage of its bus is the reactive power source of that bus
        Pairing acVoltageControlPairing = runLoadFlow(AcDcNetworkFactory.createAcDcNetworkWithAcVoltageControl());
        assertTrue(acVoltageControlPairing.pairs().entrySet().stream()
                .anyMatch(e -> e.getKey().endsWith("/" + BUS_TARGET_Q) && e.getValue().endsWith("/" + CONV_Q_AC)),
                () -> "pairing " + acVoltageControlPairing);
        assertFullyPaired(acVoltageControlPairing);

        Pairing droopPairing = runLoadFlow(AcDcNetworkFactory.createAcDcNetworkWithDroopControl());
        assertTrue(droopPairing.pairs().entrySet().stream()
                .anyMatch(e -> e.getKey().endsWith("/" + ACDC_CONV_DC_DROOP) && e.getValue().endsWith("/" + CONV_P_AC)),
                () -> "pairing " + droopPairing);
        assertFullyPaired(droopPairing);
    }
}
