/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.ac;

import com.powsybl.commons.PowsyblException;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Network;
import com.powsybl.iidm.network.extensions.LineFortescue;
import com.powsybl.iidm.network.extensions.LoadAsymmetricalAdder;
import com.powsybl.iidm.network.test.EurostagTutorialExample1Factory;
import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.OpenLoadFlowParameters;
import com.powsybl.openloadflow.ac.equations.AcStateVectorUtil;
import com.powsybl.openloadflow.ac.solver.AcSolverStatus;
import com.powsybl.openloadflow.equations.JacobianLayoutInvariants;
import com.powsybl.openloadflow.graph.EvenShiloachGraphDecrementalConnectivityFactory;
import com.powsybl.openloadflow.network.LfBus;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.SlackBusSelectionMode;
import com.powsybl.openloadflow.network.impl.Networks;
import com.powsybl.openloadflow.test.networks.*;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Consumer;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Invariants of the solver layout (bijection, paired diagonal, sorted rows, paired first, solves) and equality of the
 * load flow results with and without the model pairing, over the IEEE and Eurostag networks and over a representative
 * subset of the test networks of the OLF network factories, with dense and sparse (KLU) matrices, at the initial
 * structure and at the final one (after PV/PQ switching and the other outer loops).
 * <p>
 * Black-box oracle: the model matrix of the {@code JacobianMatrix} (which the layout never changes) and the run of the
 * same load flow with the structural pairing only.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class AcPairingInvariantsTest {

    /**
     * Normwise relative residual bound of a solve on the model matrix. A backward stable LU gives 1e-15 to 1e-13 on
     * Jacobians of these sizes (a few hundreds of unknowns); KLU with its pivot threshold 1e-3 may lose up to 3 more
     * digits on the worst structures, hence 1e-10.
     */
    private static final double RESIDUAL_TOLERANCE = 1e-10;

    /**
     * Dense LU: the pairing only permutes the elimination order, so the final states differ by round-off of the
     * Newton-Raphson iterations.
     */
    private static final double DENSE_STATE_TOLERANCE = 1e-9;

    /**
     * KLU: pivots differ with and without the pairing and the stopping criterion of Newton-Raphson is a mismatch of
     * 1e-4 pu, so the final states can differ by about the error of the last iteration: quadratic convergence puts it
     * far below 1e-6.
     */
    private static final double SPARSE_STATE_TOLERANCE = 1e-6;

    private static final AtomicInteger CHECKED_STRUCTURES = new AtomicInteger();

    private static final AtomicInteger CHECKED_LAYOUTS = new AtomicInteger();

    private static final AtomicInteger SKIPPED_NETWORKS = new AtomicInteger();

    private static void checkInvariants(AcLoadFlowContext context, Variant variant) {
        int pairCount = JacobianLayoutInvariants.check(context.getJacobianMatrix(), variant.residualTolerance);
        CHECKED_STRUCTURES.incrementAndGet();
        if (pairCount > 0) {
            CHECKED_LAYOUTS.incrementAndGet();
        }
    }

    private record NamedNetwork(String name, Supplier<Network> supplier) {
        @Override
        public String toString() {
            return name;
        }
    }

    static List<NamedNetwork> ieeeAndEurostag() {
        return List.of(
                new NamedNetwork("IEEE14", IeeeCdfNetworkFactory::create14),
                new NamedNetwork("IEEE118", IeeeCdfNetworkFactory::create118),
                new NamedNetwork("Eurostag", () -> EurostagFactory.fix(EurostagTutorialExample1Factory.create())));
    }

    /**
     * A representative subset of the OLF test networks: at least one network per built-in pairing rule and per kind of
     * structure (remote, shared and dependent voltage controls by generators, transformers, shunts and static var
     * compensators, reactive power and phase controls, zero impedance trees and loops, AC/DC converters and HVDC lines,
     * multiple areas and components, three winding transformers, boundaries, bus/breaker and node/breaker topologies).
     */
    static List<NamedNetwork> factoryNetworks() {
        return List.of(
                new NamedNetwork("AcDc.network1", AcDcNetworkFactory::createAcDcNetwork1),
                new NamedNetwork("AcDc.acVoltageControl", AcDcNetworkFactory::createAcDcNetworkWithAcVoltageControl),
                new NamedNetwork("AcDc.bipolarModel", AcDcNetworkFactory::createAcDcNetworkBipolarModel),
                new NamedNetwork("AcDc.twoVdcConverters", AcDcNetworkFactory::createNetworkWithTwoVdcConverters),
                new NamedNetwork("AcDc.droop", AcDcNetworkFactory::createAcDcNetworkWithDroopControl),
                new NamedNetwork("AutomationSystem", AutomationSystemNetworkFactory::create),
                new NamedNetwork("Boundary.tieLine", BoundaryFactory::createWithTieLine),
                new NamedNetwork("BusBreaker", BusBreakerNetworkFactory::create),
                new NamedNetwork("ConnectedComponent.threeCc", ConnectedComponentNetworkFactory::createThreeCc),
                new NamedNetwork("DistributedSlack", DistributedSlackNetworkFactory::create),
                new NamedNetwork("DistributedSlack.pvPqSwitch", DistributedSlackNetworkFactory::createWithLossesAndPvPqTypeSwitch),
                new NamedNetwork("DoubleBus", DoubleBusNetworkFactory::create),
                new NamedNetwork("FourBus.reactiveControl", FourBusNetworkFactory::createWithReactiveControl),
                new NamedNetwork("FourBus.phaseTapChanger", FourBusNetworkFactory::createWithPhaseTapChanger),
                new NamedNetwork("FourBus.severalTransformerVoltageControls", FourBusNetworkFactory::createWithSeveralTransformerVoltageControls),
                new NamedNetwork("Hvdc.vsc", HvdcNetworkFactory::createVsc),
                new NamedNetwork("Hvdc.lcc", HvdcNetworkFactory::createLcc),
                new NamedNetwork("Hvdc.acEmulation", HvdcNetworkFactory::createWithHvdcInAcEmulation),
                new NamedNetwork("MetrixTutorial", MetrixTutorialSixBusesSecurityAnalysisFactory::createWithCurrentLimits),
                new NamedNetwork("MultiArea.tieLine", MultiAreaNetworkFactory::createTwoAreasWithTieLine),
                new NamedNetwork("MultiArea.phaseShifter", MultiAreaNetworkFactory::createTwoAreasWithPhaseShifter),
                new NamedNetwork("NodeBreaker", NodeBreakerNetworkFactory::create),
                new NamedNetwork("PhaseControl.t2wt", PhaseControlFactory::createNetworkWithT2wt),
                new NamedNetwork("PhaseControl.t3wt", PhaseControlFactory::createNetworkWithT3wt),
                new NamedNetwork("ReactivePowerControl.generator", ReactivePowerControlNetworkFactory::createWithGeneratorRemoteControl),
                new NamedNetwork("ReactivePowerControl.generatorOffBranch", ReactivePowerControlNetworkFactory::createWithGeneratorRemoteControl2),
                new NamedNetwork("ReactivePowerControl.shared", ReactivePowerControlNetworkFactory::createWithGeneratorsRemoteControlShared),
                new NamedNetwork("Shunt.twoShunts", ShuntNetworkFactory::createWithTwoShuntCompensators),
                new NamedNetwork("Shunt.nonImpedant", ShuntNetworkFactory::createWithGeneratorAndShuntNonImpedant),
                new NamedNetwork("SwitchLoopIssue", SwitchLoopIssueNetworkFactory::create),
                new NamedNetwork("T3wt", T3wtFactory::create),
                new NamedNetwork("TwoBus.zeroImpedanceToShunt", TwoBusNetworkFactory::createZeroImpedanceToShuntCompensator),
                new NamedNetwork("VoltageControl.generatorRemote", VoltageControlNetworkFactory::createWithGeneratorRemoteControl),
                new NamedNetwork("VoltageControl.smallSeparatingImpedance", VoltageControlNetworkFactory::createWithGeneratorRemoteControlAndSmallSeparatingImpedance),
                new NamedNetwork("VoltageControl.transformerShared", VoltageControlNetworkFactory::createWithTransformerSharedRemoteControl),
                new NamedNetwork("VoltageControl.shuntShared", VoltageControlNetworkFactory::createWithShuntSharedRemoteControl),
                new NamedNetwork("VoltageControl.staticVarCompensator", VoltageControlNetworkFactory::createWithStaticVarCompensator),
                new NamedNetwork("VoltageControl.dependent", VoltageControlNetworkFactory::createWithDependentVoltageControls),
                new NamedNetwork("VoltageControl.t3wt", VoltageControlNetworkFactory::createNetworkWithT3wt),
                new NamedNetwork("ZeroImpedance.voltageControl", ZeroImpedanceNetworkFactory::createWithVoltageControl),
                new NamedNetwork("ZeroImpedance.loop", ZeroImpedanceNetworkFactory::createWith3BusesNonImpedantSubNetwork),
                new NamedNetwork("ZeroImpedance.t3wt", ZeroImpedanceNetworkFactory::createWithNonImpedantThreeWindingsTransformer));
    }

    /**
     * The networks with areas: area interchange control adds its equations only there.
     */
    static Stream<NamedNetwork> areaNetworks() {
        return factoryNetworks().stream().filter(network -> network.name().startsWith("MultiArea."));
    }

    static Stream<NamedNetwork> allNetworks() {
        return Stream.concat(ieeeAndEurostag().stream(), factoryNetworks().stream());
    }

    /**
     * Parameter variants: plain, and all the controls and outer loops that change the equation system structure.
     */
    private enum Variant {
        PLAIN(p -> { }, e -> e.setAcDcNetwork(true)),
        ALL_CONTROLS(p -> p.setUseReactiveLimits(true)
                .setDistributedSlack(true)
                .setTransformerVoltageControlOn(true)
                .setShuntCompensatorVoltageControlOn(true)
                .setPhaseShifterRegulationOn(true),
            e -> e.setGeneratorReactivePowerRemoteControl(true)
                .setTransformerReactivePowerControl(true)
                .setAcDcNetwork(true)
                .setMaxSlackBusCount(2)),
        // not allowed with AC/DC networks of several synchronous components: such networks are skipped
        AREA_INTERCHANGE(p -> { }, e -> e.setAreaInterchangeControl(true)),
        // positive, negative and zero sequence equations (spec D8: no built-in rule for the sequence currents)
        ASYMMETRICAL(p -> { }, e -> e.setAsymmetrical(true), 1e-6);

        /**
         * Bound of the normwise relative residual of the solves on the model matrix. A backward stable LU gives 1e-15
         * to 1e-13 on Jacobians of these sizes (a few hundreds of unknowns); KLU with its pivot threshold 1e-3 may
         * lose up to 3 more digits on the worst structures, hence 1e-10. The asymmetrical Jacobian has badly scaled
         * sequence equations: refactorizations of KLU that reuse stale pivots reach 1e-7 there with or without the
         * pairing (measured on the four node networks of AsymmetricalLoadFlowTest: 1.7e-8 paired, 1.6e-7 with the
         * structural pairing only), hence 1e-6.
         */
        private final double residualTolerance;

        private final Consumer<LoadFlowParameters> parametersSetter;

        private final Consumer<OpenLoadFlowParameters> extensionSetter;

        Variant(Consumer<LoadFlowParameters> parametersSetter, Consumer<OpenLoadFlowParameters> extensionSetter) {
            this(parametersSetter, extensionSetter, RESIDUAL_TOLERANCE);
        }

        Variant(Consumer<LoadFlowParameters> parametersSetter, Consumer<OpenLoadFlowParameters> extensionSetter, double residualTolerance) {
            this.parametersSetter = parametersSetter;
            this.extensionSetter = extensionSetter;
            this.residualTolerance = residualTolerance;
        }
    }

    private record Outcome(LfNetwork network, AcSolverStatus status, int solverIterations, int outerLoopIterations) {
    }

    /**
     * Load the network and, for each of its components, check the layout invariants at the initial structure, run the
     * load flow, and check them again at the final structure (if the run did not fail).
     *
     * @return one outcome per component
     */
    private static List<Outcome> runAndCheck(Network network, Variant variant, MatrixFactory matrixFactory, boolean modelPairing) {
        LoadFlowParameters parameters = new LoadFlowParameters().setUseReactiveLimits(false).setDistributedSlack(false);
        variant.parametersSetter.accept(parameters);
        OpenLoadFlowParameters parametersExt = OpenLoadFlowParameters.create(parameters)
                .setSlackBusSelectionMode(SlackBusSelectionMode.FIRST)
                .setJacobianNaturalPairing(OpenLoadFlowParameters.JacobianNaturalPairingMode.ENABLED);
        variant.extensionSetter.accept(parametersExt);
        AcLoadFlowParameters acParameters = OpenLoadFlowParameters.createAcParameters(network, parameters, parametersExt,
                matrixFactory, new EvenShiloachGraphDecrementalConnectivityFactory<>());
        List<Outcome> outcomes = new ArrayList<>();
        for (LfNetwork lfNetwork : Networks.load(network, acParameters.getNetworkParameters())) {
            if (lfNetwork.getValidity() != LfNetwork.Validity.VALID) {
                continue;
            }
            try (AcLoadFlowContext context = new AcLoadFlowContext(lfNetwork, acParameters)) {
                if (!modelPairing) {
                    context.getEquationSystem().setVariablePairing(null);
                }
                // the equation system exists: Jacobian invariants at the initial structure (flat state)
                AcStateVectorUtil.initStateVector(lfNetwork, context.getEquationSystem(),
                        acParameters.getVoltageInitializer());
                if (modelPairing) {
                    checkInvariants(context, variant);
                }
                AcLoadFlowResult result = new AcloadFlowEngine(context).run();
                if (modelPairing && result.getSolverStatus() == AcSolverStatus.CONVERGED) {
                    checkInvariants(context, variant);
                }
                outcomes.add(new Outcome(lfNetwork, result.getSolverStatus(), result.getSolverIterations(), result.getOuterLoopIterations()));
            }
        }
        return outcomes;
    }

    private static void assertSameResults(List<Outcome> expected, List<Outcome> actual, double stateTolerance, String name) {
        assertEquals(expected.size(), actual.size(), name);
        for (int i = 0; i < expected.size(); i++) {
            Outcome e = expected.get(i);
            Outcome a = actual.get(i);
            assertEquals(e.status(), a.status(), name);
            if (e.status() != AcSolverStatus.CONVERGED) {
                continue;
            }
            assertEquals(e.solverIterations(), a.solverIterations(), name + " solver iterations");
            assertEquals(e.outerLoopIterations(), a.outerLoopIterations(), name + " outer loop iterations");
            for (LfBus bus : a.network().getBuses()) {
                LfBus other = e.network().getBusById(bus.getId());
                assertEquals(other.getV(), bus.getV(), stateTolerance, name + " V " + bus.getId());
                assertEquals(other.getAngle(), bus.getAngle(), stateTolerance, name + " angle " + bus.getId());
            }
        }
    }

    private static void check(NamedNetwork namedNetwork, Variant variant, MatrixFactory matrixFactory, double stateTolerance) {
        Network network = namedNetwork.supplier().get();
        List<Outcome> structuralOnly;
        try {
            structuralOnly = runAndCheck(network, variant, matrixFactory, false);
        } catch (PowsyblException e) {
            // network not loadable with these parameters (not a pairing concern): nothing to compare. Only the
            // reference run may be skipped: a failure of the paired run must propagate
            if (variant != Variant.AREA_INTERCHANGE) {
                SKIPPED_NETWORKS.incrementAndGet();
            }
            return;
        }
        List<Outcome> paired = runAndCheck(namedNetwork.supplier().get(), variant, matrixFactory, true);
        assertSameResults(structuralOnly, paired, stateTolerance, namedNetwork.name() + "/" + variant);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("allNetworks")
    void testPlainDense(NamedNetwork network) {
        check(network, Variant.PLAIN, new DenseMatrixFactory(), DENSE_STATE_TOLERANCE);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("allNetworks")
    void testAllControlsDense(NamedNetwork network) {
        check(network, Variant.ALL_CONTROLS, new DenseMatrixFactory(), DENSE_STATE_TOLERANCE);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("allNetworks")
    void testPlainSparse(NamedNetwork network) {
        check(network, Variant.PLAIN, new SparseMatrixFactory(), SPARSE_STATE_TOLERANCE);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("allNetworks")
    void testAllControlsSparse(NamedNetwork network) {
        check(network, Variant.ALL_CONTROLS, new SparseMatrixFactory(), SPARSE_STATE_TOLERANCE);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("areaNetworks")
    void testAreaInterchangeDense(NamedNetwork network) {
        check(network, Variant.AREA_INTERCHANGE, new DenseMatrixFactory(), DENSE_STATE_TOLERANCE);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("areaNetworks")
    void testAreaInterchangeSparse(NamedNetwork network) {
        check(network, Variant.AREA_INTERCHANGE, new SparseMatrixFactory(), SPARSE_STATE_TOLERANCE);
    }

    /**
     * The four node asymmetrical network of AsymmetricalLoadFlowTest, balanced, with an open phase and with an
     * unbalanced load (the networks of the sweep have no asymmetrical extension: the asymmetrical load flow does not
     * support them).
     */
    private static List<NamedNetwork> asymmetricalNetworks() {
        return List.of(
                new NamedNetwork("fourNodes", AsymmetricalLoadFlowTest::fourNodescreate),
                new NamedNetwork("fourNodesOpenPhase", () -> {
                    Network network = AsymmetricalLoadFlowTest.fourNodescreate();
                    network.getLine("B2_B3_fault").getExtension(LineFortescue.class).setOpenPhaseB(true);
                    return network;
                }),
                new NamedNetwork("fourNodesUnbalancedLoad", () -> {
                    Network network = AsymmetricalLoadFlowTest.fourNodescreate();
                    network.getLoad("LOAD_4").newExtension(LoadAsymmetricalAdder.class)
                            .withDeltaPa(0.).withDeltaQa(10.).withDeltaPb(0.).withDeltaQb(0.).withDeltaPc(0.).withDeltaQc(0.)
                            .add();
                    return network;
                }));
    }

    @Test
    void testAsymmetrical() {
        for (NamedNetwork network : asymmetricalNetworks()) {
            check(network, Variant.ASYMMETRICAL, new DenseMatrixFactory(), 1e-7);
            check(network, Variant.ASYMMETRICAL, new SparseMatrixFactory(), 1e-5);
        }
    }

    @AfterAll
    static void checkCoverage() {
        // guards the sweep against silently checking nothing: every run above must have exercised layouts
        assertTrue(CHECKED_LAYOUTS.get() >= 0.8 * CHECKED_STRUCTURES.get(), "checked layouts " + CHECKED_LAYOUTS + " of structures " + CHECKED_STRUCTURES);
        assertEquals(0, SKIPPED_NETWORKS.get(), "networks not loadable with the plain or all controls variants");
    }
}
