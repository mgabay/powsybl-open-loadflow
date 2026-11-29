/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow;

import com.powsybl.computation.local.LocalComputationManager;
import com.powsybl.contingency.Contingency;
import com.powsybl.contingency.ContingencyContext;
import com.powsybl.contingency.violations.LimitViolationFilter;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Branch;
import com.powsybl.iidm.network.Bus;
import com.powsybl.iidm.network.Generator;
import com.powsybl.iidm.network.Network;
import com.powsybl.iidm.network.PhaseTapChanger;
import com.powsybl.iidm.network.TwoWindingsTransformer;
import com.powsybl.iidm.network.extensions.SecondaryVoltageControlAdder;
import com.powsybl.iidm.network.regulation.RegulationMode;
import com.powsybl.loadflow.LoadFlow;
import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.loadflow.LoadFlowResult;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.openloadflow.graph.EvenShiloachGraphDecrementalConnectivityFactory;
import com.powsybl.openloadflow.lu.BlockStructure;
import com.powsybl.openloadflow.network.SlackBusSelectionMode;
import com.powsybl.openloadflow.sa.OpenSecurityAnalysisProvider;
import com.powsybl.openloadflow.sensi.OpenSensitivityAnalysisProvider;
import com.powsybl.openloadflow.test.networks.PhaseControlFactory;
import com.powsybl.openloadflow.test.networks.ShuntNetworkFactory;
import com.powsybl.openloadflow.test.networks.VoltageControlNetworkFactory;
import com.powsybl.openloadflow.util.lu.BlockLuMatrix;
import com.powsybl.openloadflow.util.lu.BlockLuMatrixFactory;
import com.powsybl.security.SecurityAnalysisParameters;
import com.powsybl.security.SecurityAnalysisResult;
import com.powsybl.security.SecurityAnalysisRunParameters;
import com.powsybl.security.monitor.StateMonitor;
import com.powsybl.security.results.BranchResult;
import com.powsybl.security.results.BusResult;
import com.powsybl.security.results.PostContingencyResult;
import com.powsybl.sensitivity.SensitivityAnalysis;
import com.powsybl.sensitivity.SensitivityAnalysisParameters;
import com.powsybl.sensitivity.SensitivityAnalysisResult;
import com.powsybl.sensitivity.SensitivityAnalysisRunParameters;
import com.powsybl.sensitivity.SensitivityFactor;
import com.powsybl.sensitivity.SensitivityFunctionType;
import com.powsybl.sensitivity.SensitivityValue;
import com.powsybl.sensitivity.SensitivityVariableSet;
import com.powsybl.sensitivity.SensitivityVariableType;
import com.powsybl.sensitivity.WeightedSensitivityVariable;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Whole analyses with the block LU solver injected through {@link BlockLuMatrixFactory}, against the dense LU
 * decomposition (partial pivoting, the reference of the Open Load Flow tests): load flows (AC and DC), security
 * analyses (every N-1, bus losses included, with and without Jacobian structure preservation) and sensitivity analyses
 * (AC and DC, with contingencies) on IEEE networks, and the IEEE 14 bus 4 loss accuracy case.
 * <p>
 * Both solvers are backward stable on these well-conditioned systems, so Newton-Raphson follows the same path: same
 * iteration counts and statuses, and states and values equal up to round-off. The tolerances are 20 to 100 times
 * the measured differences.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class BlockLuMatrixFactoryAnalysesTest {

    /** Voltages in kV, angles in degrees (largest difference measured over all the cases: 1.0e-12). */
    private static final double STATE_TOLERANCE = 1e-10;

    /** Flows in MW and MVar, up to about 1000 (largest difference measured: 4.6e-11). */
    private static final double FLOW_TOLERANCE = 1e-9;

    /** Sensitivity values, absolute, up to 28 in these cases (largest difference measured: 3.9e-13). */
    private static final double SENSITIVITY_TOLERANCE = 1e-11;

    private record NamedNetwork(String name, Supplier<Network> supplier) {
        @Override
        public String toString() {
            return name;
        }
    }

    private static final NamedNetwork IEEE14 = new NamedNetwork("IEEE14", IeeeCdfNetworkFactory::create14);

    private static final NamedNetwork IEEE118 = new NamedNetwork("IEEE118", IeeeCdfNetworkFactory::create118);

    private static LoadFlowParameters loadFlowParameters(boolean dc, OpenLoadFlowParameters.JacobianNaturalPairingMode pairing, boolean preserveStructure) {
        LoadFlowParameters parameters = new LoadFlowParameters()
                .setDc(dc)
                .setUseReactiveLimits(true)
                .setDistributedSlack(true);
        OpenLoadFlowParameters.create(parameters)
                .setJacobianNaturalPairing(pairing)
                .setPreserveJacobianStructure(preserveStructure);
        return parameters;
    }

    static Stream<Arguments> loadFlowCases() {
        List<Arguments> arguments = new ArrayList<>();
        for (NamedNetwork network : List.of(IEEE14, IEEE118, new NamedNetwork("IEEE300", IeeeCdfNetworkFactory::create300))) {
            for (OpenLoadFlowParameters.JacobianNaturalPairingMode pairing : List.of(OpenLoadFlowParameters.JacobianNaturalPairingMode.AUTO,
                    OpenLoadFlowParameters.JacobianNaturalPairingMode.DISABLED)) {
                arguments.add(Arguments.of(network, false, pairing));
            }
            arguments.add(Arguments.of(network, true, OpenLoadFlowParameters.JacobianNaturalPairingMode.AUTO));
        }
        return arguments.stream();
    }

    /**
     * AC load flows with the natural pairing (the matrix has its pairs on the diagonal: diagonal pairing of the
     * adapter) and without (vectorized layout without structural diagonal: weighted matching), and DC load flows.
     */
    @ParameterizedTest(name = "{0} dc={1} pairing={2}")
    @MethodSource("loadFlowCases")
    void testLoadFlow(NamedNetwork namedNetwork, boolean dc, OpenLoadFlowParameters.JacobianNaturalPairingMode pairing) {
        LoadFlowParameters parameters = loadFlowParameters(dc, pairing, false);
        Network expected = namedNetwork.supplier().get();
        Network actual = namedNetwork.supplier().get();
        LoadFlowResult expectedResult = new LoadFlow.Runner(new OpenLoadFlowProvider(new DenseMatrixFactory())).run(expected, parameters);
        LoadFlowResult actualResult = new LoadFlow.Runner(new OpenLoadFlowProvider(new BlockLuMatrixFactory())).run(actual, parameters);
        assertTrue(actualResult.isFullyConverged());
        assertEquals(expectedResult.getComponentResults().size(), actualResult.getComponentResults().size());
        for (int k = 0; k < expectedResult.getComponentResults().size(); k++) {
            LoadFlowResult.ComponentResult e = expectedResult.getComponentResults().get(k);
            LoadFlowResult.ComponentResult a = actualResult.getComponentResults().get(k);
            assertEquals(e.getStatus(), a.getStatus());
            assertEquals(e.getIterationCount(), a.getIterationCount());
            assertEquals(e.getDistributedActivePower(), a.getDistributedActivePower(), FLOW_TOLERANCE);
        }
        for (Bus bus : expected.getBusView().getBuses()) {
            Bus other = actual.getBusView().getBus(bus.getId());
            if (!dc) {
                assertEquals(bus.getV(), other.getV(), STATE_TOLERANCE, bus.getId());
            }
            assertEquals(bus.getAngle(), other.getAngle(), STATE_TOLERANCE, bus.getId());
        }
        for (Branch<?> branch : expected.getBranches()) {
            Branch<?> other = actual.getBranch(branch.getId());
            assertEquals(branch.getTerminal1().getP(), other.getTerminal1().getP(), FLOW_TOLERANCE, branch.getId());
            assertEquals(branch.getTerminal2().getP(), other.getTerminal2().getP(), FLOW_TOLERANCE, branch.getId());
            if (!dc) {
                assertEquals(branch.getTerminal1().getQ(), other.getTerminal1().getQ(), FLOW_TOLERANCE, branch.getId());
                assertEquals(branch.getTerminal2().getQ(), other.getTerminal2().getQ(), FLOW_TOLERANCE, branch.getId());
            }
        }
    }

    /** Load flow with the block LU solver, against the dense LU; returns the network solved with the block LU. */
    private static Network assertSameLoadFlow(Supplier<Network> supplier, LoadFlowParameters parameters) {
        Network expected = supplier.get();
        Network actual = supplier.get();
        LoadFlowResult expectedResult = new LoadFlow.Runner(new OpenLoadFlowProvider(new DenseMatrixFactory())).run(expected, parameters);
        LoadFlowResult actualResult = new LoadFlow.Runner(new OpenLoadFlowProvider(new BlockLuMatrixFactory())).run(actual, parameters);
        assertTrue(actualResult.isFullyConverged());
        assertEquals(expectedResult.getComponentResults().getFirst().getIterationCount(), actualResult.getComponentResults().getFirst().getIterationCount());
        for (Bus bus : expected.getBusView().getBuses()) {
            Bus other = actual.getBusView().getBus(bus.getId());
            assertEquals(bus.getV(), other.getV(), STATE_TOLERANCE, bus.getId());
            assertEquals(bus.getAngle(), other.getAngle(), STATE_TOLERANCE, bus.getId());
        }
        expected.getTwoWindingsTransformers().forEach(t -> {
            TwoWindingsTransformer other = actual.getTwoWindingsTransformer(t.getId());
            t.getOptionalRatioTapChanger().ifPresent(rtc -> assertEquals(rtc.getSolvedTapPosition(), other.getRatioTapChanger().getSolvedTapPosition(), t.getId()));
            t.getOptionalPhaseTapChanger().ifPresent(ptc -> assertEquals(ptc.getSolvedTapPosition(), other.getPhaseTapChanger().getSolvedTapPosition(), t.getId()));
        });
        expected.getShuntCompensators().forEach(sc -> assertEquals(sc.getSolvedSectionCount(), actual.getShuntCompensator(sc.getId()).getSolvedSectionCount(), sc.getId()));
        return actual;
    }

    /**
     * Outer loops solving sensitivities with the Jacobian (multiple right-hand sides in bulk buffers): incremental
     * transformer voltage and reactive power controls, shunt voltage control, phase shifter current limiter (AC) and
     * active power control (DC), and secondary voltage control. Each case checks that its outer loop acted (a tap,
     * a section or a generator target moved), so that its sensitivities were solved.
     */
    @Test
    void testIncrementalOuterLoops() {
        LoadFlowParameters transformer = new LoadFlowParameters().setTransformerVoltageControlOn(true);
        OpenLoadFlowParameters.create(transformer).setTransformerVoltageControlMode(OpenLoadFlowParameters.TransformerVoltageControlMode.INCREMENTAL_VOLTAGE_CONTROL);
        Network network = assertSameLoadFlow(() -> {
            Network n = VoltageControlNetworkFactory.createNetworkWithT2wt();
            TwoWindingsTransformer t2wt = n.getTwoWindingsTransformer("T2wT");
            t2wt.getRatioTapChanger()
                    .setTapPosition(1)
                    .getVoltageRegulation()
                        .setTerminal(t2wt.getTerminal2(), 34.0)
                        .setTargetDeadband(0)
                        .setRegulating(true);
            return n;
        }, transformer);
        assertNotEquals(1, network.getTwoWindingsTransformer("T2wT").getRatioTapChanger().getSolvedTapPosition());

        LoadFlowParameters reactive = new LoadFlowParameters().setTransformerVoltageControlOn(false).setDistributedSlack(false);
        OpenLoadFlowParameters.create(reactive).setTransformerReactivePowerControl(true).setSlackBusSelectionMode(SlackBusSelectionMode.FIRST);
        network = assertSameLoadFlow(() -> {
            Network n = VoltageControlNetworkFactory.createNetworkWithT2wt();
            TwoWindingsTransformer t2wt = n.getTwoWindingsTransformer("T2wT");
            t2wt.getRatioTapChanger()
                    .setTapPosition(0)
                    .newVoltageRegulation()
                        .withMode(RegulationMode.REACTIVE_POWER)
                        .withTargetDeadband(0)
                        .withTargetValue(-0.55)
                        .withTerminal(t2wt.getTerminal1())
                        .withRegulating(true)
                        .build();
            return n;
        }, reactive);
        assertNotEquals(0, network.getTwoWindingsTransformer("T2wT").getRatioTapChanger().getSolvedTapPosition());

        LoadFlowParameters shunt = new LoadFlowParameters().setShuntCompensatorVoltageControlOn(true);
        OpenLoadFlowParameters.create(shunt).setShuntVoltageControlMode(OpenLoadFlowParameters.ShuntVoltageControlMode.INCREMENTAL_VOLTAGE_CONTROL);
        Network shuntNetwork = ShuntNetworkFactory.createWithTwoShuntCompensators();
        Map<String, Integer> sections = new TreeMap<>();
        shuntNetwork.getShuntCompensators().forEach(sc -> sections.put(sc.getId(), sc.getSectionCount()));
        network = assertSameLoadFlow(ShuntNetworkFactory::createWithTwoShuntCompensators, shunt);
        assertTrue(network.getShuntCompensatorStream().anyMatch(sc -> sc.getSolvedSectionCount() != sections.get(sc.getId())));

        LoadFlowParameters phase = new LoadFlowParameters().setPhaseShifterRegulationOn(true);
        OpenLoadFlowParameters.create(phase).setPhaseShifterControlMode(OpenLoadFlowParameters.PhaseShifterControlMode.INCREMENTAL);
        network = assertSameLoadFlow(() -> {
            Network n = PhaseControlFactory.createNetworkWithT2wt();
            TwoWindingsTransformer ps1 = n.getTwoWindingsTransformer("PS1");
            ps1.getPhaseTapChanger()
                    .setRegulationMode(PhaseTapChanger.RegulationMode.CURRENT_LIMITER)
                    .setTargetDeadband(1)
                    .setRegulating(true)
                    .setTapPosition(2)
                    .setRegulationTerminal(ps1.getTerminal1())
                    .setRegulationValue(83);
            return n;
        }, phase);
        assertNotEquals(2, network.getTwoWindingsTransformer("PS1").getPhaseTapChanger().getSolvedTapPosition());

        // DC: active power control of the phase shifter
        LoadFlowParameters dcPhase = new LoadFlowParameters().setDc(true).setPhaseShifterRegulationOn(true);
        network = assertSameLoadFlow(() -> {
            Network n = PhaseControlFactory.createNetworkWithT2wt();
            n.getTwoWindingsTransformer("PS1").getPhaseTapChanger()
                    .setRegulationMode(PhaseTapChanger.RegulationMode.ACTIVE_POWER_CONTROL)
                    .setTargetDeadband(1)
                    .setRegulating(true)
                    .setRegulationValue(83);
            return n;
        }, dcPhase);
        assertNotEquals(1, network.getTwoWindingsTransformer("PS1").getPhaseTapChanger().getSolvedTapPosition());

        LoadFlowParameters secondary = new LoadFlowParameters().setUseReactiveLimits(false);
        OpenLoadFlowParameters.create(secondary).setSecondaryVoltageControl(true);
        Supplier<Network> ieee14 = () -> {
            Network n = IeeeCdfNetworkFactory.create14();
            n.getGenerator("B8-G").newMinMaxReactiveLimits().setMinQ(-6).setMaxQ(200).add();
            n.newExtension(SecondaryVoltageControlAdder.class)
                    .newControlZone()
                    .withName("z1")
                    .newPilotPoint().withTargetV(13).withBusbarSectionsOrBusesIds(List.of("B10")).add()
                    .newControlUnit().withId("B6-G").add()
                    .newControlUnit().withId("B8-G").add()
                    .add()
                    .add();
            return n;
        };
        network = assertSameLoadFlow(ieee14, secondary);
        // the pilot point reaches its target through the generator voltage targets
        assertEquals(13, network.getBusBreakerView().getBus("B10").getV(), 1e-3);
    }

    // ---- security analysis

    private static SecurityAnalysisResult runSecurityAnalysis(Network network, MatrixFactory matrixFactory, boolean dc, boolean preserveStructure) {
        List<Contingency> contingencies = new ArrayList<>();
        for (Branch<?> branch : network.getBranches()) {
            contingencies.add(Contingency.branch(branch.getId()));
        }
        // the case of the structure preservation accuracy issue of KLU (see testBus4LossSensitivityWithStructurePreservation)
        if (network.getBranch("L2-4-1") != null) {
            contingencies.add(bus4Loss());
        }
        Set<String> branchIds = new HashSet<>();
        network.getBranches().forEach(b -> branchIds.add(b.getId()));
        Set<String> voltageLevelIds = new HashSet<>();
        network.getVoltageLevels().forEach(vl -> voltageLevelIds.add(vl.getId()));
        SecurityAnalysisParameters saParameters = new SecurityAnalysisParameters()
                .setLoadFlowParameters(loadFlowParameters(dc, OpenLoadFlowParameters.JacobianNaturalPairingMode.AUTO, preserveStructure));
        SecurityAnalysisRunParameters runParameters = new SecurityAnalysisRunParameters()
                .setFilter(new LimitViolationFilter())
                .setComputationManager(LocalComputationManager.getDefault())
                .setSecurityAnalysisParameters(saParameters)
                .setMonitors(List.of(new StateMonitor(ContingencyContext.all(), branchIds, voltageLevelIds, Set.of())));
        return new OpenSecurityAnalysisProvider(matrixFactory, new EvenShiloachGraphDecrementalConnectivityFactory<>())
                .run(network, network.getVariantManager().getWorkingVariantId(), n -> contingencies, runParameters)
                .join()
                .getResult();
    }

    static Stream<Arguments> securityAnalysisCases() {
        return Stream.of(Arguments.of(IEEE14, false, false), Arguments.of(IEEE14, false, true), Arguments.of(IEEE14, true, false),
                Arguments.of(IEEE14, true, true), Arguments.of(IEEE118, false, true));
    }

    /**
     * Every N-1 (several isolate a bus) and the loss of a bus: with structure preservation, the contingencies are
     * solved with the decomposition of the reference structure, updated with zeros and identity rows.
     */
    @ParameterizedTest(name = "{0} dc={1} preserveStructure={2}")
    @MethodSource("securityAnalysisCases")
    void testSecurityAnalysis(NamedNetwork namedNetwork, boolean dc, boolean preserveStructure) {
        SecurityAnalysisResult expected = runSecurityAnalysis(namedNetwork.supplier().get(), new DenseMatrixFactory(), dc, preserveStructure);
        SecurityAnalysisResult actual = runSecurityAnalysis(namedNetwork.supplier().get(), new BlockLuMatrixFactory(), dc, preserveStructure);
        assertEquals(expected.getPreContingencyResult().getStatus(), actual.getPreContingencyResult().getStatus());
        Map<String, PostContingencyResult> expectedById = new TreeMap<>();
        expected.getPostContingencyResults().forEach(r -> expectedById.put(r.getContingency().getId(), r));
        Map<String, PostContingencyResult> actualById = new TreeMap<>();
        actual.getPostContingencyResults().forEach(r -> actualById.put(r.getContingency().getId(), r));
        assertEquals(expectedById.keySet(), actualById.keySet());
        expectedById.forEach((id, e) -> assertSamePostContingencyResult(id, e, actualById.get(id), dc));
    }

    private static void assertSamePostContingencyResult(String id, PostContingencyResult e, PostContingencyResult a, boolean dc) {
        assertEquals(e.getStatus(), a.getStatus(), id);
        assertEquals(e.getLimitViolationsResult().getLimitViolations().size(), a.getLimitViolationsResult().getLimitViolations().size(), id);
        Map<String, BusResult> actualBuses = new TreeMap<>();
        a.getNetworkResult().getBusResults().forEach(r -> actualBuses.put(r.getBusId(), r));
        for (BusResult bus : e.getNetworkResult().getBusResults()) {
            BusResult other = actualBuses.get(bus.getBusId());
            if (!dc) {
                assertEquals(bus.getV(), other.getV(), STATE_TOLERANCE, id + " " + bus.getBusId());
            }
            assertEquals(bus.getAngle(), other.getAngle(), STATE_TOLERANCE, id + " " + bus.getBusId());
        }
        Map<String, BranchResult> actualBranches = new TreeMap<>();
        a.getNetworkResult().getBranchResults().forEach(r -> actualBranches.put(r.getBranchId(), r));
        for (BranchResult branch : e.getNetworkResult().getBranchResults()) {
            BranchResult other = actualBranches.get(branch.getBranchId());
            assertEquals(branch.getP1(), other.getP1(), FLOW_TOLERANCE, id + " " + branch.getBranchId());
            assertEquals(branch.getP2(), other.getP2(), FLOW_TOLERANCE, id + " " + branch.getBranchId());
            if (!dc) {
                assertEquals(branch.getQ1(), other.getQ1(), FLOW_TOLERANCE, id + " " + branch.getBranchId());
                assertEquals(branch.getQ2(), other.getQ2(), FLOW_TOLERANCE, id + " " + branch.getBranchId());
            }
        }
    }

    // ---- sensitivity analysis

    private static SensitivityAnalysisResult runSensitivityAnalysis(Network network, MatrixFactory matrixFactory, boolean dc, boolean preserveStructure) {
        List<SensitivityFactor> factors = new ArrayList<>();
        for (Generator generator : network.getGenerators()) {
            for (Branch<?> branch : network.getBranches()) {
                factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, branch.getId(), SensitivityVariableType.INJECTION_ACTIVE_POWER,
                        generator.getId(), false, ContingencyContext.all()));
                if (!dc) {
                    factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_REACTIVE_POWER_1, branch.getId(), SensitivityVariableType.BUS_TARGET_VOLTAGE,
                            generator.getId(), false, ContingencyContext.all()));
                }
            }
        }
        List<Contingency> contingencies = network.getBranchStream().map(b -> Contingency.branch(b.getId())).toList();
        SensitivityAnalysisParameters parameters = new SensitivityAnalysisParameters()
                .setLoadFlowParameters(loadFlowParameters(dc, OpenLoadFlowParameters.JacobianNaturalPairingMode.AUTO, preserveStructure));
        SensitivityAnalysisRunParameters runParameters = new SensitivityAnalysisRunParameters()
                .setParameters(parameters)
                .setContingencies(contingencies)
                .setComputationManager(LocalComputationManager.getDefault());
        return new SensitivityAnalysis.Runner(new OpenSensitivityAnalysisProvider(matrixFactory)).run(network, factors, runParameters);
    }

    static Stream<Arguments> sensitivityAnalysisCases() {
        return Stream.of(Arguments.of(false, false), Arguments.of(false, true), Arguments.of(true, false));
    }

    /**
     * Sensitivity values of every branch flow with respect to every generator, for the base case and every N-1: the
     * multiple right-hand side solves with a {@code DenseMatrix}, in AC and DC (Woodbury updates).
     */
    @ParameterizedTest(name = "dc={0} preserveStructure={1}")
    @MethodSource("sensitivityAnalysisCases")
    void testSensitivityAnalysis(boolean dc, boolean preserveStructure) {
        SensitivityAnalysisResult expected = runSensitivityAnalysis(IEEE14.supplier().get(), new DenseMatrixFactory(), dc, preserveStructure);
        SensitivityAnalysisResult actual = runSensitivityAnalysis(IEEE14.supplier().get(), new BlockLuMatrixFactory(), dc, preserveStructure);
        assertEquals(expected.getValues().size(), actual.getValues().size());
        assertFalse(expected.getValues().isEmpty());
        for (int k = 0; k < expected.getValues().size(); k++) {
            SensitivityValue e = expected.getValues().get(k);
            SensitivityValue a = actual.getValues().get(k);
            assertEquals(e.getFactorIndex(), a.getFactorIndex());
            assertEquals(e.getContingencyIndex(), a.getContingencyIndex());
            assertEquals(e.getValue(), a.getValue(), SENSITIVITY_TOLERANCE, "factor " + e.getFactorIndex() + " contingency " + e.getContingencyIndex());
            assertEquals(e.getFunctionReference(), a.getFunctionReference(), FLOW_TOLERANCE);
        }
    }

    /**
     * Loss of bus 4 of IEEE 14 (all its branches).
     */
    private static Contingency bus4Loss() {
        return Contingency.builder("Bus4Loss").addBranch("L2-4-1").addBranch("L3-4-1").addBranch("L4-5-1")
                .addBranch("T4-7-1").addBranch("T4-9-1").build();
    }

    // ---- accuracy with structure preservation

    private static SensitivityAnalysisResult runBus4LossSensitivityAnalysis(MatrixFactory matrixFactory, boolean preserveStructure) {
        Network network = IeeeCdfNetworkFactory.create14();
        List<SensitivityFactor> factors = new ArrayList<>();
        for (Generator generator : network.getGenerators()) {
            for (Branch<?> branch : network.getBranches()) {
                factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, branch.getId(), SensitivityVariableType.INJECTION_ACTIVE_POWER,
                        generator.getId(), false, ContingencyContext.all()));
                factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_CURRENT_1, branch.getId(), SensitivityVariableType.INJECTION_ACTIVE_POWER,
                        generator.getId(), false, ContingencyContext.all()));
                factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_REACTIVE_POWER_1, branch.getId(), SensitivityVariableType.BUS_TARGET_VOLTAGE,
                        generator.getId(), false, ContingencyContext.all()));
            }
            for (Bus bus : network.getBusBreakerView().getBuses()) {
                factors.add(new SensitivityFactor(SensitivityFunctionType.BUS_VOLTAGE, bus.getId(), SensitivityVariableType.BUS_TARGET_VOLTAGE,
                        generator.getId(), false, ContingencyContext.all()));
            }
        }
        for (Branch<?> branch : network.getBranches()) {
            factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, branch.getId(), SensitivityVariableType.INJECTION_ACTIVE_POWER,
                    "glsk", true, ContingencyContext.all()));
        }
        SensitivityVariableSet glsk = new SensitivityVariableSet("glsk", List.of(new WeightedSensitivityVariable("B1-G", 0.5),
                new WeightedSensitivityVariable("B2-G", 0.3), new WeightedSensitivityVariable("B8-G", 0.2)));
        SensitivityAnalysisParameters parameters = new SensitivityAnalysisParameters();
        parameters.getLoadFlowParameters().setReadSlackBus(false);
        OpenLoadFlowParameters.create(parameters.getLoadFlowParameters())
                .setSlackBusSelectionMode(SlackBusSelectionMode.NAME)
                .setSlackBusId("VL1")
                .setPreserveJacobianStructure(preserveStructure);
        SensitivityAnalysisRunParameters runParameters = new SensitivityAnalysisRunParameters()
                .setParameters(parameters)
                .setContingencies(List.of(bus4Loss()))
                .setVariableSets(List.of(glsk))
                .setComputationManager(LocalComputationManager.getDefault());
        return new SensitivityAnalysis.Runner(new OpenSensitivityAnalysisProvider(matrixFactory)).run(network, factors, runParameters);
    }

    /**
     * Requirement R44.2 of the solver: the IEEE 14 sensitivity analysis after the loss of bus 4, with Jacobian structure
     * preservation, where KLU refactorizations reusing their pivots lost accuracy (largest error 4.7e-6 with the
     * released native library, on matrices of condition number about 2e2; 2.5e-13 with the refactorization guard).
     * The contingency is solved with the decomposition of the base case structure, updated with the identity rows of
     * the lost bus. Reference: the dense LU without structure preservation.
     */
    @Test
    void testBus4LossSensitivityWithStructurePreservation() {
        SensitivityAnalysisResult expected = runBus4LossSensitivityAnalysis(new DenseMatrixFactory(), false);
        AtomicInteger createdMatrices = new AtomicInteger();
        BlockLuMatrixFactory countingFactory = new BlockLuMatrixFactory() {
            @Override
            public BlockLuMatrix create(int rowCount, int columnCount, int estimatedValueCount) {
                createdMatrices.incrementAndGet();
                return super.create(rowCount, columnCount, estimatedValueCount);
            }

            @Override
            public BlockLuMatrix create(int[] columnStart, int[] rowIndices, double[] values, BlockStructure blockStructure) {
                createdMatrices.incrementAndGet();
                return super.create(columnStart, rowIndices, values, blockStructure);
            }
        };
        SensitivityAnalysisResult actual = runBus4LossSensitivityAnalysis(countingFactory, true);
        // the contingency is solved with the matrix and decomposition of the base case structure
        assertEquals(1, createdMatrices.get());
        assertEquals(expected.getValues().size(), actual.getValues().size());
        double maxDifference = 0;
        int contingencyValues = 0;
        for (int k = 0; k < expected.getValues().size(); k++) {
            SensitivityValue e = expected.getValues().get(k);
            SensitivityValue a = actual.getValues().get(k);
            assertEquals(e.getFactorIndex(), a.getFactorIndex());
            assertEquals(e.getContingencyIndex(), a.getContingencyIndex());
            contingencyValues += e.getContingencyIndex() == 0 ? 1 : 0;
            if (Double.isNaN(e.getValue())) {
                assertTrue(Double.isNaN(a.getValue()), "factor " + e.getFactorIndex());
            } else {
                maxDifference = Math.max(maxDifference, Math.abs(e.getValue() - a.getValue()));
            }
        }
        assertTrue(contingencyValues > 0);
        assertEquals(0, maxDifference, 1e-12);
    }
}
