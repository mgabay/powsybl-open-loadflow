/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow;

import com.powsybl.computation.ComputationManager;
import com.powsybl.contingency.Contingency;
import com.powsybl.contingency.ContingencyContext;
import com.powsybl.contingency.violations.LimitViolationFilter;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Branch;
import com.powsybl.iidm.network.Generator;
import com.powsybl.iidm.network.Network;
import com.powsybl.iidm.network.SwitchKind;
import com.powsybl.iidm.network.test.FourSubstationsNodeBreakerFactory;
import com.powsybl.loadflow.LoadFlow;
import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.loadflow.LoadFlowResult;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.ac.solver.FastDecoupledFactory;
import com.powsybl.openloadflow.equations.PairingTestHook;
import com.powsybl.openloadflow.equations.PairingTestHook.Mode;
import com.powsybl.openloadflow.graph.dtree.DTreeGraphConnectivityFactory;
import com.powsybl.openloadflow.network.SlackBusSelectionMode;
import com.powsybl.openloadflow.sa.OpenSecurityAnalysisParameters;
import com.powsybl.openloadflow.sa.OpenSecurityAnalysisProvider;
import com.powsybl.openloadflow.sensi.OpenSensitivityAnalysisProvider;
import com.powsybl.openloadflow.test.networks.*;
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
import com.powsybl.sensitivity.SensitivityVariableType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.mockito.Mockito;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.ForkJoinPool;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Whole analyses (load flow, security analysis, sensitivity analysis, in AC and DC) with the model pairing and with
 * the structural pairing only ({@link Mode#STRUCTURAL_ONLY}): the pairing is a permutation of the linear system given
 * to the LU, so the results must be the same within the solver tolerances. The
 * recording hook ({@link Mode#RECORD}) also checks that the model pairing leaves no equation unpaired on networks
 * without remote control nor zero impedance branch, through every structure change of the analyses (bus losing
 * contingencies, PV/PQ switches).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class PairingAnalysesTest {

    /**
     * Tolerance on voltages and angles of post-contingency states (pu and rad in the Javadoc below; results of the
     * security analysis and bus views are in kV and degrees, hence the loose factor 100 where they are compared): dense LU elimination orders differ by
     * round-off only (1e-12 measured), and the stopping criterion of Newton-Raphson, 1e-4 pu of mismatch, converges
     * quadratically, so an extra or missing iteration leaves 1e-8 at most. KLU adds its own pivoting differences.
     */
    private static final double STATE_TOLERANCE = 1e-6;

    /**
     * Tolerance on flows (MW, MVar): 1e-6 pu on voltage and angle times 100 MVA times a susceptance of about 100 pu.
     */
    private static final double FLOW_TOLERANCE = 1e-2;

    /**
     * Relative tolerance on sensitivity values (linearizations at converged states, same argument as the states).
     */
    private static final double SENSITIVITY_TOLERANCE = 1e-5;

    private record NamedNetwork(String name, Supplier<Network> supplier) {
        @Override
        public String toString() {
            return name;
        }
    }

    private static List<NamedNetwork> networks() {
        return List.of(new NamedNetwork("IEEE14", IeeeCdfNetworkFactory::create14),
                new NamedNetwork("IEEE57", IeeeCdfNetworkFactory::create57));
    }

    /**
     * Networks with remote controls (shared, adjacent or not), transformer, shunt and phase controls, zero impedance
     * branches and HVDC: the structures where the model pairing has cross-element pairs and unpaired items.
     */
    private static List<NamedNetwork> controlNetworks() {
        return List.of(
                new NamedNetwork("generatorRemoteControl", VoltageControlNetworkFactory::createWithGeneratorRemoteControl),
                new NamedNetwork("simpleRemoteControl", VoltageControlNetworkFactory::createWithSimpleRemoteControl),
                new NamedNetwork("smallSeparatingImpedance", VoltageControlNetworkFactory::createWithGeneratorRemoteControlAndSmallSeparatingImpedance),
                new NamedNetwork("transformerSharedRemoteControl", VoltageControlNetworkFactory::createWithTransformerSharedRemoteControl),
                new NamedNetwork("shuntSharedRemoteControl", VoltageControlNetworkFactory::createWithShuntSharedRemoteControl),
                new NamedNetwork("t2wt", VoltageControlNetworkFactory::createNetworkWithT2wt),
                new NamedNetwork("zeroImpedanceVoltageControl", ZeroImpedanceNetworkFactory::createWithVoltageControl),
                new NamedNetwork("zeroImpedanceLoop", ZeroImpedanceNetworkFactory::createWith3BusesNonImpedantSubNetwork),
                new NamedNetwork("reactivePowerRemoteControl", ReactivePowerControlNetworkFactory::createWithGeneratorRemoteControl),
                new NamedNetwork("reactivePowerRemoteControlOffBranch", ReactivePowerControlNetworkFactory::createWithGeneratorRemoteControl2),
                new NamedNetwork("phaseShifter", PhaseControlFactory::createNetworkWithT2wt),
                new NamedNetwork("hvdcAcEmulation", HvdcNetworkFactory::createWithHvdcInAcEmulation),
                new NamedNetwork("distributedSlackPvPq", DistributedSlackNetworkFactory::createWithLossesAndPvPqTypeSwitch));
    }

    static Stream<Arguments> controlNetworksAndFactories() {
        List<Arguments> arguments = new ArrayList<>();
        for (NamedNetwork network : controlNetworks()) {
            arguments.add(Arguments.of(network, new DenseMatrixFactory()));
            arguments.add(Arguments.of(network, new SparseMatrixFactory()));
        }
        return arguments.stream();
    }

    static Stream<Arguments> networksAndFactories() {
        List<Arguments> arguments = new ArrayList<>();
        for (NamedNetwork network : networks()) {
            arguments.add(Arguments.of(network, new DenseMatrixFactory()));
            arguments.add(Arguments.of(network, new SparseMatrixFactory()));
        }
        return arguments.stream();
    }

    private static LoadFlowParameters loadFlowParameters(boolean dc, boolean reactiveLimits) {
        LoadFlowParameters parameters = new LoadFlowParameters()
                .setDc(dc)
                .setUseReactiveLimits(reactiveLimits)
                .setDistributedSlack(false)
                .setTransformerVoltageControlOn(true)
                .setShuntCompensatorVoltageControlOn(true)
                .setPhaseShifterRegulationOn(true);
        OpenLoadFlowParameters.create(parameters)
                .setJacobianNaturalPairing(OpenLoadFlowParameters.JacobianNaturalPairingMode.ENABLED)
                // the pairing of each structure is observed: not replaced by the mapping onto the reference structure
                .setPreserveJacobianStructure(false)
                .setSlackBusSelectionMode(SlackBusSelectionMode.MOST_MESHED)
                .setGeneratorReactivePowerRemoteControl(true)
                .setTransformerReactivePowerControl(true);
        return parameters;
    }

    // ---- security analysis

    private static ComputationManager computationManager() {
        ComputationManager computationManager = Mockito.mock(ComputationManager.class);
        Mockito.when(computationManager.getExecutor()).thenReturn(ForkJoinPool.commonPool());
        return computationManager;
    }

    /**
     * N-1 of every branch, monitoring every bus and branch in all states. Several of the branches isolate a bus.
     */
    private static SecurityAnalysisResult runSecurityAnalysis(Network network, MatrixFactory matrixFactory, boolean dc, boolean reactiveLimits, int threadCount) {
        List<Contingency> contingencies = new ArrayList<>();
        for (Branch<?> branch : network.getBranches()) {
            contingencies.add(Contingency.branch(branch.getId()));
        }
        return runSecurityAnalysis(network, matrixFactory, dc, reactiveLimits, threadCount, contingencies);
    }

    private static SecurityAnalysisResult runSecurityAnalysis(Network network, MatrixFactory matrixFactory, boolean dc, boolean reactiveLimits, int threadCount,
                                                              List<Contingency> contingencies) {
        Set<String> branchIds = new HashSet<>();
        network.getBranches().forEach(b -> branchIds.add(b.getId()));
        Set<String> voltageLevelIds = new HashSet<>();
        network.getVoltageLevels().forEach(vl -> voltageLevelIds.add(vl.getId()));
        List<StateMonitor> monitors = List.of(new StateMonitor(ContingencyContext.all(), branchIds, voltageLevelIds, Set.of()));
        SecurityAnalysisParameters saParameters = new SecurityAnalysisParameters();
        saParameters.setLoadFlowParameters(loadFlowParameters(dc, reactiveLimits));
        saParameters.addExtension(OpenSecurityAnalysisParameters.class, new OpenSecurityAnalysisParameters().setThreadCount(threadCount));
        SecurityAnalysisRunParameters runParameters = new SecurityAnalysisRunParameters()
                .setFilter(new LimitViolationFilter())
                .setComputationManager(computationManager())
                .setSecurityAnalysisParameters(saParameters)
                .setMonitors(monitors);
        return new OpenSecurityAnalysisProvider(matrixFactory, new DTreeGraphConnectivityFactory<>())
                .run(network, network.getVariantManager().getWorkingVariantId(), n -> contingencies, runParameters)
                .join()
                .getResult();
    }

    private static void assertSameStates(Map<String, BusResult> expected, Map<String, BusResult> actual, String name) {
        assertEquals(expected.keySet(), actual.keySet(), name);
        expected.forEach((id, e) -> {
            assertEquals(e.getV(), actual.get(id).getV(), STATE_TOLERANCE * 100, name + " V " + id);
            assertEquals(e.getAngle(), actual.get(id).getAngle(), STATE_TOLERANCE * 100, name + " angle " + id);
        });
    }

    private static void assertSameFlows(Map<String, BranchResult> expected, Map<String, BranchResult> actual, String name) {
        assertEquals(expected.keySet(), actual.keySet(), name);
        expected.forEach((id, e) -> {
            BranchResult a = actual.get(id);
            assertEquals(e.getP1(), a.getP1(), FLOW_TOLERANCE, name + " P1 " + id);
            assertEquals(e.getQ1(), a.getQ1(), FLOW_TOLERANCE, name + " Q1 " + id);
            assertEquals(e.getP2(), a.getP2(), FLOW_TOLERANCE, name + " P2 " + id);
            assertEquals(e.getQ2(), a.getQ2(), FLOW_TOLERANCE, name + " Q2 " + id);
        });
    }

    private static void assertSameSecurityAnalysis(SecurityAnalysisResult expected, SecurityAnalysisResult actual, String name) {
        assertEquals(expected.getPreContingencyResult().getStatus(), actual.getPreContingencyResult().getStatus(), name);
        assertEquals(expected.getPostContingencyResults().size(), actual.getPostContingencyResults().size(), name);
        Map<String, PostContingencyResult> expectedById = new TreeMap<>();
        expected.getPostContingencyResults().forEach(r -> expectedById.put(r.getContingency().getId(), r));
        Map<String, PostContingencyResult> actualById = new TreeMap<>();
        actual.getPostContingencyResults().forEach(r -> actualById.put(r.getContingency().getId(), r));
        assertEquals(expectedById.keySet(), actualById.keySet(), name);
        expectedById.forEach((id, e) -> {
            PostContingencyResult a = actualById.get(id);
            assertEquals(e.getStatus(), a.getStatus(), name + " " + id);
            assertEquals(e.getLimitViolationsResult().getLimitViolations().size(), a.getLimitViolationsResult().getLimitViolations().size(), name + " " + id + " violations");
            Map<String, BusResult> expectedBuses = new TreeMap<>();
            e.getNetworkResult().getBusResults().forEach(r -> expectedBuses.put(r.getBusId(), r));
            Map<String, BusResult> actualBuses = new TreeMap<>();
            a.getNetworkResult().getBusResults().forEach(r -> actualBuses.put(r.getBusId(), r));
            assertSameStates(expectedBuses, actualBuses, name + " " + id);
            Map<String, BranchResult> expectedBranches = new TreeMap<>();
            e.getNetworkResult().getBranchResults().forEach(r -> expectedBranches.put(r.getBranchId(), r));
            Map<String, BranchResult> actualBranches = new TreeMap<>();
            a.getNetworkResult().getBranchResults().forEach(r -> actualBranches.put(r.getBranchId(), r));
            assertSameFlows(expectedBranches, actualBranches, name + " " + id);
        });
    }

    private static void checkSecurityAnalysis(NamedNetwork namedNetwork, MatrixFactory matrixFactory, boolean dc, boolean reactiveLimits, int threadCount) {
        SecurityAnalysisResult[] reference = new SecurityAnalysisResult[1];
        PairingTestHook.with(Mode.STRUCTURAL_ONLY, () -> reference[0] = runSecurityAnalysis(namedNetwork.supplier().get(), matrixFactory, dc, reactiveLimits, threadCount));
        SecurityAnalysisResult[] paired = new SecurityAnalysisResult[1];
        PairingTestHook.with(Mode.NONE, () -> paired[0] = runSecurityAnalysis(namedNetwork.supplier().get(), matrixFactory, dc, reactiveLimits, threadCount));
        assertSameSecurityAnalysis(reference[0], paired[0], namedNetwork.name());
    }

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("networksAndFactories")
    void testAcSecurityAnalysis(NamedNetwork network, MatrixFactory matrixFactory) {
        checkSecurityAnalysis(network, matrixFactory, false, false, 1);
    }

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("networksAndFactories")
    void testAcSecurityAnalysisWithReactiveLimits(NamedNetwork network, MatrixFactory matrixFactory) {
        checkSecurityAnalysis(network, matrixFactory, false, true, 1);
    }

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("networksAndFactories")
    void testAcSecurityAnalysisInParallel(NamedNetwork network, MatrixFactory matrixFactory) {
        checkSecurityAnalysis(network, matrixFactory, false, false, 4);
    }

    /**
     * N-1 of every branch on networks with controls: the remote control cross pairs, tree orientations and the
     * unpaired items change with each contingency.
     */
    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("controlNetworksAndFactories")
    void testAcSecurityAnalysisWithControls(NamedNetwork network, MatrixFactory matrixFactory) {
        checkSecurityAnalysis(network, matrixFactory, false, true, 1);
    }

    /**
     * Breaker contingencies on a node-breaker network: the security analysis retains the breakers as zero impedance
     * branches, and each opening changes the zero impedance spanning trees, hence the tree orientation of the pairing.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("factories")
    void testAcSecurityAnalysisWithBreakerContingencies(MatrixFactory matrixFactory) {
        Supplier<Network> supplier = FourSubstationsNodeBreakerFactory::create;
        List<Contingency> contingencies = supplier.get().getSwitchStream()
                .filter(sw -> sw.getKind() == SwitchKind.BREAKER && !sw.isOpen())
                .map(sw -> Contingency.builder(sw.getId()).addSwitch(sw.getId()).build())
                .toList();
        assertFalse(contingencies.isEmpty());
        SecurityAnalysisResult[] reference = new SecurityAnalysisResult[1];
        PairingTestHook.with(Mode.STRUCTURAL_ONLY, () -> reference[0] = runSecurityAnalysis(supplier.get(), matrixFactory, false, true, 1, contingencies));
        SecurityAnalysisResult[] paired = new SecurityAnalysisResult[1];
        PairingTestHook.with(Mode.NONE, () -> paired[0] = runSecurityAnalysis(supplier.get(), matrixFactory, false, true, 1, contingencies));
        assertSameSecurityAnalysis(reference[0], paired[0], "FourSubstationsNodeBreaker");
    }

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("networksAndFactories")
    void testDcSecurityAnalysis(NamedNetwork network, MatrixFactory matrixFactory) {
        checkSecurityAnalysis(network, matrixFactory, true, false, 1);
    }

    /**
     * DC counterpart of {@link #testAcSecurityAnalysisWithBreakerContingencies}: each breaker opening changes the zero
     * impedance spanning trees of the DC system (angle equality deactivated, dummy flow target activated).
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("factories")
    void testDcSecurityAnalysisWithBreakerContingencies(MatrixFactory matrixFactory) {
        Supplier<Network> supplier = FourSubstationsNodeBreakerFactory::create;
        List<Contingency> contingencies = supplier.get().getSwitchStream()
                .filter(sw -> sw.getKind() == SwitchKind.BREAKER && !sw.isOpen())
                .map(sw -> Contingency.builder(sw.getId()).addSwitch(sw.getId()).build())
                .toList();
        SecurityAnalysisResult[] reference = new SecurityAnalysisResult[1];
        PairingTestHook.with(Mode.STRUCTURAL_ONLY, () -> reference[0] = runSecurityAnalysis(supplier.get(), matrixFactory, true, false, 1, contingencies));
        SecurityAnalysisResult[] paired = new SecurityAnalysisResult[1];
        PairingTestHook.with(Mode.NONE, () -> paired[0] = runSecurityAnalysis(supplier.get(), matrixFactory, true, false, 1, contingencies));
        assertSameSecurityAnalysis(reference[0], paired[0], "FourSubstationsNodeBreaker DC");
    }

    /**
     * Every structure change of the security analysis (each contingency losing a bus or not, PV/PQ switches) gets a
     * model pairing of all the equations on networks without remote control nor zero impedance branch (I4).
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("networksAndFactories")
    void testModelPairingIsCompleteThroughSecurityAnalysis(NamedNetwork network, MatrixFactory matrixFactory) {
        PairingTestHook.with(Mode.RECORD, () -> runSecurityAnalysis(network.supplier().get(), matrixFactory, false, true, 1));
        List<PairingTestHook.Computation> computations = PairingTestHook.getComputations();
        assertTrue(computations.size() > 1, "pairings computed " + computations.size());
        int baseColumnCount = computations.get(0).columnCount();
        boolean busLost = false;
        for (PairingTestHook.Computation computation : computations) {
            assertEquals(List.of(), computation.unpairedColumns(), "unpaired equations after the model pairing");
            busLost |= computation.columnCount() < baseColumnCount;
        }
        assertTrue(busLost, "no contingency lost a bus: the scenario does not cover bus losing contingencies");
    }

    // ---- load flow with reactive limits

    @Test
    void testLoadFlowWithReactiveLimitsPvPqSwitching() {
        for (NamedNetwork namedNetwork : networks()) {
            for (MatrixFactory matrixFactory : List.of(new DenseMatrixFactory(), new SparseMatrixFactory())) {
                Network paired = namedNetwork.supplier().get();
                Network structuralOnly = namedNetwork.supplier().get();
                tightenReactiveLimits(paired);
                tightenReactiveLimits(structuralOnly);
                LoadFlowParameters parameters = loadFlowParameters(false, true);
                LoadFlow.Runner runner = new LoadFlow.Runner(new OpenLoadFlowProvider(matrixFactory));
                LoadFlowResult[] results = new LoadFlowResult[2];
                PairingTestHook.with(Mode.STRUCTURAL_ONLY, () -> results[0] = runner.run(structuralOnly, parameters));
                PairingTestHook.with(Mode.RECORD, () -> results[1] = runner.run(paired, parameters));
                assertTrue(results[0].isFullyConverged(), namedNetwork.name() + " " + matrixFactory.getClass().getSimpleName() + " " + results[0].getComponentResults());
                assertTrue(results[1].isFullyConverged());
                assertEquals(results[0].getComponentResults().get(0).getIterationCount(), results[1].getComponentResults().get(0).getIterationCount(), namedNetwork.name());
                assertEquals(results[0].getComponentResults().get(0).getStatus(), results[1].getComponentResults().get(0).getStatus());
                // PV to PQ switches change the structure: more than one pairing is computed, all of them complete
                List<PairingTestHook.Computation> computations = PairingTestHook.getComputations();
                assertTrue(computations.size() > 1, namedNetwork.name() + " no PV/PQ switch: " + computations.size());
                computations.forEach(c -> assertEquals(List.of(), c.unpairedColumns()));
                structuralOnly.getBusView().getBuses().forEach(b ->
                        assertEquals(b.getV(), paired.getBusView().getBus(b.getId()).getV(), STATE_TOLERANCE * 100, namedNetwork.name() + " " + b.getId()));
                structuralOnly.getBusView().getBuses().forEach(b ->
                        assertEquals(b.getAngle(), paired.getBusView().getBus(b.getId()).getAngle(), STATE_TOLERANCE * 100, namedNetwork.name() + " " + b.getId()));
            }
        }
    }

    /**
     * Fast decoupled solver (not paired, but it builds its own Jacobian matrices next to the layout of the
     * Newton-Raphson one, and must not be affected): same states with and without the model pairing.
     */
    @Test
    void testFastDecoupledLoadFlowUnaffected() {
        for (NamedNetwork namedNetwork : networks().subList(0, 2)) {
            for (MatrixFactory matrixFactory : List.of(new DenseMatrixFactory(), new SparseMatrixFactory())) {
                Network paired = namedNetwork.supplier().get();
                Network structuralOnly = namedNetwork.supplier().get();
                LoadFlowParameters parameters = loadFlowParameters(false, false);
                parameters.setHvdcAcEmulation(false);
                OpenLoadFlowParameters.get(parameters).setAcSolverType(FastDecoupledFactory.NAME);
                LoadFlow.Runner runner = new LoadFlow.Runner(new OpenLoadFlowProvider(matrixFactory));
                PairingTestHook.with(Mode.STRUCTURAL_ONLY, () -> runner.run(structuralOnly, parameters));
                LoadFlowResult[] result = new LoadFlowResult[1];
                PairingTestHook.with(Mode.NONE, () -> result[0] = runner.run(paired, parameters));
                assertTrue(result[0].isFullyConverged(), namedNetwork.name());
                structuralOnly.getBusView().getBuses().forEach(b -> {
                    assertEquals(b.getV(), paired.getBusView().getBus(b.getId()).getV(), STATE_TOLERANCE * 100, namedNetwork.name() + " " + b.getId());
                    assertEquals(b.getAngle(), paired.getBusView().getBus(b.getId()).getAngle(), STATE_TOLERANCE * 100, namedNetwork.name() + " " + b.getId());
                });
            }
        }
    }

    /**
     * Limit the reactive power of every generator to 95% of its initial output (at least 1 MVar of range): several
     * generators then switch from PV to PQ.
     */
    private static void tightenReactiveLimits(Network network) {
        LoadFlowParameters parameters = loadFlowParameters(false, false);
        new LoadFlow.Runner(new OpenLoadFlowProvider(new DenseMatrixFactory())).run(network, parameters);
        for (Generator generator : network.getGenerators()) {
            double q = -generator.getTerminal().getQ();
            if (Double.isFinite(q)) {
                double max = Math.max(Math.abs(q) * 0.95, 1) * Math.signum(q == 0 ? 1 : q);
                generator.newMinMaxReactiveLimits().setMinQ(Math.min(max, 0) - 1).setMaxQ(Math.max(max, 0) + 1e-3).add();
            }
        }
    }

    // ---- sensitivity analysis

    private static List<SensitivityFactor> sensitivityFactors(Network network, List<String> contingencyIds) {
        List<SensitivityFactor> factors = new ArrayList<>();
        List<String> generatorIds = network.getGeneratorStream().map(Generator::getId).toList();
        List<String> contexts = new ArrayList<>();
        contexts.add(null);
        contexts.addAll(contingencyIds);
        for (String contingencyId : contexts) {
            ContingencyContext context = contingencyId == null ? ContingencyContext.all() : ContingencyContext.specificContingency(contingencyId);
            for (Branch<?> branch : network.getBranches()) {
                for (String generatorId : generatorIds) {
                    factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, branch.getId(),
                            SensitivityVariableType.INJECTION_ACTIVE_POWER, generatorId, false, context));
                }
            }
            for (var bus : network.getBusBreakerView().getBuses()) {
                for (String generatorId : generatorIds) {
                    factors.add(new SensitivityFactor(SensitivityFunctionType.BUS_VOLTAGE, bus.getId(),
                            SensitivityVariableType.BUS_TARGET_VOLTAGE, generatorId, false, context));
                }
            }
        }
        return factors;
    }

    private static SensitivityAnalysisResult runSensitivityAnalysis(Network network, MatrixFactory matrixFactory, boolean dc, List<String> contingencyIds) {
        SensitivityAnalysisParameters parameters = new SensitivityAnalysisParameters();
        parameters.setLoadFlowParameters(loadFlowParameters(dc, false));
        List<Contingency> contingencies = contingencyIds.stream().map(Contingency::branch).toList();
        List<SensitivityFactor> factors = sensitivityFactors(network, contingencyIds);
        if (dc) {
            // no bus voltage sensitivity in DC
            factors = factors.stream().filter(f -> f.getFunctionType() != SensitivityFunctionType.BUS_VOLTAGE).toList();
        }
        SensitivityAnalysisRunParameters runParameters = new SensitivityAnalysisRunParameters()
                .setContingencies(contingencies)
                .setParameters(parameters);
        return new SensitivityAnalysis.Runner(new OpenSensitivityAnalysisProvider(matrixFactory)).run(network, factors, runParameters);
    }

    private static void assertSameSensitivities(SensitivityAnalysisResult expected, SensitivityAnalysisResult actual, String name) {
        assertEquals(expected.getValues().size(), actual.getValues().size(), name);
        List<SensitivityValue> expectedValues = expected.getValues();
        List<SensitivityValue> actualValues = actual.getValues();
        for (int i = 0; i < expectedValues.size(); i++) {
            SensitivityValue e = expectedValues.get(i);
            SensitivityValue a = actualValues.get(i);
            assertEquals(e.getFactorIndex(), a.getFactorIndex(), name);
            assertEquals(e.getContingencyIndex(), a.getContingencyIndex(), name);
            assertEquals(Double.isNaN(e.getValue()), Double.isNaN(a.getValue()), name + " NaN value " + i);
            assertEquals(Double.isNaN(e.getFunctionReference()), Double.isNaN(a.getFunctionReference()), name + " NaN reference " + i);
            if (Double.isNaN(e.getValue()) || Double.isNaN(e.getFunctionReference())) {
                continue;
            }
            double scale = Math.max(1, Math.abs(e.getValue()));
            assertEquals(e.getValue(), a.getValue(), SENSITIVITY_TOLERANCE * scale, name + " value " + i);
            double functionScale = Math.max(1, Math.abs(e.getFunctionReference()));
            assertEquals(e.getFunctionReference(), a.getFunctionReference(), SENSITIVITY_TOLERANCE * functionScale, name + " reference " + i);
        }
    }

    private static void checkSensitivityAnalysis(NamedNetwork namedNetwork, MatrixFactory matrixFactory, boolean dc) {
        // contingencies: the first branches of the network (a few of them isolate a bus in the IEEE cases)
        List<String> contingencyIds = namedNetwork.supplier().get().getBranchStream().map(Branch::getId).limit(12).toList();
        SensitivityAnalysisResult[] results = new SensitivityAnalysisResult[2];
        PairingTestHook.with(Mode.STRUCTURAL_ONLY, () -> results[0] = runSensitivityAnalysis(namedNetwork.supplier().get(), matrixFactory, dc, contingencyIds));
        PairingTestHook.with(Mode.NONE, () -> results[1] = runSensitivityAnalysis(namedNetwork.supplier().get(), matrixFactory, dc, contingencyIds));
        assertSameSensitivities(results[0], results[1], namedNetwork.name());
    }

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("networksAndFactories")
    void testAcSensitivityAnalysis(NamedNetwork network, MatrixFactory matrixFactory) {
        checkSensitivityAnalysis(network, matrixFactory, false);
    }

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("networksAndFactories")
    void testDcSensitivityAnalysis(NamedNetwork network, MatrixFactory matrixFactory) {
        checkSensitivityAnalysis(network, matrixFactory, true);
    }

    static Stream<Arguments> zeroImpedanceNetworksAndFactories() {
        return controlNetworksAndFactories().filter(arguments -> ((NamedNetwork) arguments.get()[0]).name().startsWith("zeroImpedance"));
    }

    /**
     * DC sensitivity analysis on zero impedance networks: the DC system has a solver layout, through which the
     * DenseMatrix right-hand sides of the sensitivity analysis are permuted.
     */
    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("zeroImpedanceNetworksAndFactories")
    void testDcSensitivityAnalysisWithZeroImpedanceBranches(NamedNetwork network, MatrixFactory matrixFactory) {
        checkSensitivityAnalysis(network, matrixFactory, true);
    }

    // ---- published sensitivity values (AcSensitivityAnalysisTest) on remote voltage control and phase shifter

    private static SensitivityAnalysisParameters publishedParameters(String slackBusId) {
        SensitivityAnalysisParameters parameters = new SensitivityAnalysisParameters();
        LoadFlowParameters lfParameters = parameters.getLoadFlowParameters();
        lfParameters.setDc(false)
                .setDistributedSlack(true)
                .setBalanceType(LoadFlowParameters.BalanceType.PROPORTIONAL_TO_GENERATION_P_MAX);
        OpenLoadFlowParameters.create(lfParameters)
                .setJacobianNaturalPairing(OpenLoadFlowParameters.JacobianNaturalPairingMode.ENABLED)
                .setSlackBusSelectionMode(SlackBusSelectionMode.NAME)
                .setSlackBusesIds(List.of(slackBusId));
        return parameters;
    }

    /**
     * Values published in {@code AcSensitivityAnalysisTest.testBusVoltagePerTargetVRemoteControl}: g1, g2, g3 behind
     * transformers control b4 (shared remote control with cross pair Q(b4) -> V(b1)), sensitivity of the voltages to
     * the target of g1. Independent of the pairing: they come from the dense LU run without it.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("factories")
    void testSensitivityToRemoteVoltageTarget(MatrixFactory matrixFactory) {
        Network network = VoltageControlNetworkFactory.createWithGeneratorRemoteControl();
        List<SensitivityFactor> factors = network.getBusBreakerView().getBusStream()
                .map(bus -> new SensitivityFactor(SensitivityFunctionType.BUS_VOLTAGE, bus.getId(),
                        SensitivityVariableType.BUS_TARGET_VOLTAGE, "g1", false, ContingencyContext.all()))
                .toList();
        SensitivityAnalysisRunParameters runParameters = new SensitivityAnalysisRunParameters().setParameters(publishedParameters("vl1_0"));
        SensitivityAnalysisResult[] results = new SensitivityAnalysisResult[2];
        PairingTestHook.with(Mode.STRUCTURAL_ONLY, () -> results[0] = new SensitivityAnalysis.Runner(new OpenSensitivityAnalysisProvider(matrixFactory)).run(network, factors, runParameters));
        PairingTestHook.with(Mode.NONE, () -> results[1] = new SensitivityAnalysis.Runner(new OpenSensitivityAnalysisProvider(matrixFactory)).run(network, factors, runParameters));
        assertSameSensitivities(results[0], results[1], "remote voltage control");
        SensitivityAnalysisResult result = results[1];
        assertEquals(4, result.getValues().size());
        // published tolerance (LoadFlowAssert.DELTA_V): the published values are rounded
        assertEquals(0.04997d, result.getBusVoltageSensitivityValue("g1", "b1", SensitivityVariableType.BUS_TARGET_VOLTAGE), 1e-2);
        assertEquals(0.0507d, result.getBusVoltageSensitivityValue("g1", "b2", SensitivityVariableType.BUS_TARGET_VOLTAGE), 1e-2);
        assertEquals(0.0525d, result.getBusVoltageSensitivityValue("g1", "b3", SensitivityVariableType.BUS_TARGET_VOLTAGE), 1e-2);
        assertEquals(1d, result.getBusVoltageSensitivityValue("g1", "b4", SensitivityVariableType.BUS_TARGET_VOLTAGE), 1e-2);
    }

    /**
     * Values published in {@code AcSensitivityAnalysisTest.test4busesPhaseShift}: flow sensitivities to the angle of a
     * phase shifter.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("factories")
    void testSensitivityToPhaseShifterAngle(MatrixFactory matrixFactory) {
        Network network = FourBusNetworkFactory.createWithPhaseTapChangerAndGeneratorAtBus2();
        List<SensitivityFactor> factors = network.getBranchStream()
                .map(branch -> new SensitivityFactor(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, branch.getId(),
                        SensitivityVariableType.TRANSFORMER_PHASE, "l23", false, ContingencyContext.all()))
                .toList();
        SensitivityAnalysisRunParameters runParameters = new SensitivityAnalysisRunParameters().setParameters(publishedParameters("b1_vl_0"));
        SensitivityAnalysisResult[] results = new SensitivityAnalysisResult[2];
        PairingTestHook.with(Mode.STRUCTURAL_ONLY, () -> results[0] = new SensitivityAnalysis.Runner(new OpenSensitivityAnalysisProvider(matrixFactory)).run(network, factors, runParameters));
        PairingTestHook.with(Mode.NONE, () -> results[1] = new SensitivityAnalysis.Runner(new OpenSensitivityAnalysisProvider(matrixFactory)).run(network, factors, runParameters));
        assertSameSensitivities(results[0], results[1], "phase shifter");
        SensitivityAnalysisResult result = results[1];
        assertEquals(5, result.getValues().size());
        assertEquals(-0.0217d, result.getBranchFlow1SensitivityValue("l23", "l14", SensitivityVariableType.TRANSFORMER_PHASE), 1e-3);
        assertEquals(0.0647d, result.getBranchFlow1SensitivityValue("l23", "l12", SensitivityVariableType.TRANSFORMER_PHASE), 1e-3);
        assertEquals(0.0217d, result.getBranchFlow1SensitivityValue("l23", "l34", SensitivityVariableType.TRANSFORMER_PHASE), 1e-3);
        assertEquals(-0.0429d, result.getBranchFlow1SensitivityValue("l23", "l13", SensitivityVariableType.TRANSFORMER_PHASE), 1e-3);
        assertEquals(0.0647d, result.getBranchFlow1SensitivityValue("l23", "l23", SensitivityVariableType.TRANSFORMER_PHASE), 1e-3);
    }

    static Stream<MatrixFactory> factories() {
        return Stream.of(new DenseMatrixFactory(), new SparseMatrixFactory());
    }
}
