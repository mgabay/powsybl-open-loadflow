/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.sa;

import com.powsybl.action.Action;
import com.powsybl.action.LoadActionBuilder;
import com.powsybl.action.TerminalsConnectionAction;
import com.powsybl.computation.ComputationManager;
import com.powsybl.contingency.BranchContingency;
import com.powsybl.contingency.Contingency;
import com.powsybl.contingency.ContingencyContext;
import com.powsybl.contingency.strategy.OperatorStrategy;
import com.powsybl.contingency.strategy.condition.TrueCondition;
import com.powsybl.contingency.violations.LimitViolation;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Identifiable;
import com.powsybl.iidm.network.Network;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.OpenLoadFlowParameters;
import com.powsybl.openloadflow.graph.EvenShiloachGraphDecrementalConnectivityFactory;
import com.powsybl.openloadflow.network.SlackBusSelectionMode;
import com.powsybl.openloadflow.test.CountingMatrixFactory;
import com.powsybl.security.PostContingencyComputationStatus;
import com.powsybl.security.SecurityAnalysisParameters;
import com.powsybl.security.SecurityAnalysisResult;
import com.powsybl.security.SecurityAnalysisRunParameters;
import com.powsybl.security.monitor.StateMonitor;
import com.powsybl.security.results.BranchResult;
import com.powsybl.security.results.BusResult;
import com.powsybl.security.results.NetworkResult;
import com.powsybl.security.results.OperatorStrategyResult;
import com.powsybl.security.results.PostContingencyResult;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.mockito.Mockito;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ForkJoinPool;
import java.util.function.Consumer;
import java.util.function.Function;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Scenarios complementing {@link OpenSecurityAnalysisJacobianReuseTest} for the reuse of the base case Jacobian matrix
 * and LU decomposition between contingencies: reactive limits switching after a contingency, operator strategies,
 * islands, loss of the slack bus and contingencies that do not converge, in AC and DC, with dense and sparse LU.
 *
 * <p>The reference of every scenario is the same analysis restricted to one contingency (without reuse across
 * contingencies): results must be exactly the same whatever the
 * contingencies simulated before, in the same order, in the reverse order and spread on several threads. The cost of
 * the whole analysis, in full LU decompositions, must also not exceed the cost of the contingencies simulated alone.</p>
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class OpenSecurityAnalysisJacobianReuseScenariosTest {

    private static final String SPARSE = "sparse";

    /**
     * A security analysis to run: network, contingencies, operator strategies and actions, and the customization of
     * the security analysis parameters.
     */
    private record Scenario(Network network, List<Contingency> contingencies, List<OperatorStrategy> operatorStrategies,
                            List<Action> actions, Consumer<SecurityAnalysisParameters> parametersCustomizer) {

        Scenario(Network network, List<Contingency> contingencies) {
            this(network, contingencies, List.of(), List.of(), p -> { });
        }
    }

    private static MatrixFactory createMatrixFactory(String name) {
        return SPARSE.equals(name) ? new SparseMatrixFactory() : new DenseMatrixFactory();
    }

    private static Network createIeee14() {
        return IeeeCdfNetworkFactory.create14();
    }

    private static Contingency busLoss(String id, String... lines) {
        return new Contingency(id, Stream.of(lines).map(BranchContingency::new).collect(Collectors.toList()));
    }

    private static SecurityAnalysisResult run(Scenario scenario, List<Contingency> contingencies, MatrixFactory matrixFactory,
                                              boolean dc, int threadCount) {
        Network network = scenario.network();
        SecurityAnalysisParameters parameters = new SecurityAnalysisParameters();
        parameters.getLoadFlowParameters().setDc(dc);
        parameters.addExtension(OpenSecurityAnalysisParameters.class, new OpenSecurityAnalysisParameters().setThreadCount(threadCount));
        scenario.parametersCustomizer().accept(parameters);
        Set<String> contingencyIds = contingencies.stream().map(Contingency::getId).collect(Collectors.toSet());
        // operator strategies of the simulated contingencies only
        List<OperatorStrategy> operatorStrategies = scenario.operatorStrategies().stream()
                .filter(os -> contingencyIds.contains(os.getContingencyContext().getContingencyId()))
                .toList();
        Set<String> branchIds = network.getBranchStream().map(Identifiable::getId).collect(Collectors.toSet());
        Set<String> voltageLevelIds = network.getVoltageLevelStream().map(Identifiable::getId).collect(Collectors.toSet());
        ComputationManager computationManager = Mockito.mock(ComputationManager.class);
        Mockito.when(computationManager.getExecutor()).thenReturn(ForkJoinPool.commonPool());
        SecurityAnalysisRunParameters runParameters = new SecurityAnalysisRunParameters()
                .setComputationManager(computationManager)
                .setSecurityAnalysisParameters(parameters)
                .setOperatorStrategies(operatorStrategies)
                .setActions(scenario.actions())
                .setMonitors(List.of(new StateMonitor(ContingencyContext.all(), branchIds, voltageLevelIds, Collections.emptySet())));
        return new OpenSecurityAnalysisProvider(matrixFactory, new EvenShiloachGraphDecrementalConnectivityFactory<>())
                .run(network, network.getVariantManager().getWorkingVariantId(), n -> contingencies, runParameters)
                .join()
                .getResult();
    }

    private static void assertSameNetworkResults(NetworkResult expected, NetworkResult actual) {
        assertEquals(expected.getBusResults().size(), actual.getBusResults().size());
        for (BusResult expectedBus : expected.getBusResults()) {
            BusResult actualBus = actual.getBusResult(expectedBus.getBusId());
            assertEquals(expectedBus.getV(), actualBus.getV(), 0);
            assertEquals(expectedBus.getAngle(), actualBus.getAngle(), 0);
        }
        assertEquals(expected.getBranchResults().size(), actual.getBranchResults().size());
        for (BranchResult expectedBranch : expected.getBranchResults()) {
            BranchResult actualBranch = actual.getBranchResult(expectedBranch.getBranchId());
            assertEquals(expectedBranch.getP1(), actualBranch.getP1(), 0);
            assertEquals(expectedBranch.getQ1(), actualBranch.getQ1(), 0);
            assertEquals(expectedBranch.getI1(), actualBranch.getI1(), 0);
            assertEquals(expectedBranch.getP2(), actualBranch.getP2(), 0);
            assertEquals(expectedBranch.getQ2(), actualBranch.getQ2(), 0);
            assertEquals(expectedBranch.getI2(), actualBranch.getI2(), 0);
        }
    }

    private static void assertSameViolations(List<LimitViolation> expected, List<LimitViolation> actual) {
        assertEquals(expected.size(), actual.size());
        for (int i = 0; i < expected.size(); i++) {
            assertEquals(expected.get(i).getSubjectId(), actual.get(i).getSubjectId());
            assertEquals(expected.get(i).getLimitType(), actual.get(i).getLimitType());
            assertEquals(expected.get(i).getValue(), actual.get(i).getValue(), 0);
        }
    }

    /**
     * Exact comparison of the post contingency and operator strategy results of {@code actual} with the ones of
     * {@code expected}, which may contain more contingencies.
     */
    private static void assertSameResults(SecurityAnalysisResult expected, SecurityAnalysisResult actual) {
        Map<String, PostContingencyResult> expectedById = expected.getPostContingencyResults().stream()
                .collect(Collectors.toMap(r -> r.getContingency().getId(), Function.identity()));
        assertFalse(actual.getPostContingencyResults().isEmpty());
        for (PostContingencyResult actualResult : actual.getPostContingencyResults()) {
            String id = actualResult.getContingency().getId();
            PostContingencyResult expectedResult = expectedById.get(id);
            assertNotNull(expectedResult, id);
            assertEquals(expectedResult.getStatus(), actualResult.getStatus(), id);
            assertSameNetworkResults(expectedResult.getNetworkResult(), actualResult.getNetworkResult());
            assertSameViolations(expectedResult.getLimitViolationsResult().getLimitViolations(), actualResult.getLimitViolationsResult().getLimitViolations());
        }
        Map<String, OperatorStrategyResult> expectedStrategiesById = expected.getOperatorStrategyResults().stream()
                .collect(Collectors.toMap(r -> r.getOperatorStrategy().getId(), Function.identity()));
        for (OperatorStrategyResult actualResult : actual.getOperatorStrategyResults()) {
            String id = actualResult.getOperatorStrategy().getId();
            OperatorStrategyResult expectedResult = expectedStrategiesById.get(id);
            assertNotNull(expectedResult, id);
            assertEquals(expectedResult.getStatus(), actualResult.getStatus(), id);
            assertSameNetworkResults(expectedResult.getNetworkResult(), actualResult.getNetworkResult());
            assertSameViolations(expectedResult.getLimitViolationsResult().getLimitViolations(), actualResult.getLimitViolationsResult().getLimitViolations());
        }
    }

    private static int countDecompositions(Scenario scenario, List<Contingency> contingencies, String factoryName, boolean dc) {
        CountingMatrixFactory factory = new CountingMatrixFactory(createMatrixFactory(factoryName));
        run(scenario, contingencies, factory, dc, 1);
        return factory.getDecompositions();
    }

    /**
     * Runs the scenario with all contingencies, then each contingency alone, in the reverse order and on 3 threads,
     * checks that results are exactly the same, and returns the result of the first run. Also checks that reusing the
     * base case structure never costs more full decompositions than simulating the contingencies one by one.
     */
    private static SecurityAnalysisResult assertSameResultsWhateverPreviousContingencies(Scenario scenario, String factoryName, boolean dc) {
        List<Contingency> contingencies = scenario.contingencies();
        SecurityAnalysisResult result = run(scenario, contingencies, createMatrixFactory(factoryName), dc, 1);
        assertEquals(contingencies.size(), result.getPostContingencyResults().size());

        int baseDecompositions = countDecompositions(scenario, List.of(), factoryName, dc);
        int allDecompositions = countDecompositions(scenario, contingencies, factoryName, dc);
        int additionalDecompositionsOneByOne = 0;
        for (Contingency contingency : contingencies) {
            assertSameResults(result, run(scenario, List.of(contingency), createMatrixFactory(factoryName), dc, 1));
            additionalDecompositionsOneByOne += countDecompositions(scenario, List.of(contingency), factoryName, dc) - baseDecompositions;
        }
        assertTrue(allDecompositions <= baseDecompositions + additionalDecompositionsOneByOne,
                allDecompositions + " decompositions, " + baseDecompositions + " for the base case and " + additionalDecompositionsOneByOne + " more for the contingencies alone");

        List<Contingency> reversed = new ArrayList<>(contingencies);
        Collections.reverse(reversed);
        SecurityAnalysisResult reversedResult = run(scenario, reversed, createMatrixFactory(factoryName), dc, 1);
        assertEquals(contingencies.size(), reversedResult.getPostContingencyResults().size());
        assertSameResults(result, reversedResult);

        SecurityAnalysisResult threeThreadsResult = run(scenario, contingencies, createMatrixFactory(factoryName), dc, 3);
        assertEquals(contingencies.size(), threeThreadsResult.getPostContingencyResults().size());
        assertSameResults(result, threeThreadsResult);
        assertSameNetworkResults(result.getPreContingencyResult().getNetworkResult(), threeThreadsResult.getPreContingencyResult().getNetworkResult());
        return result;
    }

    private static PostContingencyResult getResult(SecurityAnalysisResult result, String contingencyId) {
        return result.getPostContingencyResults().stream()
                .filter(r -> r.getContingency().getId().equals(contingencyId))
                .findFirst().orElseThrow();
    }

    private static Stream<Arguments> factoriesAndModels() {
        return Stream.of(
                Arguments.of("dense", false),
                Arguments.of(SPARSE, false),
                Arguments.of("dense", true),
                Arguments.of(SPARSE, true));
    }

    /**
     * IEEE 14 with tight reactive limits on the generators of buses 2, 3 and 8: the base case has a generator at its
     * limit (PV to PQ switch), and several contingencies make other generators switch.
     */
    private static Network createNetworkWithReactiveLimits() {
        Network network = createIeee14();
        network.getGenerator("B2-G").newMinMaxReactiveLimits().setMinQ(-40).setMaxQ(44).add();
        network.getGenerator("B3-G").newMinMaxReactiveLimits().setMinQ(0).setMaxQ(25).add();
        network.getGenerator("B8-G").newMinMaxReactiveLimits().setMinQ(-6).setMaxQ(18).add();
        return network;
    }

    private static void setSlackBus(SecurityAnalysisParameters parameters, String slackBusId) {
        // the IEEE 14 network has a slack terminal (bus 1), which would be read by default
        parameters.getLoadFlowParameters().setReadSlackBus(false);
        OpenLoadFlowParameters.create(parameters.getLoadFlowParameters())
                .setSlackBusSelectionMode(SlackBusSelectionMode.NAME)
                .setSlackBusId(slackBusId);
    }

    private static Contingency bus3Loss() {
        return busLoss("Bus3Loss", "L2-3-1", "L3-4-1");
    }

    private static Contingency bus12Loss() {
        return busLoss("Bus12Loss", "L6-12-1", "L12-13-1");
    }

    private static void assertStatus(SecurityAnalysisResult result, String contingencyId, PostContingencyComputationStatus expected) {
        assertEquals(expected, getResult(result, contingencyId).getStatus(), contingencyId);
    }

    /**
     * Number of full decompositions caused by the contingency, on top of the ones of the base case, when it is simulated
     * alone.
     */
    private static int additionalDecompositions(Scenario scenario, Contingency contingency, String factoryName, boolean dc) {
        return countDecompositions(scenario, List.of(contingency), factoryName, dc) - countDecompositions(scenario, List.of(), factoryName, dc);
    }

    /**
     * The reactive limits outer loop changes the structure of the Jacobian matrix after a contingency (a generator
     * switches to PQ), then the base case structure must be recovered for the next contingencies, whether they
     * change the structure or not.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testReactiveLimitsSwitchingAfterContingencies(String factoryName) {
        List<Contingency> contingencies = List.of(Contingency.line("L2-5-1"), Contingency.line("L12-13-1"), bus3Loss(), Contingency.line("T5-6-1"),
                Contingency.line("L6-12-1"), Contingency.line("L1-5-1"), bus12Loss(), Contingency.line("L7-9-1"), Contingency.line("L4-5-1"));
        Scenario scenario = new Scenario(createNetworkWithReactiveLimits(), contingencies);
        // preconditions: the scenario switches generators in the base case and after contingencies
        assertTrue(countDecompositions(scenario, List.of(), factoryName, false) > 1);
        for (String id : List.of("L2-5-1", "T5-6-1", "L1-5-1")) {
            assertTrue(additionalDecompositions(scenario, Contingency.line(id), factoryName, false) > 0, id);
        }
        SecurityAnalysisResult result = assertSameResultsWhateverPreviousContingencies(scenario, factoryName, false);
        for (Contingency contingency : contingencies) {
            assertStatus(result, contingency.getId(), PostContingencyComputationStatus.CONVERGED);
        }
    }

    /**
     * A contingency that does not converge (a structure change due to the reactive limits is followed by the loss of the
     * convergence) does not alter the next contingencies.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testNonConvergingContingency(String factoryName) {
        List<Contingency> contingencies = List.of(Contingency.line("L7-9-1"), Contingency.line("L1-2-1"), Contingency.line("L12-13-1"), bus12Loss(),
                Contingency.line("L2-5-1"), bus3Loss(), Contingency.line("L4-5-1"));
        Scenario scenario = new Scenario(createNetworkWithReactiveLimits(), contingencies);
        SecurityAnalysisResult result = assertSameResultsWhateverPreviousContingencies(scenario, factoryName, false);
        assertStatus(result, "L1-2-1", PostContingencyComputationStatus.MAX_ITERATION_REACHED);
        for (String id : List.of("L7-9-1", "L12-13-1", "Bus12Loss", "L2-5-1", "Bus3Loss", "L4-5-1")) {
            assertStatus(result, id, PostContingencyComputationStatus.CONVERGED);
        }
    }

    private static Stream<Arguments> factoriesModelsAndSlackBuses() {
        return factoriesAndModels().flatMap(a -> Stream.of("VL1", "VL4").map(slack -> Arguments.of(a.get()[0], a.get()[1], slack)));
    }

    /**
     * Contingencies creating islands (with and without generation), losing the slack bus (bus 1 or bus 4, the slack
     * bus being relocated) and a branch outage between them, in AC and DC.
     */
    @ParameterizedTest(name = "{0} dc={1} slack={2}")
    @MethodSource("factoriesModelsAndSlackBuses")
    void testIslandsAndSlackBusLoss(String factoryName, boolean dc, String slackBusId) {
        List<Contingency> contingencies = List.of(Contingency.line("L7-9-1"), busLoss("Bus1Loss", "L1-2-1", "L1-5-1"), Contingency.line("L2-5-1"),
                busLoss("Island1314", "L6-13-1", "L12-13-1", "L9-14-1"), Contingency.line("L4-5-1"), busLoss("Island78", "T4-7-1", "L7-9-1"),
                busLoss("Bus4Loss", "L2-4-1", "L3-4-1", "L4-5-1", "T4-7-1", "T4-9-1"), Contingency.line("L13-14-1"), bus3Loss(), bus12Loss());
        Scenario scenario = new Scenario(createNetworkWithReactiveLimits(), contingencies, List.of(), List.of(), p -> setSlackBus(p, slackBusId));
        SecurityAnalysisResult result = assertSameResultsWhateverPreviousContingencies(scenario, factoryName, dc);
        for (Contingency contingency : contingencies) {
            assertStatus(result, contingency.getId(), PostContingencyComputationStatus.CONVERGED);
        }
        // the slack bus is the angle reference (zero up to rounding)
        String slackNetworkBusId = slackBusId.replace("VL", "B");
        assertEquals(0, result.getPreContingencyResult().getNetworkResult().getBusResult(slackNetworkBusId).getAngle(), 1e-9);
    }

    private static Scenario createOperatorStrategiesScenario() {
        List<Contingency> contingencies = List.of(Contingency.line("L2-5-1"), bus3Loss(), Contingency.line("L7-8-1"), Contingency.line("L4-5-1"), bus12Loss());
        List<Action> actions = List.of(
                new TerminalsConnectionAction("open-L9-10", "L9-10-1", true),
                new TerminalsConnectionAction("open-L9-14", "L9-14-1", true),
                new TerminalsConnectionAction("open-L13-14", "L13-14-1", true),
                new TerminalsConnectionAction("open-L6-12", "L6-12-1", true),
                new TerminalsConnectionAction("open-L12-13", "L12-13-1", true),
                new TerminalsConnectionAction("open-L6-11", "L6-11-1", true),
                new LoadActionBuilder().withId("shed-B4").withLoadId("B4-L").withRelativeValue(false).withActivePowerValue(20).build(),
                new LoadActionBuilder().withId("shed-B9").withLoadId("B9-L").withRelativeValue(false).withActivePowerValue(10).build());
        List<OperatorStrategy> operatorStrategies = List.of(
                // plain topology change, then loss of bus 14 by the actions (structure change in the strategy)
                strategy("open-L9-10", "L2-5-1", "open-L9-10"),
                strategy("lose-bus14", "L2-5-1", "open-L9-14", "open-L13-14"),
                strategy("shed-B4", "Bus3Loss", "shed-B4"),
                // loss of bus 12 by the actions after the loss of bus 8 by the contingency
                strategy("lose-bus12", "L7-8-1", "open-L6-12", "open-L12-13"),
                strategy("open-L6-11", "L4-5-1", "open-L6-11"),
                strategy("shed-B9", "Bus12Loss", "shed-B9"));
        return new Scenario(createNetworkWithReactiveLimits(), contingencies, operatorStrategies, actions, p -> { });
    }

    private static OperatorStrategy strategy(String id, String contingencyId, String... actionIds) {
        return new OperatorStrategy(id, ContingencyContext.specificContingency(contingencyId), new TrueCondition(), List.of(actionIds));
    }

    /**
     * Operator strategies applied after contingencies: the state is restored between the strategies of a contingency
     * and between contingencies, strategies changing the structure (bus loss by the actions) come before and after
     * contingencies that do not.
     */
    @ParameterizedTest(name = "{0} dc={1}")
    @MethodSource("factoriesAndModels")
    void testOperatorStrategies(String factoryName, boolean dc) {
        Scenario scenario = createOperatorStrategiesScenario();
        SecurityAnalysisResult result = assertSameResultsWhateverPreviousContingencies(scenario, factoryName, dc);
        assertEquals(scenario.operatorStrategies().size(), result.getOperatorStrategyResults().size());
        for (OperatorStrategyResult strategyResult : result.getOperatorStrategyResults()) {
            assertEquals(PostContingencyComputationStatus.CONVERGED, strategyResult.getStatus(), strategyResult.getOperatorStrategy().getId());
        }
    }
}
