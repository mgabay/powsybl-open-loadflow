/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.sensi;

import com.powsybl.action.Action;
import com.powsybl.action.TerminalsConnectionAction;
import com.powsybl.contingency.BranchContingency;
import com.powsybl.contingency.Contingency;
import com.powsybl.contingency.ContingencyContext;
import com.powsybl.contingency.strategy.OperatorStrategy;
import com.powsybl.contingency.strategy.condition.TrueCondition;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Branch;
import com.powsybl.iidm.network.Bus;
import com.powsybl.iidm.network.Generator;
import com.powsybl.iidm.network.Network;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.OpenLoadFlowParameters;
import com.powsybl.openloadflow.network.SlackBusSelectionMode;
import com.powsybl.openloadflow.test.CountingMatrixFactory;
import com.powsybl.sensitivity.*;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.function.Consumer;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Scenarios complementing {@link AcSensitivityAnalysisJacobianReuseTest} for the reuse of the base case Jacobian matrix
 * and LU decomposition between contingencies of sensitivity analyses: reactive limits switching after a contingency,
 * factors with many variables (multi right-hand side solves), sets of variables, operator strategies, islands, loss of
 * the slack bus and contingencies that do not converge, in AC and DC, with dense and sparse LU.
 *
 * <p>The reference of every scenario is the same analysis restricted to one contingency (without reuse across
 * contingencies): values and function references must be exactly the same
 * whatever the contingencies simulated before, in the same order, in the reverse order and spread on several threads.
 * The cost of the whole analysis, in full LU decompositions, must also not exceed the cost of the contingencies
 * simulated alone.</p>
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class SensitivityAnalysisJacobianReuseScenariosTest {

    private static final String SPARSE = "sparse";

    private static final String GLSK_ID = "glsk";

    /**
     * A sensitivity analysis to run: network, contingencies, operator strategies and actions, and the customization of
     * the sensitivity analysis parameters.
     */
    private record Scenario(Network network, List<Contingency> contingencies, List<OperatorStrategy> operatorStrategies,
                            List<Action> actions, Consumer<SensitivityAnalysisParameters> parametersCustomizer) {

        Scenario(Network network, List<Contingency> contingencies) {
            this(network, contingencies, List.of(), List.of(), p -> { });
        }
    }

    private static MatrixFactory createMatrixFactory(String name) {
        return SPARSE.equals(name) ? new SparseMatrixFactory() : new DenseMatrixFactory();
    }

    /**
     * IEEE 14 with tight reactive limits on the generators of buses 2, 3 and 8: the base case has a generator at its
     * limit (PV to PQ switch), and several contingencies make other generators switch.
     */
    private static Network createNetworkWithReactiveLimits() {
        Network network = IeeeCdfNetworkFactory.create14();
        network.getGenerator("B2-G").newMinMaxReactiveLimits().setMinQ(-40).setMaxQ(44).add();
        network.getGenerator("B3-G").newMinMaxReactiveLimits().setMinQ(0).setMaxQ(25).add();
        network.getGenerator("B8-G").newMinMaxReactiveLimits().setMinQ(-6).setMaxQ(18).add();
        return network;
    }

    private static Contingency busLoss(String id, String... lines) {
        return new Contingency(id, Stream.of(lines).map(BranchContingency::new).collect(Collectors.toList()));
    }

    private static Contingency bus3Loss() {
        return busLoss("Bus3Loss", "L2-3-1", "L3-4-1");
    }

    private static Contingency bus12Loss() {
        return busLoss("Bus12Loss", "L6-12-1", "L12-13-1");
    }

    private static void setSlackBus(SensitivityAnalysisParameters parameters, String slackBusId) {
        // the IEEE 14 network has a slack terminal (bus 1), which would be read by default
        parameters.getLoadFlowParameters().setReadSlackBus(false);
        OpenLoadFlowParameters.create(parameters.getLoadFlowParameters())
                .setSlackBusSelectionMode(SlackBusSelectionMode.NAME)
                .setSlackBusId(slackBusId);
    }

    private static SensitivityVariableSet createVariableSet() {
        return new SensitivityVariableSet(GLSK_ID, List.of(new WeightedSensitivityVariable("B1-G", 0.5),
                new WeightedSensitivityVariable("B2-G", 0.3), new WeightedSensitivityVariable("B8-G", 0.2)));
    }

    /**
     * Many factors with many variables (injections, target voltages and a set of variables), so that the solves have
     * many right-hand sides. Most factors are for all contingencies, some for the base case only or for one contingency
     * only.
     */
    private static List<SensitivityFactor> createFactors(Network network, List<Contingency> contingencies, boolean dc) {
        List<SensitivityFactor> factors = new ArrayList<>();
        List<SensitivityFunctionType> branchFunctions = dc
                ? List.of(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1)
                : List.of(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, SensitivityFunctionType.BRANCH_CURRENT_1);
        for (Generator generator : network.getGenerators()) {
            for (Branch<?> branch : network.getBranches()) {
                for (SensitivityFunctionType function : branchFunctions) {
                    factors.add(new SensitivityFactor(function, branch.getId(), SensitivityVariableType.INJECTION_ACTIVE_POWER, generator.getId(), false, ContingencyContext.all()));
                }
                if (!dc) {
                    for (SensitivityFunctionType function : List.of(SensitivityFunctionType.BRANCH_REACTIVE_POWER_1, SensitivityFunctionType.BRANCH_CURRENT_1)) {
                        factors.add(new SensitivityFactor(function, branch.getId(), SensitivityVariableType.BUS_TARGET_VOLTAGE, generator.getId(), false, ContingencyContext.all()));
                    }
                }
            }
            if (!dc) {
                for (Bus bus : network.getBusBreakerView().getBuses()) {
                    factors.add(new SensitivityFactor(SensitivityFunctionType.BUS_VOLTAGE, bus.getId(),
                            SensitivityVariableType.BUS_TARGET_VOLTAGE, generator.getId(), false, ContingencyContext.all()));
                }
            }
        }
        for (Branch<?> branch : network.getBranches()) {
            factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, branch.getId(), SensitivityVariableType.INJECTION_ACTIVE_POWER, GLSK_ID, true, ContingencyContext.all()));
            factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, branch.getId(), SensitivityVariableType.INJECTION_ACTIVE_POWER, "B3-G", false, ContingencyContext.none()));
            factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, branch.getId(), SensitivityVariableType.INJECTION_ACTIVE_POWER, "B6-G", false,
                    ContingencyContext.specificContingency(contingencies.getFirst().getId())));
        }
        return factors;
    }

    private static SensitivityAnalysisResult run(Scenario scenario, List<Contingency> contingencies, MatrixFactory matrixFactory,
                                                 boolean dc, int threadCount) {
        SensitivityAnalysisParameters parameters = new SensitivityAnalysisParameters();
        parameters.getLoadFlowParameters().setDc(dc);
        parameters.setOperatorStrategiesCalculationMode(SensitivityOperatorStrategiesCalculationMode.CONTINGENCIES_AND_OPERATOR_STRATEGIES);
        parameters.addExtension(OpenSensitivityAnalysisParameters.class, new OpenSensitivityAnalysisParameters().setThreadCount(threadCount));
        scenario.parametersCustomizer().accept(parameters);
        Set<String> contingencyIds = contingencies.stream().map(Contingency::getId).collect(Collectors.toSet());
        // operator strategies of the simulated contingencies only
        List<OperatorStrategy> operatorStrategies = scenario.operatorStrategies().stream()
                .filter(os -> contingencyIds.contains(os.getContingencyContext().getContingencyId()))
                .toList();
        SensitivityAnalysisRunParameters runParameters = new SensitivityAnalysisRunParameters()
                .setParameters(parameters)
                .setContingencies(contingencies)
                .setOperatorStrategies(operatorStrategies)
                .setActions(scenario.actions())
                .setVariableSets(List.of(createVariableSet()));
        // factors of all contingencies, whatever the simulated ones: same factors in all the runs of a scenario
        List<SensitivityFactor> factors = createFactors(scenario.network(), scenario.contingencies(), dc);
        return new SensitivityAnalysis.Runner(new OpenSensitivityAnalysisProvider(matrixFactory))
                .run(scenario.network(), factors, runParameters);
    }

    private record Key(String contingencyId, String operatorStrategyId, int factorIndex) {
    }

    private static String contingencyId(SensitivityAnalysisResult result, SensitivityValue value) {
        return value.getContingencyIndex() >= 0 ? result.getContingencyIds().get(value.getContingencyIndex()) : null;
    }

    private static String operatorStrategyId(SensitivityAnalysisResult result, SensitivityValue value) {
        return value.getOperatorStrategyIndex() >= 0 ? result.getOperatorStrategyIds().get(value.getOperatorStrategyIndex()) : null;
    }

    /**
     * Post contingency (and operator strategy) values, indexed by contingency, operator strategy and factor.
     */
    private static Map<Key, SensitivityValue> indexPostContingencyValues(SensitivityAnalysisResult result) {
        Map<Key, SensitivityValue> values = new HashMap<>();
        for (SensitivityValue value : result.getValues()) {
            String contingencyId = contingencyId(result, value);
            if (contingencyId != null) {
                values.put(new Key(contingencyId, operatorStrategyId(result, value), value.getFactorIndex()), value);
            }
        }
        return values;
    }

    private static Map<String, SensitivityAnalysisResult.Status> indexStatuses(SensitivityAnalysisResult result) {
        return result.getStateStatuses().stream().collect(Collectors.toMap(
                s -> s.getState().contingencyId() + "/" + s.getState().operatorStrategyId(), SensitivityAnalysisResult.SensitivityStateStatus::getStatus));
    }

    /**
     * Exact comparison of the post contingency values, function references and statuses of {@code actual} with the
     * ones of {@code expected}, which may contain more contingencies.
     */
    private static void assertSamePostContingencyValues(SensitivityAnalysisResult expected, SensitivityAnalysisResult actual) {
        Map<Key, SensitivityValue> expectedValues = indexPostContingencyValues(expected);
        for (Map.Entry<Key, SensitivityValue> e : indexPostContingencyValues(actual).entrySet()) {
            SensitivityValue expectedValue = expectedValues.get(e.getKey());
            assertNotNull(expectedValue, e.getKey().toString());
            assertEquals(expectedValue.getValue(), e.getValue().getValue(), 0, e.getKey().toString());
            assertEquals(expectedValue.getFunctionReference(), e.getValue().getFunctionReference(), 0, e.getKey().toString());
        }
        Map<String, SensitivityAnalysisResult.Status> expectedStatuses = indexStatuses(expected);
        for (Map.Entry<String, SensitivityAnalysisResult.Status> e : indexStatuses(actual).entrySet()) {
            assertEquals(expectedStatuses.get(e.getKey()), e.getValue(), e.getKey());
        }
    }

    private static void assertSamePreContingencyValues(SensitivityAnalysisResult expected, SensitivityAnalysisResult actual) {
        // values are not ordered by factor when several threads are used
        Map<Integer, SensitivityValue> expectedValues = expected.getPreContingencyValues().stream()
                .collect(Collectors.toMap(SensitivityValue::getFactorIndex, v -> v));
        assertEquals(expectedValues.size(), actual.getPreContingencyValues().size());
        for (SensitivityValue actualValue : actual.getPreContingencyValues()) {
            SensitivityValue expectedValue = expectedValues.get(actualValue.getFactorIndex());
            assertNotNull(expectedValue);
            assertEquals(expectedValue.getValue(), actualValue.getValue(), 0);
            assertEquals(expectedValue.getFunctionReference(), actualValue.getFunctionReference(), 0);
        }
    }

    private static int countDecompositions(Scenario scenario, List<Contingency> contingencies, String factoryName, boolean dc) {
        CountingMatrixFactory factory = new CountingMatrixFactory(createMatrixFactory(factoryName));
        run(scenario, contingencies, factory, dc, 1);
        return factory.getDecompositions();
    }

    /**
     * Number of full decompositions caused by the contingency, on top of the ones of the base case, when it is simulated
     * alone.
     */
    private static int additionalDecompositions(Scenario scenario, Contingency contingency, String factoryName, boolean dc) {
        return countDecompositions(scenario, List.of(contingency), factoryName, dc) - countDecompositions(scenario, List.of(), factoryName, dc);
    }

    /**
     * Runs the scenario with all contingencies, then each contingency alone, in the reverse order and on 3 threads,
     * checks that results are exactly the same, and returns the result of the first run. Also checks that reusing the
     * base case structure never costs more full decompositions than simulating the contingencies one by one.
     */
    private static SensitivityAnalysisResult assertSameResultsWhateverPreviousContingencies(Scenario scenario, String factoryName, boolean dc) {
        List<Contingency> contingencies = scenario.contingencies();
        SensitivityAnalysisResult result = run(scenario, contingencies, createMatrixFactory(factoryName), dc, 1);
        assertEquals(contingencies.size(), result.getContingencyIds().size());
        assertFalse(indexPostContingencyValues(result).isEmpty());

        int baseDecompositions = countDecompositions(scenario, List.of(), factoryName, dc);
        int allDecompositions = countDecompositions(scenario, contingencies, factoryName, dc);
        int additionalDecompositionsOneByOne = 0;
        for (Contingency contingency : contingencies) {
            SensitivityAnalysisResult alone = run(scenario, List.of(contingency), createMatrixFactory(factoryName), dc, 1);
            assertSamePostContingencyValues(result, alone);
            // the values of the contingency are all there (none for a contingency that does not converge)
            assertEquals(indexPostContingencyValues(result).keySet().stream().filter(k -> k.contingencyId().equals(contingency.getId())).count(),
                    indexPostContingencyValues(alone).size());
            assertSamePreContingencyValues(result, alone);
            additionalDecompositionsOneByOne += additionalDecompositions(scenario, contingency, factoryName, dc);
        }
        assertTrue(allDecompositions <= baseDecompositions + additionalDecompositionsOneByOne,
                allDecompositions + " decompositions, " + baseDecompositions + " for the base case and " + additionalDecompositionsOneByOne + " more for the contingencies alone");

        List<Contingency> reversed = new ArrayList<>(contingencies);
        Collections.reverse(reversed);
        SensitivityAnalysisResult reversedResult = run(scenario, reversed, createMatrixFactory(factoryName), dc, 1);
        assertEquals(indexPostContingencyValues(result).size(), indexPostContingencyValues(reversedResult).size());
        assertSamePostContingencyValues(result, reversedResult);

        SensitivityAnalysisResult threeThreadsResult = run(scenario, contingencies, createMatrixFactory(factoryName), dc, 3);
        assertEquals(indexPostContingencyValues(result).size(), indexPostContingencyValues(threeThreadsResult).size());
        assertSamePostContingencyValues(result, threeThreadsResult);
        assertSamePreContingencyValues(result, threeThreadsResult);
        return result;
    }

    private static void assertStatus(SensitivityAnalysisResult result, String contingencyId, String operatorStrategyId, SensitivityAnalysisResult.Status expected) {
        assertEquals(expected, indexStatuses(result).get(contingencyId + "/" + operatorStrategyId), contingencyId + "/" + operatorStrategyId);
    }

    private static Stream<Arguments> factoriesAndModels() {
        return Stream.of(
                Arguments.of("dense", false),
                Arguments.of(SPARSE, false),
                Arguments.of("dense", true),
                Arguments.of(SPARSE, true));
    }

    /**
     * The reactive limits outer loop changes the structure of the Jacobian matrix after a contingency (a generator
     * switches to PQ), then the base case structure must be recovered for the next contingencies, whether they
     * change the structure or not. Factors with many variables: the right-hand side of the solves has many columns.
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
        SensitivityAnalysisResult result = assertSameResultsWhateverPreviousContingencies(scenario, factoryName, false);
        for (Contingency contingency : contingencies) {
            assertStatus(result, contingency.getId(), null, SensitivityAnalysisResult.Status.SUCCESS);
        }
    }

    /**
     * A contingency that does not converge (the reactive limits make the contingency diverge) does not alter the next
     * contingencies.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testNonConvergingContingency(String factoryName) {
        List<Contingency> contingencies = List.of(Contingency.line("L7-9-1"), Contingency.line("L1-2-1"), Contingency.line("L12-13-1"), bus12Loss(),
                Contingency.line("L2-5-1"), bus3Loss(), Contingency.line("L4-5-1"));
        Scenario scenario = new Scenario(createNetworkWithReactiveLimits(), contingencies);
        SensitivityAnalysisResult result = assertSameResultsWhateverPreviousContingencies(scenario, factoryName, false);
        assertStatus(result, "L1-2-1", null, SensitivityAnalysisResult.Status.FAILURE);
        for (String id : List.of("L7-9-1", "L12-13-1", "Bus12Loss", "L2-5-1", "Bus3Loss", "L4-5-1")) {
            assertStatus(result, id, null, SensitivityAnalysisResult.Status.SUCCESS);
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
        SensitivityAnalysisResult result = assertSameResultsWhateverPreviousContingencies(scenario, factoryName, dc);
        for (Contingency contingency : contingencies) {
            assertStatus(result, contingency.getId(), null, SensitivityAnalysisResult.Status.SUCCESS);
        }
    }

    /**
     * Operator strategies after contingencies: the state is restored between the strategies of a contingency and between
     * contingencies, strategies changing the structure (bus loss by the actions) come before and after contingencies that
     * do not.
     */
    @ParameterizedTest(name = "{0} dc={1}")
    @MethodSource("factoriesAndModels")
    void testOperatorStrategies(String factoryName, boolean dc) {
        List<Contingency> contingencies = List.of(Contingency.line("L2-5-1"), bus3Loss(), Contingency.line("L7-8-1"), Contingency.line("L4-5-1"), bus12Loss());
        List<Action> actions = List.of(
                new TerminalsConnectionAction("open-L9-10", "L9-10-1", true),
                new TerminalsConnectionAction("open-L9-14", "L9-14-1", true),
                new TerminalsConnectionAction("open-L13-14", "L13-14-1", true),
                new TerminalsConnectionAction("open-L6-12", "L6-12-1", true),
                new TerminalsConnectionAction("open-L12-13", "L12-13-1", true),
                new TerminalsConnectionAction("open-L6-11", "L6-11-1", true));
        List<OperatorStrategy> operatorStrategies = List.of(
                // plain topology change, then loss of bus 14 by the actions (structure change in the strategy)
                strategy("open-L9-10", "L2-5-1", "open-L9-10"),
                strategy("lose-bus14", "L2-5-1", "open-L9-14", "open-L13-14"),
                strategy("open-L6-11", "Bus3Loss", "open-L6-11"),
                // loss of bus 12 by the actions after the loss of bus 8 by the contingency
                strategy("lose-bus12", "L7-8-1", "open-L6-12", "open-L12-13"),
                strategy("open-L9-10-bis", "L4-5-1", "open-L9-10"));
        Scenario scenario = new Scenario(createNetworkWithReactiveLimits(), contingencies, operatorStrategies, actions, p -> { });
        SensitivityAnalysisResult result = assertSameResultsWhateverPreviousContingencies(scenario, factoryName, dc);
        for (OperatorStrategy operatorStrategy : operatorStrategies) {
            assertStatus(result, operatorStrategy.getContingencyContext().getContingencyId(), operatorStrategy.getId(), SensitivityAnalysisResult.Status.SUCCESS);
        }
        assertTrue(indexPostContingencyValues(result).keySet().stream().anyMatch(k -> Objects.equals(k.operatorStrategyId(), "lose-bus14")));
    }

    private static OperatorStrategy strategy(String id, String contingencyId, String... actionIds) {
        return new OperatorStrategy(id, ContingencyContext.specificContingency(contingencyId), new TrueCondition(), List.of(actionIds));
    }
}
