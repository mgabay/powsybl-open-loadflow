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
import com.powsybl.iidm.network.HvdcLine;
import com.powsybl.iidm.network.Network;
import com.powsybl.iidm.network.PhaseTapChanger;
import com.powsybl.iidm.network.TwoWindingsTransformer;
import com.powsybl.iidm.network.regulation.RegulationMode;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.OpenLoadFlowParameters;
import com.powsybl.openloadflow.ac.JacobianStructurePreservationTestUtil;
import com.powsybl.openloadflow.network.SlackBusSelectionMode;
import com.powsybl.openloadflow.test.CountingMatrixFactory;
import com.powsybl.openloadflow.test.networks.HvdcNetworkFactory;
import com.powsybl.openloadflow.test.networks.VoltageControlNetworkFactory;
import com.powsybl.sensitivity.SensitivityAnalysis;
import com.powsybl.sensitivity.SensitivityAnalysisParameters;
import com.powsybl.sensitivity.SensitivityAnalysisResult;
import com.powsybl.sensitivity.SensitivityAnalysisRunParameters;
import com.powsybl.sensitivity.SensitivityFactor;
import com.powsybl.sensitivity.SensitivityFunctionType;
import com.powsybl.sensitivity.SensitivityOperatorStrategiesCalculationMode;
import com.powsybl.sensitivity.SensitivityValue;
import com.powsybl.sensitivity.SensitivityVariableSet;
import com.powsybl.sensitivity.SensitivityVariableType;
import com.powsybl.sensitivity.WeightedSensitivityVariable;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Consumer;
import java.util.function.Supplier;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Scenarios complementing {@link AcSensitivityAnalysisJacobianStructurePreservationTest} for the preservation of the
 * Jacobian matrix structure in AC sensitivity analyses: outer loops (incremental transformer and shunt voltage controls,
 * incremental phase shifter control, reactive limits) after contingencies losing buses, factors with many variables (right-hand
 * side matrices of the solves, injections, target voltages, a set of variables, phase shifter angle), islands with and
 * without generation, loss of the slack bus, a contingency that does not converge between contingencies with a mapped
 * structure, operator strategies losing buses, and networks with HVDC lines and three windings transformers.
 *
 * <p>Every scenario is run with and without the preservation, with dense and sparse (KLU) LU decompositions: statuses and
 * values must be the same within rounding tolerances (a mapped structure is solved with another pivot sequence) and the
 * number of LU factorizations must be the same (same iterations and outer loop decisions); with the preservation, values
 * of a contingency must not depend on the contingencies simulated before it (alone, in the reverse order, on several
 * threads).</p>
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class AcSensitivityAnalysisJacobianStructurePreservationScenariosTest {

    private static final String SPARSE = "sparse";

    private static final String GLSK_ID = "glsk";

    private static final String[] CONTROL_CONTINGENCY_IDS = {"L2-5-1", "Bus3Loss", "Bus12Loss", "Bus14Loss", "L9-10-1", "Island1314", "Bus8Loss", "Bus9Loss", "L6-11-1", "Island78"};

    /**
     * Relative tolerance (at least 1 in absolute value) on sensitivity values and function references compared with the
     * analysis without preservation: a mapped structure only changes the Newton-Raphson steps and the sensitivity solves by
     * rounding errors, of the order of 1e-13 on these networks, far below the 1e-6 accuracy expected from sensitivities.
     */
    private static final double TOLERANCE = 1e-6;

    /**
     * Relative tolerance for values that the analysis without preservation does not reproduce exactly from one run to the other
     * (a few ulps on HVDC networks).
     */
    private static final double TIGHT_TOLERANCE = 1e-12;

    private record Scenario(Network network, List<Contingency> contingencies, List<OperatorStrategy> operatorStrategies,
                            List<Action> actions, Consumer<SensitivityAnalysisParameters> parametersCustomizer,
                            List<SensitivityFactor> factors) {
    }

    private static MatrixFactory createMatrixFactory(String name) {
        return SPARSE.equals(name) ? new SparseMatrixFactory() : new DenseMatrixFactory();
    }

    private static Contingency busLoss(String id, String... lines) {
        return new Contingency(id, Stream.of(lines).map(BranchContingency::new).collect(Collectors.toList()));
    }

    private static OperatorStrategy strategy(String id, String contingencyId, String... actionIds) {
        return new OperatorStrategy(id, ContingencyContext.specificContingency(contingencyId), new TrueCondition(), List.of(actionIds));
    }

    private static OpenLoadFlowParameters ext(SensitivityAnalysisParameters parameters) {
        return OpenLoadFlowParameters.create(parameters.getLoadFlowParameters());
    }

    private static SensitivityVariableSet createVariableSet() {
        return new SensitivityVariableSet(GLSK_ID, List.of(new WeightedSensitivityVariable("B1-G", 0.5),
                new WeightedSensitivityVariable("B2-G", 0.3), new WeightedSensitivityVariable("B8-G", 0.2)));
    }

    /**
     * IEEE 14 with generators of buses 2, 3 and 8 with reactive limits (generators switch to PQ in the base case and after
     * contingencies, which adds equations: structure changes not mapped).
     */
    private static Network createIeee14WithReactiveLimits() {
        Network network = IeeeCdfNetworkFactory.create14();
        network.getGenerator("B2-G").newMinMaxReactiveLimits().setMinQ(-40).setMaxQ(44).add();
        network.getGenerator("B3-G").newMinMaxReactiveLimits().setMinQ(0).setMaxQ(25).add();
        network.getGenerator("B8-G").newMinMaxReactiveLimits().setMinQ(-6).setMaxQ(18).add();
        return network;
    }

    /**
     * Many factors with many variables, for all contingencies: branch active and reactive powers and currents, and bus
     * voltages, per generator injection and target voltage, a set of variables, and the angle of the phase shifter if any.
     */
    private static List<SensitivityFactor> createIeee14Factors(Network network) {
        return createIeee14Factors(network, true);
    }

    /**
     * @param currents whether to include the branch currents, whose derivatives with respect to the ratio of a transformer
     *                 with a voltage control are not implemented
     */
    private static List<SensitivityFactor> createIeee14Factors(Network network, boolean currents) {
        List<SensitivityFactor> factors = new ArrayList<>();
        for (Generator generator : network.getGenerators()) {
            for (Branch<?> branch : network.getBranches()) {
                factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, branch.getId(),
                        SensitivityVariableType.INJECTION_ACTIVE_POWER, generator.getId(), false, ContingencyContext.all()));
                if (currents) {
                    factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_CURRENT_1, branch.getId(),
                            SensitivityVariableType.INJECTION_ACTIVE_POWER, generator.getId(), false, ContingencyContext.all()));
                }
                factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_REACTIVE_POWER_1, branch.getId(),
                        SensitivityVariableType.BUS_TARGET_VOLTAGE, generator.getId(), false, ContingencyContext.all()));
            }
            for (Bus bus : network.getBusBreakerView().getBuses()) {
                factors.add(new SensitivityFactor(SensitivityFunctionType.BUS_VOLTAGE, bus.getId(),
                        SensitivityVariableType.BUS_TARGET_VOLTAGE, generator.getId(), false, ContingencyContext.all()));
            }
        }
        for (Branch<?> branch : network.getBranches()) {
            factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, branch.getId(),
                    SensitivityVariableType.INJECTION_ACTIVE_POWER, GLSK_ID, true, ContingencyContext.all()));
            // the base case only
            factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, branch.getId(),
                    SensitivityVariableType.INJECTION_ACTIVE_POWER, "B3-G", false, ContingencyContext.none()));
        }
        return factors;
    }

    private static Scenario ieee14Scenario(Network network, List<Contingency> contingencies, Consumer<SensitivityAnalysisParameters> customizer) {
        return new Scenario(network, contingencies, List.of(), List.of(), customizer, createIeee14Factors(network));
    }

    private static Scenario ieee14ScenarioWithoutCurrents(Network network, List<Contingency> contingencies, Consumer<SensitivityAnalysisParameters> customizer) {
        return new Scenario(network, contingencies, List.of(), List.of(), customizer, createIeee14Factors(network, false));
    }

    private static SensitivityAnalysisResult run(Scenario scenario, List<Contingency> contingencies, MatrixFactory matrixFactory,
                                                 int threadCount, boolean preserveJacobianStructure) {
        SensitivityAnalysisParameters parameters = new SensitivityAnalysisParameters();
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
        JacobianStructurePreservationTestUtil.setPreserveJacobianStructure(parameters.getLoadFlowParameters(), preserveJacobianStructure);
        return new SensitivityAnalysis.Runner(new OpenSensitivityAnalysisProvider(matrixFactory))
                .run(scenario.network(), scenario.factors(), runParameters);
    }

    private record Key(String contingencyId, String operatorStrategyId, int factorIndex) {
    }

    private static String contingencyId(SensitivityAnalysisResult result, SensitivityValue value) {
        return value.getContingencyIndex() >= 0 ? result.getContingencyIds().get(value.getContingencyIndex()) : null;
    }

    private static String operatorStrategyId(SensitivityAnalysisResult result, SensitivityValue value) {
        return value.getOperatorStrategyIndex() >= 0 ? result.getOperatorStrategyIds().get(value.getOperatorStrategyIndex()) : null;
    }

    private static Map<Key, SensitivityValue> indexValues(SensitivityAnalysisResult result) {
        Map<Key, SensitivityValue> values = new HashMap<>();
        for (SensitivityValue value : result.getValues()) {
            values.put(new Key(contingencyId(result, value), operatorStrategyId(result, value), value.getFactorIndex()), value);
        }
        return values;
    }

    private static Map<String, SensitivityAnalysisResult.Status> indexStatuses(SensitivityAnalysisResult result) {
        return result.getStateStatuses().stream().collect(Collectors.toMap(
                s -> s.getState().contingencyId() + "/" + s.getState().operatorStrategyId(), SensitivityAnalysisResult.SensitivityStateStatus::getStatus));
    }

    private static void assertClose(double expected, double actual, double tolerance, String message) {
        // NaN for elements lost by a contingency, equal to NaN
        assertEquals(expected, actual, Double.isNaN(expected) ? 0 : tolerance * Math.max(1, Math.abs(expected)), message);
    }

    /**
     * Compares the values, function references and statuses of {@code actual} with the ones of {@code expected}, which may
     * contain more contingencies, within a relative tolerance (at least 1 in absolute value), exactly if zero. The pre
     * contingency values are included.
     */
    private static void assertCloseValues(SensitivityAnalysisResult expected, SensitivityAnalysisResult actual, double tolerance) {
        Map<Key, SensitivityValue> expectedValues = indexValues(expected);
        Map<Key, SensitivityValue> actualValues = indexValues(actual);
        assertFalse(actualValues.isEmpty());
        for (Map.Entry<Key, SensitivityValue> e : actualValues.entrySet()) {
            SensitivityValue expectedValue = expectedValues.get(e.getKey());
            assertNotNull(expectedValue, e.getKey().toString());
            assertClose(expectedValue.getValue(), e.getValue().getValue(), tolerance, e.getKey().toString());
            assertClose(expectedValue.getFunctionReference(), e.getValue().getFunctionReference(), tolerance, e.getKey().toString());
        }
        Map<String, SensitivityAnalysisResult.Status> expectedStatuses = indexStatuses(expected);
        for (Map.Entry<String, SensitivityAnalysisResult.Status> e : indexStatuses(actual).entrySet()) {
            assertEquals(expectedStatuses.get(e.getKey()), e.getValue(), e.getKey());
        }
    }

    private record Counts(int decompositions, int updatesWithoutPivotReuse, int updatesWithPivotReuse) {

        int factorizations() {
            return decompositions + updatesWithoutPivotReuse + updatesWithPivotReuse;
        }

        static Counts of(CountingMatrixFactory factory) {
            return new Counts(factory.getDecompositions(), factory.getUpdatesWithoutPivotReuse(), factory.getUpdatesWithPivotReuse());
        }
    }

    /**
     * What values with preservation must satisfy for a contingency simulated alone, in the reverse order or on several threads.
     */
    private enum Determinism {
        /** Exactly the values of the whole analysis: they depend only on the base case structure. */
        EXACT,
        /** The values of the whole analysis up to a few ulps, as the analysis without preservation. */
        TIGHT
    }

    private record Outcome(SensitivityAnalysisResult result, Counts withoutPreservation, Counts withPreservation) {

        SensitivityAnalysisResult.Status status(String contingencyId, String operatorStrategyId) {
            return indexStatuses(result).get(contingencyId + "/" + operatorStrategyId);
        }
    }

    /**
     * Runs the scenario with and without preservation (1 and 3 threads) and checks that statuses are the same and values equal
     * within rounding tolerances, that the number of LU factorizations is the same (same iterations and outer loop decisions)
     * and the number of full decompositions not higher, then checks that values with the preservation do not depend on the
     * contingencies simulated before: each contingency alone, reverse order and 3 threads give the same values.
     *
     * @param mapping whether the scenario must save full decompositions
     */
    private static Outcome assertSameValuesWithAndWithoutPreservation(Scenario scenario, String factoryName, boolean mapping, Determinism determinism) {
        List<Contingency> contingencies = scenario.contingencies();
        CountingMatrixFactory withoutPreservationFactory = new CountingMatrixFactory(createMatrixFactory(factoryName));
        SensitivityAnalysisResult withoutPreservation = run(scenario, contingencies, withoutPreservationFactory, 1, false);
        CountingMatrixFactory withPreservationFactory = new CountingMatrixFactory(createMatrixFactory(factoryName));
        SensitivityAnalysisResult result = run(scenario, contingencies, withPreservationFactory, 1, true);
        assertEquals(contingencies.size(), result.getContingencyIds().size());
        assertEquals(indexValues(withoutPreservation).size(), indexValues(result).size());
        assertCloseValues(withoutPreservation, result, TOLERANCE);

        Counts withoutPreservationCounts = Counts.of(withoutPreservationFactory);
        Counts withPreservationCounts = Counts.of(withPreservationFactory);
        assertEquals(withoutPreservationCounts.factorizations(), withPreservationCounts.factorizations(), "LU factorizations");
        assertTrue(withPreservationCounts.decompositions() <= withoutPreservationCounts.decompositions(), "full decompositions");
        if (mapping) {
            assertTrue(withPreservationCounts.decompositions() < withoutPreservationCounts.decompositions(),
                    withPreservationCounts.decompositions() + " full decompositions instead of " + withoutPreservationCounts.decompositions());
        }
        assertEquals(withPreservationCounts.decompositions(), withPreservationFactory.getCloses());

        // the same partition of the contingencies in 3 threads, with and without preservation
        SensitivityAnalysisResult withoutPreservationThreeThreads = run(scenario, contingencies, createMatrixFactory(factoryName), 3, false);
        SensitivityAnalysisResult threeThreadsResult = run(scenario, contingencies, createMatrixFactory(factoryName), 3, true);
        assertEquals(indexValues(withoutPreservationThreeThreads).size(), indexValues(threeThreadsResult).size());
        assertCloseValues(withoutPreservationThreeThreads, threeThreadsResult, TOLERANCE);

        // values of a contingency depend only on the base case structure (the reference one)
        double tolerance = determinism == Determinism.EXACT ? 0 : TIGHT_TOLERANCE;
        for (Contingency contingency : contingencies) {
            SensitivityAnalysisResult alone = run(scenario, List.of(contingency), createMatrixFactory(factoryName), 1, true);
            assertCloseValues(result, alone, tolerance);
        }
        List<Contingency> reversed = new ArrayList<>(contingencies);
        Collections.reverse(reversed);
        SensitivityAnalysisResult reversedResult = run(scenario, reversed, createMatrixFactory(factoryName), 1, true);
        assertEquals(indexValues(result).size(), indexValues(reversedResult).size());
        assertCloseValues(result, reversedResult, tolerance);
        assertCloseValues(result, threeThreadsResult, tolerance);
        return new Outcome(result, withoutPreservationCounts, withPreservationCounts);
    }

    private static void assertAllSuccess(Outcome outcome, String... contingencyIds) {
        for (String id : contingencyIds) {
            assertEquals(SensitivityAnalysisResult.Status.SUCCESS, outcome.status(id, null), id);
        }
    }

    private static List<Contingency> createBusLossContingencies() {
        return List.of(
                Contingency.line("L2-5-1"),
                busLoss("Bus3Loss", "L2-3-1", "L3-4-1"),
                Contingency.line("L4-5-1"),
                busLoss("Island1314", "L6-13-1", "L12-13-1", "L9-14-1"),
                Contingency.line("L9-10-1"),
                busLoss("Bus12Loss", "L6-12-1", "L12-13-1"),
                Contingency.line("L7-9-1"),
                busLoss("Bus8Loss", "L7-8-1"),
                Contingency.line("L13-14-1"));
    }

    // ---- outer loops

    private static void addTransformerVoltageControl(Network network) {
        TwoWindingsTransformer transformer = network.getTwoWindingsTransformer("T4-9-1");
        transformer.newRatioTapChanger()
                .beginStep().setRho(0.94).endStep()
                .beginStep().setRho(0.97).endStep()
                .beginStep().setRho(1.0).endStep()
                .beginStep().setRho(1.03).endStep()
                .beginStep().setRho(1.06).endStep()
                .setTapPosition(2)
                .setLoadTapChangingCapabilities(true)
                .newVoltageRegulation()
                    .withRegulating(true)
                    .withMode(RegulationMode.VOLTAGE)
                    .withTerminal(transformer.getTerminal2())
                    .withTargetValue(12.0)
                    .withTargetDeadband(0.05)
                    .add()
                .add();
    }

    private static void addShuntVoltageControl(Network network) {
        network.getVoltageLevel("VL14").newShuntCompensator()
                .setId("B14-SH")
                .setBus("B14")
                .setConnectableBus("B14")
                .setSectionCount(0)
                .setLocalTargetV(12.7)
                .newNonLinearModel()
                    .beginSection().setB(0.02).setG(0).endSection()
                    .beginSection().setB(0.04).setG(0).endSection()
                    .beginSection().setB(0.06).setG(0).endSection()
                    .add()
                .newVoltageRegulation()
                    .withRegulating(true)
                    .withMode(RegulationMode.VOLTAGE)
                    .withTargetDeadband(0.1)
                    .add()
                .add();
    }

    private static void addPhaseShifter(Network network) {
        TwoWindingsTransformer transformer = network.getTwoWindingsTransformer("T4-7-1");
        transformer.newPhaseTapChanger()
                .beginStep().setAlpha(-6).endStep()
                .beginStep().setAlpha(-3).endStep()
                .beginStep().setAlpha(0).endStep()
                .beginStep().setAlpha(3).endStep()
                .beginStep().setAlpha(6).endStep()
                .setTapPosition(2)
                .setRegulationMode(PhaseTapChanger.RegulationMode.ACTIVE_POWER_CONTROL)
                .setTargetDeadband(1)
                .setRegulationTerminal(transformer.getTerminal1())
                .setRegulationValue(20)
                .setRegulating(true)
                .add();
    }

    private static void enableControls(SensitivityAnalysisParameters parameters, boolean transformer, boolean shunt, boolean phase) {
        if (transformer) {
            parameters.getLoadFlowParameters().setTransformerVoltageControlOn(true);
            ext(parameters).setTransformerVoltageControlMode(OpenLoadFlowParameters.TransformerVoltageControlMode.INCREMENTAL_VOLTAGE_CONTROL);
        }
        if (shunt) {
            parameters.getLoadFlowParameters().setShuntCompensatorVoltageControlOn(true);
            ext(parameters).setShuntVoltageControlMode(OpenLoadFlowParameters.ShuntVoltageControlMode.INCREMENTAL_VOLTAGE_CONTROL);
        }
        if (phase) {
            parameters.getLoadFlowParameters().setPhaseShifterRegulationOn(true);
            ext(parameters).setPhaseShifterControlMode(OpenLoadFlowParameters.PhaseShifterControlMode.INCREMENTAL);
        }
    }

    /**
     * Contingencies losing buses, with the controlled equipment kept (buses 3, 12, 8) and lost (bus 14 and islands, the
     * shunt, the controlled bus 9, the transformers).
     */
    private static List<Contingency> createControlContingencies() {
        return List.of(
                Contingency.line("L2-5-1"),
                busLoss("Bus3Loss", "L2-3-1", "L3-4-1"),
                busLoss("Bus12Loss", "L6-12-1", "L12-13-1"),
                busLoss("Bus14Loss", "L13-14-1", "L9-14-1"),
                Contingency.line("L9-10-1"),
                busLoss("Island1314", "L6-13-1", "L12-13-1", "L9-14-1"),
                busLoss("Bus8Loss", "L7-8-1"),
                busLoss("Bus9Loss", "L7-9-1", "L9-10-1", "L9-14-1", "T4-9-1"),
                Contingency.line("L6-11-1"),
                busLoss("Island78", "T4-7-1", "L7-9-1"));
    }

    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testTransformerVoltageControl(String factoryName) {
        Network network = IeeeCdfNetworkFactory.create14();
        addTransformerVoltageControl(network);
        Scenario scenario = ieee14ScenarioWithoutCurrents(network, createControlContingencies(), p -> enableControls(p, true, false, false));
        Outcome outcome = assertSameValuesWithAndWithoutPreservation(scenario, factoryName, true, Determinism.EXACT);
        assertAllSuccess(outcome, CONTROL_CONTINGENCY_IDS);
    }

    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testShuntVoltageControl(String factoryName) {
        Network network = IeeeCdfNetworkFactory.create14();
        addShuntVoltageControl(network);
        Scenario scenario = ieee14Scenario(network, createControlContingencies(), p -> enableControls(p, false, true, false));
        Outcome outcome = assertSameValuesWithAndWithoutPreservation(scenario, factoryName, true, Determinism.EXACT);
        assertAllSuccess(outcome, CONTROL_CONTINGENCY_IDS);
    }

    /**
     * Phase shifter control, with the sensitivity of the flows to the angle of the phase shifter among the factors.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testPhaseShifterControl(String factoryName) {
        Network network = IeeeCdfNetworkFactory.create14();
        addPhaseShifter(network);
        List<SensitivityFactor> factors = new ArrayList<>(createIeee14Factors(network));
        for (Branch<?> branch : network.getBranches()) {
            factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, branch.getId(),
                    SensitivityVariableType.TRANSFORMER_PHASE, "T4-7-1", false, ContingencyContext.all()));
        }
        Scenario scenario = new Scenario(network, createControlContingencies(), List.of(), List.of(), p -> enableControls(p, false, false, true), factors);
        Outcome outcome = assertSameValuesWithAndWithoutPreservation(scenario, factoryName, true, Determinism.EXACT);
        assertAllSuccess(outcome, CONTROL_CONTINGENCY_IDS);
    }

    /**
     * All the controls with reactive limits and the default distributed slack, as in a STANDARD like parameter set.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testAllControlsTogether(String factoryName) {
        Network network = createIeee14WithReactiveLimits();
        addTransformerVoltageControl(network);
        addShuntVoltageControl(network);
        addPhaseShifter(network);
        Scenario scenario = ieee14ScenarioWithoutCurrents(network, createControlContingencies(), p -> enableControls(p, true, true, true));
        Outcome outcome = assertSameValuesWithAndWithoutPreservation(scenario, factoryName, false, Determinism.EXACT);
        assertAllSuccess(outcome, CONTROL_CONTINGENCY_IDS);
    }

    /**
     * Reactive limits switching after contingencies losing buses.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testReactiveLimitsAfterBusLoss(String factoryName) {
        List<Contingency> contingencies = new ArrayList<>(createBusLossContingencies());
        contingencies.add(Contingency.line("L1-5-1"));
        contingencies.add(Contingency.line("T5-6-1"));
        Scenario scenario = ieee14Scenario(createIeee14WithReactiveLimits(), contingencies, p -> { });
        Outcome outcome = assertSameValuesWithAndWithoutPreservation(scenario, factoryName, false, Determinism.EXACT);
        assertAllSuccess(outcome, contingencies.stream().map(Contingency::getId).toArray(String[]::new));
    }

    // ---- islands, slack bus, non converging contingency, operator strategies

    private static void selectSlackBus(SensitivityAnalysisParameters parameters, SlackBusSelectionMode mode, String slackBusId) {
        // the IEEE 14 network has a slack terminal (bus 1), which would be read by default
        parameters.getLoadFlowParameters().setReadSlackBus(false);
        OpenLoadFlowParameters parametersExt = ext(parameters).setSlackBusSelectionMode(mode);
        if (slackBusId != null) {
            parametersExt.setSlackBusId(slackBusId);
        }
    }

    private static Stream<Arguments> factoriesAndSlackBuses() {
        return Stream.of("dense", SPARSE).flatMap(factory -> Stream.of(
                Arguments.of(factory, SlackBusSelectionMode.NAME, "VL1"),
                Arguments.of(factory, SlackBusSelectionMode.NAME, "VL4"),
                Arguments.of(factory, SlackBusSelectionMode.MOST_MESHED, null)));
    }

    /**
     * Contingencies creating islands without generation (buses 12, 13 and 14), with generation (bus 8, buses 7 and 8) and
     * losing the slack bus (bus 1 with 232 MW, bus 4), the slack bus being relocated. The loss of bus 4 is not included:
     * with KLU and the preservation, its sensitivities deviate by about 5e-6 from the ones without preservation (tracked
     * separately).
     */
    @ParameterizedTest(name = "{0} {1} {2}")
    @MethodSource("factoriesAndSlackBuses")
    void testIslandsAndSlackBusLoss(String factoryName, SlackBusSelectionMode mode, String slackBusId) {
        List<Contingency> contingencies = List.of(
                Contingency.line("L7-9-1"),
                busLoss("Bus1Loss", "L1-2-1", "L1-5-1"),
                Contingency.line("L2-5-1"),
                busLoss("Island1314", "L6-13-1", "L12-13-1", "L9-14-1"),
                Contingency.line("L4-5-1"),
                busLoss("Island78", "T4-7-1", "L7-9-1"),
                Contingency.line("L13-14-1"),
                busLoss("Bus12Loss", "L6-12-1", "L12-13-1"),
                busLoss("Bus8Loss", "L7-8-1"));
        Scenario scenario = ieee14Scenario(IeeeCdfNetworkFactory.create14(), contingencies, p -> selectSlackBus(p, mode, slackBusId));
        Outcome outcome = assertSameValuesWithAndWithoutPreservation(scenario, factoryName, true, Determinism.EXACT);
        assertAllSuccess(outcome, contingencies.stream().map(Contingency::getId).toArray(String[]::new));
    }

    /**
     * Mapped structures before and after a contingency that does not converge (the reactive limits make the loss of the
     * branch between buses 1 and 2 diverge): the failure does not alter next contingencies, statuses are the same with and
     * without preservation.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testNonConvergingContingencyBetweenMappedContingencies(String factoryName) {
        List<Contingency> contingencies = List.of(
                busLoss("Bus3Loss", "L2-3-1", "L3-4-1"),
                Contingency.line("L1-2-1"),
                busLoss("Island1314", "L6-13-1", "L12-13-1", "L9-14-1"),
                Contingency.line("L7-9-1"),
                busLoss("Bus12Loss", "L6-12-1", "L12-13-1"),
                busLoss("Bus1Loss", "L1-2-1", "L1-5-1"),
                Contingency.line("L2-5-1"),
                busLoss("Bus14Loss", "L13-14-1", "L9-14-1"));
        Scenario scenario = ieee14Scenario(createIeee14WithReactiveLimits(), contingencies, p -> { });
        Outcome outcome = assertSameValuesWithAndWithoutPreservation(scenario, factoryName, true, Determinism.EXACT);
        assertEquals(SensitivityAnalysisResult.Status.FAILURE, outcome.status("L1-2-1", null));
        assertAllSuccess(outcome, "Bus3Loss", "Island1314", "L7-9-1", "Bus12Loss", "L2-5-1", "Bus14Loss");
    }

    /**
     * Operator strategies losing buses by their actions after contingencies that already lost buses, several strategies for
     * one contingency, strategies after contingencies losing nothing.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testOperatorStrategiesAfterBusLosses(String factoryName) {
        List<Contingency> contingencies = List.of(
                Contingency.line("L2-5-1"),
                busLoss("Bus3Loss", "L2-3-1", "L3-4-1"),
                busLoss("Island1314", "L6-13-1", "L12-13-1", "L9-14-1"),
                Contingency.line("L4-5-1"),
                busLoss("Bus8Loss", "L7-8-1"));
        List<Action> actions = List.of(
                new TerminalsConnectionAction("open-L9-10", "L9-10-1", true),
                new TerminalsConnectionAction("open-L9-14", "L9-14-1", true),
                new TerminalsConnectionAction("open-L13-14", "L13-14-1", true),
                new TerminalsConnectionAction("open-L6-12", "L6-12-1", true),
                new TerminalsConnectionAction("open-L12-13", "L12-13-1", true),
                new TerminalsConnectionAction("open-L10-11", "L10-11-1", true));
        List<OperatorStrategy> operatorStrategies = List.of(
                strategy("plain-after-L2-5", "L2-5-1", "open-L9-10"),
                strategy("bus14-after-L2-5", "L2-5-1", "open-L9-14", "open-L13-14"),
                strategy("bus14-after-bus3", "Bus3Loss", "open-L9-14", "open-L13-14"),
                strategy("bus12-after-bus3", "Bus3Loss", "open-L6-12", "open-L12-13"),
                strategy("bus12-after-island", "Island1314", "open-L6-12"),
                strategy("bus10-after-bus8", "Bus8Loss", "open-L9-10", "open-L10-11"),
                strategy("bus14-after-L4-5", "L4-5-1", "open-L9-14", "open-L13-14"));
        Network network = createIeee14WithReactiveLimits();
        Scenario scenario = new Scenario(network, contingencies, operatorStrategies, actions, p -> { }, createIeee14Factors(network));
        Outcome outcome = assertSameValuesWithAndWithoutPreservation(scenario, factoryName, true, Determinism.EXACT);
        for (OperatorStrategy operatorStrategy : operatorStrategies) {
            assertEquals(SensitivityAnalysisResult.Status.SUCCESS, outcome.status(operatorStrategy.getContingencyContext().getContingencyId(), operatorStrategy.getId()),
                    operatorStrategy.getId());
        }
    }

    // ---- HVDC and three windings transformers

    /**
     * Branch flows and bus voltages per generator injection and target voltage, and per HVDC line active power setpoint, of a
     * network.
     */
    private static List<SensitivityFactor> createFactors(Network network) {
        List<SensitivityFactor> factors = new ArrayList<>();
        for (Generator generator : network.getGenerators()) {
            for (Branch<?> branch : network.getBranches()) {
                factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, branch.getId(),
                        SensitivityVariableType.INJECTION_ACTIVE_POWER, generator.getId(), false, ContingencyContext.all()));
            }
            for (Bus bus : network.getBusBreakerView().getBuses()) {
                factors.add(new SensitivityFactor(SensitivityFunctionType.BUS_VOLTAGE, bus.getId(),
                        SensitivityVariableType.BUS_TARGET_VOLTAGE, generator.getId(), false, ContingencyContext.all()));
            }
        }
        for (HvdcLine hvdcLine : network.getHvdcLines()) {
            for (Branch<?> branch : network.getBranches()) {
                factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, branch.getId(),
                        SensitivityVariableType.HVDC_LINE_ACTIVE_POWER, hvdcLine.getId(), false, ContingencyContext.all()));
            }
        }
        return factors;
    }

    /**
     * Every outage of a branch and the loss of every bus (all its branches), alternated. No outage of an HVDC line: the
     * sensitivities to an HVDC line setpoint of the contingencies simulated after an outage of the HVDC line are zero, in an
     * analysis with or without preservation (pre-existing behavior).
     */
    private static List<Contingency> createAutomaticContingencies(Network network) {
        List<Contingency> losses = new ArrayList<>();
        for (Bus bus : network.getBusBreakerView().getBuses()) {
            String[] branchIds = network.getBranchStream()
                    .filter(b -> isConnectedTo(b, bus))
                    .map(Branch::getId)
                    .toArray(String[]::new);
            if (branchIds.length > 0) {
                losses.add(busLoss("loss-" + bus.getId(), branchIds));
            }
        }
        List<Contingency> others = new ArrayList<>();
        network.getBranchStream().forEach(b -> others.add(new Contingency(b.getId(), new BranchContingency(b.getId()))));
        // alternate bus losses and plain outages
        List<Contingency> alternated = new ArrayList<>();
        for (int i = 0; i < Math.max(losses.size(), others.size()); i++) {
            if (i < losses.size()) {
                alternated.add(losses.get(i));
            }
            if (i < others.size()) {
                alternated.add(others.get(i));
            }
        }
        return alternated;
    }

    private static boolean isConnectedTo(Branch<?> branch, Bus bus) {
        Bus bus1 = branch.getTerminal1().getBusBreakerView().getBus();
        Bus bus2 = branch.getTerminal2().getBusBreakerView().getBus();
        return bus1 != null && bus1.getId().equals(bus.getId()) || bus2 != null && bus2.getId().equals(bus.getId());
    }

    private static Stream<Arguments> factoriesAndNetworks() {
        List<Arguments> networks = List.of(
                Arguments.of("vsc", (Supplier<Network>) HvdcNetworkFactory::createVsc, true),
                Arguments.of("lcc", (Supplier<Network>) HvdcNetworkFactory::createLcc, true),
                Arguments.of("hvdc in ac emulation", (Supplier<Network>) HvdcNetworkFactory::createWithHvdcInAcEmulation, true),
                Arguments.of("hvdc and transformer", (Supplier<Network>) HvdcNetworkFactory::createLinkedNetworkWithTransformer, true),
                Arguments.of("t3wt", (Supplier<Network>) VoltageControlNetworkFactory::createNetworkWithT3wt, false),
                Arguments.of("t3wt and t2wt", (Supplier<Network>) VoltageControlNetworkFactory::createNetworkWithT3wtAndT2wt, true));
        return networks.stream().flatMap(a -> Stream.of("dense", SPARSE).map(factory -> Arguments.of(factory, a.get()[0], a.get()[1], a.get()[2])));
    }

    /**
     * Networks with HVDC lines (VSC, LCC, AC emulation) and three windings transformers: all outages and bus losses give the
     * same statuses and values with and without preservation.
     */
    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("factoriesAndNetworks")
    void testHvdcAndThreeWindingsTransformerNetworks(String factoryName, String name, Supplier<Network> networkSupplier, boolean mapping) {
        Network network = networkSupplier.get();
        Scenario scenario = new Scenario(network, createAutomaticContingencies(network), List.of(), List.of(), p -> { }, createFactors(network));
        assertFalse(scenario.contingencies().isEmpty());
        assertSameValuesWithAndWithoutPreservation(scenario, factoryName, mapping, Determinism.TIGHT);
    }
}
