/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.sa;

import com.powsybl.action.Action;
import com.powsybl.action.TerminalsConnectionAction;
import com.powsybl.computation.ComputationManager;
import com.powsybl.contingency.BranchContingency;
import com.powsybl.contingency.Contingency;
import com.powsybl.contingency.ContingencyContext;
import com.powsybl.contingency.HvdcLineContingency;
import com.powsybl.contingency.ThreeWindingsTransformerContingency;
import com.powsybl.contingency.strategy.OperatorStrategy;
import com.powsybl.contingency.strategy.condition.TrueCondition;
import com.powsybl.contingency.violations.LimitViolation;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Branch;
import com.powsybl.iidm.network.Bus;
import com.powsybl.iidm.network.Network;
import com.powsybl.iidm.network.PhaseTapChanger;
import com.powsybl.iidm.network.TwoWindingsTransformer;
import com.powsybl.iidm.network.VoltageLevel;
import com.powsybl.iidm.network.extensions.SecondaryVoltageControlAdder;
import com.powsybl.iidm.network.regulation.RegulationMode;
import com.powsybl.loadflow.LoadFlow;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.OpenLoadFlowParameters;
import com.powsybl.openloadflow.ac.JacobianStructurePreservationTestUtil;
import com.powsybl.openloadflow.graph.EvenShiloachGraphDecrementalConnectivityFactory;
import com.powsybl.openloadflow.network.SlackBusSelectionMode;
import com.powsybl.openloadflow.test.CountingMatrixFactory;
import com.powsybl.openloadflow.test.networks.HvdcNetworkFactory;
import com.powsybl.openloadflow.test.networks.VoltageControlNetworkFactory;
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
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ForkJoinPool;
import java.util.function.Consumer;
import java.util.function.Function;
import java.util.function.Supplier;
import java.util.function.ToIntFunction;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Scenarios complementing {@link OpenSecurityAnalysisJacobianStructurePreservationTest} for the preservation of the AC
 * Jacobian matrix structure in security analyses: outer loops solving with the Jacobian matrix (secondary voltage control,
 * incremental transformer and shunt voltage controls, incremental phase shifter control) after contingencies losing buses,
 * reactive limits switching after a bus loss, operator strategies losing buses after a contingency that lost buses,
 * islands with and without generation, loss of the slack bus, a contingency that does not converge between contingencies
 * with a mapped structure, and networks with HVDC lines and three windings transformers.
 *
 * <p>Every scenario is run with and without the preservation, with dense and sparse (KLU) LU decompositions: statuses
 * must be the same and results equal within rounding tolerances (a mapped structure is solved with another pivot
 * sequence), and the number of LU factorizations must be the same (same Newton-Raphson iterations and same outer loop
 * decisions), with fewer full decompositions when the scenario maps structures. With the preservation, results of a
 * contingency must not depend on the contingencies simulated before it: same results exactly for each contingency
 * alone, in the reverse order and on several threads.</p>
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class OpenSecurityAnalysisJacobianStructurePreservationScenariosTest {

    private static final String SPARSE = "sparse";

    // Tolerances of the comparison with the analysis without preservation: 1e-6 pu, 1e-6 rad, 1e-4 MW (100 times below the
    // default Newton-Raphson stopping criterion, a mismatch of 1e-4 pu or 0.01 MW per equation) and 1e-3 A for currents
    // (same relative precision as flows):
    // a mapped structure only changes the Newton-Raphson steps by rounding errors (about 1e-13 relative on these
    // networks), far below the stopping criteria, as long as outer loops take the same decisions (checked through the
    // number of LU factorizations). Voltages in pu of the nominal voltage, angles in degrees.
    private static final double V_TOLERANCE = 1e-6;
    private static final double ANGLE_TOLERANCE = Math.toDegrees(1e-6);
    private static final double POWER_TOLERANCE = 1e-4;
    private static final double CURRENT_TOLERANCE = 1e-3;

    /**
     * A security analysis to run: network, contingencies, operator strategies and actions, and the customization of the
     * security analysis parameters.
     */
    private record Scenario(Network network, List<Contingency> contingencies, List<OperatorStrategy> operatorStrategies,
                            List<Action> actions, Consumer<SecurityAnalysisParameters> parametersCustomizer) {

        Scenario(Network network, List<Contingency> contingencies) {
            this(network, contingencies, List.of(), List.of(), p -> { });
        }

        Scenario(Network network, List<Contingency> contingencies, Consumer<SecurityAnalysisParameters> parametersCustomizer) {
            this(network, contingencies, List.of(), List.of(), parametersCustomizer);
        }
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

    private static OpenLoadFlowParameters ext(SecurityAnalysisParameters parameters) {
        return OpenLoadFlowParameters.create(parameters.getLoadFlowParameters());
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
     * Contingencies of IEEE 14 losing buses (3, 8 behind L7-8-1 which also loses its generator, 12, 13 and 14 together),
     * interleaved with outages of meshed branches.
     */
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

    private static SecurityAnalysisResult run(Scenario scenario, List<Contingency> contingencies, MatrixFactory matrixFactory, int threadCount,
                                              boolean preserveJacobianStructure) {
        SecurityAnalysisParameters parameters = new SecurityAnalysisParameters();
        parameters.addExtension(OpenSecurityAnalysisParameters.class, new OpenSecurityAnalysisParameters().setThreadCount(threadCount));
        scenario.parametersCustomizer().accept(parameters);
        Network network = scenario.network();
        Set<String> contingencyIds = contingencies.stream().map(Contingency::getId).collect(Collectors.toSet());
        // operator strategies of the simulated contingencies only
        List<OperatorStrategy> operatorStrategies = scenario.operatorStrategies().stream()
                .filter(os -> contingencyIds.contains(os.getContingencyContext().getContingencyId()))
                .toList();
        Set<String> branchIds = new HashSet<>();
        network.getBranchStream().forEach(b -> branchIds.add(b.getId()));
        Set<String> voltageLevelIds = network.getVoltageLevelStream().map(VoltageLevel::getId).collect(Collectors.toSet());
        ComputationManager computationManager = Mockito.mock(ComputationManager.class);
        Mockito.when(computationManager.getExecutor()).thenReturn(ForkJoinPool.commonPool());
        SecurityAnalysisRunParameters runParameters = new SecurityAnalysisRunParameters()
                .setComputationManager(computationManager)
                .setSecurityAnalysisParameters(parameters)
                .setOperatorStrategies(operatorStrategies)
                .setActions(scenario.actions())
                .setMonitors(List.of(new StateMonitor(ContingencyContext.all(), branchIds, voltageLevelIds, Collections.emptySet())));
        JacobianStructurePreservationTestUtil.setPreserveJacobianStructure(parameters.getLoadFlowParameters(), preserveJacobianStructure);
        // the natural pairing explicitly enabled: in AUTO mode, it would depend on the matrix factory class, which differs
        // between the counting runs (CountingMatrixFactory, wrapping a dense factory) and the other ones (DenseMatrixFactory),
        // whose results are compared exactly
        parameters.getLoadFlowParameters().getExtension(OpenLoadFlowParameters.class)
                .setJacobianNaturalPairing(OpenLoadFlowParameters.JacobianNaturalPairingMode.ENABLED);
        return new OpenSecurityAnalysisProvider(matrixFactory, new EvenShiloachGraphDecrementalConnectivityFactory<>())
                .run(network, network.getVariantManager().getWorkingVariantId(), n -> contingencies, runParameters)
                .join()
                .getResult();
    }

    private record Tolerances(double v, double angle, double power, double current) {

        private static final Tolerances EXACT = new Tolerances(0, 0, 0, 0);

        /**
         * Rounding errors of a few ulps (1e-16 relative) amplified by the conditioning of the networks, for results that
         * the analysis without preservation itself does not reproduce exactly from one run to the other (HVDC lines).
         */
        private static final Tolerances TIGHT = new Tolerances(1e-12, Math.toDegrees(1e-12), 1e-9, 1e-9);

        private static final Tolerances ROUNDING = new Tolerances(V_TOLERANCE, ANGLE_TOLERANCE, POWER_TOLERANCE, CURRENT_TOLERANCE);
    }

    private static void assertCloseNetworkResults(Network network, NetworkResult expected, NetworkResult actual, Tolerances tolerances, String context) {
        assertEquals(expected.getBusResults().size(), actual.getBusResults().size(), context);
        for (BusResult expectedBus : expected.getBusResults()) {
            BusResult actualBus = actual.getBusResult(expectedBus.getBusId());
            assertNotNull(actualBus, context + " " + expectedBus.getBusId());
            double nominalV = network.getVoltageLevel(expectedBus.getVoltageLevelId()).getNominalV();
            assertEquals(expectedBus.getV(), actualBus.getV(), tolerances.v() * nominalV, context + " " + expectedBus.getBusId());
            assertEquals(expectedBus.getAngle(), actualBus.getAngle(), tolerances.angle(), context + " " + expectedBus.getBusId());
        }
        assertEquals(expected.getBranchResults().size(), actual.getBranchResults().size(), context);
        for (BranchResult expectedBranch : expected.getBranchResults()) {
            BranchResult actualBranch = actual.getBranchResult(expectedBranch.getBranchId());
            assertNotNull(actualBranch, context + " " + expectedBranch.getBranchId());
            String message = context + " " + expectedBranch.getBranchId();
            assertEquals(expectedBranch.getP1(), actualBranch.getP1(), tolerances.power(), message);
            assertEquals(expectedBranch.getQ1(), actualBranch.getQ1(), tolerances.power(), message);
            assertEquals(expectedBranch.getI1(), actualBranch.getI1(), tolerances.current(), message);
            assertEquals(expectedBranch.getP2(), actualBranch.getP2(), tolerances.power(), message);
            assertEquals(expectedBranch.getQ2(), actualBranch.getQ2(), tolerances.power(), message);
            assertEquals(expectedBranch.getI2(), actualBranch.getI2(), tolerances.current(), message);
        }
    }

    private static void assertCloseViolations(List<LimitViolation> expected, List<LimitViolation> actual, Tolerances tolerances, String context) {
        assertEquals(expected.size(), actual.size(), context);
        for (int i = 0; i < expected.size(); i++) {
            assertEquals(expected.get(i).getSubjectId(), actual.get(i).getSubjectId(), context);
            assertEquals(expected.get(i).getLimitType(), actual.get(i).getLimitType(), context);
            assertEquals(expected.get(i).getValue(), actual.get(i).getValue(), Math.max(tolerances.power(), tolerances.current()), context);
        }
    }

    /**
     * Compares the pre contingency, post contingency and operator strategy results of {@code actual} with the ones of
     * {@code expected}, which may contain more contingencies: same statuses, same violations, values within the tolerances.
     */
    private static void assertCloseResults(Network network, SecurityAnalysisResult expected, SecurityAnalysisResult actual, Tolerances tolerances) {
        assertEquals(expected.getPreContingencyResult().getStatus(), actual.getPreContingencyResult().getStatus());
        assertCloseNetworkResults(network, expected.getPreContingencyResult().getNetworkResult(), actual.getPreContingencyResult().getNetworkResult(),
                tolerances, "pre-contingency");
        Map<String, PostContingencyResult> expectedById = expected.getPostContingencyResults().stream()
                .collect(Collectors.toMap(r -> r.getContingency().getId(), Function.identity()));
        assertFalse(actual.getPostContingencyResults().isEmpty());
        for (PostContingencyResult actualResult : actual.getPostContingencyResults()) {
            String id = actualResult.getContingency().getId();
            PostContingencyResult expectedResult = expectedById.get(id);
            assertNotNull(expectedResult, id);
            assertEquals(expectedResult.getStatus(), actualResult.getStatus(), id);
            assertCloseNetworkResults(network, expectedResult.getNetworkResult(), actualResult.getNetworkResult(), tolerances, id);
            assertCloseViolations(expectedResult.getLimitViolationsResult().getLimitViolations(), actualResult.getLimitViolationsResult().getLimitViolations(),
                    tolerances, id);
        }
        Map<String, OperatorStrategyResult> expectedStrategiesById = expected.getOperatorStrategyResults().stream()
                .collect(Collectors.toMap(r -> r.getOperatorStrategy().getId(), Function.identity()));
        for (OperatorStrategyResult actualResult : actual.getOperatorStrategyResults()) {
            String id = actualResult.getOperatorStrategy().getId();
            OperatorStrategyResult expectedResult = expectedStrategiesById.get(id);
            assertNotNull(expectedResult, id);
            assertEquals(expectedResult.getStatus(), actualResult.getStatus(), id);
            assertCloseNetworkResults(network, expectedResult.getNetworkResult(), actualResult.getNetworkResult(), tolerances, id);
            assertCloseViolations(expectedResult.getLimitViolationsResult().getLimitViolations(), actualResult.getLimitViolationsResult().getLimitViolations(),
                    tolerances, id);
        }
    }

    /**
     * What results with preservation must satisfy for a contingency simulated alone, in the reverse order or on several threads.
     */
    private enum Determinism {
        /** Exactly the results of the whole analysis: they depend only on the base case structure. */
        EXACT,
        /** The results of the whole analysis up to a few ulps, as the analysis without preservation. */
        TIGHT,
        /** The results of the analysis without preservation for the same contingencies in the same order, within rounding. */
        FOLLOWS_WITHOUT_PRESERVATION
    }

    /**
     * LU operation counts of a one thread run.
     */
    private record Counts(int decompositions, int updatesWithoutPivotReuse, int updatesWithPivotReuse) {

        int factorizations() {
            return decompositions + updatesWithoutPivotReuse + updatesWithPivotReuse;
        }

        static Counts of(CountingMatrixFactory factory) {
            return new Counts(factory.getDecompositions(), factory.getUpdatesWithoutPivotReuse(), factory.getUpdatesWithPivotReuse());
        }
    }

    /**
     * Outcome of {@link #assertSameResultsWithAndWithoutPreservation}: the result with the preservation and the LU
     * operation counts of the runs with and without it.
     */
    private record Outcome(SecurityAnalysisResult result, Counts withoutPreservation, Counts withPreservation) {

        PostContingencyResult postContingencyResult(String contingencyId) {
            return result.getPostContingencyResults().stream()
                    .filter(r -> r.getContingency().getId().equals(contingencyId))
                    .findFirst().orElseThrow();
        }

        OperatorStrategyResult operatorStrategyResult(String operatorStrategyId) {
            return result.getOperatorStrategyResults().stream()
                    .filter(r -> r.getOperatorStrategy().getId().equals(operatorStrategyId))
                    .findFirst().orElseThrow();
        }
    }

    /**
     * Runs the scenario with and without preservation (1 and 3 threads) and checks that statuses are the same and results
     * equal within rounding tolerances, that the number of LU factorizations is the same (same iterations and outer loop
     * decisions) and the number of full decompositions not higher, then checks that results with the preservation do
     * not depend on the contingencies simulated before: each contingency alone, reverse order and 3 threads give exactly
     * the same results.
     *
     * @param mapping     whether the scenario must save full decompositions
     * @param determinism what results with preservation must satisfy for the contingencies alone, in another order or in 3
     *                    threads: the analysis without preservation depends on the contingencies simulated before in a few
     *                    cases (secondary voltage control: stopping criteria of the outer loop, HVDC lines: 1 ulp)
     */
    private static Outcome assertSameResultsWithAndWithoutPreservation(Scenario scenario, String factoryName, boolean mapping, Determinism determinism) {
        Network network = scenario.network();
        List<Contingency> contingencies = scenario.contingencies();
        CountingMatrixFactory withoutPreservationFactory = new CountingMatrixFactory(createMatrixFactory(factoryName));
        SecurityAnalysisResult withoutPreservation = run(scenario, contingencies, withoutPreservationFactory, 1, false);
        CountingMatrixFactory withPreservationFactory = new CountingMatrixFactory(createMatrixFactory(factoryName));
        SecurityAnalysisResult result = run(scenario, contingencies, withPreservationFactory, 1, true);
        assertEquals(contingencies.size(), result.getPostContingencyResults().size());
        assertEquals(withoutPreservation.getOperatorStrategyResults().size(), result.getOperatorStrategyResults().size());
        assertCloseResults(network, withoutPreservation, result, Tolerances.ROUNDING);

        Counts withoutPreservationCounts = Counts.of(withoutPreservationFactory);
        Counts withPreservationCounts = Counts.of(withPreservationFactory);
        assertEquals(withoutPreservationCounts.factorizations(), withPreservationCounts.factorizations(), "LU factorizations");
        assertTrue(withPreservationCounts.decompositions() <= withoutPreservationCounts.decompositions(), "full decompositions");
        if (mapping) {
            assertTrue(withPreservationCounts.decompositions() < withoutPreservationCounts.decompositions(),
                    withPreservationCounts.decompositions() + " full decompositions instead of " + withoutPreservationCounts.decompositions());
        }
        assertEquals(withPreservationCounts.decompositions(), withPreservationFactory.getCloses());

        // the same partition of the contingencies in 3 threads, with and without preservation: results of the analysis without
        // preservation may depend on the contingencies simulated before in the same thread (outer loops stopping on
        // criteria looser than the Newton-Raphson one), but not to the extent of changing statuses or decisions
        SecurityAnalysisResult withoutPreservationThreeThreads = run(scenario, contingencies, createMatrixFactory(factoryName), 3, false);
        SecurityAnalysisResult threeThreadsResult = run(scenario, contingencies, createMatrixFactory(factoryName), 3, true);
        assertEquals(contingencies.size(), threeThreadsResult.getPostContingencyResults().size());
        assertCloseResults(network, withoutPreservationThreeThreads, threeThreadsResult, Tolerances.ROUNDING);

        List<Contingency> reversed = new ArrayList<>(contingencies);
        Collections.reverse(reversed);
        if (determinism == Determinism.FOLLOWS_WITHOUT_PRESERVATION) {
            // the analysis without preservation is itself sensitive to the contingencies simulated before: the analysis with
            // preservation must follow it, each contingency alone and in the reverse order
            for (Contingency contingency : contingencies) {
                assertCloseResults(network, run(scenario, List.of(contingency), createMatrixFactory(factoryName), 1, false),
                        run(scenario, List.of(contingency), createMatrixFactory(factoryName), 1, true), Tolerances.ROUNDING);
            }
            assertCloseResults(network, run(scenario, reversed, createMatrixFactory(factoryName), 1, false),
                    run(scenario, reversed, createMatrixFactory(factoryName), 1, true), Tolerances.ROUNDING);
        } else {
            // results of a contingency depend only on the base case structure (the reference one)
            Tolerances tolerances = determinism == Determinism.EXACT ? Tolerances.EXACT : Tolerances.TIGHT;
            for (Contingency contingency : contingencies) {
                assertCloseResults(network, result, run(scenario, List.of(contingency), createMatrixFactory(factoryName), 1, true), tolerances);
            }
            SecurityAnalysisResult reversedResult = run(scenario, reversed, createMatrixFactory(factoryName), 1, true);
            assertEquals(contingencies.size(), reversedResult.getPostContingencyResults().size());
            assertCloseResults(network, result, reversedResult, tolerances);
            assertCloseResults(network, result, threeThreadsResult, tolerances);
        }
        return new Outcome(result, withoutPreservationCounts, withPreservationCounts);
    }

    /**
     * Checks on a load flow of the base case, in a temporary variant, that the control of the scenario acts: the tap or
     * section of the controlled equipment is not the initial one.
     */
    private static void assertControlActs(Scenario scenario, ToIntFunction<Network> solvedPosition, int initialPosition) {
        Network network = scenario.network();
        String workingVariantId = network.getVariantManager().getWorkingVariantId();
        network.getVariantManager().cloneVariant(workingVariantId, "control-check");
        try {
            network.getVariantManager().setWorkingVariant("control-check");
            SecurityAnalysisParameters parameters = new SecurityAnalysisParameters();
            scenario.parametersCustomizer().accept(parameters);
            assertTrue(LoadFlow.find().run(network, parameters.getLoadFlowParameters()).isFullyConverged());
            assertNotEquals(initialPosition, solvedPosition.applyAsInt(network));
        } finally {
            network.getVariantManager().setWorkingVariant(workingVariantId);
            network.getVariantManager().removeVariant("control-check");
        }
    }

    private static void assertAllConverged(Outcome outcome, String... contingencyIds) {
        for (String id : contingencyIds) {
            assertEquals(PostContingencyComputationStatus.CONVERGED, outcome.postContingencyResult(id).getStatus(), id);
        }
    }

    // ---- secondary voltage control

    private static Network createIeee14WithSecondaryVoltageControl() {
        Network network = IeeeCdfNetworkFactory.create14();
        // adjust reactive limit to avoid generators to be at limit
        network.getGenerator("B8-G").newMinMaxReactiveLimits().setMinQ(-6).setMaxQ(200).add();
        network.newExtension(SecondaryVoltageControlAdder.class)
                .newControlZone()
                .withName("z1")
                .newPilotPoint().withTargetV(13).withBusbarSectionsOrBusesIds(List.of("B10")).add()
                .newControlUnit().withId("B6-G").add()
                .newControlUnit().withId("B8-G").add()
                .add()
                .add();
        return network;
    }

    private static void enableSecondaryVoltageControl(SecurityAnalysisParameters parameters) {
        parameters.getLoadFlowParameters().setUseReactiveLimits(false);
        ext(parameters).setSecondaryVoltageControl(true).setMaxPlausibleTargetVoltage(1.6);
    }

    /**
     * The secondary voltage control outer loop solves with the Jacobian matrix (sensitivity of the pilot point voltage to
     * the generator targets) after contingencies losing buses outside and inside the zone (bus 8 holds a control unit, bus 10
     * the pilot point), mapped or not.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testSecondaryVoltageControl(String factoryName) {
        List<Contingency> contingencies = List.of(
                Contingency.line("L2-5-1"),
                busLoss("Bus3Loss", "L2-3-1", "L3-4-1"),
                Contingency.line("L4-5-1"),
                busLoss("Bus8Loss", "L7-8-1"),
                busLoss("Bus10Loss", "L9-10-1", "L10-11-1"),
                Contingency.line("L6-11-1"));
        Scenario scenario = new Scenario(createIeee14WithSecondaryVoltageControl(), contingencies, OpenSecurityAnalysisJacobianStructurePreservationScenariosTest::enableSecondaryVoltageControl);
        Outcome outcome = assertSameResultsWithAndWithoutPreservation(scenario, factoryName, true, Determinism.FOLLOWS_WITHOUT_PRESERVATION);
        assertAllConverged(outcome, "L2-5-1", "Bus3Loss", "L4-5-1", "Bus8Loss", "Bus10Loss", "L6-11-1");
    }

    // ---- transformer, shunt and phase shifter controls

    /**
     * IEEE 14 with a ratio tap changer on the transformer between buses 4 and 9 regulating the voltage of bus 9 (12.67 kV
     * in the base case) to 12.0 kV.
     */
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

    private static Network createIeee14WithTransformerVoltageControl() {
        Network network = IeeeCdfNetworkFactory.create14();
        addTransformerVoltageControl(network);
        return network;
    }

    private static void enableTransformerVoltageControl(SecurityAnalysisParameters parameters,
                                                        OpenLoadFlowParameters.TransformerVoltageControlMode mode) {
        parameters.getLoadFlowParameters().setTransformerVoltageControlOn(true);
        ext(parameters).setTransformerVoltageControlMode(mode);
    }

    /**
     * IEEE 14 with a shunt compensator at bus 14 with 3 sections (2.9, 5.8 and 8.6 MVar at 12 kV) regulating the bus voltage
     * (12.43 kV in the base case) to 12.7 kV.
     */
    private static void addShuntVoltageControl(Network network) {
        VoltageLevel vl14 = network.getVoltageLevel("VL14");
        vl14.newShuntCompensator()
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

    private static Network createIeee14WithShuntVoltageControl() {
        Network network = IeeeCdfNetworkFactory.create14();
        addShuntVoltageControl(network);
        return network;
    }

    private static void enableShuntVoltageControl(SecurityAnalysisParameters parameters) {
        parameters.getLoadFlowParameters().setShuntCompensatorVoltageControlOn(true);
        ext(parameters).setShuntVoltageControlMode(OpenLoadFlowParameters.ShuntVoltageControlMode.INCREMENTAL_VOLTAGE_CONTROL);
    }

    /**
     * IEEE 14 with a phase tap changer on the transformer between buses 4 and 7 controlling its active power flow (28 MW in
     * the base case) to 20 MW.
     */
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

    private static Network createIeee14WithPhaseShifter() {
        Network network = IeeeCdfNetworkFactory.create14();
        addPhaseShifter(network);
        return network;
    }

    private static void enablePhaseControl(SecurityAnalysisParameters parameters) {
        parameters.getLoadFlowParameters().setPhaseShifterRegulationOn(true);
        ext(parameters).setPhaseShifterControlMode(OpenLoadFlowParameters.PhaseShifterControlMode.INCREMENTAL);
    }

    /**
     * Contingencies losing buses, with the controlled equipment kept (buses 3, 12, 8) and lost (bus 14 and islands, the
     * shunt, the controlled bus 9 and the transformers).
     */
    private static List<Contingency> createControlContingencies() {
        return List.of(
                Contingency.line("L2-5-1"),
                busLoss("Bus3Loss", "L2-3-1", "L3-4-1"),
                Contingency.line("L4-5-1"),
                busLoss("Bus12Loss", "L6-12-1", "L12-13-1"),
                busLoss("Bus14Loss", "L13-14-1", "L9-14-1"),
                Contingency.line("L9-10-1"),
                busLoss("Island1314", "L6-13-1", "L12-13-1", "L9-14-1"),
                busLoss("Bus8Loss", "L7-8-1"),
                busLoss("Bus9Loss", "L7-9-1", "L9-10-1", "L9-14-1", "T4-9-1"),
                Contingency.line("L6-11-1"),
                busLoss("Island78", "T4-7-1", "L7-9-1"));
    }

    private static Stream<Arguments> factoriesAndTransformerModes() {
        return Stream.of(
                Arguments.of("dense", OpenLoadFlowParameters.TransformerVoltageControlMode.INCREMENTAL_VOLTAGE_CONTROL),
                Arguments.of(SPARSE, OpenLoadFlowParameters.TransformerVoltageControlMode.INCREMENTAL_VOLTAGE_CONTROL),
                Arguments.of("dense", OpenLoadFlowParameters.TransformerVoltageControlMode.WITH_GENERATOR_VOLTAGE_CONTROL),
                Arguments.of(SPARSE, OpenLoadFlowParameters.TransformerVoltageControlMode.WITH_GENERATOR_VOLTAGE_CONTROL));
    }

    /**
     * Transformer voltage control, as an outer loop solving with the Jacobian matrix (incremental) or as equations of the
     * Newton-Raphson system (with the generator voltage controls), after bus losses mapped or not.
     */
    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("factoriesAndTransformerModes")
    void testTransformerVoltageControl(String factoryName, OpenLoadFlowParameters.TransformerVoltageControlMode mode) {
        Scenario scenario = new Scenario(createIeee14WithTransformerVoltageControl(), createControlContingencies(), p -> enableTransformerVoltageControl(p, mode));
        assertControlActs(scenario, n -> n.getTwoWindingsTransformer("T4-9-1").getRatioTapChanger().getSolvedTapPosition(), 2);
        Outcome outcome = assertSameResultsWithAndWithoutPreservation(scenario, factoryName, true, Determinism.EXACT);
        assertAllConverged(outcome, "L2-5-1", "Bus3Loss", "L4-5-1", "Bus12Loss", "Bus14Loss", "Island1314", "Bus8Loss", "Bus9Loss", "L6-11-1", "Island78");
    }

    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testShuntVoltageControl(String factoryName) {
        Scenario scenario = new Scenario(createIeee14WithShuntVoltageControl(), createControlContingencies(),
                OpenSecurityAnalysisJacobianStructurePreservationScenariosTest::enableShuntVoltageControl);
        assertControlActs(scenario, n -> n.getShuntCompensator("B14-SH").getSolvedSectionCount(), 0);
        Outcome outcome = assertSameResultsWithAndWithoutPreservation(scenario, factoryName, true, Determinism.EXACT);
        assertAllConverged(outcome, "L2-5-1", "Bus3Loss", "L4-5-1", "Bus12Loss", "Bus14Loss", "Island1314", "Bus8Loss", "Bus9Loss", "L6-11-1", "Island78");
    }

    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testPhaseShifterControl(String factoryName) {
        Scenario scenario = new Scenario(createIeee14WithPhaseShifter(), createControlContingencies(),
                OpenSecurityAnalysisJacobianStructurePreservationScenariosTest::enablePhaseControl);
        assertControlActs(scenario, n -> n.getTwoWindingsTransformer("T4-7-1").getPhaseTapChanger().getSolvedTapPosition(), 2);
        Outcome outcome = assertSameResultsWithAndWithoutPreservation(scenario, factoryName, true, Determinism.EXACT);
        assertAllConverged(outcome, "L2-5-1", "Bus3Loss", "L4-5-1", "Bus12Loss", "Bus14Loss", "Island1314", "Bus8Loss", "Bus9Loss", "L6-11-1", "Island78");
    }

    /**
     * Reactive limits switching after contingencies losing buses (generators switch to PQ in the base case and after
     * contingencies, which adds equations: the structure of those contingencies cannot be mapped), generator of bus 8
     * and generators with reactive limits lost with their bus, with the default (STANDARD like) outer loops.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testReactiveLimitsAfterBusLoss(String factoryName) {
        List<Contingency> contingencies = new ArrayList<>(createBusLossContingencies());
        contingencies.add(busLoss("Bus2Loss", "L1-2-1", "L2-3-1", "L2-4-1", "L2-5-1"));
        contingencies.add(Contingency.line("L1-5-1"));
        contingencies.add(Contingency.line("T5-6-1"));
        Scenario scenario = new Scenario(createIeee14WithReactiveLimits(), contingencies);
        Outcome outcome = assertSameResultsWithAndWithoutPreservation(scenario, factoryName, false, Determinism.EXACT);
        assertAllConverged(outcome, contingencies.stream().map(Contingency::getId).filter(id -> !"Bus2Loss".equals(id)).toArray(String[]::new));
    }

    /**
     * All the controls, reactive limits and the default outer loops (distributed slack) together, as in a STANDARD like
     * parameter set: bus losses keep or lose the controlled equipment.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testAllControlsTogether(String factoryName) {
        Network network = createIeee14WithReactiveLimits();
        addTransformerVoltageControl(network);
        addShuntVoltageControl(network);
        addPhaseShifter(network);
        Scenario scenario = new Scenario(network, createControlContingencies(), p -> {
            enableTransformerVoltageControl(p, OpenLoadFlowParameters.TransformerVoltageControlMode.INCREMENTAL_VOLTAGE_CONTROL);
            enableShuntVoltageControl(p);
            enablePhaseControl(p);
        });
        Outcome outcome = assertSameResultsWithAndWithoutPreservation(scenario, factoryName, false, Determinism.EXACT);
        assertAllConverged(outcome, "L2-5-1", "Bus3Loss", "L4-5-1", "Bus12Loss", "Bus14Loss", "Island1314", "Bus8Loss", "Bus9Loss", "L6-11-1", "Island78");
    }

    private static void selectSlackBus(SecurityAnalysisParameters parameters, SlackBusSelectionMode mode, String slackBusId) {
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
     * Contingencies creating islands without generation (buses 12 and 13 and 14), with generation (bus 8 with its generator, buses
     * 7 and 8, bus 2 with 40 MW) and losing the slack bus (bus 1 with 232 MW, bus 4), the slack bus being relocated, mixed with outages of meshed
     * branches.
     */
    @ParameterizedTest(name = "{0} {1} {2}")
    @MethodSource("factoriesAndSlackBuses")
    void testIslandsAndSlackBusLoss(String factoryName, SlackBusSelectionMode mode, String slackBusId) {
        List<Contingency> contingencies = List.of(
                Contingency.line("L7-9-1"),
                busLoss("Bus1Loss", "L1-2-1", "L1-5-1"),
                Contingency.line("L2-5-1"),
                busLoss("Island1314", "L6-13-1", "L12-13-1", "L9-14-1"),
                busLoss("Bus2Loss", "L1-2-1", "L2-3-1", "L2-4-1", "L2-5-1"),
                Contingency.line("L4-5-1"),
                busLoss("Island78", "T4-7-1", "L7-9-1"),
                busLoss("Bus4Loss", "L2-4-1", "L3-4-1", "L4-5-1", "T4-7-1", "T4-9-1"),
                Contingency.line("L13-14-1"),
                busLoss("Bus12Loss", "L6-12-1", "L12-13-1"),
                busLoss("Bus8Loss", "L7-8-1"));
        Scenario scenario = new Scenario(IeeeCdfNetworkFactory.create14(), contingencies, p -> selectSlackBus(p, mode, slackBusId));
        Outcome outcome = assertSameResultsWithAndWithoutPreservation(scenario, factoryName, true, Determinism.EXACT);
        // the loss of bus 2 and its generation does not converge: same status with and without preservation, nothing else expected
        assertAllConverged(outcome, contingencies.stream().map(Contingency::getId).filter(id -> !"Bus2Loss".equals(id)).toArray(String[]::new));
    }

    /**
     * Mapped structures before and after a contingency that does not converge (the reactive limits make the loss of the
     * branch between buses 1 and 2 diverge): the failure does not alter next contingencies, and the statuses are the same
     * with and without preservation.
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
        Scenario scenario = new Scenario(createIeee14WithReactiveLimits(), contingencies);
        Outcome outcome = assertSameResultsWithAndWithoutPreservation(scenario, factoryName, true, Determinism.EXACT);
        assertEquals(PostContingencyComputationStatus.MAX_ITERATION_REACHED, outcome.postContingencyResult("L1-2-1").getStatus());
        assertAllConverged(outcome, "Bus3Loss", "Island1314", "L7-9-1", "Bus12Loss", "L2-5-1", "Bus14Loss");
    }

    private static List<Action> createActions() {
        return List.of(
                new TerminalsConnectionAction("open-L9-10", "L9-10-1", true),
                new TerminalsConnectionAction("open-L9-14", "L9-14-1", true),
                new TerminalsConnectionAction("open-L13-14", "L13-14-1", true),
                new TerminalsConnectionAction("open-L6-12", "L6-12-1", true),
                new TerminalsConnectionAction("open-L12-13", "L12-13-1", true),
                new TerminalsConnectionAction("open-L10-11", "L10-11-1", true));
    }

    /**
     * Operator strategies losing buses by their actions after contingencies that already lost buses (bus 3, buses 13 and 14,
     * bus 8), several strategies for one contingency (the state is restored between them) and strategies after
     * contingencies losing nothing.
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
        List<OperatorStrategy> operatorStrategies = List.of(
                strategy("plain-after-L2-5", "L2-5-1", "open-L9-10"),
                strategy("bus14-after-L2-5", "L2-5-1", "open-L9-14", "open-L13-14"),
                strategy("bus14-after-bus3", "Bus3Loss", "open-L9-14", "open-L13-14"),
                strategy("bus12-after-bus3", "Bus3Loss", "open-L6-12", "open-L12-13"),
                strategy("bus12-after-island", "Island1314", "open-L6-12"),
                strategy("bus10-after-bus8", "Bus8Loss", "open-L9-10", "open-L10-11"),
                strategy("bus14-after-L4-5", "L4-5-1", "open-L9-14", "open-L13-14"));
        Scenario scenario = new Scenario(createIeee14WithReactiveLimits(), contingencies, operatorStrategies, createActions(), p -> { });
        Outcome outcome = assertSameResultsWithAndWithoutPreservation(scenario, factoryName, true, Determinism.EXACT);
        assertEquals(operatorStrategies.size(), outcome.result().getOperatorStrategyResults().size());
        for (OperatorStrategy operatorStrategy : operatorStrategies) {
            assertEquals(PostContingencyComputationStatus.CONVERGED, outcome.operatorStrategyResult(operatorStrategy.getId()).getStatus(), operatorStrategy.getId());
        }
    }

    /**
     * Every outage of a branch, of a three windings transformer and of an HVDC line, and the loss of every bus (all its
     * branches), of a network.
     */
    private static List<Contingency> createAutomaticContingencies(Network network) {
        List<Contingency> contingencies = new ArrayList<>();
        for (Bus bus : network.getBusBreakerView().getBuses()) {
            List<String> branchIds = network.getBranchStream()
                    .filter(b -> isConnectedTo(b, bus))
                    .map(Branch::getId)
                    .toList();
            if (!branchIds.isEmpty()) {
                contingencies.add(busLoss("loss-" + bus.getId(), branchIds.toArray(String[]::new)));
            }
        }
        network.getBranchStream().forEach(b -> contingencies.add(new Contingency(b.getId(), new BranchContingency(b.getId()))));
        network.getHvdcLineStream().forEach(h -> contingencies.add(new Contingency(h.getId(), new HvdcLineContingency(h.getId()))));
        network.getThreeWindingsTransformerStream().forEach(t -> contingencies.add(new Contingency(t.getId(), new ThreeWindingsTransformerContingency(t.getId()))));
        // alternate bus losses and plain outages
        List<Contingency> alternated = new ArrayList<>();
        List<Contingency> losses = contingencies.stream().filter(c -> c.getId().startsWith("loss-")).toList();
        List<Contingency> others = contingencies.stream().filter(c -> !c.getId().startsWith("loss-")).toList();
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
                Arguments.of("vsc", (Supplier<Network>) HvdcNetworkFactory::createVsc),
                Arguments.of("lcc", (Supplier<Network>) HvdcNetworkFactory::createLcc),
                Arguments.of("hvdc in ac emulation", (Supplier<Network>) HvdcNetworkFactory::createWithHvdcInAcEmulation),
                Arguments.of("hvdc in ac emulation, symmetric", (Supplier<Network>) HvdcNetworkFactory::createHvdcInAcEmulationInSymetricNetwork),
                Arguments.of("hvdc and transformer", (Supplier<Network>) HvdcNetworkFactory::createLinkedNetworkWithTransformer),
                Arguments.of("lcc with generators", (Supplier<Network>) HvdcNetworkFactory::createLccWithBiggerComponents),
                Arguments.of("t3wt", (Supplier<Network>) VoltageControlNetworkFactory::createNetworkWithT3wt),
                Arguments.of("t3wt and t2wt", (Supplier<Network>) VoltageControlNetworkFactory::createNetworkWithT3wtAndT2wt));
        return networks.stream().flatMap(a -> Stream.of("dense", SPARSE).map(factory -> Arguments.of(factory, a.get()[0], a.get()[1])));
    }

    /**
     * Networks with HVDC lines (VSC, LCC, AC emulation) and three windings transformers: all outages and bus losses give the
     * same statuses and results with and without preservation.
     */
    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("factoriesAndNetworks")
    void testHvdcAndThreeWindingsTransformerNetworks(String factoryName, String name, Supplier<Network> networkSupplier) {
        Network network = networkSupplier.get();
        Scenario scenario = new Scenario(network, createAutomaticContingencies(network));
        assertFalse(scenario.contingencies().isEmpty());
        assertSameResultsWithAndWithoutPreservation(scenario, factoryName, true, Determinism.TIGHT);
    }
}
