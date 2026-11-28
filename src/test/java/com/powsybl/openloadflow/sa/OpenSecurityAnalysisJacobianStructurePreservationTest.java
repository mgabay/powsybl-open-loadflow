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
import com.powsybl.contingency.strategy.OperatorStrategy;
import com.powsybl.contingency.strategy.condition.TrueCondition;
import com.powsybl.contingency.violations.LimitViolation;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Identifiable;
import com.powsybl.iidm.network.Line;
import com.powsybl.iidm.network.Network;
import com.powsybl.iidm.network.ThreeSides;
import com.powsybl.iidm.network.TwoSides;
import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.OpenLoadFlowParameters;
import com.powsybl.openloadflow.ac.JacobianStructurePreservationTestUtil;
import com.powsybl.openloadflow.graph.EvenShiloachGraphDecrementalConnectivityFactory;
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
import org.junit.jupiter.params.provider.ValueSource;
import org.mockito.Mockito;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ForkJoinPool;
import java.util.function.Function;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * AC security analysis with the preservation of the Jacobian matrix structure (bus and island losses mapped onto the
 * converged base case structure), compared with the same analysis without it: same statuses and same results up to
 * rounding errors, fewer full LU decompositions and the same number of LU factorizations (same Newton-Raphson
 * iterations). With the preservation, results of a contingency do not depend on the contingencies simulated before it
 * (alone, in another order, on several threads).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class OpenSecurityAnalysisJacobianStructurePreservationTest {

    private static final String SPARSE = "sparse";

    // Tolerances of the comparison with the analysis without preservation: a mapped structure is solved with another
    // pivot sequence (with KLU, the ordering of the base case), which changes the Newton-Raphson steps by rounding
    // errors only (relative differences of about 1e-14 on these networks), far below the stopping criteria. Voltages
    // in pu of the nominal voltage, angles in degrees (1e-7 rad), flows in MW and MVar, currents in A.
    private static final double V_TOLERANCE = 1e-7;
    private static final double ANGLE_TOLERANCE = Math.toDegrees(1e-7);
    private static final double POWER_TOLERANCE = 1e-4;
    private static final double CURRENT_TOLERANCE = 1e-4;

    /**
     * IEEE 14 with tight reactive limits on the generators of buses 2, 3 and 8: generators switch to PQ in the base
     * case and after contingencies (structure changes with an added equation, not mapped).
     */
    private static Network createNetwork() {
        Network network = IeeeCdfNetworkFactory.create14();
        network.getGenerator("B2-G").newMinMaxReactiveLimits().setMinQ(-40).setMaxQ(44).add();
        network.getGenerator("B3-G").newMinMaxReactiveLimits().setMinQ(0).setMaxQ(25).add();
        network.getGenerator("B8-G").newMinMaxReactiveLimits().setMinQ(-6).setMaxQ(18).add();
        return network;
    }

    private static Contingency busLoss(String id, String... lines) {
        return new Contingency(id, Stream.of(lines).map(BranchContingency::new).collect(Collectors.toList()));
    }

    /**
     * Losses of buses (3, 8 behind L7-8-1, 12) and of islands (buses 13 and 14, buses 7 and 8), interleaved with
     * outages of meshed branches and a generator contingency (structure change not mapped).
     */
    private static List<Contingency> createContingencies() {
        return List.of(
                Contingency.line("L2-5-1"),
                busLoss("Bus3Loss", "L2-3-1", "L3-4-1"),
                Contingency.line("L7-8-1"),
                Contingency.line("L4-5-1"),
                busLoss("Island1314", "L6-13-1", "L12-13-1", "L9-14-1"),
                Contingency.generator("B8-G"),
                busLoss("Bus12Loss", "L6-12-1", "L12-13-1"),
                Contingency.line("L9-10-1"),
                busLoss("Island78", "T4-7-1", "L7-9-1"),
                Contingency.line("L13-14-1"));
    }

    private static List<Action> createActions() {
        return List.of(
                new TerminalsConnectionAction("open-L9-10", "L9-10-1", true),
                new TerminalsConnectionAction("open-L9-14", "L9-14-1", true),
                new TerminalsConnectionAction("open-L13-14", "L13-14-1", true),
                new TerminalsConnectionAction("open-L6-12", "L6-12-1", true),
                new TerminalsConnectionAction("open-L12-13", "L12-13-1", true));
    }

    private static OperatorStrategy strategy(String id, String contingencyId, String... actionIds) {
        return new OperatorStrategy(id, ContingencyContext.specificContingency(contingencyId), new TrueCondition(), List.of(actionIds));
    }

    /**
     * Strategies losing buses by their actions (mapped structures), after a branch outage or a bus loss.
     */
    private static List<OperatorStrategy> createOperatorStrategies() {
        return List.of(
                strategy("open-L9-10", "L2-5-1", "open-L9-10"),
                strategy("lose-bus14", "L2-5-1", "open-L9-14", "open-L13-14"),
                strategy("lose-bus12", "L7-8-1", "open-L6-12", "open-L12-13"));
    }

    private static MatrixFactory createMatrixFactory(String name) {
        return SPARSE.equals(name) ? new SparseMatrixFactory() : new DenseMatrixFactory();
    }

    private static SecurityAnalysisResult run(Network network, List<Contingency> contingencies, MatrixFactory matrixFactory, int threadCount,
                                              boolean preserveJacobianStructure) {
        return run(network, contingencies, new LoadFlowParameters(), matrixFactory, threadCount, preserveJacobianStructure);
    }

    private static SecurityAnalysisResult run(Network network, List<Contingency> contingencies, LoadFlowParameters loadFlowParameters,
                                              MatrixFactory matrixFactory, int threadCount, boolean preserveJacobianStructure) {
        SecurityAnalysisParameters parameters = new SecurityAnalysisParameters();
        parameters.setLoadFlowParameters(loadFlowParameters);
        parameters.addExtension(OpenSecurityAnalysisParameters.class, new OpenSecurityAnalysisParameters().setThreadCount(threadCount));
        Set<String> contingencyIds = contingencies.stream().map(Contingency::getId).collect(Collectors.toSet());
        List<OperatorStrategy> operatorStrategies = createOperatorStrategies().stream()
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
                // the actions refer to branches of the IEEE 14 buses network
                .setActions(operatorStrategies.isEmpty() ? List.of() : createActions())
                .setMonitors(List.of(new StateMonitor(ContingencyContext.all(), branchIds, voltageLevelIds, Collections.emptySet())));
        JacobianStructurePreservationTestUtil.setPreserveJacobianStructure(loadFlowParameters, preserveJacobianStructure);
        return new OpenSecurityAnalysisProvider(matrixFactory, new EvenShiloachGraphDecrementalConnectivityFactory<>())
                .run(network, network.getVariantManager().getWorkingVariantId(), n -> contingencies, runParameters)
                .join()
                .getResult();
    }

    /**
     * Tolerances of a comparison, all zero for an exact comparison.
     */
    private record Tolerances(double v, double angle, double power, double current) {

        private static final Tolerances EXACT = new Tolerances(0, 0, 0, 0);

        private static final Tolerances ROUNDING = new Tolerances(V_TOLERANCE, ANGLE_TOLERANCE, POWER_TOLERANCE, CURRENT_TOLERANCE);
    }

    private static void assertCloseNetworkResults(Network network, NetworkResult expected, NetworkResult actual, Tolerances tolerances, String context) {
        assertEquals(expected.getBusResults().size(), actual.getBusResults().size(), context);
        for (BusResult expectedBus : expected.getBusResults()) {
            BusResult actualBus = actual.getBusResult(expectedBus.getBusId());
            double nominalV = network.getVoltageLevel(expectedBus.getVoltageLevelId()).getNominalV();
            assertEquals(expectedBus.getV(), actualBus.getV(), tolerances.v() * nominalV, context);
            assertEquals(expectedBus.getAngle(), actualBus.getAngle(), tolerances.angle(), context);
        }
        assertEquals(expected.getBranchResults().size(), actual.getBranchResults().size(), context);
        for (BranchResult expectedBranch : expected.getBranchResults()) {
            BranchResult actualBranch = actual.getBranchResult(expectedBranch.getBranchId());
            assertEquals(expectedBranch.getP1(), actualBranch.getP1(), tolerances.power(), context);
            assertEquals(expectedBranch.getQ1(), actualBranch.getQ1(), tolerances.power(), context);
            assertEquals(expectedBranch.getI1(), actualBranch.getI1(), tolerances.current(), context);
            assertEquals(expectedBranch.getP2(), actualBranch.getP2(), tolerances.power(), context);
            assertEquals(expectedBranch.getQ2(), actualBranch.getQ2(), tolerances.power(), context);
            assertEquals(expectedBranch.getI2(), actualBranch.getI2(), tolerances.current(), context);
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
     * Compares the post contingency and operator strategy results of {@code actual} with the ones of {@code expected},
     * which may contain more contingencies: same statuses, same violations, values within the tolerances.
     */
    private static void assertCloseResults(Network network, SecurityAnalysisResult expected, SecurityAnalysisResult actual, Tolerances tolerances) {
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
     * Same statuses and results within rounding tolerances as without preservation, with 1 and 3 threads; with
     * preservation, exactly the same results for each contingency simulated alone, in the reverse order and on 3
     * threads.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testSameResultsAsWithoutPreservation(String factoryName) {
        Network network = createNetwork();
        List<Contingency> contingencies = createContingencies();
        SecurityAnalysisResult result = run(network, contingencies, createMatrixFactory(factoryName), 1, true);
        assertEquals(contingencies.size(), result.getPostContingencyResults().size());
        assertEquals(createOperatorStrategies().size(), result.getOperatorStrategyResults().size());
        for (PostContingencyResult contingencyResult : result.getPostContingencyResults()) {
            assertEquals(PostContingencyComputationStatus.CONVERGED, contingencyResult.getStatus(), contingencyResult.getContingency().getId());
        }

        for (int threadCount : new int[] {1, 3}) {
            SecurityAnalysisResult withoutPreservation = run(network, contingencies, createMatrixFactory(factoryName), threadCount, false);
            assertCloseResults(network, withoutPreservation, result, Tolerances.ROUNDING);
            assertCloseNetworkResults(network, withoutPreservation.getPreContingencyResult().getNetworkResult(),
                    result.getPreContingencyResult().getNetworkResult(), Tolerances.ROUNDING, "pre-contingency");
        }

        // results of a contingency depend only on the base case structure (the reference one)
        for (Contingency contingency : contingencies) {
            assertCloseResults(network, result, run(network, List.of(contingency), createMatrixFactory(factoryName), 1, true), Tolerances.EXACT);
        }
        List<Contingency> reversed = new ArrayList<>(contingencies);
        Collections.reverse(reversed);
        assertCloseResults(network, result, run(network, reversed, createMatrixFactory(factoryName), 1, true), Tolerances.EXACT);
        SecurityAnalysisResult threeThreadsResult = run(network, contingencies, createMatrixFactory(factoryName), 3, true);
        assertEquals(contingencies.size(), threeThreadsResult.getPostContingencyResults().size());
        assertCloseResults(network, result, threeThreadsResult, Tolerances.EXACT);
    }

    /**
     * Bus and island losses cost no full decomposition with preservation, in each thread: fewer full decompositions,
     * replaced by updates without pivot reuse, and the same total number of LU factorizations (same Newton-Raphson
     * iterations), with 1 and 3 threads.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testFewerFullDecompositions(String factoryName) {
        Network network = createNetwork();
        for (int threadCount : new int[] {1, 3}) {
            CountingMatrixFactory withoutPreservation = new CountingMatrixFactory(createMatrixFactory(factoryName));
            run(network, createContingencies(), withoutPreservation, threadCount, false);
            CountingMatrixFactory withPreservation = new CountingMatrixFactory(createMatrixFactory(factoryName));
            run(network, createContingencies(), withPreservation, threadCount, true);

            String context = threadCount + " threads";
            assertTrue(withPreservation.getDecompositions() < withoutPreservation.getDecompositions(), context);
            assertEquals(withoutPreservation.getDecompositions() + withoutPreservation.getUpdatesWithoutPivotReuse() + withoutPreservation.getUpdatesWithPivotReuse(),
                    withPreservation.getDecompositions() + withPreservation.getUpdatesWithoutPivotReuse() + withPreservation.getUpdatesWithPivotReuse(), context);
            assertEquals(withoutPreservation.getUpdatesWithPivotReuse(), withPreservation.getUpdatesWithPivotReuse(), context);
            assertEquals(withPreservation.getDecompositions(), withPreservation.getCloses(), context);
        }
    }

    /**
     * IEEE 14 with an automation system opening the line between buses 7 and 8 as soon as the line between buses 7 and 9
     * carries a current: bus 8 is lost during the base case load flow, so that the converged base case structure is a
     * strict subset of the first structure built.
     */
    private static Network createNetworkWithBusLostByAutomationSystem() {
        Network network = IeeeCdfNetworkFactory.create14();
        Line line = network.getLine("L7-8-1");
        line.getTerminal1().getVoltageLevel().getSubstation().orElseThrow()
                .newOverloadManagementSystem()
                .setId("L7-8-1-tripping")
                .setEnabled(true)
                .setMonitoredElementId("L7-9-1")
                .setMonitoredElementSide(ThreeSides.ONE)
                .newBranchTripping()
                    .setKey("L7-8-1-key")
                    .setBranchToOperateId(line.getId())
                    .setSideToOperate(TwoSides.ONE)
                    .setCurrentLimit(1)
                .add()
                .add();
        return network;
    }

    /**
     * The reference structure is the converged base case one, also when the base case structure is mapped onto the
     * first structure built (here a strict subset of it, a bus being lost by an automation system): its matrix is built
     * and fully decomposed once, the base case and the contingencies are then solved on it, with the same results as
     * without preservation.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testBaseCaseMappedOntoFirstStructure(String factoryName) {
        Network network = createNetworkWithBusLostByAutomationSystem();
        // without reactive limits, so that no contingency adds an equation (PV to PQ switching)
        LoadFlowParameters loadFlowParameters = new LoadFlowParameters().setUseReactiveLimits(false);
        OpenLoadFlowParameters.create(loadFlowParameters).setSimulateAutomationSystems(true);
        List<Contingency> contingencies = List.of(
                busLoss("Bus3Loss", "L2-3-1", "L3-4-1"),
                Contingency.line("L4-5-1"),
                busLoss("Island1314", "L6-13-1", "L12-13-1", "L9-14-1"),
                busLoss("Bus12Loss", "L6-12-1", "L12-13-1"),
                Contingency.line("L9-10-1"));

        CountingMatrixFactory matrixFactory = new CountingMatrixFactory(createMatrixFactory(factoryName));
        SecurityAnalysisResult result = run(network, contingencies, loadFlowParameters, matrixFactory, 1, true);
        // the first structure and the base case one, built when chosen as the reference, which the contingencies are
        // mapped onto
        assertEquals(2, matrixFactory.getMatrices().size());
        assertEquals(matrixFactory.getMatrices().get(0).getRowCount() - 2, matrixFactory.getMatrices().get(1).getRowCount());
        assertEquals(2, matrixFactory.getDecompositions());
        assertEquals(matrixFactory.getDecompositions(), matrixFactory.getCloses());
        assertTrue(result.getPreContingencyResult().getNetworkResult().getBranchResult("L7-8-1") == null
                || Double.isNaN(result.getPreContingencyResult().getNetworkResult().getBranchResult("L7-8-1").getP1()));

        SecurityAnalysisResult withoutPreservation = run(network, contingencies, loadFlowParameters, createMatrixFactory(factoryName), 1, false);
        assertEquals(contingencies.size(), result.getPostContingencyResults().size());
        assertCloseResults(network, withoutPreservation, result, Tolerances.ROUNDING);
        assertCloseNetworkResults(network, withoutPreservation.getPreContingencyResult().getNetworkResult(),
                result.getPreContingencyResult().getNetworkResult(), Tolerances.ROUNDING, "pre-contingency");
    }

    /**
     * IEEE 118 and 300 buses networks with KLU, outages of their first 150 branches, some of them losing buses (5 and 20
     * full decompositions avoided), with reactive limits and slack distribution: same statuses (including load flows
     * that do not converge on the 300 buses network) and same results within rounding tolerances as without
     * preservation; with preservation, exactly the same results on 3 threads and in the reverse order.
     */
    @ParameterizedTest
    @ValueSource(ints = {118, 300})
    void testLargerNetworks(int busCount) {
        Network network = busCount == 118 ? IeeeCdfNetworkFactory.create118() : IeeeCdfNetworkFactory.create300();
        List<Contingency> contingencies = network.getBranchStream().limit(150).map(branch -> Contingency.branch(branch.getId())).toList();
        SecurityAnalysisResult withoutPreservation = run(network, contingencies, new SparseMatrixFactory(), 1, false);
        SecurityAnalysisResult result = run(network, contingencies, new SparseMatrixFactory(), 1, true);
        assertEquals(contingencies.size(), result.getPostContingencyResults().size());
        assertEquals(busCount == 300, result.getPostContingencyResults().stream()
                .anyMatch(r -> r.getStatus() == PostContingencyComputationStatus.MAX_ITERATION_REACHED));
        assertCloseResults(network, withoutPreservation, result, Tolerances.ROUNDING);
        assertCloseNetworkResults(network, withoutPreservation.getPreContingencyResult().getNetworkResult(),
                result.getPreContingencyResult().getNetworkResult(), Tolerances.ROUNDING, "pre-contingency");

        assertCloseResults(network, result, run(network, contingencies, new SparseMatrixFactory(), 3, true), Tolerances.EXACT);
        List<Contingency> reversed = new ArrayList<>(contingencies);
        Collections.reverse(reversed);
        assertCloseResults(network, result, run(network, reversed, new SparseMatrixFactory(), 1, true), Tolerances.EXACT);
    }
}
