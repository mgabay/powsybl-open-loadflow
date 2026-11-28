/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.sensi;

import com.powsybl.contingency.BranchContingency;
import com.powsybl.contingency.Contingency;
import com.powsybl.contingency.ContingencyContext;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Branch;
import com.powsybl.iidm.network.Bus;
import com.powsybl.iidm.network.Generator;
import com.powsybl.iidm.network.Network;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.ac.JacobianStructurePreservationTestUtil;
import com.powsybl.openloadflow.test.CountingMatrixFactory;
import com.powsybl.sensitivity.SensitivityAnalysis;
import com.powsybl.sensitivity.SensitivityAnalysisParameters;
import com.powsybl.sensitivity.SensitivityAnalysisResult;
import com.powsybl.sensitivity.SensitivityAnalysisRunParameters;
import com.powsybl.sensitivity.SensitivityFactor;
import com.powsybl.sensitivity.SensitivityFunctionType;
import com.powsybl.sensitivity.SensitivityValue;
import com.powsybl.sensitivity.SensitivityVariableType;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * AC sensitivity analysis with the preservation of the Jacobian matrix structure (bus and island losses mapped onto the
 * converged base case structure, solved with right-hand side matrices), compared with the same analysis without it:
 * same statuses and same values up to rounding errors, fewer full LU decompositions and the same number of LU
 * factorizations. With the preservation, values of a contingency do not depend on the contingencies simulated before
 * it (alone, in another order, on several threads).
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class AcSensitivityAnalysisJacobianStructurePreservationTest {

    private static final String SPARSE = "sparse";

    /**
     * Relative tolerance (at least 1 in absolute value) on sensitivity values and function references compared with the
     * analysis without preservation: the solves with a mapped structure only differ by rounding errors (another pivot
     * sequence with KLU), of the order of 1e-13 on this network.
     */
    private static final double TOLERANCE = 1e-6;

    /**
     * IEEE 14 with narrow reactive limits on the generator of bus 6, which switches to PQ during the base case load
     * flow: the converged base case structure differs from the first one.
     */
    private static Network createNetwork() {
        Network network = IeeeCdfNetworkFactory.create14();
        network.getGenerator("B6-G").newMinMaxReactiveLimits().setMinQ(-6).setMaxQ(6).add();
        return network;
    }

    private static Contingency busLoss(String id, String... lines) {
        return new Contingency(id, Stream.of(lines).map(BranchContingency::new).collect(Collectors.toList()));
    }

    /**
     * Losses of buses (8 behind L7-8-1, 3, 12) and of the island of buses 13 and 14, interleaved with outages of meshed
     * branches and a generator contingency (structure change not mapped).
     */
    private static List<Contingency> createContingencies() {
        return List.of(
                Contingency.line("L7-8-1"),
                Contingency.line("L2-5-1"),
                busLoss("Bus3Loss", "L2-3-1", "L3-4-1"),
                Contingency.generator("B8-G"),
                busLoss("Island1314", "L6-13-1", "L12-13-1", "L9-14-1"),
                Contingency.line("L9-10-1"),
                busLoss("Bus12Loss", "L6-12-1", "L12-13-1"),
                Contingency.line("L13-14-1"));
    }

    /**
     * Active power flows of all branches per generator injection, and voltages of all buses per generator target
     * voltage, for all contingencies.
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
        return factors;
    }

    private static MatrixFactory createMatrixFactory(String name) {
        return SPARSE.equals(name) ? new SparseMatrixFactory() : new DenseMatrixFactory();
    }

    private static SensitivityAnalysisResult run(Network network, List<Contingency> contingencies, MatrixFactory matrixFactory, int threadCount,
                                                 boolean preserveJacobianStructure) {
        return run(network, contingencies, createFactors(network), matrixFactory, threadCount, preserveJacobianStructure);
    }

    private static SensitivityAnalysisResult run(Network network, List<Contingency> contingencies, List<SensitivityFactor> factors, MatrixFactory matrixFactory,
                                                 int threadCount, boolean preserveJacobianStructure) {
        SensitivityAnalysisParameters parameters = new SensitivityAnalysisParameters();
        parameters.addExtension(OpenSensitivityAnalysisParameters.class, new OpenSensitivityAnalysisParameters().setThreadCount(threadCount));
        SensitivityAnalysisRunParameters runParameters = new SensitivityAnalysisRunParameters()
                .setParameters(parameters)
                .setContingencies(contingencies);
        JacobianStructurePreservationTestUtil.setPreserveJacobianStructure(parameters.getLoadFlowParameters(), preserveJacobianStructure);
        return new SensitivityAnalysis.Runner(new OpenSensitivityAnalysisProvider(matrixFactory))
                .run(network, factors, runParameters);
    }

    private record Key(String contingencyId, int factorIndex) {
    }

    private static Map<Key, SensitivityValue> indexValues(SensitivityAnalysisResult result) {
        Map<Key, SensitivityValue> values = new HashMap<>();
        for (SensitivityValue value : result.getValues()) {
            String contingencyId = value.getContingencyIndex() >= 0 ? result.getContingencyIds().get(value.getContingencyIndex()) : null;
            values.put(new Key(contingencyId, value.getFactorIndex()), value);
        }
        return values;
    }

    private static Map<String, SensitivityAnalysisResult.Status> indexStatuses(SensitivityAnalysisResult result) {
        return result.getStateStatuses().stream().collect(Collectors.toMap(s -> s.getState().contingencyId() + "/" + s.getState().operatorStrategyId(),
                SensitivityAnalysisResult.SensitivityStateStatus::getStatus));
    }

    private static void assertClose(double expected, double actual, double tolerance, String message) {
        // NaN for elements lost by a contingency, equal to NaN
        assertEquals(expected, actual, Double.isNaN(expected) ? 0 : tolerance * Math.max(1, Math.abs(expected)), message);
    }

    /**
     * Compares the values, function references and statuses of {@code actual} with the ones of {@code expected}, which
     * may contain more contingencies, within a relative tolerance (at least 1 in absolute value), exactly if zero.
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

    /**
     * Same statuses and values within rounding tolerances as without preservation, with 1 and 3 threads; with
     * preservation, exactly the same values for each contingency simulated alone, in the reverse order and on 3
     * threads.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testSameValuesAsWithoutPreservation(String factoryName) {
        Network network = createNetwork();
        List<Contingency> contingencies = createContingencies();
        SensitivityAnalysisResult result = run(network, contingencies, createMatrixFactory(factoryName), 1, true);
        assertEquals(contingencies.size(), result.getContingencyIds().size());

        for (int threadCount : new int[] {1, 3}) {
            SensitivityAnalysisResult withoutPreservation = run(network, contingencies, createMatrixFactory(factoryName), threadCount, false);
            assertEquals(indexValues(withoutPreservation).size(), indexValues(result).size());
            assertCloseValues(withoutPreservation, result, TOLERANCE);
        }

        // values of a contingency depend only on the base case structure (the reference one)
        for (Contingency contingency : contingencies) {
            assertCloseValues(result, run(network, List.of(contingency), createMatrixFactory(factoryName), 1, true), 0);
        }
        List<Contingency> reversed = new ArrayList<>(contingencies);
        Collections.reverse(reversed);
        assertCloseValues(result, run(network, reversed, createMatrixFactory(factoryName), 1, true), 0);
        SensitivityAnalysisResult threeThreadsResult = run(network, contingencies, createMatrixFactory(factoryName), 3, true);
        assertEquals(indexValues(result).size(), indexValues(threeThreadsResult).size());
        assertCloseValues(result, threeThreadsResult, 0);
    }

    /**
     * Bus and island losses cost no full decomposition with preservation, in each thread: fewer full decompositions and
     * the same total number of LU factorizations, with 1 and 3 threads.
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
     * Active power flows of all branches per injection of each of the first generators, and voltage of the bus of each
     * of these generators per its target voltage.
     */
    private static List<SensitivityFactor> createFactors(Network network, int generatorCount) {
        List<SensitivityFactor> factors = new ArrayList<>();
        for (Generator generator : network.getGeneratorStream().limit(generatorCount).toList()) {
            for (Branch<?> branch : network.getBranches()) {
                factors.add(new SensitivityFactor(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, branch.getId(),
                        SensitivityVariableType.INJECTION_ACTIVE_POWER, generator.getId(), false, ContingencyContext.all()));
            }
            factors.add(new SensitivityFactor(SensitivityFunctionType.BUS_VOLTAGE, generator.getTerminal().getBusBreakerView().getBus().getId(),
                    SensitivityVariableType.BUS_TARGET_VOLTAGE, generator.getId(), false, ContingencyContext.all()));
        }
        return factors;
    }

    /**
     * IEEE 118 and 300 buses networks with KLU, outages of their first 100 branches, some of them losing buses (2 and 13
     * full decompositions avoided): same statuses (including failures of the load flow on the 300 buses network) and same
     * values within rounding tolerances as without preservation; with preservation, exactly the same values on 3 threads
     * and in the reverse order.
     */
    @ParameterizedTest
    @ValueSource(ints = {118, 300})
    void testLargerNetworks(int busCount) {
        Network network = busCount == 118 ? IeeeCdfNetworkFactory.create118() : IeeeCdfNetworkFactory.create300();
        List<Contingency> contingencies = network.getBranchStream().limit(100).map(branch -> Contingency.branch(branch.getId())).toList();
        List<SensitivityFactor> factors = createFactors(network, 6);
        SensitivityAnalysisResult withoutPreservation = run(network, contingencies, factors, new SparseMatrixFactory(), 1, false);
        SensitivityAnalysisResult result = run(network, contingencies, factors, new SparseMatrixFactory(), 1, true);
        assertEquals(busCount == 300, indexStatuses(result).containsValue(SensitivityAnalysisResult.Status.FAILURE));
        assertEquals(indexValues(withoutPreservation).size(), indexValues(result).size());
        assertCloseValues(withoutPreservation, result, TOLERANCE);

        assertCloseValues(result, run(network, contingencies, factors, new SparseMatrixFactory(), 3, true), 0);
        List<Contingency> reversed = new ArrayList<>(contingencies);
        Collections.reverse(reversed);
        assertCloseValues(result, run(network, reversed, factors, new SparseMatrixFactory(), 1, true), 0);
    }
}
