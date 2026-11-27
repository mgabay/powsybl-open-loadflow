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
import com.powsybl.openloadflow.test.CountingMatrixFactory;
import com.powsybl.sensitivity.*;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * AC sensitivity analysis results do not depend on the reuse of the base case Jacobian matrix and LU decomposition
 * between contingencies: a contingency gives exactly the same results whatever the contingencies simulated before it
 * in the same thread, i.e. alone (as without reuse), in another order, or with several threads.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class AcSensitivityAnalysisJacobianReuseTest {

    private static final String SPARSE = "sparse";

    /**
     * IEEE 14 with narrow reactive limits on the generator of bus 6, which switches to PQ during the base case load
     * flow: the converged base case structure, restored after each contingency, differs from the first one.
     */
    private static Network createNetwork() {
        Network network = IeeeCdfNetworkFactory.create14();
        network.getGenerator("B6-G").newMinMaxReactiveLimits().setMinQ(-6).setMaxQ(6).add();
        return network;
    }

    /**
     * Contingencies alternating losses of buses (8, 3 and 12) and outages of meshed branches (without reactive limit
     * switching), so that the base case structure is restored after each bus loss, including in each thread when they
     * are split between 3 threads.
     */
    private static List<Contingency> createContingencies() {
        return List.of(
                Contingency.line("L7-8-1"),
                Contingency.line("L2-5-1"),
                new Contingency("Bus3Loss", new BranchContingency("L2-3-1"), new BranchContingency("L3-4-1")),
                Contingency.line("L9-10-1"),
                new Contingency("Bus12Loss", new BranchContingency("L6-12-1"), new BranchContingency("L12-13-1")),
                Contingency.line("L13-14-1"));
    }

    private static List<Contingency> busLossContingencies() {
        List<Contingency> contingencies = createContingencies();
        return List.of(contingencies.get(0), contingencies.get(2), contingencies.get(4));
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

    private static SensitivityAnalysisResult runSensitivityAnalysis(Network network, List<Contingency> contingencies, MatrixFactory matrixFactory,
                                                                    int threadCount) {
        SensitivityAnalysisParameters parameters = new SensitivityAnalysisParameters();
        parameters.addExtension(OpenSensitivityAnalysisParameters.class, new OpenSensitivityAnalysisParameters().setThreadCount(threadCount));
        SensitivityAnalysisRunParameters runParameters = new SensitivityAnalysisRunParameters()
                .setParameters(parameters)
                .setContingencies(contingencies);
        return new SensitivityAnalysis.Runner(new OpenSensitivityAnalysisProvider(matrixFactory))
                .run(network, createFactors(network), runParameters);
    }

    private record Key(String contingencyId, int factorIndex) {
    }

    private static Map<Key, SensitivityValue> indexPostContingencyValues(SensitivityAnalysisResult result) {
        Map<Key, SensitivityValue> values = new HashMap<>();
        for (SensitivityValue value : result.getValues()) {
            if (value.getContingencyIndex() >= 0) {
                values.put(new Key(result.getContingencyIds().get(value.getContingencyIndex()), value.getFactorIndex()), value);
            }
        }
        return values;
    }

    /**
     * Exact comparison of the post contingency values and function references of the contingencies of {@code actual}
     * with the ones of {@code expected}.
     */
    private static void assertSamePostContingencyValues(SensitivityAnalysisResult expected, SensitivityAnalysisResult actual) {
        Map<Key, SensitivityValue> expectedValues = indexPostContingencyValues(expected);
        Map<Key, SensitivityValue> actualValues = indexPostContingencyValues(actual);
        assertFalse(actualValues.isEmpty());
        for (Map.Entry<Key, SensitivityValue> e : actualValues.entrySet()) {
            SensitivityValue expectedValue = expectedValues.get(e.getKey());
            assertNotNull(expectedValue, e.getKey().toString());
            assertEquals(expectedValue.getValue(), e.getValue().getValue(), 0, e.getKey().toString());
            assertEquals(expectedValue.getFunctionReference(), e.getValue().getFunctionReference(), 0, e.getKey().toString());
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testSameResultsWhateverPreviousContingencies(String factoryName) {
        Network network = createNetwork();
        List<Contingency> contingencies = createContingencies();
        SensitivityAnalysisResult result = runSensitivityAnalysis(network, contingencies, createMatrixFactory(factoryName), 1);
        assertEquals(contingencies.size(), result.getContingencyIds().size());

        // each contingency alone: no previous contingency, so no reuse of the base case after a structure change
        for (Contingency contingency : contingencies) {
            assertSamePostContingencyValues(result, runSensitivityAnalysis(network, List.of(contingency), createMatrixFactory(factoryName), 1));
        }

        // reverse order
        List<Contingency> reversed = new ArrayList<>(contingencies);
        Collections.reverse(reversed);
        assertSamePostContingencyValues(result, runSensitivityAnalysis(network, reversed, createMatrixFactory(factoryName), 1));

        // contingencies split between 3 threads, each one with a bus loss followed by a branch outage
        SensitivityAnalysisResult multiThreadResult = runSensitivityAnalysis(network, contingencies, createMatrixFactory(factoryName), 3);
        assertSamePostContingencyValues(result, multiThreadResult);
        assertEquals(indexPostContingencyValues(result).size(), indexPostContingencyValues(multiThreadResult).size());
    }

    /**
     * After a bus loss, the restoration of the base case followed by a branch outage reuses the base case LU
     * decomposition: the meshed branch outages cost no full decomposition, also in each thread of a multi-threaded
     * analysis. This requires the reference structure to be the converged base case one, not the first one, which has
     * been changed by the reactive limits during the base case load flow.
     */
    @ParameterizedTest
    @ValueSource(strings = {"dense", SPARSE})
    void testNoFullDecompositionAfterRestoration(String factoryName) {
        Network network = createNetwork();
        for (int threadCount : new int[] {1, 3}) {
            CountingMatrixFactory allContingencies = new CountingMatrixFactory(createMatrixFactory(factoryName));
            runSensitivityAnalysis(network, createContingencies(), allContingencies, threadCount);
            CountingMatrixFactory busLossesOnly = new CountingMatrixFactory(createMatrixFactory(factoryName));
            runSensitivityAnalysis(network, busLossContingencies(), busLossesOnly, threadCount);

            assertEquals(busLossesOnly.getDecompositions(), allContingencies.getDecompositions());
            // reuse after each bus loss, plus the meshed branch outages (values only)
            assertTrue(allContingencies.getUpdatesWithoutPivotReuse() >= busLossesOnly.getUpdatesWithoutPivotReuse() + 3);
            // all LU decompositions, kept or not, are released
            assertEquals(allContingencies.getDecompositions(), allContingencies.getCloses());
        }
    }
}
