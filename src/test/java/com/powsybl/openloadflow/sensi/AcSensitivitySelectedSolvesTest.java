/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.sensi;

import com.powsybl.commons.report.ReportNode;
import com.powsybl.computation.local.LocalComputationManager;
import com.powsybl.contingency.Contingency;
import com.powsybl.contingency.ContingencyContext;
import com.powsybl.contingency.GeneratorContingency;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Network;
import com.powsybl.iidm.network.extensions.SecondaryVoltageControlAdder;
import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.math.matrix.MatrixFactory;
import com.powsybl.openloadflow.OpenLoadFlowParameters;
import com.powsybl.openloadflow.graph.EvenShiloachGraphDecrementalConnectivityFactory;
import com.powsybl.openloadflow.network.SlackBusSelectionMode;
import com.powsybl.openloadflow.network.impl.PropagatedContingencyCreationParameters;
import com.powsybl.openloadflow.util.lu.BlockLuMatrixFactory;
import com.powsybl.sensitivity.*;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.ExecutionException;

import static org.junit.jupiter.api.Assertions.*;

/**
 * AC sensitivity analysis with the selected solves of the block LU solver (only the state rows read by the factors,
 * from sparse right-hand sides, the slack participation shared by the injection columns solved once and added to each
 * of them), against the dense LU solving every row of every column.
 * <p>
 * IEEE 118 with distributed slack on the generators (54 participating injections, so that the participation is
 * shared), two secondary voltage control zones, and contingencies. The factors cover the branch active power,
 * reactive power and current on both sides, bus voltages, and as variables injections at participating generator
 * buses (whose own entry repeats a row of the shared participation), at the slack bus (no own entry: only the shared
 * part), at load buses, generator target voltages, a GLSK and the pilot point targets of both zones (their columns, without
 * the participation, are solved in the same calls as the shared part, not superposed). The rows that the
 * selected solves do not compute are NaN: a sensitivity reading a row outside the variables of its function term
 * would be NaN.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class AcSensitivitySelectedSolvesTest {

    /** Sensitivity values and function references, relative (requirement R57: 1e-10 relative, absolute floor 1e-12). */
    private static final double TOLERANCE = 1e-10;

    private static final double ABSOLUTE_FLOOR = 1e-12;

    private static Network network() {
        Network network = IeeeCdfNetworkFactory.create118();
        network.newExtension(SecondaryVoltageControlAdder.class)
                .newControlZone()
                    .withName("z1")
                    .newPilotPoint().withTargetV(network.getBusBreakerView().getBus("B60").getV()).withBusbarSectionsOrBusesIds(List.of("B60")).add()
                    .newControlUnit().withId("B59-G").add()
                    .newControlUnit().withId("B61-G").add()
                    .add()
                .newControlZone()
                    .withName("z2")
                    .newPilotPoint().withTargetV(network.getBusBreakerView().getBus("B67").getV()).withBusbarSectionsOrBusesIds(List.of("B67")).add()
                    .newControlUnit().withId("B65-G").add()
                    .newControlUnit().withId("B66-G").add()
                    .add()
                .add();
        return network;
    }

    private static SensitivityAnalysisParameters parameters() {
        SensitivityAnalysisParameters parameters = new SensitivityAnalysisParameters();
        LoadFlowParameters loadFlowParameters = parameters.getLoadFlowParameters()
                .setUseReactiveLimits(false)
                .setDistributedSlack(true)
                .setBalanceType(LoadFlowParameters.BalanceType.PROPORTIONAL_TO_GENERATION_P_MAX);
        OpenLoadFlowParameters.create(loadFlowParameters)
                .setSecondaryVoltageControl(true)
                .setMaxPlausibleTargetVoltage(1.6)
                .setSlackBusSelectionMode(SlackBusSelectionMode.NAME)
                .setSlackBusesIds(List.of("B69"));
        return parameters;
    }

    private static List<SensitivityFactor> factors(Network network) {
        List<String> branches = network.getBranchStream().map(b -> b.getId()).filter(id -> id.hashCode() % 4 == 0).toList();
        List<SensitivityFunctionType> flowTypes = List.of(SensitivityFunctionType.BRANCH_ACTIVE_POWER_1, SensitivityFunctionType.BRANCH_ACTIVE_POWER_2,
                SensitivityFunctionType.BRANCH_REACTIVE_POWER_1, SensitivityFunctionType.BRANCH_REACTIVE_POWER_2,
                SensitivityFunctionType.BRANCH_CURRENT_1, SensitivityFunctionType.BRANCH_CURRENT_2);
        List<String> injections = new ArrayList<>(List.of("B69-G", "B10-G", "B12-G", "B25-G", "B59-G", "B2-L", "B44-L"));
        List<SensitivityFactor> factors = new ArrayList<>();
        for (String branch : branches) {
            for (SensitivityFunctionType type : flowTypes) {
                boolean reactive = type == SensitivityFunctionType.BRANCH_REACTIVE_POWER_1 || type == SensitivityFunctionType.BRANCH_REACTIVE_POWER_2;
                if (!reactive) {
                    // reactive power functions are not supported with injection variables
                    for (String injection : injections) {
                        factors.add(new SensitivityFactor(type, branch, SensitivityVariableType.INJECTION_ACTIVE_POWER, injection, false, ContingencyContext.all()));
                    }
                    factors.add(new SensitivityFactor(type, branch, SensitivityVariableType.INJECTION_ACTIVE_POWER, "glsk", true, ContingencyContext.all()));
                }
                factors.add(new SensitivityFactor(type, branch, SensitivityVariableType.SVC_PILOT_POINT_TARGET_VOLTAGE, "z1", false, ContingencyContext.all()));
                factors.add(new SensitivityFactor(type, branch, SensitivityVariableType.SVC_PILOT_POINT_TARGET_VOLTAGE, "z2", false, ContingencyContext.all()));
            }
        }
        for (String bus : List.of("B10", "B60", "B67", "B80")) {
            for (String generator : List.of("B10-G", "B12-G", "B80-G")) {
                factors.add(new SensitivityFactor(SensitivityFunctionType.BUS_VOLTAGE, bus, SensitivityVariableType.BUS_TARGET_VOLTAGE, generator, false, ContingencyContext.all()));
            }
        }
        return factors;
    }

    private record Run(List<SensitivityValue> values, AcSensitivityAnalysis.SelectedSolveStatistics statistics) {
    }

    private static Run run(MatrixFactory matrixFactory, double unreadStateValue) throws ExecutionException, InterruptedException {
        Network network = network();
        List<SensitivityFactor> factors = factors(network);
        List<Contingency> contingencies = List.of(Contingency.branch("L5-6-1"), Contingency.branch("L9-10-1"),
                new Contingency("G_B12-G", new GeneratorContingency("B12-G")));
        List<SensitivityVariableSet> variableSets = List.of(new SensitivityVariableSet("glsk", List.of(
                new WeightedSensitivityVariable("B10-G", 0.5), new WeightedSensitivityVariable("B25-G", 0.3), new WeightedSensitivityVariable("B2-L", 0.2))));
        SensitivityAnalysisParameters parameters = parameters();
        AcSensitivityAnalysis analysis = new AcSensitivityAnalysis(matrixFactory, new EvenShiloachGraphDecrementalConnectivityFactory<>(), parameters);
        analysis.setUnreadStateValue(unreadStateValue);
        SensitivityResultModelWriter resultWriter = new SensitivityResultModelWriter(contingencies, Collections.emptyList());
        PropagatedContingencyCreationParameters creationParameters = new PropagatedContingencyCreationParameters()
                .setContingencyPropagation(false);
        analysis.analyse(network, network.getVariantManager().getWorkingVariantId(), contingencies, Collections.emptyList(), Collections.emptyList(),
                creationParameters, variableSets, new SensitivityFactorModelReader(factors, network), resultWriter, ReportNode.NO_OP,
                OpenSensitivityAnalysisParameters.getOrDefault(parameters), LocalComputationManager.getDefault().getExecutor());
        return new Run(resultWriter.getValues(), analysis.getSelectedSolveStatistics());
    }

    /** Within the tolerance, or both NaN (e.g. the current of an open branch with both solvers). */
    private static void assertClose(double expected, double actual, String context) {
        if (Double.isNaN(expected)) {
            assertTrue(Double.isNaN(actual), context + ": " + actual);
        } else {
            assertEquals(expected, actual, Math.max(ABSOLUTE_FLOOR, TOLERANCE * Math.abs(expected)), context);
        }
    }

    @Test
    void testSameValuesAsTheDenseSolver() throws ExecutionException, InterruptedException {
        Run dense = run(new DenseMatrixFactory(), 0);
        Run blockLu = run(new BlockLuMatrixFactory(), Double.NaN);
        // selected solves with the block LU only: base case and each contingency; the slack participation is shared by
        // the injection columns, and the injection at the slack bus has no own part
        assertEquals(0, dense.statistics().solves());
        AcSensitivityAnalysis.SelectedSolveStatistics statistics = blockLu.statistics();
        assertEquals(4, statistics.solves());
        // 33 generators participate (positive maximum active power)
        assertEquals(33, statistics.maxSharedLength(), statistics.toString());
        // the 7 injections and the GLSK at each solve
        assertEquals(4 * 8, statistics.sharedColumns(), statistics.toString());
        // at least the injection at the slack bus at each solve
        assertTrue(statistics.emptyOwnParts() >= 4, statistics.toString());
        List<SensitivityValue> expected = dense.values();
        List<SensitivityValue> actual = blockLu.values();
        assertEquals(expected.size(), actual.size());
        int nonZero = 0;
        for (int k = 0; k < expected.size(); k++) {
            SensitivityValue e = expected.get(k);
            SensitivityValue a = actual.get(k);
            String context = "factor " + e.getFactorIndex() + " contingency " + e.getContingencyIndex();
            assertEquals(e.getFactorIndex(), a.getFactorIndex(), context);
            assertEquals(e.getContingencyIndex(), a.getContingencyIndex(), context);
            assertClose(e.getValue(), a.getValue(), context);
            assertClose(e.getFunctionReference(), a.getFunctionReference(), context + " reference");
            if (Math.abs(e.getValue()) > 1e-6) {
                nonZero++;
            }
        }
        // most sensitivities are significant (not a comparison of zeros)
        assertTrue(nonZero > expected.size() / 2, nonZero + " of " + expected.size());
    }
}
