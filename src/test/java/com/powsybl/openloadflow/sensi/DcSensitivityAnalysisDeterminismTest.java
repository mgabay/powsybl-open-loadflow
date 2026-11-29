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
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Network;
import com.powsybl.openloadflow.test.CommonTestConfig;
import com.powsybl.sensitivity.SensitivityAnalysisParameters;
import com.powsybl.sensitivity.SensitivityAnalysisResult;
import com.powsybl.sensitivity.SensitivityFactor;
import com.powsybl.sensitivity.SensitivityState;
import com.powsybl.sensitivity.SensitivityValue;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

/**
 * Two identical DC sensitivity analyses (same network data, same parameters, same JVM) must give bit for bit the same
 * post-contingency sensitivity values. The post-contingency values are computed with the Woodbury identity on the
 * contingency elements (lost branches): the order of these elements must not change from one run to the other,
 * otherwise the small Woodbury system is assembled and factorized in another order and the results differ in their
 * last bits.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class DcSensitivityAnalysisDeterminismTest extends AbstractSensitivityAnalysisTest {

    private static final int RUNS = 30;

    DcSensitivityAnalysisDeterminismTest(CommonTestConfig commonTestConfig) {
        super(commonTestConfig);
    }

    private static Contingency lines(String id, String... lines) {
        return new Contingency(id, Stream.of(lines).map(BranchContingency::new).collect(Collectors.toList()));
    }

    private List<SensitivityValue> run(Contingency contingency) {
        // a fresh network at each run: its terminals and switches have new identity hash codes
        Network network = IeeeCdfNetworkFactory.create14();
        // the slack is distributed proportionally to the maximum active power of the generators: values with a full
        // mantissa (same in every run) avoid exact roundings that could hide an order dependency
        Random random = new Random(42);
        for (var generator : network.getGenerators()) {
            generator.setMaxP(300.0 + 200.0 * random.nextDouble());
        }
        SensitivityAnalysisParameters parameters = createParameters(true);
        List<SensitivityFactor> factors = new ArrayList<>();
        // flow on every line (side 1) per injection increase on every generator, in the post-contingency state only
        for (var generator : network.getGenerators()) {
            for (var line : network.getLines()) {
                if (contingency.getElements().stream().noneMatch(e -> e.getId().equals(line.getId()))) {
                    factors.add(createBranchFlowPerInjectionIncrease(line.getId(), generator.getId(), contingency.getId()));
                }
            }
        }
        SensitivityAnalysisResult result = sensiRunner.run(network, network.getVariantManager().getWorkingVariantId(),
                factors, List.of(contingency), List.of(), parameters);
        return result.getValues(SensitivityState.postContingency(contingency.getId()));
    }

    private void assertRepeatable(Contingency contingency) {
        List<SensitivityValue> reference = run(contingency);
        assertFalse(reference.isEmpty());
        for (int i = 1; i < RUNS; i++) {
            List<SensitivityValue> actual = run(contingency);
            assertEquals(reference.size(), actual.size());
            for (int k = 0; k < reference.size(); k++) {
                // exact comparison: same inputs and same algorithm must give the same bits
                assertEquals(reference.get(k).getValue(), actual.get(k).getValue(), 0.0, contingency.getId() + " run " + i + " value " + k);
                assertEquals(reference.get(k).getFunctionReference(), actual.get(k).getFunctionReference(), 0.0, contingency.getId() + " run " + i + " reference " + k);
            }
        }
    }

    /**
     * Buses 12, 13 and 14 are isolated: several lost branches remain contingency elements in the Woodbury computation.
     */
    @Test
    void testThreeBusesIsolated() {
        assertRepeatable(lines("Island121314", "L6-12-1", "L6-13-1", "L9-14-1"));
    }

    /**
     * Control: a single lost branch, without connectivity loss.
     */
    @Test
    void testNoConnectivityLoss() {
        assertRepeatable(lines("L1-2", "L1-2-1"));
    }
}
