/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.sa;

import com.powsybl.contingency.BranchContingency;
import com.powsybl.contingency.Contingency;
import com.powsybl.contingency.ContingencyElement;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Network;
import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.openloadflow.OpenLoadFlowParameters;
import com.powsybl.openloadflow.test.CommonTestConfig;
import com.powsybl.security.SecurityAnalysisParameters;
import com.powsybl.security.results.BranchResult;
import com.powsybl.security.results.PostContingencyResult;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

/**
 * Two identical DC security analyses in fast mode (same network data, same parameters, same JVM) must give bit for bit
 * the same post-contingency flows. The post-contingency flows are computed with the Woodbury identity on the
 * contingency elements (lost branches): the order of these elements must not change from one run to the other,
 * otherwise the small Woodbury system is assembled and factorized in another order and the flows differ in their
 * last bits.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class WoodburyDcSecurityAnalysisDeterminismTest extends AbstractOpenSecurityAnalysisTest {

    private static final int RUNS = 30;

    WoodburyDcSecurityAnalysisDeterminismTest(CommonTestConfig commonTestConfig) {
        super(commonTestConfig);
    }

    private PostContingencyResult run(Contingency contingency) {
        // a fresh network at each run: its terminals and switches have new identity hash codes
        Network network = IeeeCdfNetworkFactory.create14();
        // the slack is distributed proportionally to the maximum active power of the generators: values with a full
        // mantissa (same in every run) avoid exact roundings that could hide an order dependency
        Random random = new Random(42);
        for (var generator : network.getGenerators()) {
            generator.setMaxP(300.0 + 200.0 * random.nextDouble());
        }
        LoadFlowParameters parameters = new LoadFlowParameters().setDc(true);
        OpenLoadFlowParameters.create(parameters);
        SecurityAnalysisParameters securityAnalysisParameters = new SecurityAnalysisParameters().setLoadFlowParameters(parameters);
        securityAnalysisParameters.addExtension(OpenSecurityAnalysisParameters.class, new OpenSecurityAnalysisParameters().setDcFastMode(true));
        List<PostContingencyResult> results = runSecurityAnalysis(network, List.of(contingency), createAllBranchesMonitors(network),
                securityAnalysisParameters).getPostContingencyResults();
        assertEquals(1, results.size());
        return results.getFirst();
    }

    private void assertRepeatable(Contingency contingency) {
        PostContingencyResult reference = run(contingency);
        assertFalse(reference.getNetworkResult().getBranchResults().isEmpty());
        for (int i = 1; i < RUNS; i++) {
            PostContingencyResult actual = run(contingency);
            assertEquals(reference.getStatus(), actual.getStatus());
            for (BranchResult expected : reference.getNetworkResult().getBranchResults()) {
                BranchResult result = actual.getNetworkResult().getBranchResult(expected.getBranchId());
                // exact comparison: same inputs and same algorithm must give the same bits
                assertEquals(expected.getP1(), result.getP1(), 0.0, contingency.getId() + " run " + i + " p1 " + expected.getBranchId());
                assertEquals(expected.getP2(), result.getP2(), 0.0, contingency.getId() + " run " + i + " p2 " + expected.getBranchId());
            }
        }
    }

    private static Contingency lines(String id, String... lines) {
        return new Contingency(id, Stream.of(lines).<ContingencyElement>map(BranchContingency::new).toList());
    }

    /**
     * Five lost lines, without connectivity loss: five contingency elements in the Woodbury computation.
     */
    @Test
    void testSeveralLinesWithoutConnectivityLoss() {
        assertRepeatable(lines("FiveLines", "L2-3-1", "L2-4-1", "L4-5-1", "L7-9-1", "L10-11-1"));
    }

    /**
     * Four lost lines, bus 14 is isolated.
     */
    @Test
    void testSeveralLinesWithConnectivityLoss() {
        assertRepeatable(lines("Island14", "L6-13-1", "L9-14-1", "L13-14-1", "L6-11-1"));
    }
}
