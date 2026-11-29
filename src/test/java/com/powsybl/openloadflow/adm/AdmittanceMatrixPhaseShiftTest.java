/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.adm;

import com.powsybl.iidm.network.Bus;
import com.powsybl.iidm.network.Network;
import com.powsybl.iidm.network.Substation;
import com.powsybl.iidm.network.TopologyKind;
import com.powsybl.iidm.network.TwoWindingsTransformer;
import com.powsybl.iidm.network.VoltageLevel;
import com.powsybl.iidm.network.regulation.RegulationMode;
import com.powsybl.loadflow.LoadFlow;
import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.loadflow.LoadFlowResult;
import com.powsybl.math.matrix.DenseMatrix;
import com.powsybl.math.matrix.DenseMatrixFactory;
import com.powsybl.openloadflow.equations.VariableSet;
import com.powsybl.openloadflow.network.FirstSlackBusSelector;
import com.powsybl.openloadflow.network.LfBus;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.impl.LfNetworkLoaderImpl;
import org.apache.commons.math3.complex.Complex;
import org.apache.commons.math3.complex.ComplexUtils;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Admittance matrix of a single phase shifting transformer between two buses (no other element in the matrix).
 * With the ideal transformer {@code k = rho exp(j alpha)} on side 1 followed by the series admittance
 * {@code y = 1 / (r + jx)}, and without shunt admittance: {@code I1 = |k|^2 y V1 - conj(k) y V2} and
 * {@code I2 = -k y V1 + y V2}. The general reference, shunt admittances and ratio included, is independent of the
 * admittance code: the branch flows computed by the AC load flow of the same network.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class AdmittanceMatrixPhaseShiftTest {

    private static final double SB = 100; // MVA, OLF per unit base power
    private static final double R = 2.0; // ohm, on the side 2 (225 kV) base
    private static final double X = 25.0; // ohm

    /** Per unit: the matrix entries are exact up to rounding, the flows come from a tightly converged state of the same model. */
    private static final double TOLERANCE = 1e-9;

    private static Network createNetwork(double alphaDegrees, double ratedU1, double b) {
        Network network = Network.create("pst", "test");
        Substation s = network.newSubstation().setId("S").add();
        VoltageLevel vl1 = s.newVoltageLevel().setId("VL1").setNominalV(400).setTopologyKind(TopologyKind.BUS_BREAKER).add();
        vl1.getBusBreakerView().newBus().setId("B1").add();
        vl1.newGenerator().setId("G").setConnectableBus("B1").setBus("B1").setTargetP(80).setMinP(0).setMaxP(200)
                .setLocalTargetV(405)
                .newVoltageRegulation().withRegulating(true).withMode(RegulationMode.VOLTAGE).add()
                .add();
        VoltageLevel vl2 = s.newVoltageLevel().setId("VL2").setNominalV(225).setTopologyKind(TopologyKind.BUS_BREAKER).add();
        vl2.getBusBreakerView().newBus().setId("B2").add();
        vl2.newLoad().setId("LD").setConnectableBus("B2").setBus("B2").setP0(80).setQ0(30).add();
        TwoWindingsTransformer twt = s.newTwoWindingsTransformer().setId("PST")
                .setVoltageLevel1("VL1").setBus1("B1").setConnectableBus1("B1")
                .setVoltageLevel2("VL2").setBus2("B2").setConnectableBus2("B2")
                .setRatedU1(ratedU1).setRatedU2(225).setR(R).setX(X).setG(0).setB(b)
                .add();
        twt.newPhaseTapChanger().setTapPosition(0).setRegulating(false)
                .beginStep().setAlpha(alphaDegrees).setRho(1).setR(0).setX(0).setG(0).setB(0).endStep()
                .add();
        return network;
    }

    /** Entries Y11, Y12, Y21, Y22 (per unit) of the admittance matrix built by OLF for the transformer. */
    private static Complex[] admittances(Network network) {
        LfNetwork lfNetwork = LfNetwork.load(network, new LfNetworkLoaderImpl(), new FirstSlackBusSelector()).get(0);
        LfBus bus1 = lfNetwork.getBusById("VL1_0");
        LfBus bus2 = lfNetwork.getBusById("VL2_0");
        VariableSet<AdmittanceVariableType> variables = new VariableSet<>();
        var ySystem = AdmittanceEquationSystem.create(lfNetwork, variables);
        try (var y = AdmittanceMatrix.create(ySystem, new DenseMatrixFactory())) {
            DenseMatrix m = y.getMatrix().toDense();
            return new Complex[] {
                entry(m, variables, ySystem, bus1, bus1),
                entry(m, variables, ySystem, bus1, bus2),
                entry(m, variables, ySystem, bus2, bus1),
                entry(m, variables, ySystem, bus2, bus2)
            };
        }
    }

    /** Complex admittance {@code d(Ix + j Iy) / dVx} of the current equations of a bus with respect to the voltage of a bus. */
    private static Complex entry(DenseMatrix m, VariableSet<AdmittanceVariableType> variables, AdmittanceEquationSystem ySystem, LfBus equationBus, LfBus variableBus) {
        // rows of the matrix: variables, columns: equations
        int vx = variables.getVariable(variableBus.getNum(), AdmittanceVariableType.BUS_ADM_VX).getRow();
        int ix = ySystem.getEquationSystem().getEquation(equationBus.getNum(), AdmittanceEquationType.BUS_ADM_IX).orElseThrow().getColumn();
        int iy = ySystem.getEquationSystem().getEquation(equationBus.getNum(), AdmittanceEquationType.BUS_ADM_IY).orElseThrow().getColumn();
        return new Complex(m.get(vx, ix), m.get(vx, iy));
    }

    private static Complex voltage(Bus bus) {
        return ComplexUtils.polar2Complex(bus.getV() / bus.getVoltageLevel().getNominalV(), Math.toRadians(bus.getAngle()));
    }

    /**
     * Power flows {@code S = V conj(Y V)} computed from the admittance matrix and the voltages of the AC load flow,
     * against the terminal flows of the AC load flow.
     */
    private static void checkFlows(double alphaDegrees, double ratedU1, double b) {
        Network network = createNetwork(alphaDegrees, ratedU1, b);
        // provider found by name: the admittance package (and its tests) must not depend on the load flow provider
        LoadFlowResult result = LoadFlow.find("OpenLoadFlow").run(network, new LoadFlowParameters().setDistributedSlack(false));
        assertEquals(LoadFlowResult.Status.FULLY_CONVERGED, result.getStatus());
        TwoWindingsTransformer twt = network.getTwoWindingsTransformer("PST");
        Complex v1 = voltage(twt.getTerminal1().getBusView().getBus());
        Complex v2 = voltage(twt.getTerminal2().getBusView().getBus());
        Complex s1 = new Complex(twt.getTerminal1().getP(), twt.getTerminal1().getQ()).divide(SB);
        Complex s2 = new Complex(twt.getTerminal2().getP(), twt.getTerminal2().getQ()).divide(SB);

        Complex[] y = admittances(network);
        Complex i1 = y[0].multiply(v1).add(y[1].multiply(v2));
        Complex i2 = y[2].multiply(v1).add(y[3].multiply(v2));
        // power flowing from the bus into the branch (terminal convention)
        assertSame(s1, v1.multiply(i1.conjugate()), "S1");
        assertSame(s2, v2.multiply(i2.conjugate()), "S2");
    }

    private static Complex seriesAdmittance() {
        double zb = 225.0 * 225.0 / SB;
        return new Complex(R / zb, X / zb).reciprocal();
    }

    private static void assertSame(Complex expected, Complex actual, String name) {
        assertEquals(expected.getReal(), actual.getReal(), TOLERANCE, name + " real part");
        assertEquals(expected.getImaginary(), actual.getImaginary(), TOLERANCE, name + " imaginary part");
    }

    @ParameterizedTest
    @ValueSource(doubles = {5, 20, -20, 60})
    void testY21(double alphaDegrees) {
        // Y21 = -k y with k = exp(j alpha) (ratio 1, no shunt admittance)
        Complex expected = seriesAdmittance().multiply(ComplexUtils.polar2Complex(1, Math.toRadians(alphaDegrees))).negate();
        assertSame(expected, admittances(createNetwork(alphaDegrees, 400, 0))[2], "Y21");
    }

    @ParameterizedTest
    @ValueSource(doubles = {5, 20, -20, 60})
    void testY12(double alphaDegrees) {
        // Y12 = -conj(k) y with k = exp(j alpha); also Y12 = y conj(Y21 / y), whatever the angle convention
        Complex y = seriesAdmittance();
        Complex expected = y.multiply(ComplexUtils.polar2Complex(1, -Math.toRadians(alphaDegrees))).negate();
        Complex[] admittances = admittances(createNetwork(alphaDegrees, 400, 0));
        assertSame(expected, admittances[1], "Y12");
        assertSame(y.multiply(admittances[2].divide(y).conjugate()), admittances[1], "Y12 from Y21");
    }

    @ParameterizedTest
    @ValueSource(doubles = {5, 20, -20, 60})
    void testDiagonal(double alphaDegrees) {
        // Y11 = Y22 = y (ratio 1, no shunt admittance), independent of the phase shift
        Complex[] admittances = admittances(createNetwork(alphaDegrees, 400, 0));
        assertSame(seriesAdmittance(), admittances[0], "Y11");
        assertSame(seriesAdmittance(), admittances[3], "Y22");
    }

    @Test
    void testNoPhaseShift() {
        checkFlows(0, 400, 0);
    }

    /** Phase shift, then also with an off-nominal ratio (410 kV rated on side 1) and a magnetizing susceptance. */
    @ParameterizedTest
    @CsvSource({"5, 400, 0", "20, 400, 0", "-20, 400, 0", "20, 410, 0", "-20, 410, 1e-4"})
    void testFlows(double alphaDegrees, double ratedU1, double b) {
        checkFlows(alphaDegrees, ratedU1, b);
    }
}
