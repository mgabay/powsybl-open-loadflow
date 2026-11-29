/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.equations;

import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Network;
import com.powsybl.math.matrix.SparseMatrix;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.ac.equations.AcEquationSystemCreator;
import com.powsybl.openloadflow.ac.equations.AcEquationType;
import com.powsybl.openloadflow.ac.equations.AcStateVectorUtil;
import com.powsybl.openloadflow.ac.equations.AcVariableType;
import com.powsybl.openloadflow.lu.BlockStructure;
import com.powsybl.openloadflow.lu.LuAnalysis;
import com.powsybl.openloadflow.network.FirstSlackBusSelector;
import com.powsybl.openloadflow.network.LfBus;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.impl.Networks;
import com.powsybl.openloadflow.network.util.UniformValueVoltageInitializer;
import com.powsybl.openloadflow.util.lu.BlockLuMatrix;
import com.powsybl.openloadflow.util.lu.BlockLuMatrixFactory;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.Arrays;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests of the block LU solver matrix of {@link JacobianSolverLayout}: built at once from arrays with the blocks of the
 * model (decision D51 of the block LU solver design), it is the same matrix as built entry by entry, and each AC bus is
 * one 2x2 block whatever its equations, so that the solver runs its 2x2 kernel without padding, also on networks with
 * voltage controlled (PV) buses.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class JacobianSolverLayoutBlocksTest {

    static Stream<Arguments> networks() {
        return Stream.of(Arguments.of("ieee14", (Supplier<Network>) IeeeCdfNetworkFactory::create14),
                Arguments.of("ieee118", (Supplier<Network>) IeeeCdfNetworkFactory::create118),
                Arguments.of("ieee300", (Supplier<Network>) IeeeCdfNetworkFactory::create300));
    }

    private static EquationSystem<AcVariableType, AcEquationType> createEquationSystem(LfNetwork network) {
        EquationSystem<AcVariableType, AcEquationType> equationSystem = new AcEquationSystemCreator(network).create();
        AcStateVectorUtil.initStateVector(network, equationSystem, new UniformValueVoltageInitializer());
        return equationSystem;
    }

    private static void assertSameMatrix(SparseMatrix expected, SparseMatrix actual) {
        int n = expected.getColumnCount();
        int count = expected.getColumnStart()[n];
        assertArrayEquals(expected.getColumnStart(), Arrays.copyOf(actual.getColumnStart(), n + 1));
        assertArrayEquals(Arrays.copyOf(expected.getRowIndices(), count), Arrays.copyOf(actual.getRowIndices(), count));
        assertArrayEquals(Arrays.copyOf(expected.getValues(), count), Arrays.copyOf(actual.getValues(), count));
    }

    /**
     * The block LU solver matrix, built from arrays, has exactly the entries, in the same order, of the solver matrix
     * built entry by entry (KLU), before and after a value update through the element indexes of the entries.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("networks")
    void testSameMatrixAsEntryByEntry(String name, Supplier<Network> networkSupplier) {
        LfNetwork network = Networks.load(networkSupplier.get(), new FirstSlackBusSelector()).get(0);
        EquationSystem<AcVariableType, AcEquationType> equationSystem = createEquationSystem(network);
        // both Jacobian matrices record entry numbers (natural pairing with a model pairing that is not the identity):
        // they may share the equation system
        try (var sparse = new JacobianMatrix<>(equationSystem, new SparseMatrixFactory(), true, true);
             var blockLu = new JacobianMatrix<>(equationSystem, new BlockLuMatrixFactory(), true, true)) {
            JacobianSolverLayout sparseLayout = sparse.getSolverLayout();
            JacobianSolverLayout blockLuLayout = blockLu.getSolverLayout();
            assertInstanceOf(BlockLuMatrix.class, blockLuLayout.getSolverMatrix());
            assertArrayEquals(sparseLayout.getColumnPositions(), blockLuLayout.getColumnPositions());
            assertArrayEquals(sparseLayout.getRowPositions(), blockLuLayout.getRowPositions());
            assertSameMatrix((SparseMatrix) sparseLayout.getSolverMatrix(), blockLuLayout.getSolverMatrix().toSparse());

            // new state: values updated through the element index of each entry in each solver matrix
            StateVector state = equationSystem.getStateVector();
            double[] x = state.get().clone();
            for (int i = 0; i < x.length; i++) {
                x[i] *= 1 + 0.01 * ((i % 7) - 3);
            }
            state.set(x);
            assertSameMatrix((SparseMatrix) sparse.getSolverLayout().getSolverMatrix(), blockLu.getSolverLayout().getSolverMatrix().toSparse());
        }
    }

    /**
     * Each bus is one block of its two variables (also a voltage controlled bus, whose second equation is its voltage
     * target), each pair on the diagonal, and the analysis runs the 2x2 kernel without padding.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("networks")
    void testBusBlocks(String name, Supplier<Network> networkSupplier) {
        LfNetwork network = Networks.load(networkSupplier.get(), new FirstSlackBusSelector()).get(0);
        assertTrue(network.getBuses().stream().anyMatch(LfBus::isGeneratorVoltageControlled));
        EquationSystem<AcVariableType, AcEquationType> equationSystem = createEquationSystem(network);
        try (var j = new JacobianMatrix<>(equationSystem, new BlockLuMatrixFactory(), true, true)) {
            int n = equationSystem.getIndex().getColumnCount();
            BlockStructure blocks = ((BlockLuMatrix) j.getSolverLayout().getSolverMatrix()).getBlockStructure();
            assertEquals(n, j.getSolverLayout().getPairCount());
            for (int position = 0; position < n; position++) {
                assertEquals(position, blocks.pairedRow(position));
            }
            Map<String, Integer> blockOfVariable = JacobianSolverLayoutTestUtil.getSolverBlocks(j, equationSystem);
            Set<Integer> busBlocks = new HashSet<>();
            for (LfBus bus : network.getBuses()) {
                int phiBlock = blockOfVariable.get(bus.getId() + "/" + AcVariableType.BUS_PHI);
                assertEquals(phiBlock, blockOfVariable.get(bus.getId() + "/" + AcVariableType.BUS_V), bus.getId());
                assertTrue(busBlocks.add(phiBlock), bus.getId());
            }
            assertEquals(network.getBuses().size(), blocks.itemCount());

            LuAnalysis analysis = JacobianSolverLayoutTestUtil.analyzeSolverMatrix(j);
            assertEquals(2, analysis.kernelBlockSize());
            assertEquals(0, analysis.paddingCount());
            assertEquals(network.getBuses().size(), analysis.blockCount());
        }
    }
}
