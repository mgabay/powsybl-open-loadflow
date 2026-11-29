/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.equations;

import com.google.auto.service.AutoService;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Test hook on the creation of every AC and DC equation system, to exercise the pairing through whole analyses (load
 * flow, security analysis, sensitivity analysis) where the equation system is not reachable.
 * <p>
 * It is registered as an {@link EquationSystemPostProcessor}, which runs at the end of the equation system creators,
 * after they set their pairing. It does nothing unless a test sets a {@link Mode}: always set the mode in a
 * try/finally block (see {@link #with}), as the hook is global to the JVM.
 * <ul>
 *     <li>{@link Mode#STRUCTURAL_ONLY} removes the model pairing: only the structural rules S1 and S2 remain. This is
 *     the reference of the "results with and without pairing" checks.</li>
 *     <li>{@link Mode#RECORD} wraps the model pairing to record, at each structure change, how many columns the model
 *     pairing alone left unpaired (before the structural rules).</li>
 * </ul>
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
@AutoService(EquationSystemPostProcessor.class)
public class PairingTestHook implements EquationSystemPostProcessor {

    public enum Mode {
        NONE,
        STRUCTURAL_ONLY,
        RECORD
    }

    /**
     * One pairing computation of the model pairing.
     *
     * @param columnCount number of active equations
     * @param unpairedColumns names of the equations left unpaired by the model pairing
     */
    public record Computation(int columnCount, List<String> unpairedColumns) {
    }

    private static final AtomicReference<Mode> MODE = new AtomicReference<>(Mode.NONE);

    private static final List<Computation> COMPUTATIONS = new CopyOnWriteArrayList<>();

    /**
     * Run a task with a hook mode, and restore {@link Mode#NONE} afterwards.
     */
    public static void with(Mode mode, Runnable task) {
        COMPUTATIONS.clear();
        MODE.set(mode);
        try {
            task.run();
        } finally {
            MODE.set(Mode.NONE);
        }
    }

    /**
     * Computations recorded since the last {@link #with}, in {@link Mode#RECORD} mode.
     */
    public static List<Computation> getComputations() {
        return List.copyOf(COMPUTATIONS);
    }

    @Override
    public void onCreate(EquationSystem<?, ?> equationSystem) {
        onCreateTyped(equationSystem);
    }

    private static <V extends Enum<V> & Quantity, E extends Enum<E> & Quantity> void onCreateTyped(EquationSystem<V, E> equationSystem) {
        switch (MODE.get()) {
            case STRUCTURAL_ONLY -> equationSystem.setVariablePairing(null);
            case RECORD -> {
                EquationVariablePairing<V, E> pairing = equationSystem.getVariablePairing();
                if (pairing != null) {
                    equationSystem.setVariablePairing(context -> {
                        pairing.pair(context);
                        int columnCount = equationSystem.getIndex().getColumnCount();
                        List<String> columnNames = equationSystem.getColumnNames();
                        List<String> unpaired = new ArrayList<>();
                        for (int column = 0; column < columnCount; column++) {
                            if (((JacobianPairing<V, E>) context).getPairedRow(column) == -1) {
                                unpaired.add(columnNames.get(column));
                            }
                        }
                        COMPUTATIONS.add(new Computation(columnCount, unpaired));
                    });
                }
            }
            default -> {
                // nothing
            }
        }
    }
}
