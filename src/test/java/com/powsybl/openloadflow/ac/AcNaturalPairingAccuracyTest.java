/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.ac;

import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Network;
import com.powsybl.math.matrix.SparseMatrix;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.ac.equations.AcEquationSystemCreator;
import com.powsybl.openloadflow.ac.equations.AcEquationType;
import com.powsybl.openloadflow.ac.equations.AcStateVectorUtil;
import com.powsybl.openloadflow.ac.equations.AcVariableType;
import com.powsybl.openloadflow.equations.EquationSystem;
import com.powsybl.openloadflow.equations.EquationVector;
import com.powsybl.openloadflow.equations.JacobianMatrix;
import com.powsybl.openloadflow.equations.Vectors;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.MostMeshedSlackBusSelector;
import com.powsybl.openloadflow.network.impl.Networks;
import com.powsybl.openloadflow.network.util.UniformValueVoltageInitializer;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Accuracy of KLU solves with the natural equation/variable pairing.
 * <p>
 * KLU (default settings, BTF on) computes a structural maximum matching before factorizing. Without a pairing, the
 * vectorized Jacobian has almost no structural diagonal and the matching is arbitrary: KLU then pivots partially
 * (threshold 1e-3) inside poor blocks, and refactorizations that reuse the pivots of the first factorization
 * ({@code update(true)}, every Newton iteration) can lose a lot of accuracy. With the natural pairing on the
 * diagonal, KLU keeps it and every pivot is a dominant derivative.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class AcNaturalPairingAccuracyTest {

    /**
     * Bound on the componentwise backward error of each Newton solve. On the stressed IEEE 300 case below, paired KLU
     * solves measure 2.3e-14 and solves with the structural pairing only 7.8e-12 (on RTE 6515 Jacobians, the latter
     * reach up to 5.6e-4 and paired ones stay below 2e-14): the bound is 40 times the paired error. The unpaired error
     * is not asserted: on such a small case its margin over the bound depends on the platform and the KLU build.
     */
    private static final double MAX_BACKWARD_ERROR = 1e-12;

    private static final int NEWTON_ITERATIONS = 6;

    /**
     * Componentwise backward error (Oettli-Prager) of x as a solution of A^T x = b, A in compressed sparse columns:
     * max over the columns c of |b - A^T x|_c / (|A^T| |x| + |b|)_c.
     */
    private static double backwardError(SparseMatrix a, double[] x, double[] b) {
        int[] columnStart = a.getColumnStart();
        int[] rowIndices = a.getRowIndices();
        double[] values = a.getValues();
        double error = 0;
        for (int c = 0; c < a.getColumnCount(); c++) {
            double residual = b[c];
            double scale = Math.abs(b[c]);
            for (int k = columnStart[c]; k < columnStart[c + 1]; k++) {
                residual -= values[k] * x[rowIndices[k]];
                scale += Math.abs(values[k] * x[rowIndices[k]]);
            }
            if (scale > 0) {
                error = Math.max(error, Math.abs(residual) / scale);
            }
        }
        return error;
    }

    /**
     * Run Newton iterations from a flat start with KLU (first iteration: full factorization, next ones:
     * refactorization reusing the pivots) and return the largest backward error of the solves.
     */
    private static double maxNewtonBackwardError(Network network) {
        LfNetwork lfNetwork = Networks.load(network, new MostMeshedSlackBusSelector()).get(0);
        EquationSystem<AcVariableType, AcEquationType> equationSystem = new AcEquationSystemCreator(lfNetwork).create();
        AcStateVectorUtil.initStateVector(lfNetwork, equationSystem, new UniformValueVoltageInitializer());
        double maxError = 0;
        try (var targetVector = new AcTargetVector(lfNetwork, equationSystem);
             var equationVector = new EquationVector<>(equationSystem);
             var j = new JacobianMatrix<>(equationSystem, new SparseMatrixFactory(), true, true)) {
            for (int iteration = 0; iteration < NEWTON_ITERATIONS; iteration++) {
                double[] mismatch = equationVector.getArray().clone();
                Vectors.minus(mismatch, targetVector.getArray());
                double[] dx = mismatch.clone();
                j.solveTransposed(dx);
                maxError = Math.max(maxError, backwardError((SparseMatrix) j.getMatrix(), dx, mismatch));
                equationSystem.getStateVector().minus(dx);
            }
        }
        return maxError;
    }

    @Test
    void testStressedIeee300() {
        // loads increased by 30%: a stressed operating point, where the arbitrary matching of KLU shows its error
        Network network = IeeeCdfNetworkFactory.create300();
        network.getLoadStream().forEach(load -> load.setP0(load.getP0() * 1.3).setQ0(load.getQ0() * 1.3));
        double pairedError = maxNewtonBackwardError(network);
        assertTrue(pairedError <= MAX_BACKWARD_ERROR, "backward error with the natural pairing: " + pairedError);
    }
}
