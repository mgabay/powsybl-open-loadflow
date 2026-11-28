/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */

/**
 * Pure Java sparse LU solver for the square, real, structurally almost symmetric linear systems of Open Load Flow.
 *
 * <h2>Scope and dependencies</h2>
 * The package is self-contained: it depends on {@code java.*} only (no Open Load Flow, powsybl-core or logging
 * classes), so that it can later move to its own module. Adapters to the powsybl-core {@code MatrixFactory} /
 * {@code LUDecomposition} API live outside of it. It does not log and does not read system properties: diagnostics
 * are returned as values.
 *
 * <h2>Algorithm outline</h2>
 * <ol>
 *     <li><b>Input</b>: a square pattern in compressed sparse column form ({@link com.powsybl.openloadflow.lu.CscPattern}),
 *     where duplicates are summed, explicit zeros are kept and rows may be unsorted, and the values as a plain array
 *     in entry order ({@link com.powsybl.openloadflow.lu.CscMatrix}).</li>
 *     <li><b>Pairing and blocks</b>: each column is paired with a row (given by the caller, e.g. a bus active power
 *     balance with the bus voltage angle, otherwise computed structurally), and the paired items are grouped into
 *     small blocks (e.g. the 2x2 block of an AC bus). The factorization works on the paired, block-permuted matrix
 *     {@code P A Q = L (D U)}, with {@code L} unit block lower triangular, {@code D} block diagonal and {@code D U}
 *     block upper triangular stored unnormalized.</li>
 *     <li><b>Ordering</b>: exact minimum degree on the block graph (Tinney and Walker, scheme 2), dense nodes
 *     postponed, followed by a postorder of the elimination tree.</li>
 *     <li><b>Symbolic analysis</b>: elimination tree and pattern of the factors of the symmetrized block pattern,
 *     and a map from each caller entry to its place in the factorization, computed once per structure.</li>
 *     <li><b>Numeric factorization</b>: left-looking static block LU. Pivoting is static across blocks and partial
 *     inside each diagonal block, chosen from the current values at every factorization, so that there is no stale
 *     pivot sequence. Power-of-2 row and column scale factors are used for pivot choices and indicators only.</li>
 *     <li><b>Accuracy control</b>: growth indicators computed during the factorization arm iterative refinement only
 *     when needed; tiny pivots are perturbed and flagged; a condition estimate decides whether a matrix is reported
 *     singular.</li>
 * </ol>
 *
 * <h2>Thread model</h2>
 * Patterns, block structures, options and analysis results are immutable and can be shared between threads.
 * Numeric factorizations are mutable and must be confined to one thread at a time. There is no mutable static state,
 * and results are bit-identical for identical inputs, whatever the thread.
 *
 * <h2>References</h2>
 * <ul>
 *     <li>T. A. Davis, "Direct Methods for Sparse Linear Systems", SIAM, 2006.</li>
 *     <li>W. F. Tinney, J. W. Walker, "Direct solutions of sparse network equations by optimally ordered triangular
 *     factorization", Proc. IEEE 55(11), 1967.</li>
 *     <li>N. J. Higham, "Accuracy and Stability of Numerical Algorithms", 2nd ed., SIAM, 2002.</li>
 *     <li>M. Arioli, J. W. Demmel, I. S. Duff, "Solving sparse linear systems with sparse backward error", SIAM J.
 *     Matrix Anal. Appl. 10(2), 1989.</li>
 * </ul>
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
package com.powsybl.openloadflow.lu;
