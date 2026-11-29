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
 *     <li><b>Input</b>: a square pattern in compressed sparse column form ({@link
 *     com.powsybl.openloadflow.lu.CscPattern}), where duplicates are summed, explicit zeros are kept and rows may be
 *     unsorted, and the values as a plain array in entry order ({@link com.powsybl.openloadflow.lu.CscMatrix}).</li>
 *     <li><b>Pairing and blocks</b>: each column is paired with a row (given by the caller, e.g. a bus active power
 *     balance with the bus voltage angle, otherwise computed structurally), and the paired items are grouped into
 *     small blocks (e.g. the 2x2 block of an AC bus). The factorization works on the paired, block-permuted matrix
 *     {@code P A Q = L (D U)}, with {@code L} unit block lower triangular, {@code D} block diagonal and {@code D U}
 *     block upper triangular stored unnormalized.</li>
 *     <li><b>Ordering</b>: exact minimum degree on the block graph (Tinney and Walker, scheme 2), dense nodes
 *     postponed, ties broken by the smallest elimination tree level, followed by a postorder of the elimination
 *     tree.</li>
 *     <li><b>Symbolic analysis</b>: elimination tree and pattern of the factors of the symmetrized block pattern,
 *     and a map from each caller entry to its place in the factorization, computed once per structure.</li>
 *     <li><b>Numeric factorization</b>: left-looking static block LU. Pivoting is static across blocks and partial
 *     inside each diagonal block, chosen from the current values at every factorization, so that there is no stale
 *     pivot sequence. Power-of-2 row and column scale factors are used for pivot choices and indicators only.</li>
 *     <li><b>Accuracy control</b>: growth indicators computed during the factorization arm iterative refinement only
 *     when needed; tiny pivots are perturbed and flagged; a condition estimate decides whether a matrix is reported
 *     singular.</li>
 *     <li><b>Solves</b>: dense right-hand sides in both orientations, and sparse right-hand sides with selected
 *     outputs, restricted to the elimination tree paths of the right-hand side and of the outputs (the pattern is
 *     symmetrized, so these paths are the reach of both triangular solves).</li>
 * </ol>
 *
 * <h2>Accuracy policy</h2>
 * Accuracy is measured by the componentwise backward error
 * {@code berr = max_i |b - A x|_i / (|A| |x| + |b|)_i}, with the normwise denominator of Arioli, Demmel and Duff on
 * rows where the componentwise one vanishes. The forward error is then bounded by about {@code condcw * berr}, with
 * {@code condcw} the componentwise condition number of the system. Target: {@code berr <= 1e-12} on every solve
 * returned, {@code <= 1e-13} on non-stressed matrices.
 * <ul>
 *     <li>The factorization computes, on the virtually scaled matrix, the smallest pivot, the largest entry of {@code L}
 *     and the reciprocal pivot growth. Refinement is armed when an entry of {@code L} exceeds 1e3, the growth indicator
 *     is below 1e-2, their ratio {@code maxL / rgrowth} exceeds 1e4 (each within its threshold, together large: an
 *     unrefined backward error of 5.5e-11 was found on a synthetic 6x6 matrix) or a pivot was perturbed. These
 *     thresholds come from 480 real Open Load Flow solves (RTE 1888 and 6515: load flows, security and sensitivity
 *     analyses, stressed and diverging Newton iterates), where static pivoting reached {@code berr <= 6.3e-12} unrefined
 *     and {@code <= 3.5e-16} after one refinement step: they arm refinement on 4.0% of the solves (19 of the 477 with a
 *     right-hand side), including all those whose unrefined backward error exceeds 1e-13; unarmed solves had {@code berr
 *     <= 2.7e-14}.</li>
 *     <li>Refinement uses the original (unscaled) matrix and a residual in double precision, and stops when the
 *     backward error reaches 4 machine epsilons, stops decreasing by a factor 2, or after 3 steps (10 when a pivot was
 *     perturbed).</li>
 *     <li>A pivot whose scaled magnitude is below 1.5e-8 (about the square root of the machine epsilon) is perturbed to
 *     that magnitude (static pivoting, Li and Demmel), and the perturbation is corrected exactly in every solve by the
 *     Sherman-Morrison-Woodbury formula (up to 8 perturbed pivots; beyond, refinement corrects the perturbations).
 *     When a refined solve still misses 1e-12, the factorization is replaced, for its values, by a sparse LU with
 *     threshold partial pivoting (Gilbert-Peierls), which allocates; the matrix is reported singular if it finds no
 *     pivot, or by the condition estimate below. Real data
 *     never needed it (smallest scaled pivot 1.1e-5); synthetic matrices with badly scaled rows and columns or a
 *     singular leading block do.</li>
 *     <li>Singularity: whenever refinement is armed (a pivot perturbed, the smallest scaled pivot below 1e-8, or the
 *     growth indicators beyond their thresholds: an exactly zero pivot computed with a growth of 1e7 to 1e12 comes out
 *     as rounding noise around 1e-9 to 1e-6, above the pivot thresholds), the matrix is reported singular if the
 *     correction of the perturbations is singular, or if its 1-norm condition number, estimated (Hager-Higham) with
 *     exact solves, exceeds 1e12. The estimate is first computed on the matrix with the power-of-2 scaling of the
 *     factorization: an estimate in any scaling bounds the best-scaling one from above, so a value below 1e12 (and
 *     reliable, see below) supports the regular verdict. Otherwise it is computed again on the 1-norm equilibrated
 *     matrix, which rescues regular matrices that only look singular because of their scaling. Real data arms
 *     refinement, hence runs the estimate, on about 4% of the factorizations. On synthetic power-flow matrices with a lost angle reference {@code theta_ref
 *     - (1 - delta) theta_k}, the estimate is above 1.6e16 for {@code delta = 0}, in [1.5e13, 1.6e14] for 1e-12 and
 *     below 1.4e10 for 1e-8, against 15 to 800 for regular grids and at most 3.5e7 for random regular matrices with
 *     scale factors over 16 orders of magnitude. The backward error is never the criterion: singular systems are solved
 *     with tiny backward errors. A diverging Newton iterate that crosses both thresholds is reported singular instead
 *     of iterating further.</li>
 *     <li>The static factorization does not decide alone when it is doubtful: a singular verdict with perturbed pivots
 *     (a static pairing with exact zeros on its pivots, e.g. a structure mapped onto a reference one, gives factors
 *     with a growth up to 1e8 and more, which made the correction or the estimate report regular matrices singular), a
 *     regular verdict whose estimate the growth makes unreliable ({@code eps x growth x estimate > 1}, below 0.1 on
 *     real data), and an
 *     elimination of finite values that overflows (a cascade of perturbed pivots). The matrix is then factorized with
 *     threshold partial pivoting, whose growth per elimination step is bounded by 11, and its verdict decides: singular
 *     if it finds no pivot or if the condition estimate with its solves exceeds 1e12.</li>
 *     <li>Scaling: the verdict does not depend on power-of-2 row and column scale factors within 1e-8..1e8 (entry
 *     factors). Beyond, for matrices that are not fully indecomposable (e.g. block triangular), no equilibration is
 *     canonical and the estimate can exceed the threshold: a regular 4x4 block triangular matrix scaled by factors
 *     2^-40..2^41 gets an estimate of 2e14 and is reported singular.</li>
 * </ul>
 * All thresholds are {@link com.powsybl.openloadflow.lu.LuOptions options}.
 *
 * <h2>Thread model</h2>
 * Patterns, block structures, options and analysis results are immutable and can be shared between threads.
 * Numeric factorizations are mutable and must be confined to one thread at a time. There is no mutable static state,
 * and results are bit-identical for identical inputs, whatever the thread. Within a factorization, scale factors are
 * reused along a sequence of factorizations (a Newton sequence) and restart at a restore of the reference: results are
 * bit-identical for identical sequences since the last restore (or since the creation of the factorization), so that
 * they do not depend on the order of the contingencies nor on how they are split between threads. With a reference,
 * refactorizations of new values (Newton iterations, contingencies that do not change the zeros) depend only on the
 * values and the reference: partial relative to it, or full with its scale factors.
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
