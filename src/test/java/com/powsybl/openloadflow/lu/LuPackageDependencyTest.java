/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.lu;

import com.tngtech.archunit.core.domain.JavaClasses;
import com.tngtech.archunit.core.importer.ClassFileImporter;
import com.tngtech.archunit.core.importer.ImportOption;
import org.junit.jupiter.api.Test;

import static com.tngtech.archunit.lang.syntax.ArchRuleDefinition.noClasses;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * The solver package must stay self-contained (requirement R70): its production classes depend on {@code java.*}
 * only, so that it can be moved to another repository or module by a rename.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class LuPackageDependencyTest {

    private static void checkJavaOnly(String packageName) {
        JavaClasses classes = new ClassFileImporter()
                .withImportOption(ImportOption.Predefined.DO_NOT_INCLUDE_TESTS)
                .importPackages(packageName);
        noClasses().that().resideInAPackage(packageName)
                .should().dependOnClassesThat().resideOutsideOfPackages("java..", packageName)
                .check(classes);
    }

    @Test
    void dependsOnJavaOnly() {
        checkJavaOnly("com.powsybl.openloadflow.lu");
    }

    @Test
    void ruleDetectsOtherDependencies() {
        // the util package uses powsybl-core and SLF4J: the rule must reject it
        assertThrows(AssertionError.class, () -> checkJavaOnly("com.powsybl.openloadflow.util"));
    }
}
