# ==============================================================================
# @file OptionManager.cmake
# @brief Declares the build options.
#
# The options of the plug-ins (COGNITIVE_USE_<NAME>, the install flags of each
# dependency, ...) are declared by the plug-in files themselves, so loading the
# plug-ins is part of initializing the options.
# ==============================================================================

include_guard(GLOBAL)

include(utils/Registry)

function(cognitive_initialize_options)
    option(COGNITIVE_VERBOSE "Print informational configure messages" ${COGNITIVE_IS_TOP_LEVEL})

    option(COGNITIVE_BUILD_TESTS      "Build the test suite"            ${COGNITIVE_IS_TOP_LEVEL})
    option(COGNITIVE_BUILD_EXAMPLES   "Build the examples"              ${COGNITIVE_IS_TOP_LEVEL})
    option(COGNITIVE_BUILD_PLAYGROUND "Build the development playground" ${COGNITIVE_IS_TOP_LEVEL})

    # Vision has its own tests (tests_vision/) and examples (examples_vision/), kept apart
    # from the core ones. They are built only when COGNITIVE_USE_VISION is ON.
    option(COGNITIVE_BUILD_VISION_TESTS    "Build the vision test suite (needs COGNITIVE_USE_VISION)" ${COGNITIVE_IS_TOP_LEVEL})
    option(COGNITIVE_BUILD_VISION_EXAMPLES "Build the vision examples (needs COGNITIVE_USE_VISION)"   ${COGNITIVE_IS_TOP_LEVEL})

    # Learn has its own tests (tests_learn/), kept apart from the core ones. They are built only
    # when COGNITIVE_USE_LEARN is ON.
    option(COGNITIVE_BUILD_LEARN_TESTS "Build the learn test suite (needs COGNITIVE_USE_LEARN)" ${COGNITIVE_IS_TOP_LEVEL})

    # Wave: its own tests (tests_wave/) and examples (examples_wave/), only when COGNITIVE_USE_WAVE is ON.
    option(COGNITIVE_BUILD_WAVE_TESTS    "Build the wave test suite (needs COGNITIVE_USE_WAVE)" ${COGNITIVE_IS_TOP_LEVEL})
    option(COGNITIVE_BUILD_WAVE_EXAMPLES "Build the wave examples (needs COGNITIVE_USE_WAVE)"   ${COGNITIVE_IS_TOP_LEVEL})

    set(COGNITIVE_SANITIZER "" CACHE STRING
        "Sanitizers for tests/examples, comma-separated: address | thread | undefined (empty = none). Example: address,undefined")
    set_property(CACHE COGNITIVE_SANITIZER PROPERTY STRINGS "" address thread undefined)

    # Dependency management (see DependencyManager.cmake).
    set(COGNITIVE_DEPENDENCY_DIR "${PROJECT_SOURCE_DIR}/libraries" CACHE PATH
        "Where dependencies are installed or built when the library manages them")
    set(COGNITIVE_PACKAGE_MANAGER "auto" CACHE STRING
        "Package manager used by TRY_INSTALL: auto | none | pacman | pkg | apk | apt | dnf | brew")
    set_property(CACHE COGNITIVE_PACKAGE_MANAGER PROPERTY STRINGS auto none pacman pkg apk apt dnf brew)
    option(COGNITIVE_TRY_INSTALL_ALL
        "TRY_INSTALL for every dependency: install missing ones with the package manager" OFF)
    option(COGNITIVE_FORCE_INSTALL_ALL
        "FORCE_INSTALL for every dependency: clone and build missing ones from source" OFF)

    if(NOT COGNITIVE_PACKAGE_MANAGER MATCHES "^(auto|none|pacman|pkg|apk|apt|dnf|brew)$")
        cognitive_log(FATAL_ERROR OPTION 002 "option=COGNITIVE_PACKAGE_MANAGER"
            "reason=expected auto, none, pacman, pkg, apk, apt, dnf or brew")
    endif()

    cognitive_load_plugins(dependency)
    cognitive_load_plugins(backend)
    cognitive_load_plugins(module)

    cognitive_log(INFO OPTION 001)
endfunction()
