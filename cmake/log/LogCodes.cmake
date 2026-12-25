# ==============================================================================
# @file LogCodes.cmake
# @brief Defines the official Cognitive CMake logging codes and severity levels.
#
# This file contains the centralized registry of log codes used by Cognitive's
# CMake managers and providers.
#
# Each entry follows the format:
#   "CATEGORY|CODE|SEVERITY"
#
# Categories identify the subsystem responsible for the message, while codes
# uniquely identify individual logging events within that category.
#
# Supported severity levels:
#   INFO        - General information and process status.
#   WARNING     - Non-fatal issues that may affect available capabilities.
#   ERROR       - Errors reported without immediately terminating configuration.
#   FATAL_ERROR - Critical errors that terminate CMake configuration.
#
# Available categories:
#   DEPENDENCY - Dependency discovery, validation, requirements and resolution.
#   FETCH      - Dependency source acquisition.
#   BUILD      - Dependency configuration and build operations.
#   BACKEND    - Backend initialization and availability.
#   MODULE     - Optional module initialization and availability.
#   PACKAGE    - Package manager detection and package discovery.
#   VERSION    - Project version validation and generated version headers.
#   CONFIG     - Generated configuration headers.
#   OPTION     - Build option initialization and validation.
#   TARGET     - Library target assembly.
#   DEVELOP    - Development environment: flags, sanitizers, tests, examples.
#
# Log codes are intended to remain stable across Cognitive releases so that
# build logs, diagnostics and issue reports can reference them consistently.
#
# This file only defines logging metadata. It does not execute dependency
# resolution, determine build behavior or perform any installation operation.
# ==============================================================================

set(COGNITIVE_LOG_CODES
    # --------------------------------------------------------------------------
    # Dependency discovery
    # --------------------------------------------------------------------------

    "DEPENDENCY|001|INFO"         # Searching for dependency
    "DEPENDENCY|002|INFO"         # Dependency found
    "DEPENDENCY|003|WARNING"      # Dependency not found
    "DEPENDENCY|004|INFO"         # Validating dependency
    "DEPENDENCY|005|ERROR"        # Dependency validation failed
    "DEPENDENCY|006|INFO"         # Dependency is required
    "DEPENDENCY|007|INFO"         # Dependency is optional
    "DEPENDENCY|008|FATAL_ERROR"  # Required dependency unavailable
    "DEPENDENCY|009|WARNING"      # Optional dependency disabled
    "DEPENDENCY|010|INFO"         # Selecting dependency provider
    "DEPENDENCY|011|INFO"         # Trying system provider
    "DEPENDENCY|012|INFO"         # Trying package manager provider
    "DEPENDENCY|013|INFO"         # Trying Git provider
    "DEPENDENCY|014|WARNING"      # Provider unavailable
    "DEPENDENCY|015|ERROR"        # All dependency providers failed
    "DEPENDENCY|016|WARNING"      # Dependency version mismatch
    "DEPENDENCY|017|INFO"         # Dependency version accepted
    "DEPENDENCY|018|WARNING"      # Dependency version unsupported
    "DEPENDENCY|019|INFO"         # Dependency resolution completed
    "DEPENDENCY|020|FATAL_ERROR"  # Dependency configuration is invalid
    "DEPENDENCY|021|INFO"          # Dependency provided by the user
    "DEPENDENCY|022|INFO"          # Install policy of a dependency
    "DEPENDENCY|023|INFO"          # Capability available
    "DEPENDENCY|024|INFO"          # Capability unavailable
    "DEPENDENCY|025|INFO"          # Dependency resolved through a provider
    "DEPENDENCY|026|WARNING"       # Optional dependency unavailable, build continues
    "DEPENDENCY|027|INFO"          # Dependency not found by a search
    "DEPENDENCY|028|INFO"          # Checking the dependencies directory

    # --------------------------------------------------------------------------
    # Fetch
    # --------------------------------------------------------------------------

    "FETCH|001|INFO"              # Trying to acquire dependency
    "FETCH|002|INFO"              # Fetch started
    "FETCH|003|INFO"              # Fetch completed
    "FETCH|004|ERROR"             # Fetch failed
    "FETCH|005|WARNING"           # Fetch skipped
    "FETCH|006|INFO"              # Fetch source already available
    "FETCH|007|ERROR"             # Invalid fetch source
    "FETCH|008|FATAL_ERROR"       # Required source acquisition failed
    "FETCH|009|WARNING"            # Could not acquire a dependency

    # --------------------------------------------------------------------------
    # Build
    # --------------------------------------------------------------------------

    "BUILD|001|INFO"              # Configuring dependency
    "BUILD|002|INFO"              # Building dependency
    "BUILD|003|INFO"              # Build completed
    "BUILD|004|ERROR"             # Build failed
    "BUILD|005|WARNING"           # Build skipped
    "BUILD|006|INFO"              # Build configuration accepted
    "BUILD|007|ERROR"             # Invalid build configuration
    "BUILD|008|FATAL_ERROR"       # Required dependency build failed
    "BUILD|009|INFO"               # Installing a dependency into a directory
    "BUILD|010|WARNING"            # Could not build a dependency
    "BUILD|011|INFO"               # Dependency operation in progress
    "BUILD|012|WARNING"            # Building a large dependency can take long

    # --------------------------------------------------------------------------
    # Backend
    # --------------------------------------------------------------------------

    "BACKEND|001|INFO"            # Initializing backend
    "BACKEND|002|INFO"            # Backend enabled
    "BACKEND|003|WARNING"         # Backend disabled
    "BACKEND|004|ERROR"           # Backend initialization failed
    "BACKEND|005|INFO"            # Backend capability detected
    "BACKEND|006|WARNING"         # Backend capability unavailable
    "BACKEND|007|INFO"            # Falling back to another backend
    "BACKEND|008|ERROR"           # Backend operation failed
    "BACKEND|009|FATAL_ERROR"     # Required backend unavailable

    # --------------------------------------------------------------------------
    # Module
    # --------------------------------------------------------------------------

    "MODULE|001|INFO"             # Initializing module
    "MODULE|002|INFO"             # Module enabled
    "MODULE|003|WARNING"          # Module disabled
    "MODULE|004|ERROR"            # Module initialization failed
    "MODULE|005|INFO"             # Module dependencies validated
    "MODULE|006|WARNING"          # Module dependencies unavailable
    "MODULE|007|INFO"             # Module configuration completed
    "MODULE|008|FATAL_ERROR"      # Required module initialization failed

    # --------------------------------------------------------------------------
    # Package manager
    # --------------------------------------------------------------------------

    "PACKAGE|001|INFO"            # Detecting package managers
    "PACKAGE|002|INFO"            # Package manager detected
    "PACKAGE|003|INFO"            # Searching for package
    "PACKAGE|004|INFO"            # Package found
    "PACKAGE|005|WARNING"         # Package not found
    "PACKAGE|006|WARNING"         # Package manager unavailable
    "PACKAGE|007|INFO"            # Package manager selected
    "PACKAGE|008|ERROR"           # Package manager operation failed
    "PACKAGE|009|INFO"            # Package manager initialized
    "PACKAGE|010|WARNING"         # Package manager skipped
    "PACKAGE|011|ERROR"           # Package manager configuration invalid
    "PACKAGE|012|FATAL_ERROR"     # Required package manager operation failed
    "PACKAGE|013|INFO"             # Installing a package
    "PACKAGE|014|INFO"             # Package installed
    "PACKAGE|015|WARNING"          # Could not install a package
    "PACKAGE|016|WARNING"          # Package manager cannot install into a directory: skipped

    # --------------------------------------------------------------------------
    # Version management
    # --------------------------------------------------------------------------

    "VERSION|001|INFO"             # Reading project version
    "VERSION|002|INFO"             # Version validated
    "VERSION|003|INFO"             # Generating version header
    "VERSION|004|INFO"             # Version header generated
    "VERSION|005|WARNING"          # Version information incomplete
    "VERSION|006|FATAL_ERROR"      # Project version unavailable
    "VERSION|007|FATAL_ERROR"      # Version template unavailable
    "VERSION|008|FATAL_ERROR"      # Version header generation failed
    "VERSION|009|INFO"             # Version header already up to date
    "VERSION|010|WARNING"          # Version metadata is inconsistent
    "VERSION|011|ERROR"            # Invalid version format
    "VERSION|012|FATAL_ERROR"      # Invalid required version components

    # --------------------------------------------------------------------------
    # Generated configuration headers
    # --------------------------------------------------------------------------

    "CONFIG|001|INFO"              # Generating configuration header
    "CONFIG|002|INFO"              # Configuration header generated
    "CONFIG|003|FATAL_ERROR"       # Configuration template unavailable
    "CONFIG|004|FATAL_ERROR"       # Configuration header generation failed

    # --------------------------------------------------------------------------
    # Options
    # --------------------------------------------------------------------------

    "OPTION|001|INFO"              # Options initialized
    "OPTION|002|FATAL_ERROR"       # Invalid option value

    # --------------------------------------------------------------------------
    # Library target
    # --------------------------------------------------------------------------

    "TARGET|001|INFO"              # Creating library target
    "TARGET|002|INFO"              # Library target ready

    # --------------------------------------------------------------------------
    # Development environment
    # --------------------------------------------------------------------------

    "DEVELOP|001|INFO"             # Development environment enabled
    "DEVELOP|002|INFO"             # Sanitizer enabled
    "DEVELOP|003|FATAL_ERROR"      # Invalid sanitizer
    "DEVELOP|004|INFO"             # Tests enabled
    "DEVELOP|005|INFO"             # Examples enabled
    "DEVELOP|006|INFO"             # Playground enabled
    "DEVELOP|007|INFO"             # Vision tests enabled
    "DEVELOP|008|INFO"             # Vision examples enabled
    "DEVELOP|009|WARNING"          # Vision tests/examples requested but vision is off
    "DEVELOP|010|INFO"             # Learn tests enabled
    "DEVELOP|011|WARNING"          # Learn tests requested but learn is off
    "DEVELOP|012|INFO"             # Wave tests enabled
    "DEVELOP|013|INFO"             # Wave examples enabled
    "DEVELOP|014|WARNING"          # Wave tests/examples requested but wave is off
)
