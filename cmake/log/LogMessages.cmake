# ==============================================================================
# @file LogMessages.cmake
# @brief Defines the message templates used by Cognitive's CMake logging system.
#
# This file contains the centralized collection of log message templates used
# by Cognitive's CMake managers and providers.
#
# Each entry follows the format:
#   "CATEGORY|CODE|MESSAGE"
#
# CATEGORY identifies the subsystem responsible for the message.
# CODE uniquely identifies the logging event within that category.
# MESSAGE defines the text displayed to the user.
#
# Messages may contain named placeholders enclosed in curly braces.
# These placeholders are replaced with runtime values by LogManager when
# the corresponding log message is generated.
#
# Example:
#   "DEPENDENCY|001|Searching for {dependency}."
#
# Common placeholders:
#   {dependency} - Dependency name.
#   {version}    - Detected or requested dependency version.
#   {provider}   - Provider or package manager name.
#   {reason}     - Failure or diagnostic explanation.
#   {backend}    - Backend name.
#   {module}     - Module name.
#   {output}     - Generated output path.
#   {path}       - File or directory path.
#   {source}     - Source location or repository.
#   {package}    - Package name.
#   {operation}  - Operation being performed.
#   {target}     - CMake target name.
#   {option}     - Build option name.
#   {sanitizer}  - Sanitizer name.
#
# Message identifiers must correspond to entries defined in LogCodes.cmake.
# Each CATEGORY and CODE combination must be unique.
#
# This file only defines message templates. It does not determine message
# severity, execute logging operations or control dependency resolution.
# ==============================================================================

set(COGNITIVE_LOG_MESSAGES
    # --------------------------------------------------------------------------
    # Dependency discovery
    # --------------------------------------------------------------------------

    "DEPENDENCY|001|Searching for {dependency}."
    "DEPENDENCY|002|Dependency found: {dependency} ({version})."
    "DEPENDENCY|003|Dependency not found: {dependency}."
    "DEPENDENCY|004|Validating dependency: {dependency}."
    "DEPENDENCY|005|Dependency validation failed: {dependency}. Reason: {reason}."
    "DEPENDENCY|006|Dependency is required: {dependency}."
    "DEPENDENCY|007|Dependency is optional: {dependency}."
    "DEPENDENCY|008|Required dependency is unavailable: {dependency}."
    "DEPENDENCY|009|Optional dependency disabled: {dependency}."
    "DEPENDENCY|010|Selecting provider for {dependency}."
    "DEPENDENCY|011|Trying system provider for {dependency}."
    "DEPENDENCY|012|Trying package manager provider for {dependency}."
    "DEPENDENCY|013|Trying Git provider for {dependency}."
    "DEPENDENCY|014|Provider unavailable for {dependency}: {provider}."
    "DEPENDENCY|015|All available providers failed for {dependency}. Reason: {reason}."
    "DEPENDENCY|016|Dependency version mismatch: {dependency}. Expected: {version}, found: {found_version}."
    "DEPENDENCY|017|Dependency version accepted: {dependency} ({version})."
    "DEPENDENCY|018|Unsupported dependency version: {dependency} ({version})."
    "DEPENDENCY|019|Dependency resolution completed: {dependency}."
    "DEPENDENCY|020|Invalid dependency configuration: {dependency}. Reason: {reason}."
    "DEPENDENCY|021|Using the dependency provided by the user: {dependency} ({path}). Nothing will be installed for it."
    "DEPENDENCY|022|Install policy for {dependency}: TRY_INSTALL={try}, FORCE_INSTALL={force}."
    "DEPENDENCY|023|Capability available: {provider}."
    "DEPENDENCY|024|Capability unavailable: {provider}."
    "DEPENDENCY|025|Dependency {dependency} resolved through {provider}."
    "DEPENDENCY|026|Optional dependency {dependency} is unavailable ({reason}). Continuing without it."
    "DEPENDENCY|027|Not found: {dependency} ({provider})."
    "DEPENDENCY|028|Checking {path} for a previously installed {dependency}."

    # --------------------------------------------------------------------------
    # Fetch
    # --------------------------------------------------------------------------

    "FETCH|001|Trying to acquire {dependency}."
    "FETCH|002|Fetching source for {dependency}: {source}."
    "FETCH|003|Source acquired successfully: {dependency}."
    "FETCH|004|Failed to acquire {dependency}. Reason: {reason}."
    "FETCH|005|Source acquisition skipped for {dependency}: {reason}."
    "FETCH|006|Source already available for {dependency}."
    "FETCH|007|Invalid fetch source for {dependency}: {source}."
    "FETCH|008|Failed to acquire required source for {dependency}."
    "FETCH|009|Could not acquire {dependency}: {reason}."

    # --------------------------------------------------------------------------
    # Build
    # --------------------------------------------------------------------------

    "BUILD|001|Configuring {dependency}."
    "BUILD|002|Building {dependency}."
    "BUILD|003|Build completed successfully: {dependency}."
    "BUILD|004|Build failed for {dependency}. Reason: {reason}."
    "BUILD|005|Build skipped for {dependency}: {reason}."
    "BUILD|006|Build configuration accepted: {dependency}."
    "BUILD|007|Invalid build configuration for {dependency}: {reason}."
    "BUILD|008|Failed to build required dependency: {dependency}."
    "BUILD|009|Installing {dependency} into {path}."
    "BUILD|010|Could not build {dependency}: {reason}."
    "BUILD|011|{dependency}: {operation}"
    "BUILD|012|{dependency} is a large library: building it from source can take a long time (log: {path})."

    # --------------------------------------------------------------------------
    # Backend
    # --------------------------------------------------------------------------

    "BACKEND|001|Initializing backend: {backend}."
    "BACKEND|002|Backend enabled: {backend}."
    "BACKEND|003|Backend disabled: {backend}. Reason: {reason}."
    "BACKEND|004|Backend initialization failed: {backend}. Reason: {reason}."
    "BACKEND|005|Backend capability detected: {backend}."
    "BACKEND|006|Backend capability unavailable: {backend}."
    "BACKEND|007|Falling back from {backend} to {fallback}."
    "BACKEND|008|Backend operation failed: {backend}. Reason: {reason}."
    "BACKEND|009|Required backend is unavailable: {backend}. Reason: {reason}."

    # --------------------------------------------------------------------------
    # Module
    # --------------------------------------------------------------------------

    "MODULE|001|Initializing module: {module}."
    "MODULE|002|Module enabled: {module}."
    "MODULE|003|Module disabled: {module}. Reason: {reason}."
    "MODULE|004|Module initialization failed: {module}. Reason: {reason}."
    "MODULE|005|Module dependencies validated: {module}."
    "MODULE|006|Module dependencies unavailable: {module}. Reason: {reason}."
    "MODULE|007|Module configuration completed: {module}."
    "MODULE|008|Required module initialization failed: {module}."

    # --------------------------------------------------------------------------
    # Package manager
    # --------------------------------------------------------------------------

    "PACKAGE|001|Detecting available package managers."
    "PACKAGE|002|Package manager detected: {provider}."
    "PACKAGE|003|Searching for package {package} using {provider}."
    "PACKAGE|004|Package found through {provider}: {package} ({version})."
    "PACKAGE|005|Package not found through {provider}: {package}."
    "PACKAGE|006|Package manager unavailable: {provider}."
    "PACKAGE|007|Selected package manager: {provider}."
    "PACKAGE|008|Package manager operation failed: {provider}. Reason: {reason}."
    "PACKAGE|009|Package manager initialized: {provider}."
    "PACKAGE|010|Package manager operation skipped: {provider}. Reason: {reason}."
    "PACKAGE|011|Invalid package manager configuration: {provider}. Reason: {reason}."
    "PACKAGE|012|Required package manager operation failed: {provider}."
    "PACKAGE|013|Installing package {package} with {provider}."
    "PACKAGE|014|Package installed: {package} ({provider})."
    "PACKAGE|015|Could not install package {package} with {provider}: {reason}."
    "PACKAGE|016|{provider} cannot install into a directory, so it is skipped: nothing is installed system wide ({package})."

    # --------------------------------------------------------------------------
    # Version management
    # --------------------------------------------------------------------------

    "VERSION|001|Reading project version information."
    "VERSION|002|Project version validated: {version}."
    "VERSION|003|Generating version header: {output}."
    "VERSION|004|Version header generated successfully: {output}."
    "VERSION|005|Project version information is incomplete: {reason}."
    "VERSION|006|Project version is not defined."
    "VERSION|007|Version template not found: {path}."
    "VERSION|008|Failed to generate version header: {reason}."
    "VERSION|009|Version header is already up to date: {output}."
    "VERSION|010|Project version metadata is inconsistent: {reason}."
    "VERSION|011|Invalid project version format: {version}."
    "VERSION|012|Required project version components are invalid: {reason}."

    # --------------------------------------------------------------------------
    # Generated configuration headers
    # --------------------------------------------------------------------------

    "CONFIG|001|Generating configuration header: {output}."
    "CONFIG|002|Configuration header generated successfully: {output}."
    "CONFIG|003|Configuration template not found: {path}."
    "CONFIG|004|Failed to generate configuration header: {reason}."

    # --------------------------------------------------------------------------
    # Options
    # --------------------------------------------------------------------------

    "OPTION|001|Build options initialized."
    "OPTION|002|Invalid value for option {option}: {reason}."

    # --------------------------------------------------------------------------
    # Library target
    # --------------------------------------------------------------------------

    "TARGET|001|Creating library target: {target}."
    "TARGET|002|Library target ready: {target}."

    # --------------------------------------------------------------------------
    # Development environment
    # --------------------------------------------------------------------------

    "DEVELOP|001|Development environment enabled."
    "DEVELOP|002|Sanitizer enabled: {sanitizer}."
    "DEVELOP|003|Invalid sanitizer '{sanitizer}'. Expected one of: {reason}."
    "DEVELOP|004|Tests enabled."
    "DEVELOP|005|Examples enabled."
    "DEVELOP|006|Playground enabled."
    "DEVELOP|007|Vision tests enabled."
    "DEVELOP|008|Vision examples enabled."
    "DEVELOP|009|{option} is ON but the vision module is off, so it is skipped. Configure with -DCOGNITIVE_USE_VISION=ON."
    "DEVELOP|010|Learn tests enabled."
    "DEVELOP|011|{option} is ON but the learn module is off, so it is skipped. Configure with -DCOGNITIVE_USE_LEARN=ON."
    "DEVELOP|012|Wave tests enabled."
    "DEVELOP|013|Wave examples enabled."
    "DEVELOP|014|{option} is ON but the wave module is off, so it is skipped. Configure with -DCOGNITIVE_USE_WAVE=ON."
)
