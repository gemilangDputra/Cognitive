# ==============================================================================
# @file DependencyManager.cmake
# @brief Finds, installs or builds the libraries Cognitive needs.
#
# One procedure for every dependency (required or optional):
#
#   1. detect what the machine can do: git, a package manager
#   2. search the system                                     -> found: use it
#   3. TRY_INSTALL on:  look the package up in the package manager and install
#                       it INTO THE DEPENDENCIES DIRECTORY (never system wide, no root):
#                       the packages are downloaded and unpacked there
#                       (pacman, apt, pkg on Termux, apk, dnf). A package manager that
#                       cannot do this (brew, pkg on FreeBSD) is skipped.
#   4. FORCE_INSTALL on: git clone the source and build it by hand
#                       (large libraries - ffmpeg, BLAS, LAPACK, oneDNN - warn first: it can take long)
#   5. still nothing:   optional -> warning and the build goes on
#                       required -> FATAL ERROR
#
# A source the user chose (-DCOGNITIVE_<NAME>_ROOT=<path>) is the only thing
# looked at: nothing is searched elsewhere or installed for it.
#
# Declared by a plug-in file (cmake/dependencies/*.cmake or cmake/backends/*.cmake):
#
#   cognitive_declare_dependency(<name>
#       [CORE]            resolved by cognitive_resolve_dependencies() and linked to `cognitive`
#       [NO_INSTALL]      nothing to install (no TRY/FORCE flags), e.g. Threads
#       [LARGE]           large library: FORCE_INSTALL works, but warns first that the build can take long
#       [AUTO_INSTALL]    FORCE_INSTALL defaults to ON: created without a flag, inside the dependencies directory (e.g. stb_image)
#       FIND <function>   function(<function> out_found out_targets out_version)
#       PACKAGES <manager>=<pkg>[+<pkg>...] ...   (manager: pacman pkg apk apt dnf brew)
#       GIT_URL <url> [GIT_TAG <tag>]
#       BUILD cmake|autotools|headers   [BUILD_ARGS ...] [HEADERS <globs>... HEADER_SUBDIR <dir>])
#
# Flags (one pair per dependency, plus ALL):
#   COGNITIVE_TRY_INSTALL_<NAME>   COGNITIVE_TRY_INSTALL_ALL
#   COGNITIVE_FORCE_INSTALL_<NAME> COGNITIVE_FORCE_INSTALL_ALL
#   COGNITIVE_<NAME>_ROOT          use this copy, install nothing
#   COGNITIVE_DEPENDENCY_DIR       where installs and builds go
#
# Public functions:
#   cognitive_resolve_dependencies()                       the CORE ones
#   cognitive_resolve_dependency(<name> REQUIRED|OPTIONAL [DIR <dir>])
#   cognitive_dependency_found(<name> <var>)
#   cognitive_dependency_targets(<name> <var>)
# ==============================================================================

include_guard(GLOBAL)

include(utils/Registry)
include(utils/Process)
include(utils/gitclone)

set(_COGNITIVE_PACKAGE_MANAGERS pacman pkg apk apt dnf brew)
set(_COGNITIVE_PM_PROGRAM_pacman pacman)
set(_COGNITIVE_PM_PROGRAM_pkg    pkg)
set(_COGNITIVE_PM_PROGRAM_apk    apk)
set(_COGNITIVE_PM_PROGRAM_apt    apt-get)
set(_COGNITIVE_PM_PROGRAM_dnf    dnf)
set(_COGNITIVE_PM_PROGRAM_brew   brew)

# ------------------------------------------------------------------------------
# Step 1: capabilities (git, package manager). Detected once.
# ------------------------------------------------------------------------------
function(cognitive_detect_capabilities)
    get_property(_ready GLOBAL PROPERTY COGNITIVE_CAPABILITIES_READY)
    if(_ready)
        return()
    endif()
    set_property(GLOBAL PROPERTY COGNITIVE_CAPABILITIES_READY TRUE)

    find_program(COGNITIVE_GIT_EXECUTABLE NAMES git)
    if(COGNITIVE_GIT_EXECUTABLE)
        cognitive_log(INFO DEPENDENCY 023 "provider=git")
    else()
        cognitive_log(INFO DEPENDENCY 024 "provider=git")
    endif()

    cognitive_log(INFO PACKAGE 001)
    set(_pm "")
    set(_program "")
    if(NOT COGNITIVE_PACKAGE_MANAGER STREQUAL "none")
        foreach(_key IN LISTS _COGNITIVE_PACKAGE_MANAGERS)
            if(COGNITIVE_PACKAGE_MANAGER STREQUAL "auto" OR COGNITIVE_PACKAGE_MANAGER STREQUAL _key)
                find_program(COGNITIVE_PM_${_key} NAMES ${_COGNITIVE_PM_PROGRAM_${_key}})
                if(COGNITIVE_PM_${_key})
                    set(_pm "${_key}")
                    set(_program "${COGNITIVE_PM_${_key}}")
                    break()
                endif()
            endif()
        endforeach()
    endif()

    if(_pm)
        cognitive_log(INFO PACKAGE 002 "provider=${_pm}")
        cognitive_log(INFO PACKAGE 007 "provider=${_pm}")
        cognitive_log(INFO DEPENDENCY 023 "provider=package manager (${_pm})")
    else()
        cognitive_log(INFO DEPENDENCY 024 "provider=package manager")
    endif()

    set_property(GLOBAL PROPERTY COGNITIVE_CAP_GIT "${COGNITIVE_GIT_EXECUTABLE}")
    set_property(GLOBAL PROPERTY COGNITIVE_CAP_PM "${_pm}")
    set_property(GLOBAL PROPERTY COGNITIVE_CAP_PM_PROGRAM "${_program}")
endfunction()

# ------------------------------------------------------------------------------
# Declaration and queries
# ------------------------------------------------------------------------------
function(cognitive_declare_dependency name)
    cmake_parse_arguments(PARSE_ARGV 1 _d
        "CORE;NO_INSTALL;LARGE;AUTO_INSTALL"
        "FIND;GIT_URL;GIT_TAG;BUILD;HEADER_SUBDIR"
        "PACKAGES;BUILD_ARGS;HEADERS")

    string(TOUPPER "${name}" _u)
    set_property(GLOBAL APPEND PROPERTY COGNITIVE_DEPENDENCIES "${name}")
    foreach(_field CORE NO_INSTALL LARGE FIND GIT_URL GIT_TAG BUILD HEADER_SUBDIR PACKAGES BUILD_ARGS HEADERS)
        set_property(GLOBAL PROPERTY COGNITIVE_DEP_${name}_${_field} "${_d_${_field}}")
    endforeach()

    if(NOT _d_NO_INSTALL)
        # AUTO_INSTALL: created without being asked, but only inside the dependencies
        # directory (git); a package manager only installs into that directory as well.
        if(_d_AUTO_INSTALL)
            set(_force_default ON)
        else()
            set(_force_default OFF)
        endif()
        option(COGNITIVE_TRY_INSTALL_${_u}
            "Install ${name} with the package manager when it is not found" OFF)
        option(COGNITIVE_FORCE_INSTALL_${_u}
            "Clone and build ${name} from source when nothing else worked" ${_force_default})
    endif()
    set(COGNITIVE_${_u}_ROOT "" CACHE PATH
        "Use this copy of ${name} (nothing is searched or installed for it)")
endfunction()

function(cognitive_dependency_found name out)
    get_property(_v GLOBAL PROPERTY COGNITIVE_DEP_${name}_FOUND)
    if(_v)
        set(${out} TRUE PARENT_SCOPE)
    else()
        set(${out} FALSE PARENT_SCOPE)
    endif()
endfunction()

function(cognitive_dependency_targets name out)
    get_property(_v GLOBAL PROPERTY COGNITIVE_DEP_${name}_TARGETS)
    set(${out} "${_v}" PARENT_SCOPE)
endfunction()

# kind: TRY | FORCE
function(_cognitive_install_flag kind name out)
    string(TOUPPER "${name}" _u)
    get_property(_no_install GLOBAL PROPERTY COGNITIVE_DEP_${name}_NO_INSTALL)
    if(NOT _no_install AND (COGNITIVE_${kind}_INSTALL_ALL OR COGNITIVE_${kind}_INSTALL_${_u}))
        set(${out} ON PARENT_SCOPE)
    else()
        set(${out} OFF PARENT_SCOPE)
    endif()
endfunction()

# The places the manager itself installs into (searched before anything is installed again).
function(_cognitive_local_prefixes dir out)
    set(_list "")
    foreach(_candidate "${dir}/install"
            "${dir}/pacman-root/usr" "${dir}/apt-root/usr" "${dir}/apk-root/usr" "${dir}/dnf-root/usr"
            "${dir}/apt-root/data/data/com.termux/files/usr")   # Termux keeps its prefix here
        if(IS_DIRECTORY "${_candidate}")
            list(APPEND _list "${_candidate}")
        endif()
    endforeach()
    set(${out} "${_list}" PARENT_SCOPE)
endfunction()

# ------------------------------------------------------------------------------
# One search. mode: SYSTEM (normal paths) | LOCAL (dependencies directory only)
#                   | USER (COGNITIVE_<NAME>_ROOT only)
# The result is left in the GLOBAL properties COGNITIVE_DEP_<name>_FOUND/_TARGETS/_VERSION.
# ------------------------------------------------------------------------------
function(_cognitive_dep_find name dir mode)
    string(TOUPPER "${name}" _u)
    get_property(_fn GLOBAL PROPERTY COGNITIVE_DEP_${name}_FIND)
    set_property(GLOBAL PROPERTY COGNITIVE_DEP_${name}_FOUND FALSE)

    set(_roots "")
    if(mode STREQUAL "USER")
        set(_roots "${COGNITIVE_${_u}_ROOT}")
    elseif(mode STREQUAL "LOCAL")
        _cognitive_local_prefixes("${dir}" _roots)
        if(NOT _roots)
            return()
        endif()
    endif()

    if(_roots)
        # Only these roots: the system must not answer for them.
        set(CMAKE_PREFIX_PATH "${_roots}")
        set(CMAKE_FIND_USE_CMAKE_SYSTEM_PATH FALSE)
        set(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH FALSE)
        set(CMAKE_FIND_USE_PACKAGE_REGISTRY FALSE)
        set(CMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY FALSE)
    endif()

    set(_found FALSE)
    set(_targets "")
    set(_version "")
    cmake_language(CALL ${_fn} _found _targets _version)

    if(_found)
        string(REPLACE ";" " " _version "${_version}")   # a library list must not reach the log as a list
        set_property(GLOBAL PROPERTY COGNITIVE_DEP_${name}_FOUND TRUE)
        set_property(GLOBAL PROPERTY COGNITIVE_DEP_${name}_TARGETS "${_targets}")
        set_property(GLOBAL PROPERTY COGNITIVE_DEP_${name}_VERSION "${_version}")
    endif()
endfunction()

# ------------------------------------------------------------------------------
# Provider: package manager
# ------------------------------------------------------------------------------
function(_cognitive_pm_has pm program package out)
    if(pm STREQUAL "pacman")
        set(_cmd "${program}" -Si "${package}")
    elseif(pm STREQUAL "pkg")
        set(_cmd "${program}" show "${package}")
    elseif(pm STREQUAL "apk")
        set(_cmd "${program}" search -e "${package}")
    elseif(pm STREQUAL "apt")
        set(_cmd "${program}" -s install "${package}")
    elseif(pm STREQUAL "dnf")
        set(_cmd "${program}" -q info "${package}")
    else()
        set(_cmd "${program}" info "${package}")
    endif()
    execute_process(COMMAND ${_cmd} RESULT_VARIABLE _rc OUTPUT_VARIABLE _output ERROR_QUIET)
    if(_rc STREQUAL "0" AND (NOT pm STREQUAL "apk" OR _output))
        set(${out} TRUE PARENT_SCOPE)
    else()
        set(${out} FALSE PARENT_SCOPE)
    endif()
endfunction()

# pacman without root: ask for the download URLs of the package and of the
# dependencies that are not installed yet, download them and unpack them into
# <dir>/pacman-root.
function(_cognitive_pacman_install name program packages dir out_ok out_why)
    set(${out_ok} FALSE PARENT_SCOPE)
    set(_cache "${dir}/pacman-cache")
    set(_root "${dir}/pacman-root")
    set(_log "${dir}/logs/${name}-package.log")

    execute_process(COMMAND "${program}" -Sp --needed ${packages}
        RESULT_VARIABLE _rc OUTPUT_VARIABLE _output ERROR_VARIABLE _error)
    if(NOT _rc STREQUAL "0")
        string(STRIP "${_error}" _error)
        string(REPLACE ";" "," _error "${_error}")
        set(${out_why} "pacman -Sp failed: ${_error}" PARENT_SCOPE)
        return()
    endif()

    string(REPLACE "\n" ";" _lines "${_output}")
    set(_urls "")
    foreach(_line IN LISTS _lines)
        string(STRIP "${_line}" _line)
        if(_line MATCHES "^(https?|ftp|file)://")
            list(APPEND _urls "${_line}")
        endif()
    endforeach()
    if(NOT _urls)
        set(${out_why} "pacman has nothing to download (already installed, but the search does not find it)" PARENT_SCOPE)
        return()
    endif()

    file(MAKE_DIRECTORY "${_cache}" "${_root}")
    foreach(_url IN LISTS _urls)
        get_filename_component(_file "${_url}" NAME)
        set(_archive "${_cache}/${_file}")
        if(NOT EXISTS "${_archive}")
            cognitive_log(INFO BUILD 011 "dependency=${name}" "operation=downloading ${_file}")
            if(_url MATCHES "^file://(.*)$")
                file(COPY "${CMAKE_MATCH_1}" DESTINATION "${_cache}")
            else()
                file(DOWNLOAD "${_url}" "${_archive}" STATUS _status)
                list(GET _status 0 _code)
                if(NOT _code EQUAL 0)
                    file(REMOVE "${_archive}")
                    set(${out_why} "download of ${_file} failed (${_status})" PARENT_SCOPE)
                    return()
                endif()
            endif()
        endif()
        cognitive_log(INFO BUILD 011 "dependency=${name}" "operation=unpacking ${_file}")
        cognitive_run_logged(_rc "${_log}"
            COMMAND "${CMAKE_COMMAND}" -E tar xf "${_archive}" WORKING_DIRECTORY "${_root}")
        if(NOT _rc STREQUAL "0")
            set(${out_why} "unpacking ${_file} failed (log: ${_log})" PARENT_SCOPE)
            return()
        endif()
    endforeach()
    _cognitive_relink_to_system("${_root}")
    set(${out_ok} TRUE PARENT_SCOPE)
endfunction()

# ------------------------------------------------------------------------------
# Local installs: every package manager below only DOWNLOADS the packages and
# unpacks them into <dir>/<manager>-root. Nothing is written to the system and
# no root (sudo) is ever used. A manager that cannot do that is skipped.
# ------------------------------------------------------------------------------

# A manager only downloads what is NOT installed yet. So a dev package unpacked here can hold
# libfoo.so -> libfoo.so.1 while libfoo.so.1 itself is already on the system (installed
# earlier, so it was not downloaded): the link would dangle and the linker would skip it.
# Such a link is pointed at the system's copy. The system is only read, never changed.
function(_cognitive_relink_to_system root)
    file(GLOB_RECURSE _libs LIST_DIRECTORIES false
        "${root}/*.so" "${root}/*.so.*" "${root}/*.dylib")
    set(_count 0)
    foreach(_lib IN LISTS _libs)
        if(IS_SYMLINK "${_lib}" AND NOT EXISTS "${_lib}")
            file(READ_SYMLINK "${_lib}" _target)
            if(NOT IS_ABSOLUTE "${_target}")
                get_filename_component(_dir "${_lib}" DIRECTORY)
                file(RELATIVE_PATH _rel "${root}" "${_dir}")
                set(_system "/${_rel}/${_target}")
                if(EXISTS "${_system}")
                    file(REMOVE "${_lib}")
                    file(CREATE_LINK "${_system}" "${_lib}" SYMBOLIC)
                    math(EXPR _count "${_count} + 1")
                endif()
            endif()
        endif()
    endforeach()
    if(_count GREATER 0)
        cognitive_log(INFO BUILD 011 "dependency=packages"
            "operation=${_count} library link(s) point at runtime libraries the system already has (read only)")
    endif()
endfunction()

# Unpack package files into a root. kind: deb | rpm | tar
function(_cognitive_unpack_packages name kind root log out_ok out_why files)
    set(${out_ok} FALSE PARENT_SCOPE)
    file(MAKE_DIRECTORY "${root}")
    foreach(_file IN LISTS files)
        get_filename_component(_short "${_file}" NAME)
        cognitive_log(INFO BUILD 011 "dependency=${name}" "operation=unpacking ${_short}")
        if(kind STREQUAL "deb")
            cognitive_run_logged(_rc "${log}" COMMAND "${COGNITIVE_DPKG_DEB_EXECUTABLE}" -x "${_file}" "${root}")
        elseif(kind STREQUAL "rpm" AND COGNITIVE_RPM2CPIO_EXECUTABLE AND COGNITIVE_CPIO_EXECUTABLE)
            execute_process(
                COMMAND "${COGNITIVE_RPM2CPIO_EXECUTABLE}" "${_file}"
                COMMAND "${COGNITIVE_CPIO_EXECUTABLE}" -idmu --quiet
                WORKING_DIRECTORY "${root}"
                RESULT_VARIABLE _rcs OUTPUT_QUIET ERROR_QUIET)
            set(_rc 0)
            foreach(_r IN LISTS _rcs)
                if(NOT _r STREQUAL "0")
                    set(_rc "${_r}")
                endif()
            endforeach()
        else()
            cognitive_run_logged(_rc "${log}"
                COMMAND "${CMAKE_COMMAND}" -E tar xf "${_file}" WORKING_DIRECTORY "${root}")
        endif()
        if(NOT _rc STREQUAL "0")
            set(${out_why} "unpacking ${_short} failed (log: ${log})" PARENT_SCOPE)
            return()
        endif()
    endforeach()
    _cognitive_relink_to_system("${root}")
    set(${out_ok} TRUE PARENT_SCOPE)
endfunction()

# apt (and pkg on Termux, which is apt): `apt-get -s` says which packages are
# missing, `apt-get download` fetches them without root, dpkg-deb unpacks them.
function(_cognitive_deb_install name packages dir out_ok out_why)
    set(${out_ok} FALSE PARENT_SCOPE)
    find_program(COGNITIVE_APT_GET_EXECUTABLE NAMES apt-get)
    find_program(COGNITIVE_DPKG_DEB_EXECUTABLE NAMES dpkg-deb)
    if(NOT COGNITIVE_APT_GET_EXECUTABLE OR NOT COGNITIVE_DPKG_DEB_EXECUTABLE)
        set(${out_why} "apt-get and dpkg-deb are needed to install into a directory" PARENT_SCOPE)
        return()
    endif()
    set(_cache "${dir}/apt-cache/${name}")
    set(_root "${dir}/apt-root")
    set(_log "${dir}/logs/${name}-package.log")

    execute_process(COMMAND "${COGNITIVE_APT_GET_EXECUTABLE}" -s -o Debug::NoLocking=1
            install --no-install-recommends ${packages}
        RESULT_VARIABLE _rc OUTPUT_VARIABLE _output ERROR_VARIABLE _error)
    if(NOT _rc STREQUAL "0")
        string(STRIP "${_error}" _error)
        string(REPLACE ";" "," _error "${_error}")
        set(${out_why} "apt-get could not plan the install (is the package list up to date?): ${_error}" PARENT_SCOPE)
        return()
    endif()
    string(REGEX MATCHALL "(^|\n)Inst [^ ]+" _inst "${_output}")
    set(_missing "")
    foreach(_line IN LISTS _inst)
        string(REGEX REPLACE "^\n?Inst " "" _pkg "${_line}")
        list(APPEND _missing "${_pkg}")
    endforeach()
    if(NOT _missing)
        set(${out_why} "apt has nothing to download (already installed, but the search does not find it)" PARENT_SCOPE)
        return()
    endif()

    list(LENGTH _missing _count)
    file(MAKE_DIRECTORY "${_cache}" "${_root}")
    cognitive_log(INFO BUILD 011 "dependency=${name}" "operation=downloading ${_count} package(s) with apt-get download")
    cognitive_run_logged(_rc "${_log}"
        COMMAND "${COGNITIVE_APT_GET_EXECUTABLE}" download ${_missing} WORKING_DIRECTORY "${_cache}")
    if(NOT _rc STREQUAL "0")
        set(${out_why} "apt-get download failed (log: ${_log})" PARENT_SCOPE)
        return()
    endif()
    file(GLOB _debs "${_cache}/*.deb")
    _cognitive_unpack_packages("${name}" deb "${_root}" "${_log}" _ok _why "${_debs}")
    if(NOT _ok)
        set(${out_why} "${_why}" PARENT_SCOPE)
        return()
    endif()
    set(${out_ok} TRUE PARENT_SCOPE)
endfunction()

# apk: `apk add --simulate` lists what is missing, `apk fetch` downloads it.
function(_cognitive_apk_install name program packages dir out_ok out_why)
    set(${out_ok} FALSE PARENT_SCOPE)
    set(_cache "${dir}/apk-cache/${name}")
    set(_root "${dir}/apk-root")
    set(_log "${dir}/logs/${name}-package.log")

    execute_process(COMMAND "${program}" add --simulate ${packages}
        RESULT_VARIABLE _rc OUTPUT_VARIABLE _output ERROR_VARIABLE _error)
    if(NOT _rc STREQUAL "0")
        string(STRIP "${_error}" _error)
        string(REPLACE ";" "," _error "${_error}")
        set(${out_why} "apk could not plan the install: ${_error}" PARENT_SCOPE)
        return()
    endif()
    string(REGEX MATCHALL "Installing [^ ]+" _inst "${_output}")
    set(_missing "")
    foreach(_line IN LISTS _inst)
        string(REGEX REPLACE "^Installing " "" _pkg "${_line}")
        list(APPEND _missing "${_pkg}")
    endforeach()
    if(NOT _missing)
        set(${out_why} "apk has nothing to download (already installed, but the search does not find it)" PARENT_SCOPE)
        return()
    endif()

    list(LENGTH _missing _count)
    file(MAKE_DIRECTORY "${_cache}" "${_root}")
    cognitive_log(INFO BUILD 011 "dependency=${name}" "operation=downloading ${_count} package(s) with apk fetch")
    cognitive_run_logged(_rc "${_log}"
        COMMAND "${program}" fetch --output "${_cache}" ${_missing})
    if(NOT _rc STREQUAL "0")
        set(${out_why} "apk fetch failed (log: ${_log})" PARENT_SCOPE)
        return()
    endif()
    file(GLOB _apks "${_cache}/*.apk")
    _cognitive_unpack_packages("${name}" tar "${_root}" "${_log}" _ok _why "${_apks}")
    if(NOT _ok)
        set(${out_why} "${_why}" PARENT_SCOPE)
        return()
    endif()
    set(${out_ok} TRUE PARENT_SCOPE)
endfunction()

# dnf: `dnf download --resolve` fetches the package and what it still needs.
function(_cognitive_dnf_install name program packages dir out_ok out_why)
    set(${out_ok} FALSE PARENT_SCOPE)
    set(_cache "${dir}/dnf-cache/${name}")
    set(_root "${dir}/dnf-root")
    set(_log "${dir}/logs/${name}-package.log")
    find_program(COGNITIVE_RPM2CPIO_EXECUTABLE NAMES rpm2cpio)
    find_program(COGNITIVE_CPIO_EXECUTABLE NAMES cpio)

    file(MAKE_DIRECTORY "${_cache}" "${_root}")
    cognitive_log(INFO BUILD 011 "dependency=${name}" "operation=downloading with dnf download --resolve")
    cognitive_run_logged(_rc "${_log}"
        COMMAND "${program}" -y download --resolve --destdir "${_cache}" ${packages})
    if(NOT _rc STREQUAL "0")
        set(${out_why} "dnf download failed (needs dnf-plugins-core; log: ${_log})" PARENT_SCOPE)
        return()
    endif()
    file(GLOB _rpms "${_cache}/*.rpm")
    if(NOT _rpms)
        set(${out_why} "dnf has nothing to download (already installed, but the search does not find it)" PARENT_SCOPE)
        return()
    endif()
    _cognitive_unpack_packages("${name}" rpm "${_root}" "${_log}" _ok _why "${_rpms}")
    if(NOT _ok)
        set(${out_why} "${_why}" PARENT_SCOPE)
        return()
    endif()
    set(${out_ok} TRUE PARENT_SCOPE)
endfunction()

function(_cognitive_dep_try_pm name dir out_ok out_why)
    set(${out_ok} FALSE PARENT_SCOPE)
    get_property(_pm GLOBAL PROPERTY COGNITIVE_CAP_PM)
    get_property(_program GLOBAL PROPERTY COGNITIVE_CAP_PM_PROGRAM)
    if(NOT _pm)
        cognitive_log(WARNING DEPENDENCY 014 "dependency=${name}" "provider=package manager")
        set(${out_why} "no supported package manager found" PARENT_SCOPE)
        return()
    endif()

    get_property(_entries GLOBAL PROPERTY COGNITIVE_DEP_${name}_PACKAGES)
    set(_packages "")
    foreach(_entry IN LISTS _entries)
        if(_entry MATCHES "^${_pm}=(.+)$")
            string(REPLACE "+" ";" _packages "${CMAKE_MATCH_1}")
        endif()
    endforeach()
    if(NOT _packages)
        cognitive_log(INFO DEPENDENCY 027 "dependency=${name}" "provider=${_pm}, no package name known")
        set(${out_why} "no ${_pm} package is known for ${name}" PARENT_SCOPE)
        return()
    endif()

    foreach(_package IN LISTS _packages)
        cognitive_log(INFO PACKAGE 003 "provider=${_pm}" "package=${_package}")
        _cognitive_pm_has("${_pm}" "${_program}" "${_package}" _has)
        if(NOT _has)
            cognitive_log(WARNING PACKAGE 005 "provider=${_pm}" "package=${_package}")
            set(${out_why} "${_pm} does not know ${_package}" PARENT_SCOPE)
            return()
        endif()
        cognitive_log(INFO PACKAGE 004 "provider=${_pm}" "package=${_package}" "version=available")
    endforeach()

    string(REPLACE ";" " " _shown "${_packages}")

    # Which way of installing into a directory does this manager have?
    set(_method "")
    if(_pm STREQUAL "pacman")
        set(_method pacman)
    elseif(_pm STREQUAL "apt")
        set(_method deb)
    elseif(_pm STREQUAL "pkg")
        find_program(_cognitive_termux_apt NAMES apt-get)
        find_program(_cognitive_termux_dpkg NAMES dpkg-deb)
        if(_cognitive_termux_apt AND _cognitive_termux_dpkg)
            set(_method deb)   # Termux: pkg is a front end of apt
        endif()
    elseif(_pm STREQUAL "apk")
        set(_method apk)
    elseif(_pm STREQUAL "dnf")
        set(_method dnf)
    endif()
    if(NOT _method)
        cognitive_log(WARNING PACKAGE 016 "provider=${_pm}" "package=${_shown}")
        set(${out_why} "${_pm} cannot install into a directory (nothing is installed system wide)" PARENT_SCOPE)
        return()
    endif()

    cognitive_log(INFO PACKAGE 013 "provider=${_pm}" "package=${_shown}")
    if(_method STREQUAL "pacman")
        cognitive_log(INFO BUILD 009 "dependency=${name}" "path=${dir}/pacman-root")
        _cognitive_pacman_install("${name}" "${_program}" "${_packages}" "${dir}" _ok _why)
    elseif(_method STREQUAL "deb")
        cognitive_log(INFO BUILD 009 "dependency=${name}" "path=${dir}/apt-root")
        _cognitive_deb_install("${name}" "${_packages}" "${dir}" _ok _why)
    elseif(_method STREQUAL "apk")
        cognitive_log(INFO BUILD 009 "dependency=${name}" "path=${dir}/apk-root")
        _cognitive_apk_install("${name}" "${_program}" "${_packages}" "${dir}" _ok _why)
    else()
        cognitive_log(INFO BUILD 009 "dependency=${name}" "path=${dir}/dnf-root")
        _cognitive_dnf_install("${name}" "${_program}" "${_packages}" "${dir}" _ok _why)
    endif()

    if(_ok)
        cognitive_log(INFO PACKAGE 014 "provider=${_pm}" "package=${_shown}")
        set(${out_ok} TRUE PARENT_SCOPE)
    else()
        cognitive_log(WARNING PACKAGE 015 "provider=${_pm}" "package=${_shown}" "reason=${_why}")
        set(${out_why} "${_why}" PARENT_SCOPE)
    endif()
endfunction()

# ------------------------------------------------------------------------------
# Provider: git clone + manual build
# ------------------------------------------------------------------------------
function(_cognitive_build_source name src prefix dir out_ok out_why)
    set(${out_ok} FALSE PARENT_SCOPE)
    get_property(_kind GLOBAL PROPERTY COGNITIVE_DEP_${name}_BUILD)
    get_property(_args GLOBAL PROPERTY COGNITIVE_DEP_${name}_BUILD_ARGS)
    set(_bdir "${dir}/build/${name}")
    cmake_host_system_information(RESULT _jobs QUERY NUMBER_OF_LOGICAL_CORES)

    if(_kind STREQUAL "headers")
        get_property(_globs GLOBAL PROPERTY COGNITIVE_DEP_${name}_HEADERS)
        get_property(_subdir GLOBAL PROPERTY COGNITIVE_DEP_${name}_HEADER_SUBDIR)
        set(_files "")
        foreach(_glob IN LISTS _globs)
            file(GLOB _hit "${src}/${_glob}")
            list(APPEND _files ${_hit})
        endforeach()
        if(NOT _files)
            set(${out_why} "none of the headers were found in the clone" PARENT_SCOPE)
            return()
        endif()
        cognitive_log(INFO BUILD 009 "dependency=${name}" "path=${prefix}/include/${_subdir}")
        file(MAKE_DIRECTORY "${prefix}/include/${_subdir}")
        file(COPY ${_files} DESTINATION "${prefix}/include/${_subdir}")
        set(${out_ok} TRUE PARENT_SCOPE)
        return()
    endif()

    if(_kind STREQUAL "cmake")
        set(_configure "${CMAKE_COMMAND}" -S "${src}" -B "${_bdir}"
            -DCMAKE_BUILD_TYPE=Release "-DCMAKE_INSTALL_PREFIX=${prefix}" ${_args})
        if(CMAKE_GENERATOR)
            list(APPEND _configure -G "${CMAKE_GENERATOR}")
        endif()
        if(CMAKE_VERSION VERSION_GREATER_EQUAL 4.0)
            # CMake 4 refuses projects that still ask for a policy version below 3.5.
            list(APPEND _configure -DCMAKE_POLICY_VERSION_MINIMUM=3.5)
        endif()
        foreach(_var CMAKE_TOOLCHAIN_FILE CMAKE_C_COMPILER CMAKE_CXX_COMPILER)
            if(${_var})
                list(APPEND _configure "-D${_var}=${${_var}}")
            endif()
        endforeach()
        set(_build "${CMAKE_COMMAND}" --build "${_bdir}" --config Release --parallel)
        set(_install "${CMAKE_COMMAND}" --install "${_bdir}" --config Release)
        set(_workdir "")
    elseif(_kind STREQUAL "autotools")
        find_program(COGNITIVE_MAKE_EXECUTABLE NAMES make gmake)
        if(NOT EXISTS "${src}/configure" OR NOT COGNITIVE_MAKE_EXECUTABLE)
            set(${out_why} "needs the clone's configure script and make" PARENT_SCOPE)
            return()
        endif()
        set(_configure "${src}/configure" "--prefix=${prefix}" ${_args})
        set(_build "${COGNITIVE_MAKE_EXECUTABLE}" -j${_jobs})
        set(_install "${COGNITIVE_MAKE_EXECUTABLE}" install)
        set(_workdir WORKING_DIRECTORY "${_bdir}")
    else()
        set(${out_why} "unknown build kind '${_kind}'" PARENT_SCOPE)
        return()
    endif()

    cognitive_log(INFO BUILD 001 "dependency=${name}")
    cognitive_run_logged(_rc "${dir}/logs/${name}-configure.log" COMMAND ${_configure} ${_workdir})
    if(NOT _rc STREQUAL "0")
        set(${out_why} "configure exited with ${_rc} (log: ${dir}/logs/${name}-configure.log)" PARENT_SCOPE)
        return()
    endif()

    cognitive_log(INFO BUILD 011 "dependency=${name}" "operation=building (this can take a while, log: ${dir}/logs/${name}-build.log)")
    cognitive_run_logged(_rc "${dir}/logs/${name}-build.log" COMMAND ${_build} ${_workdir})
    if(NOT _rc STREQUAL "0")
        set(${out_why} "build exited with ${_rc} (log: ${dir}/logs/${name}-build.log)" PARENT_SCOPE)
        return()
    endif()
    cognitive_log(INFO BUILD 003 "dependency=${name}")

    cognitive_log(INFO BUILD 009 "dependency=${name}" "path=${prefix}")
    cognitive_run_logged(_rc "${dir}/logs/${name}-install.log" COMMAND ${_install} ${_workdir})
    if(NOT _rc STREQUAL "0")
        set(${out_why} "install exited with ${_rc} (log: ${dir}/logs/${name}-install.log)" PARENT_SCOPE)
        return()
    endif()
    set(${out_ok} TRUE PARENT_SCOPE)
endfunction()

function(_cognitive_dep_try_git name dir out_ok out_why)
    set(${out_ok} FALSE PARENT_SCOPE)
    get_property(_git GLOBAL PROPERTY COGNITIVE_CAP_GIT)
    if(NOT _git)
        cognitive_log(WARNING DEPENDENCY 014 "dependency=${name}" "provider=git")
        set(${out_why} "git is not available" PARENT_SCOPE)
        return()
    endif()
    get_property(_url GLOBAL PROPERTY COGNITIVE_DEP_${name}_GIT_URL)
    get_property(_tag GLOBAL PROPERTY COGNITIVE_DEP_${name}_GIT_TAG)
    if(NOT _url)
        set(${out_why} "no git source is declared for ${name}" PARENT_SCOPE)
        return()
    endif()

    get_property(_large GLOBAL PROPERTY COGNITIVE_DEP_${name}_LARGE)
    if(_large)
        cognitive_log(WARNING BUILD 012 "dependency=${name}" "path=${dir}/logs")
    endif()

    set(_src "${dir}/src/${name}")
    set(_tag_args "")
    if(_tag)
        set(_tag_args TAG "${_tag}")
    endif()
    cognitive_git_clone(DEPENDENCY "${name}" URL "${_url}" ${_tag_args} DEST "${_src}"
        LOG "${dir}/logs/${name}-clone.log" RESULT _cloned REASON _reason)
    if(NOT _cloned)
        cognitive_log(WARNING FETCH 009 "dependency=${name}" "reason=${_reason}")
        set(${out_why} "${_reason}" PARENT_SCOPE)
        return()
    endif()

    _cognitive_build_source("${name}" "${_src}" "${dir}/install" "${dir}" _built _reason)
    if(NOT _built)
        cognitive_log(WARNING BUILD 010 "dependency=${name}" "reason=${_reason}")
        set(${out_why} "${_reason}" PARENT_SCOPE)
        return()
    endif()
    set(${out_ok} TRUE PARENT_SCOPE)
endfunction()

# ------------------------------------------------------------------------------
# Outcomes
# ------------------------------------------------------------------------------
function(_cognitive_dep_done name provider)
    get_property(_version GLOBAL PROPERTY COGNITIVE_DEP_${name}_VERSION)
    if(NOT _version)
        set(_version "version unknown")
    endif()
    set_property(GLOBAL PROPERTY COGNITIVE_DEP_${name}_STATE "${provider}")
    cognitive_log(INFO DEPENDENCY 002 "dependency=${name}" "version=${_version}")
    cognitive_log(INFO DEPENDENCY 025 "dependency=${name}" "provider=${provider}")
    cognitive_log(INFO DEPENDENCY 019 "dependency=${name}")
    cognitive_summary_add(dependency "${name}: ${provider} (${_version})")
endfunction()

function(_cognitive_dep_fail name required reason)
    set_property(GLOBAL PROPERTY COGNITIVE_DEP_${name}_STATE "unavailable")
    if(required)
        cognitive_log(ERROR DEPENDENCY 015 "dependency=${name}" "reason=${reason}")
        cognitive_log(FATAL_ERROR DEPENDENCY 008 "dependency=${name}")
    else()
        cognitive_log(WARNING DEPENDENCY 026 "dependency=${name}" "reason=${reason}")
        cognitive_summary_add(dependency "${name}: not available (optional)")
    endif()
endfunction()

# ------------------------------------------------------------------------------
# The procedure
# ------------------------------------------------------------------------------
function(cognitive_resolve_dependency name)
    cmake_parse_arguments(PARSE_ARGV 1 _r "REQUIRED;OPTIONAL" "DIR" "")
    string(TOUPPER "${name}" _u)

    get_property(_declared GLOBAL PROPERTY COGNITIVE_DEPENDENCIES)
    if(NOT name IN_LIST _declared)
        cognitive_log(FATAL_ERROR DEPENDENCY 020 "dependency=${name}"
            "reason=not declared in cmake/dependencies or cmake/backends")
    endif()
    get_property(_state GLOBAL PROPERTY COGNITIVE_DEP_${name}_STATE)
    if(_state)
        return()   # resolved earlier (for example by another backend)
    endif()

    set(_required FALSE)
    if(_r_REQUIRED)
        set(_required TRUE)
    endif()
    set(_dir "${_r_DIR}")
    if(NOT _dir)
        set(_dir "${COGNITIVE_DEPENDENCY_DIR}")
    endif()

    cognitive_detect_capabilities()
    cognitive_log(INFO DEPENDENCY 001 "dependency=${name}")
    if(_required)
        cognitive_log(INFO DEPENDENCY 006 "dependency=${name}")
    else()
        cognitive_log(INFO DEPENDENCY 007 "dependency=${name}")
    endif()

    _cognitive_install_flag(TRY "${name}" _try)
    _cognitive_install_flag(FORCE "${name}" _force)
    cognitive_log(INFO DEPENDENCY 022 "dependency=${name}" "try=${_try}" "force=${_force}")

    # A source chosen by the user is the only one used.
    if(COGNITIVE_${_u}_ROOT)
        cognitive_log(INFO DEPENDENCY 021 "dependency=${name}" "path=${COGNITIVE_${_u}_ROOT}")
        _cognitive_dep_find("${name}" "${_dir}" USER)
        cognitive_dependency_found("${name}" _ok)
        if(_ok)
            _cognitive_dep_done("${name}" "user (${COGNITIVE_${_u}_ROOT})")
        else()
            _cognitive_dep_fail("${name}" ${_required}
                "COGNITIVE_${_u}_ROOT=${COGNITIVE_${_u}_ROOT} does not contain a usable ${name}")
        endif()
        return()
    endif()

    set(_trail "")

    # Search the system.
    cognitive_log(INFO DEPENDENCY 011 "dependency=${name}")
    _cognitive_dep_find("${name}" "${_dir}" SYSTEM)
    cognitive_dependency_found("${name}" _ok)
    if(_ok)
        _cognitive_dep_done("${name}" "system")
        return()
    endif()
    cognitive_log(INFO DEPENDENCY 027 "dependency=${name}" "provider=system")
    list(APPEND _trail "system: not found")

    # Something this manager installed on an earlier run.
    _cognitive_local_prefixes("${_dir}" _local)
    if(_local)
        cognitive_log(INFO DEPENDENCY 028 "dependency=${name}" "path=${_dir}")
        _cognitive_dep_find("${name}" "${_dir}" LOCAL)
        cognitive_dependency_found("${name}" _ok)
        if(_ok)
            _cognitive_dep_done("${name}" "dependencies directory (${_dir})")
            return()
        endif()
        list(APPEND _trail "dependencies directory: not found")
    endif()

    # TRY_INSTALL: package manager.
    if(_try)
        cognitive_log(INFO DEPENDENCY 012 "dependency=${name}")
        _cognitive_dep_try_pm("${name}" "${_dir}" _installed _why)
        if(_installed)
            _cognitive_dep_find("${name}" "${_dir}" SYSTEM)
            cognitive_dependency_found("${name}" _ok)
            if(NOT _ok)
                _cognitive_dep_find("${name}" "${_dir}" LOCAL)
                cognitive_dependency_found("${name}" _ok)
            endif()
            if(_ok)
                get_property(_pm GLOBAL PROPERTY COGNITIVE_CAP_PM)
                _cognitive_dep_done("${name}" "package manager (${_pm})")
                return()
            endif()
            set(_why "installed, but still not found afterwards")
        endif()
        list(APPEND _trail "package manager: ${_why}")
    else()
        list(APPEND _trail "package manager: TRY_INSTALL is off")
    endif()

    # FORCE_INSTALL: git clone + manual build.
    if(_force)
        cognitive_log(INFO DEPENDENCY 013 "dependency=${name}")
        _cognitive_dep_try_git("${name}" "${_dir}" _built _why)
        if(_built)
            _cognitive_dep_find("${name}" "${_dir}" LOCAL)
            cognitive_dependency_found("${name}" _ok)
            if(_ok)
                _cognitive_dep_done("${name}" "git, built into ${_dir}")
                return()
            endif()
            set(_why "built, but still not found afterwards")
        endif()
        list(APPEND _trail "git: ${_why}")
    else()
        list(APPEND _trail "git: FORCE_INSTALL is off")
    endif()

    string(JOIN ", " _reason ${_trail})
    if(NOT _try AND NOT _force)
        string(APPEND _reason ". Try -DCOGNITIVE_TRY_INSTALL_${_u}=ON, -DCOGNITIVE_FORCE_INSTALL_${_u}=ON"
            " or -DCOGNITIVE_${_u}_ROOT=<path>")
    endif()
    cognitive_log(INFO DEPENDENCY 027 "dependency=${name}" "provider=all providers")
    _cognitive_dep_fail("${name}" ${_required} "${_reason}")
endfunction()

# The CORE dependencies are always required and are linked to the cognitive target.
function(cognitive_resolve_dependencies)
    cognitive_load_plugins(dependency)
    get_property(_all GLOBAL PROPERTY COGNITIVE_DEPENDENCIES)
    foreach(_name IN LISTS _all)
        get_property(_core GLOBAL PROPERTY COGNITIVE_DEP_${_name}_CORE)
        if(_core)
            cognitive_resolve_dependency(${_name} REQUIRED)
            cognitive_dependency_targets(${_name} _targets)
            cognitive_link_target(${_targets})
        endif()
    endforeach()
endfunction()
