# spdlog: error / warning / info messages of the library. Required.

cognitive_declare_dependency(spdlog CORE
    FIND cognitive_find_spdlog
    PACKAGES
        pacman=spdlog pkg=spdlog apk=spdlog-dev apt=libspdlog-dev dnf=spdlog-devel brew=spdlog
    GIT_URL https://github.com/gabime/spdlog.git
    GIT_TAG v1.14.1
    BUILD cmake
    BUILD_ARGS
        -DSPDLOG_BUILD_EXAMPLE=OFF -DSPDLOG_BUILD_TESTS=OFF -DSPDLOG_BUILD_BENCH=OFF
        -DSPDLOG_INSTALL=ON -DCMAKE_POSITION_INDEPENDENT_CODE=ON)

function(cognitive_find_spdlog out_found out_targets out_version)
    find_package(spdlog 1.9 CONFIG QUIET)
    # The header-only flavour needs nothing built or linked.
    if(TARGET spdlog::spdlog_header_only)
        set(_target spdlog::spdlog_header_only)
    elseif(TARGET spdlog::spdlog)
        set(_target spdlog::spdlog)
    else()
        set(${out_found} FALSE PARENT_SCOPE)
        return()
    endif()
    set(${out_found} TRUE PARENT_SCOPE)
    set(${out_targets} "${_target}" PARENT_SCOPE)
    set(${out_version} "${spdlog_VERSION}" PARENT_SCOPE)
endfunction()
