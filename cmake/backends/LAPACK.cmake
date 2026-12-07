# LAPACK: getrf, getrs, gesdd. LAPACK sits on top of BLAS, so asking for it also provides BLAS.
# Without a system copy, FORCE_INSTALL builds OpenBLAS (it includes LAPACK).

option(COGNITIVE_USE_LAPACK "Link LAPACK (implies BLAS; see BLA_VENDOR)" OFF)

cognitive_declare_dependency(lapack LARGE
    FIND cognitive_find_lapack
    PACKAGES
        pacman=lapack+openblas pkg=liblapack apk=lapack-dev apt=liblapack-dev
        dnf=lapack-devel brew=lapack
    GIT_URL https://github.com/OpenMathLib/OpenBLAS.git
    GIT_TAG v0.3.28
    BUILD cmake
    BUILD_ARGS
        -DBUILD_TESTING=OFF -DNOFORTRAN=ON -DC_LAPACK=ON -DBUILD_SHARED_LIBS=ON)

function(cognitive_find_lapack out_found out_targets out_version)
    find_package(LAPACK QUIET)   # also locates BLAS
    if(LAPACK_FOUND AND TARGET LAPACK::LAPACK)
        set(_targets LAPACK::LAPACK)
        if(TARGET BLAS::BLAS)
            list(APPEND _targets BLAS::BLAS)
        endif()
        set(${out_found} TRUE PARENT_SCOPE)
        set(${out_targets} "${_targets}" PARENT_SCOPE)
        set(${out_version} "${LAPACK_LIBRARIES}" PARENT_SCOPE)
    else()
        set(${out_found} FALSE PARENT_SCOPE)
    endif()
endfunction()

function(cognitive_backend_lapack)
    cognitive_backend_from_dependency(lapack FEATURES LAPACK BLAS)
endfunction()
