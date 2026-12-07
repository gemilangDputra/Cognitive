# BLAS: GEMM, GEMV, AXPY. BLAS is an interface that many libraries implement, so
# CMake's FindBLAS picks one (BLA_VENDOR chooses, BLAS_LIBRARIES bypasses the
# search with an exact library, -DCOGNITIVE_BLAS_ROOT=<path> uses that prefix only).

option(COGNITIVE_USE_BLAS "Link a BLAS implementation (see BLA_VENDOR)" OFF)

cognitive_declare_dependency(blas LARGE
    FIND cognitive_find_blas
    PACKAGES
        pacman=openblas pkg=libopenblas apk=openblas-dev apt=libopenblas-dev
        dnf=openblas-devel brew=openblas
    GIT_URL https://github.com/OpenMathLib/OpenBLAS.git
    GIT_TAG v0.3.28
    BUILD cmake
    BUILD_ARGS
        -DBUILD_TESTING=OFF -DNOFORTRAN=ON -DC_LAPACK=ON -DBUILD_SHARED_LIBS=ON)

function(cognitive_find_blas out_found out_targets out_version)
    find_package(BLAS QUIET)
    if(BLAS_FOUND AND TARGET BLAS::BLAS)
        set(${out_found} TRUE PARENT_SCOPE)
        set(${out_targets} BLAS::BLAS PARENT_SCOPE)
        set(${out_version} "${BLAS_LIBRARIES}" PARENT_SCOPE)
    else()
        set(${out_found} FALSE PARENT_SCOPE)
    endif()
endfunction()

function(cognitive_backend_blas)
    cognitive_backend_from_dependency(blas FEATURES BLAS)
endfunction()
