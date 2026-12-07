# Eigen: header-only; elementwise math and small linear algebra.

option(COGNITIVE_USE_EIGEN "Link Eigen3" OFF)

cognitive_declare_dependency(eigen
    FIND cognitive_find_eigen
    PACKAGES
        pacman=eigen pkg=eigen apk=eigen-dev apt=libeigen3-dev dnf=eigen3-devel brew=eigen
    GIT_URL https://gitlab.com/libeigen/eigen.git
    GIT_TAG 3.4.0
    BUILD cmake
    BUILD_ARGS -DBUILD_TESTING=OFF -DEIGEN_BUILD_DOC=OFF -DEIGEN_BUILD_PKGCONFIG=OFF)

function(cognitive_find_eigen out_found out_targets out_version)
    find_package(Eigen3 3.3 NO_MODULE QUIET)
    if(TARGET Eigen3::Eigen)
        set(${out_found} TRUE PARENT_SCOPE)
        set(${out_targets} Eigen3::Eigen PARENT_SCOPE)
        set(${out_version} "${Eigen3_VERSION}" PARENT_SCOPE)
    else()
        set(${out_found} FALSE PARENT_SCOPE)
    endif()
endfunction()

function(cognitive_backend_eigen)
    cognitive_backend_from_dependency(eigen FEATURES EIGEN)
endfunction()
