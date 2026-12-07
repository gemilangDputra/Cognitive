# oneDNN: matmul and binary operations.

option(COGNITIVE_USE_ONEDNN "Link oneDNN" OFF)

cognitive_declare_dependency(onednn LARGE
    FIND cognitive_find_onednn
    PACKAGES pacman=onednn apt=libdnnl-dev brew=onednn
    GIT_URL https://github.com/oneapi-src/oneDNN.git
    GIT_TAG v3.5.3
    BUILD cmake
    BUILD_ARGS
        -DONEDNN_BUILD_TESTS=OFF -DONEDNN_BUILD_EXAMPLES=OFF -DONEDNN_BUILD_DOC=OFF)

function(cognitive_find_onednn out_found out_targets out_version)
    find_package(dnnl QUIET)   # provides DNNL::dnnl
    if(TARGET DNNL::dnnl)
        set(${out_found} TRUE PARENT_SCOPE)
        set(${out_targets} DNNL::dnnl PARENT_SCOPE)
        set(${out_version} "${dnnl_VERSION}" PARENT_SCOPE)
    else()
        set(${out_found} FALSE PARENT_SCOPE)
    endif()
endfunction()

function(cognitive_backend_onednn)
    cognitive_backend_from_dependency(onednn FEATURES ONEDNN)
endfunction()
