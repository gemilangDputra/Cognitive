# stb_image: single-header image decoder. REQUIRED by the vision module.
# Created automatically: AUTO_INSTALL makes FORCE_INSTALL default to ON, so a missing copy
# is cloned and copied into the dependencies directory without any flag
# (-DCOGNITIVE_FORCE_INSTALL_STB_IMAGE=OFF turns that off). The package manager is only
# used when TRY_INSTALL_STB_IMAGE is switched on, and it only unpacks into the
# dependencies directory (nothing is installed system wide).
#
# Target created: stb::image (include directory only; use #include <stb_image.h>).

cognitive_declare_dependency(stb_image AUTO_INSTALL
    FIND cognitive_find_stb_image
    PACKAGES pacman=stb apt=libstb-dev brew=stb
    GIT_URL https://github.com/nothings/stb.git
    BUILD headers
    HEADERS stb_image.h stb_image_write.h
    HEADER_SUBDIR stb)

function(cognitive_find_stb_image out_found out_targets out_version)
    if(NOT TARGET stb::image)
        unset(COGNITIVE_STB_IMAGE_INCLUDE CACHE)   # a path cached by an earlier search must not answer this one
        find_path(COGNITIVE_STB_IMAGE_INCLUDE NAMES stb_image.h PATH_SUFFIXES stb)
        if(NOT COGNITIVE_STB_IMAGE_INCLUDE)
            set(${out_found} FALSE PARENT_SCOPE)
            return()
        endif()
        add_library(stb::image INTERFACE IMPORTED GLOBAL)
        set_target_properties(stb::image PROPERTIES
            INTERFACE_INCLUDE_DIRECTORIES "${COGNITIVE_STB_IMAGE_INCLUDE}")
    endif()
    set(${out_found} TRUE PARENT_SCOPE)
    set(${out_targets} stb::image PARENT_SCOPE)
    set(${out_version} "header only" PARENT_SCOPE)
endfunction()
