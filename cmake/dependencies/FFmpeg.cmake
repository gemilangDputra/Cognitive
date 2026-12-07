# FFmpeg (libraries and, when present, the ffmpeg program): needed by the vision
# module. The module asks for it; it is not linked to the core target.
#
# Target created: FFmpeg::FFmpeg. The ffmpeg program, if found, is in the global
# property COGNITIVE_FFMPEG_EXECUTABLE.

# Without nasm/yasm an x86 FFmpeg only configures with its assembly turned off.
set(_cognitive_ffmpeg_args --disable-doc --disable-debug --disable-ffplay --disable-ffprobe --enable-shared)
find_program(COGNITIVE_NASM_EXECUTABLE NAMES nasm yasm)
if(NOT COGNITIVE_NASM_EXECUTABLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86|X86|AMD64|amd64|i[3-6]86")
    list(APPEND _cognitive_ffmpeg_args --disable-x86asm)
endif()

cognitive_declare_dependency(ffmpeg LARGE
    FIND cognitive_find_ffmpeg
    PACKAGES
        pacman=ffmpeg pkg=ffmpeg apk=ffmpeg-dev
        apt=ffmpeg+libavformat-dev+libavcodec-dev+libavutil-dev+libswscale-dev+libswresample-dev
        dnf=ffmpeg-devel brew=ffmpeg
    GIT_URL https://github.com/FFmpeg/FFmpeg.git
    GIT_TAG n7.1
    BUILD autotools
    BUILD_ARGS ${_cognitive_ffmpeg_args})

function(cognitive_find_ffmpeg out_found out_targets out_version)
    if(TARGET FFmpeg::FFmpeg)
        get_property(_version GLOBAL PROPERTY COGNITIVE_FFMPEG_VERSION)
        set(${out_found} TRUE PARENT_SCOPE)
        set(${out_targets} FFmpeg::FFmpeg PARENT_SCOPE)
        set(${out_version} "${_version}" PARENT_SCOPE)
        return()
    endif()

    set(_libs "")
    set(_includes "")
    foreach(_part avformat avcodec swscale swresample avutil)
        # A path cached by an earlier search (system or dependencies directory) must not answer this one.
        unset(COGNITIVE_FFMPEG_${_part}_LIBRARY CACHE)
        unset(COGNITIVE_FFMPEG_${_part}_INCLUDE CACHE)
        find_library(COGNITIVE_FFMPEG_${_part}_LIBRARY NAMES ${_part})
        find_path(COGNITIVE_FFMPEG_${_part}_INCLUDE NAMES lib${_part}/${_part}.h)
        if(NOT COGNITIVE_FFMPEG_${_part}_LIBRARY OR NOT COGNITIVE_FFMPEG_${_part}_INCLUDE)
            set(${out_found} FALSE PARENT_SCOPE)
            return()
        endif()
        list(APPEND _libs "${COGNITIVE_FFMPEG_${_part}_LIBRARY}")
        list(APPEND _includes "${COGNITIVE_FFMPEG_${_part}_INCLUDE}")
    endforeach()
    # Debian-style packages keep a few headers (avconfig.h, ...) in include/<arch>/. The compiler knows
    # that directory for the system's copy, but not for a copy unpacked into the dependencies directory.
    if(CMAKE_LIBRARY_ARCHITECTURE)
        set(_arch_includes "")
        foreach(_include IN LISTS _includes)
            if(IS_DIRECTORY "${_include}/${CMAKE_LIBRARY_ARCHITECTURE}")
                list(APPEND _arch_includes "${_include}/${CMAKE_LIBRARY_ARCHITECTURE}")
            endif()
        endforeach()
        list(APPEND _includes ${_arch_includes})
    endif()
    list(REMOVE_DUPLICATES _includes)

    set(_version "")
    foreach(_include IN LISTS _includes)
        if(EXISTS "${_include}/libavutil/ffversion.h")
            file(STRINGS "${_include}/libavutil/ffversion.h" _line REGEX "define FFMPEG_VERSION")
            if(_line MATCHES "\"([^\"]+)\"")
                set(_version "${CMAKE_MATCH_1}")
            endif()
            break()
        endif()
    endforeach()

    add_library(FFmpeg::FFmpeg INTERFACE IMPORTED GLOBAL)
    set_target_properties(FFmpeg::FFmpeg PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${_includes}"
        INTERFACE_LINK_LIBRARIES "${_libs}")

    # Copies this manager installed (not the system's) must be found again at link and run time.
    if(UNIX AND NOT APPLE)
        set(_options "")
        foreach(_lib IN LISTS _libs)
            get_filename_component(_dir "${_lib}" DIRECTORY)
            if(_dir MATCHES "/(pacman-root|apt-root|apk-root|dnf-root|install)/")
                list(APPEND _options "-Wl,-rpath,${_dir}" "-Wl,-rpath-link,${_dir}")
            endif()
        endforeach()
        list(REMOVE_DUPLICATES _options)
        if(_options)
            set_target_properties(FFmpeg::FFmpeg PROPERTIES INTERFACE_LINK_OPTIONS "${_options}")
        endif()
    endif()

    unset(COGNITIVE_FFMPEG_PROGRAM CACHE)
    find_program(COGNITIVE_FFMPEG_PROGRAM NAMES ffmpeg)
    set_property(GLOBAL PROPERTY COGNITIVE_FFMPEG_EXECUTABLE "${COGNITIVE_FFMPEG_PROGRAM}")
    set_property(GLOBAL PROPERTY COGNITIVE_FFMPEG_VERSION "${_version}")

    set(${out_found} TRUE PARENT_SCOPE)
    set(${out_targets} FFmpeg::FFmpeg PARENT_SCOPE)
    set(${out_version} "${_version}" PARENT_SCOPE)
endfunction()
