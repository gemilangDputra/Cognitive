# libsndfile: reading and writing audio files. REQUIRED by the wave module (and only by it);
# it is not linked to the core target.
#
# Target created: SndFile::sndfile (from libsndfile's own CMake package when there is one,
# otherwise made here from the library and header found).
#
# Built from git it only gets FLAC / Ogg Vorbis / Opus (and MP3) when their development
# packages are present; without them WAV, AIFF, AU and CAF still work.

cognitive_declare_dependency(sndfile
    FIND cognitive_find_sndfile
    PACKAGES
        pacman=libsndfile pkg=libsndfile apk=libsndfile-dev apt=libsndfile1-dev
        dnf=libsndfile-devel brew=libsndfile
    GIT_URL https://github.com/libsndfile/libsndfile.git
    GIT_TAG 1.2.2
    BUILD cmake
    BUILD_ARGS
        -DBUILD_PROGRAMS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF
        -DINSTALL_MANPAGES=OFF -DBUILD_SHARED_LIBS=ON)

function(cognitive_find_sndfile out_found out_targets out_version)
    if(NOT TARGET SndFile::sndfile)
        unset(SndFile_DIR CACHE)   # a path cached by an earlier search must not answer this one
        find_package(SndFile CONFIG QUIET)
    endif()
    if(TARGET SndFile::sndfile)
        set(${out_found} TRUE PARENT_SCOPE)
        set(${out_targets} SndFile::sndfile PARENT_SCOPE)
        set(${out_version} "${SndFile_VERSION}" PARENT_SCOPE)
        return()
    endif()

    unset(COGNITIVE_SNDFILE_LIBRARY CACHE)
    unset(COGNITIVE_SNDFILE_INCLUDE CACHE)
    find_library(COGNITIVE_SNDFILE_LIBRARY NAMES sndfile)
    find_path(COGNITIVE_SNDFILE_INCLUDE NAMES sndfile.h)
    if(NOT COGNITIVE_SNDFILE_LIBRARY OR NOT COGNITIVE_SNDFILE_INCLUDE)
        set(${out_found} FALSE PARENT_SCOPE)
        return()
    endif()

    add_library(SndFile::sndfile INTERFACE IMPORTED GLOBAL)
    set_target_properties(SndFile::sndfile PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${COGNITIVE_SNDFILE_INCLUDE}"
        INTERFACE_LINK_LIBRARIES "${COGNITIVE_SNDFILE_LIBRARY}")

    # A copy this manager unpacked (not the system's) must be found again at link and run time.
    get_filename_component(_dir "${COGNITIVE_SNDFILE_LIBRARY}" DIRECTORY)
    if(UNIX AND NOT APPLE AND _dir MATCHES "/(pacman-root|apt-root|apk-root|dnf-root|install)/")
        set_target_properties(SndFile::sndfile PROPERTIES
            INTERFACE_LINK_OPTIONS "-Wl,-rpath,${_dir};-Wl,-rpath-link,${_dir}")
    endif()

    set(${out_found} TRUE PARENT_SCOPE)
    set(${out_targets} SndFile::sndfile PARENT_SCOPE)
    set(${out_version} "unknown version" PARENT_SCOPE)
endfunction()
