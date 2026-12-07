# Threads: std::shared_mutex / std::thread need pthreads. Part of the toolchain, nothing to install.

cognitive_declare_dependency(threads CORE NO_INSTALL FIND cognitive_find_threads)

function(cognitive_find_threads out_found out_targets out_version)
    set(THREADS_PREFER_PTHREAD_FLAG ON)
    find_package(Threads QUIET)
    if(Threads_FOUND AND TARGET Threads::Threads)
        set(${out_found} TRUE PARENT_SCOPE)
        set(${out_targets} Threads::Threads PARENT_SCOPE)
    else()
        set(${out_found} FALSE PARENT_SCOPE)
    endif()
endfunction()
