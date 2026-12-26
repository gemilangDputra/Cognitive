# OpenCL: experimental device layer (cognitive/device/opencl/). Not connected to tensor yet.

option(COGNITIVE_USE_OPENCL "Build the experimental OpenCL device layer" OFF)

function(cognitive_backend_opencl)
    find_package(OpenCL REQUIRED)
    cognitive_link_target(OpenCL::OpenCL)
    cognitive_enable_feature(OPENCL)
endfunction()
