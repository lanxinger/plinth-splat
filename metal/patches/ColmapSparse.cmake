# Build the patched C bridge as an object before the native static archive.
# The linker then uses the archive only for the remaining COLMAP objects.
# Never patch a user's checkout or assume an XCFramework has private headers.
function(instantgs_enable_parallel_sfm root)
    set(bridge "${root}/ios/src/colmap_sparse.mm")
    set(api "${COLMAP_SPARSE_INCLUDE_DIR}/ColmapSparse.h")
    set(core "${root}/build-ios/core/macosx-arm64")
    set(deps "${root}/build-ios/deps")
    foreach(file IN ITEMS
            "${bridge}" "${api}" "${root}/ios/src/pose_refinement.h"
            "${root}/src/colmap/controllers/incremental_pipeline.h"
            "${root}/src/colmap/util/threading.h"
            "${root}/src/thirdparty/SiftMetal/SiftMetal.h"
            "${core}/generated/include/colmap/util/caspar_config.h"
            "${core}/boost-include/boost/version.hpp"
            "${deps}/common/include/eigen3/Eigen/Core"
            "${deps}/macosx-arm64/include/ceres/ceres.h"
            "${deps}/macosx-arm64/include/glog/logging.h"
            "${deps}/macosx-arm64/include/PoseLib/types.h")
        if(NOT EXISTS "${file}")
            message(STATUS "Using stock ColmapSparse (missing ${file})")
            return()
        endif()
    endforeach()

    # Pin the patch to the 0.4.0 bridge. A new upstream release may already
    # include this optimization or change the internal C++ interface.
    # The bridge constructs IncrementalPipelineOptions and passes it across
    # the C++ ABI. A newer checkout can have an unchanged C API alongside a
    # different options layout and the previous 0.4.0 binary.
    set(pipeline "${root}/src/colmap/controllers/incremental_pipeline.h")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${bridge}" "${api}" "${pipeline}")
    file(SHA256 "${bridge}" bridge_sha)
    file(SHA256 "${api}" api_sha)
    file(SHA256 "${pipeline}" pipeline_sha)
    if(NOT bridge_sha STREQUAL "15932cffb44f3f6109cc9e805875aec98511bad1fafa37bf8bdd2567f4ff194a"
       OR NOT api_sha STREQUAL "a6da349deb93f61b4121ff3422f606a0f7f93cbfd9932187c30b40ad2a315b45"
       OR NOT pipeline_sha STREQUAL "decfa1cf9fbe5d8ab66579fc350e0fa83afecf394e196d1e89f9cade27ff8412")
        message(STATUS "Using stock ColmapSparse (different source revision)")
        return()
    endif()

    set(diff "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/colmap-sparse-macos.patch")
    set(output "${CMAKE_CURRENT_BINARY_DIR}/colmap_sparse_parallel.mm")
    add_custom_command(OUTPUT "${output}"
        COMMAND "${CMAKE_COMMAND}" -E rm -f "${output}"
        COMMAND /usr/bin/patch -s -f -o "${output}" "${bridge}" "${diff}"
        DEPENDS "${bridge}" "${diff}" VERBATIM)
    add_library(instantgs_colmap_bridge OBJECT "${output}")
    set_target_properties(instantgs_colmap_bridge PROPERTIES
        OBJCXX_STANDARD 17 OBJCXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
    target_compile_options(instantgs_colmap_bridge PRIVATE -O3 -fobjc-arc)
    target_include_directories(instantgs_colmap_bridge PRIVATE
        "${COLMAP_SPARSE_INCLUDE_DIR}" "${root}/ios/src" "${core}/generated/include"
        "${root}/src" "${root}/src/thirdparty/SiftMetal" "${root}/src/thirdparty/SiftMetal/include")
    target_include_directories(instantgs_colmap_bridge SYSTEM PRIVATE
        "${core}/boost-include" "${deps}/common/include/eigen3" "${deps}/macosx-arm64/include")
    target_compile_definitions(instantgs_colmap_bridge PRIVATE
        EIGEN_MPL2_ONLY COLMAP_GPU_ENABLED COLMAP_METAL_ENABLED COLMAP_IOS_SPARSE_BUILD
        GLOG_USE_GLOG_EXPORT GLOG_VERSION_MAJOR=0 GLOG_VERSION_MINOR=7
        MAX_STURM_RECURSION_DEPTH_LIMIT=300 POSELIB_DEBUG=0)
    target_compile_definitions(instantgs-sfm-metal PRIVATE INSTANTGS_PARALLEL_VERIFICATION=1)
    target_sources(instantgs-sfm-metal PRIVATE $<TARGET_OBJECTS:instantgs_colmap_bridge>)
    message(STATUS "ColmapSparse parallel pair verification enabled")
endfunction()
