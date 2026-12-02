cmake_minimum_required(VERSION 3.28)

project(conduit
    VERSION 0.1.0
    DESCRIPTION "Cross-platform rendering hardware interface"
    HOMEPAGE_URL "https://github.com/theperlinproject/conduit"
    LANGUAGES C CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(CONDUIT_TOP_LEVEL ON)
else()
    set(CONDUIT_TOP_LEVEL OFF)
endif()

set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(GNUInstallDirs)

set(CONDUIT_UWP OFF)
if(CMAKE_SYSTEM_NAME STREQUAL "WindowsStore")
    set(CONDUIT_UWP ON)
    if(NOT WIN32 OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR
       CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM|arm|aarch)" OR
       CMAKE_CXX_COMPILER_TARGET MATCHES "^(arm|aarch)" OR
       CMAKE_GENERATOR_PLATFORM MATCHES "^(ARM|arm)")
        message(FATAL_ERROR "Conduit WindowsStore currently supports Xbox x64 only")
    endif()
endif()

set(_conduit_windows_x64 OFF)
if(WIN32 AND NOT CONDUIT_UWP AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$" AND NOT CMAKE_CXX_COMPILER_TARGET MATCHES "^(aarch64|arm64)")
    set(_conduit_windows_x64 ON)
endif()
set(_conduit_vulkan_default ON)
if(APPLE OR EMSCRIPTEN OR CONDUIT_UWP)
    set(_conduit_vulkan_default OFF)
endif()
set(_conduit_webgpu_default OFF)
if(EMSCRIPTEN)
    set(_conduit_webgpu_default ON)
endif()

option(CONDUIT_VULKAN "Build the Vulkan backend" ${_conduit_vulkan_default})
option(CONDUIT_D3D12 "Build the Direct3D 12 backend" ${WIN32})
option(CONDUIT_D3D11 "Build the Direct3D 11 backend" OFF)
option(CONDUIT_METAL "Build the Metal backend" ${APPLE})
set(_conduit_gles_default ON)
if(APPLE OR CONDUIT_UWP)
    set(_conduit_gles_default OFF)
endif()
option(CONDUIT_GLES "Build the OpenGL ES 3 / WebGL 2 backend (last resort for phones and Firefox)" ${_conduit_gles_default})
option(CONDUIT_WEBGPU "Build the WebGPU backend" ${_conduit_webgpu_default})
option(CONDUIT_STREAMLINE "Build the DLSS, Reflex and frame generation layer" ${_conduit_windows_x64})
set(_conduit_tests_default ${CONDUIT_TOP_LEVEL})
if(CONDUIT_UWP)
    # Desktop test executables are not deployable UWP applications.
    set(_conduit_tests_default OFF)
endif()
option(CONDUIT_BUILD_TESTS "Build the conduit tests" ${_conduit_tests_default})
option(CONDUIT_INSTALL "Generate the install target" ${CONDUIT_TOP_LEVEL})
option(CONDUIT_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(CONDUIT_LTO "Build conduit with link-time optimization" OFF)
option(CONDUIT_CLANG_TIDY "Run clang-tidy while compiling conduit" OFF)
option(CONDUIT_UNITY_BUILD "Compile conduit's own sources in a few large units (faster clean builds)" OFF)
set(CONDUIT_PGO "" CACHE STRING "Profile-guided optimization with clang or gcc: 'generate' builds an instrumented library, 'use' builds from CONDUIT_PGO_DATA")
set_property(CACHE CONDUIT_PGO PROPERTY STRINGS "" generate use)
set(CONDUIT_PGO_DATA "" CACHE FILEPATH "Profile for CONDUIT_PGO=use: a .profdata file for clang, a directory of .gcda files for gcc")
set(CONDUIT_DEPS_DIR "" CACHE PATH "Directory with Vulkan-Headers, volk, vma, d3d12ma, DirectX-Headers, Streamline and wgpu checkouts")

if(CONDUIT_UWP)
    if(NOT CONDUIT_D3D12)
        message(FATAL_ERROR "Conduit UWP requires the Direct3D 12 backend")
    endif()
    foreach(backend VULKAN D3D11 METAL WEBGPU GLES STREAMLINE)
        if(CONDUIT_${backend})
            message(FATAL_ERROR "CONDUIT_${backend} is not supported by the native UWP backend")
        endif()
    endforeach()
    if(CONDUIT_BUILD_TESTS)
        message(FATAL_ERROR "Conduit desktop test executables cannot run in an AppContainer; use a desktop build for those tests")
    endif()
endif()

include(conduit_dependencies)
include(conduit_shaders)

set(CONDUIT_SOURCES
    src/core.cpp
    src/submission.cpp
    src/queue_graph.cpp
    src/shader_library.cpp
    src/render_profile.cpp
    src/vendor/vendor.cpp
    src/common/state_validator.cpp
    src/common/shader_reflect.cpp
    src/null/null_device.cpp)

if(CONDUIT_VULKAN)
    list(APPEND CONDUIT_SOURCES
        src/vulkan/vulkan_instance.cpp
        src/vulkan/vulkan_device.cpp
        src/vulkan/vulkan_commands.cpp
        src/vulkan/vulkan_swapchain.cpp
        src/vulkan/vma_impl.cpp
        "${volk_SOURCE_DIR}/volk.c")
    set_source_files_properties(src/vulkan/vma_impl.cpp "${volk_SOURCE_DIR}/volk.c" PROPERTIES SKIP_LINTING ON)
endif()

if(CONDUIT_D3D12)
    list(APPEND CONDUIT_SOURCES
        src/d3d12/d3d12_instance.cpp
        src/d3d12/d3d12_device.cpp
        src/d3d12/d3d12_commands.cpp
        src/d3d12/d3d12_swapchain.cpp
        src/d3d12/d3d12ma_impl.cpp)
    if(NOT MSVC)
        list(APPEND CONDUIT_SOURCES "${directx_headers_SOURCE_DIR}/src/dxguids.cpp")
    endif()
endif()

if(CONDUIT_D3D11)
    list(APPEND CONDUIT_SOURCES
        src/d3d11/d3d11_instance.cpp
        src/d3d11/d3d11_device.cpp
        src/d3d11/d3d11_commands.cpp)
endif()

set(_conduit_metal_sources
    src/metal/metal_convert.mm
    src/metal/metal_device.mm
    src/metal/metal_commands.mm
    src/metal/metal_instance.mm)
if(CONDUIT_METAL)
    list(APPEND CONDUIT_SOURCES ${_conduit_metal_sources})
    set_source_files_properties(${_conduit_metal_sources}
        PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;objective-c++;-fobjc-arc")
endif()

if(CONDUIT_WEBGPU)
    list(APPEND CONDUIT_SOURCES
        src/webgpu/webgpu_convert.cpp
        src/webgpu/webgpu_device.cpp
        src/webgpu/webgpu_pipeline.cpp
        src/webgpu/webgpu_commands.cpp
        src/webgpu/webgpu_instance.cpp)
endif()

if(CONDUIT_GLES)
    list(APPEND CONDUIT_SOURCES
        src/gles/gles_platform.cpp
        src/gles/gles_translate.cpp
        src/gles/gles_device.cpp
        src/gles/gles_pipeline.cpp
        src/gles/gles_commands.cpp
        src/gles/gles_instance.cpp)
    foreach(f spirv_cross.cpp spirv_glsl.cpp spirv_cfg.cpp spirv_parser.cpp spirv_cross_parsed_ir.cpp)
        list(APPEND CONDUIT_SOURCES "${spirv_cross_SOURCE_DIR}/${f}")
        set_source_files_properties("${spirv_cross_SOURCE_DIR}/${f}" PROPERTIES SKIP_LINTING ON COMPILE_OPTIONS "-w")
    endforeach()
endif()

set(_conduit_with_streamline OFF)
if(CONDUIT_STREAMLINE AND WIN32)
    set(_conduit_with_streamline ON)
endif()

add_library(conduit STATIC ${CONDUIT_SOURCES})
add_library(conduit::conduit ALIAS conduit)
set_target_properties(conduit PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    CXX_EXTENSIONS OFF
    CXX_SCAN_FOR_MODULES OFF
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    POSITION_INDEPENDENT_CODE ON)
target_compile_features(conduit PUBLIC cxx_std_23)
if(CONDUIT_UWP)
    # Public feature flag is also the contract used by applications that consume Conduit.
    target_compile_definitions(conduit PUBLIC CONDUIT_HAS_UWP=1
        WINAPI_FAMILY=WINAPI_FAMILY_APP _WIN32_WINNT=0x0A00)
    # Unlike the desktop backend, AppContainer code uses imported OS entry points.
    target_link_libraries(conduit PUBLIC d3d12 dxgi windowsapp runtimeobject)
endif()
target_include_directories(conduit
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")

set(_conduit_msvc_like OFF)
if(MSVC OR CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set(_conduit_msvc_like ON)
endif()
if(_conduit_msvc_like)
    set(_conduit_warnings /W4 /permissive- /Zc:__cplusplus /utf-8)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        list(APPEND _conduit_warnings -Wno-missing-field-initializers)
    endif()
    if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        list(APPEND _conduit_warnings /Zc:preprocessor /Zc:inline /bigobj /MP
            /wd4244 /wd4267 /wd4245 /wd4305 /wd4310 /wd4389
            /wd4456 /wd4457 /wd4458 /wd4459
            /wd4127 /wd4201 /wd4324 /wd4701 /wd4703 /wd4702 /wd4706 /wd5054)
    endif()
    if(CONDUIT_WARNINGS_AS_ERRORS)
        list(APPEND _conduit_warnings /WX)
    endif()
else()
    set(_conduit_warnings -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
    if(CONDUIT_WARNINGS_AS_ERRORS)
        list(APPEND _conduit_warnings -Werror)
    endif()
endif()
target_compile_options(conduit PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${_conduit_warnings}>")

if(CONDUIT_LTO AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC" AND CMAKE_CXX_COMPILER_ID MATCHES "Clang"
   AND NOT CMAKE_LINKER MATCHES "lld-link")
    message(STATUS "conduit: link-time optimization with clang-cl needs CMAKE_LINKER=lld-link, building without it")
    set(CONDUIT_LTO OFF)
endif()

if(CONDUIT_LTO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT _conduit_ipo OUTPUT _conduit_ipo_error LANGUAGES CXX)
    if(_conduit_ipo)
        set_target_properties(conduit PROPERTIES INTERPROCEDURAL_OPTIMIZATION ON)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND NOT APPLE AND NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
            target_link_options(conduit INTERFACE -fuse-ld=lld)
        endif()
    else()
        message(WARNING "conduit: link-time optimization unavailable: ${_conduit_ipo_error}")
    endif()
endif()

if(CONDUIT_CLANG_TIDY)
    find_program(CONDUIT_CLANG_TIDY_EXE NAMES clang-tidy-18 clang-tidy REQUIRED)
    set_target_properties(conduit PROPERTIES CXX_CLANG_TIDY "${CONDUIT_CLANG_TIDY_EXE}")
endif()

# one section per function and per variable, so a linker that drops unused sections (--gc-sections, /OPT:REF,
# -dead_strip) leaves out the backends and entry points an application never calls
if(_conduit_msvc_like)
    target_compile_options(conduit PRIVATE /Gy /Gw)
elseif(NOT APPLE AND NOT EMSCRIPTEN)
    target_compile_options(conduit PRIVATE -ffunction-sections -fdata-sections)
endif()

if(CONDUIT_UNITY_BUILD)
    set_target_properties(conduit PROPERTIES UNITY_BUILD ON UNITY_BUILD_MODE GROUP)
    # one unit per backend: each keeps its own platform headers and file-local names to itself
    foreach(source IN LISTS CONDUIT_SOURCES)
        if(source MATCHES "_impl\\.cpp$")
            set_source_files_properties("${source}" PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
        elseif(source MATCHES "^src/([a-z0-9_]+)/[^/]+\\.cpp$")
            set_source_files_properties("${source}" PROPERTIES UNITY_GROUP "${CMAKE_MATCH_1}")
        elseif(source MATCHES "^src/[^/]+\\.cpp$")
            set_source_files_properties("${source}" PROPERTIES UNITY_GROUP core)
        else()
            set_source_files_properties("${source}" PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
        endif()
    endforeach()
endif()

# a profile comes from running an instrumented build of the application (or tests/conduit_bench) through a
# typical session; measured on conduit_bench it trims a few percent from recording
if(CONDUIT_PGO)
    if(_conduit_msvc_like OR NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        message(WARNING "conduit: CONDUIT_PGO is set up for clang and gcc only, building without it")
    elseif(CONDUIT_PGO STREQUAL "generate")
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            target_compile_options(conduit PRIVATE -fprofile-instr-generate)
            target_link_options(conduit INTERFACE -fprofile-instr-generate)
        else()
            target_compile_options(conduit PRIVATE -fprofile-generate)
            target_link_options(conduit INTERFACE -fprofile-generate)
        endif()
    elseif(CONDUIT_PGO STREQUAL "use")
        if(NOT CONDUIT_PGO_DATA OR NOT EXISTS "${CONDUIT_PGO_DATA}")
            message(FATAL_ERROR "conduit: CONDUIT_PGO=use needs CONDUIT_PGO_DATA to point at an existing profile")
        endif()
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            target_compile_options(conduit PRIVATE "-fprofile-instr-use=${CONDUIT_PGO_DATA}"
                -Wno-profile-instr-unprofiled -Wno-profile-instr-out-of-date)
        else()
            target_compile_options(conduit PRIVATE "-fprofile-use=${CONDUIT_PGO_DATA}" -fprofile-correction
                -Wno-missing-profile)
        endif()
    else()
        message(FATAL_ERROR "conduit: CONDUIT_PGO must be empty, 'generate' or 'use'")
    endif()
endif()

if(NOT EMSCRIPTEN)
    find_package(Threads REQUIRED)
    target_link_libraries(conduit PUBLIC Threads::Threads)
endif()

if(WIN32)
    target_compile_definitions(conduit PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

foreach(api VULKAN D3D12 D3D11 METAL WEBGPU GLES)
    if(CONDUIT_${api})
        target_compile_definitions(conduit PUBLIC CONDUIT_HAS_${api}=1)
    endif()
endforeach()

if(CONDUIT_VULKAN)
    target_include_directories(conduit SYSTEM PRIVATE
        "${vulkan_headers_SOURCE_DIR}/include" "${volk_SOURCE_DIR}" "${vma_SOURCE_DIR}/include")
    target_compile_definitions(conduit PRIVATE VK_NO_PROTOTYPES)
    if(UNIX AND NOT APPLE)
        target_link_libraries(conduit PUBLIC ${CMAKE_DL_LIBS})
    endif()
endif()

if(CONDUIT_GLES)
    target_include_directories(conduit SYSTEM PRIVATE
        "${spirv_cross_SOURCE_DIR}" "${opengl_registry_SOURCE_DIR}/api" "${egl_registry_SOURCE_DIR}/api")
    # a private namespace: applications such as Perlin link their own SPIRV-Cross, and two copies of the same
    # symbols would collide at link time
    target_compile_definitions(conduit PRIVATE SPIRV_CROSS_NAMESPACE_OVERRIDE=conduit_spirv_cross)
    if(NOT EMSCRIPTEN)
        target_link_libraries(conduit PUBLIC ${CMAKE_DL_LIBS})
    else()
        # the canvas is "#canvas" unless CONDUIT_GLES_CANVAS is defined (a '#' in a CMake argument starts a comment)
        target_compile_options(conduit PUBLIC -fexceptions)
        target_link_options(conduit PUBLIC -fexceptions -sMAX_WEBGL_VERSION=2 -sFULL_ES3=1)
    endif()
endif()

if(CONDUIT_D3D12)
    target_include_directories(conduit SYSTEM PRIVATE
        "${directx_headers_SOURCE_DIR}/include" "${directx_headers_SOURCE_DIR}/include/directx"
        "${directx_headers_SOURCE_DIR}/include/dxguids" "${d3d12ma_SOURCE_DIR}/include" "${d3d12ma_SOURCE_DIR}/src")
endif()

if(_conduit_with_streamline)
    add_library(conduit_streamline OBJECT src/vendor/streamline.cpp)
    set_target_properties(conduit_streamline PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        CXX_SCAN_FOR_MODULES OFF
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        POSITION_INDEPENDENT_CODE ON)
    target_include_directories(conduit_streamline PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_include_directories(conduit_streamline SYSTEM PRIVATE "${streamline_SOURCE_DIR}/include")
    if(MINGW)
        target_include_directories(conduit_streamline SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/vendor/compat")
    endif()
    if(CONDUIT_VULKAN)
        target_include_directories(conduit_streamline SYSTEM PRIVATE "${vulkan_headers_SOURCE_DIR}/include")
    endif()
    target_compile_definitions(conduit_streamline PRIVATE
        CONDUIT_HAS_STREAMLINE=1 NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS
        $<$<BOOL:${CONDUIT_VULKAN}>:CONDUIT_HAS_VULKAN=1 VK_NO_PROTOTYPES>
        $<$<BOOL:${CONDUIT_D3D12}>:CONDUIT_HAS_D3D12=1>
        $<$<BOOL:${CONDUIT_D3D11}>:CONDUIT_HAS_D3D11=1>)
    target_compile_options(conduit_streamline PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${_conduit_warnings}>")
    if(CONDUIT_LTO AND _conduit_ipo)
        set_target_properties(conduit_streamline PROPERTIES INTERPROCEDURAL_OPTIMIZATION ON)
    endif()
    if(CONDUIT_CLANG_TIDY)
        set_target_properties(conduit_streamline PROPERTIES CXX_CLANG_TIDY "${CONDUIT_CLANG_TIDY_EXE}")
    endif()
    target_sources(conduit PRIVATE $<TARGET_OBJECTS:conduit_streamline>)
    target_compile_definitions(conduit PUBLIC CONDUIT_HAS_STREAMLINE=1)
endif()

if(CONDUIT_WEBGPU)
    if(EMSCRIPTEN)
        target_compile_options(conduit PUBLIC --use-port=emdawnwebgpu)
        target_link_options(conduit PUBLIC --use-port=emdawnwebgpu)
    else()
        target_include_directories(conduit SYSTEM PRIVATE
            $<BUILD_INTERFACE:${CONDUIT_WGPU_DIR}/include>
            $<BUILD_INTERFACE:${CONDUIT_WGPU_DIR}/include/webgpu>)
        target_link_libraries(conduit PUBLIC "${CONDUIT_WGPU_LIB}")
        if(WIN32)
            target_link_libraries(conduit PUBLIC ws2_32 userenv ntdll bcrypt d3dcompiler opengl32 gdi32 ole32 oleaut32 propsys runtimeobject)
        elseif(APPLE)
            target_link_libraries(conduit PUBLIC "-framework Metal" "-framework QuartzCore" "-framework Foundation"
                "-framework CoreFoundation" "-framework CoreGraphics" "-framework AppKit" "-framework IOSurface" "-framework Security" objc iconv)
        elseif(ANDROID)
            target_link_libraries(conduit PUBLIC android log m ${CMAKE_DL_LIBS})
        elseif(UNIX)
            target_link_libraries(conduit PUBLIC ${CMAKE_DL_LIBS} m)
        endif()
    endif()
endif()

if(CONDUIT_METAL)
    target_link_libraries(conduit PUBLIC "-framework Metal" "-framework QuartzCore" "-framework Foundation" "-framework CoreGraphics")
endif()

if(CONDUIT_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(CONDUIT_INSTALL)
    include(CMakePackageConfigHelpers)
    install(TARGETS conduit EXPORT conduit-targets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(DIRECTORY include/conduit DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(FILES tools/pack_shaders.py DESTINATION ${CMAKE_INSTALL_DATADIR}/conduit)
    install(FILES cmake/conduit_shaders.cmake DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/conduit)
    install(EXPORT conduit-targets NAMESPACE conduit:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/conduit)
    configure_package_config_file(cmake/conduit-config.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/conduit-config.cmake"
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/conduit)
    write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/conduit-config-version.cmake"
        COMPATIBILITY SameMinorVersion)
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/conduit-config.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/conduit-config-version.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/conduit)
endif()
