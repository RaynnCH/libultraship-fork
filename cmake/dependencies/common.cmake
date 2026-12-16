include(FetchContent)

find_package(OpenGL QUIET)

#=================== ImGui ===================
set(imgui_fixes_and_config_patch_file ${CMAKE_CURRENT_SOURCE_DIR}/cmake/dependencies/patches/imgui-fixes-and-config.patch)
set(imgui_apply_patch_command ${CMAKE_COMMAND} -Dpatch_file=${imgui_fixes_and_config_patch_file} -Dwith_reset=TRUE -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/dependencies/git-patch.cmake)

FetchContent_Declare(
    ImGui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG v1.91.9b-docking
    PATCH_COMMAND ${imgui_apply_patch_command}
)
FetchContent_MakeAvailable(ImGui)
list(APPEND ADDITIONAL_LIB_INCLUDES ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)

add_library(ImGui STATIC)
set_property(TARGET ImGui PROPERTY CXX_STANDARD 20)

target_sources(ImGui
    PRIVATE
    ${imgui_SOURCE_DIR}/imgui_demo.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/imgui.cpp
)

target_sources(ImGui
    PRIVATE
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_sdl2.cpp
)

target_include_directories(ImGui PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends PRIVATE ${SDL2_INCLUDE_DIRS})

#=================== Vulkan backend deps (shaderc) ===================
# Runtime GLSL -> SPIR-V for the Fast3D combiner shaders. The NDK ships
# shaderc sources without CMake files, so fetch google/shaderc (Apache-2.0)
# plus its glslang (BSD-3-Clause) / SPIRV-Tools (Apache-2.0) / SPIRV-Headers
# dependencies at the revisions pinned by shaderc v2024.4's DEPS file, and
# point shaderc's third_party lookup at them. Everything is static and
# behind LUS_ENABLE_VULKAN, so non-Vulkan builds pay nothing.
if (LUS_ENABLE_VULKAN)
    target_sources(ImGui PRIVATE ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp)
    # Dynamic loading only (ImGui_ImplVulkan_LoadFunctions); no DT_NEEDED
    # on libvulkan, matching gfx_vulkan.cpp.
    target_compile_definitions(ImGui PRIVATE VK_NO_PROTOTYPES IMGUI_IMPL_VULKAN_NO_PROTOTYPES)

    set(SHADERC_SKIP_TESTS ON CACHE BOOL "" FORCE)
    set(SHADERC_SKIP_EXAMPLES ON CACHE BOOL "" FORCE)
    set(SHADERC_SKIP_INSTALL ON CACHE BOOL "" FORCE)
    set(SHADERC_SKIP_COPYRIGHT_CHECK ON CACHE BOOL "" FORCE)
    set(SHADERC_ENABLE_WERROR_COMPILE OFF CACHE BOOL "" FORCE)
    # HLSL support in glslang must stay ON even though only GLSL is
    # compiled: libshaderc_util calls TShader::setHlslIoMapping()
    # unconditionally, and that symbol only exists with ENABLE_HLSL.
    set(ENABLE_HLSL ON CACHE BOOL "" FORCE)
    set(ENABLE_GLSLANG_BINARIES OFF CACHE BOOL "" FORCE)
    set(GLSLANG_TESTS OFF CACHE BOOL "" FORCE)
    set(SPIRV_SKIP_TESTS ON CACHE BOOL "" FORCE)
    set(SPIRV_SKIP_EXECUTABLES ON CACHE BOOL "" FORCE)
    set(SPIRV_WERROR OFF CACHE BOOL "" FORCE)
    # No install/export rules for the shader compiler stack: glslang's
    # export set otherwise references SPIRV-Tools-opt, which is not
    # exported, and CMake generation fails.
    set(GLSLANG_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    set(SKIP_GLSLANG_INSTALL ON CACHE BOOL "" FORCE)
    set(SKIP_SPIRV_TOOLS_INSTALL ON CACHE BOOL "" FORCE)
    # shaderc sets GLSLANG_ENABLE_INSTALL to a generator expression that
    # CMake evaluates as truthy, so glslang install/export rules stay on;
    # with ENABLE_OPT on, its export set references SPIRV-Tools-opt and
    # generation fails. libshaderc links SPIRV-Tools-opt directly, so
    # glslang's own spirv-opt integration is not needed.
    set(ENABLE_OPT OFF CACHE BOOL "" FORCE)

    FetchContent_Declare(
        lus_glslang
        GIT_REPOSITORY https://github.com/KhronosGroup/glslang.git
        GIT_TAG a0995c49ebcaca2c6d3b03efbabf74f3843decdb
        SOURCE_SUBDIR cmake-populate-only
    )
    FetchContent_Declare(
        lus_spirv_headers
        GIT_REPOSITORY https://github.com/KhronosGroup/SPIRV-Headers.git
        GIT_TAG 3f17b2af6784bfa2c5aa5dbb8e0e74a607dd8b3b
        SOURCE_SUBDIR cmake-populate-only
    )
    FetchContent_Declare(
        lus_spirv_tools
        GIT_REPOSITORY https://github.com/KhronosGroup/SPIRV-Tools.git
        GIT_TAG 4d2f0b40bfe290dea6c6904dafdf7fd8328ba346
        SOURCE_SUBDIR cmake-populate-only
    )
    FetchContent_MakeAvailable(lus_glslang lus_spirv_headers lus_spirv_tools)

    set(SHADERC_GLSLANG_DIR "${lus_glslang_SOURCE_DIR}" CACHE STRING "" FORCE)
    set(SHADERC_SPIRV_HEADERS_DIR "${lus_spirv_headers_SOURCE_DIR}" CACHE STRING "" FORCE)
    set(SHADERC_SPIRV_TOOLS_DIR "${lus_spirv_tools_SOURCE_DIR}" CACHE STRING "" FORCE)

    FetchContent_Declare(
        shaderc
        GIT_REPOSITORY https://github.com/google/shaderc.git
        GIT_TAG v2024.4
    )
    FetchContent_MakeAvailable(shaderc)
endif()

# ========= StormLib =============
if(INCLUDE_MPQ_SUPPORT)
    set(stormlib_patch_file ${CMAKE_CURRENT_SOURCE_DIR}/cmake/dependencies/patches/stormlib-optimizations.patch)
    set(stormlib_apply_patch_command ${CMAKE_COMMAND} -Dpatch_file=${stormlib_patch_file} -Dwith_reset=TRUE -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/dependencies/git-patch.cmake)

    FetchContent_Declare(
        StormLib
        GIT_REPOSITORY https://github.com/ladislav-zezula/StormLib.git
        GIT_TAG v9.25
        PATCH_COMMAND ${stormlib_apply_patch_command}
    )
    FetchContent_MakeAvailable(StormLib)
    list(APPEND ADDITIONAL_LIB_INCLUDES ${stormlib_SOURCE_DIR}/src)
endif()

#=================== STB ===================
set(STB_DIR ${CMAKE_BINARY_DIR}/_deps/stb)
set(stb_url "https://github.com/nothings/stb/raw/0bc88af4de5fb022db643c2d8e549a0927749354/stb_image.h")
set(stb_expected_hash c54b15a689e6a1f32c75e2ec23afa442e3e0e37e894b73c1974d08679b20dd5c)

# file(DOWNLOAD) does not report error pages or truncated bodies, so verify the hash and retry.
set(stb_verified FALSE)
if(EXISTS "${STB_DIR}/stb_image.h")
    file(SHA256 "${STB_DIR}/stb_image.h" stb_actual_hash)
    if(stb_actual_hash STREQUAL "${stb_expected_hash}")
        set(stb_verified TRUE)
    endif()
endif()

foreach(stb_attempt RANGE 1 4)
    if(stb_verified)
        break()
    endif()
    if(stb_attempt GREATER 1)
        message(STATUS "Retrying stb_image.h download (attempt ${stb_attempt})")
        execute_process(COMMAND ${CMAKE_COMMAND} -E sleep 3)
    endif()
    file(DOWNLOAD "${stb_url}" "${STB_DIR}/stb_image.h" STATUS stb_status)
    file(SHA256 "${STB_DIR}/stb_image.h" stb_actual_hash)
    if(stb_actual_hash STREQUAL "${stb_expected_hash}")
        set(stb_verified TRUE)
    else()
        list(GET stb_status 1 stb_error)
        message(STATUS "stb_image.h download failed: ${stb_error}")
    endif()
endforeach()

if(NOT stb_verified)
    message(FATAL_ERROR "Failed to download a valid stb_image.h from ${stb_url}")
endif()

file(WRITE "${STB_DIR}/stb_impl.c" "#define STB_IMAGE_IMPLEMENTATION\n#include \"stb_image.h\"")

add_library(stb STATIC)

target_sources(stb PRIVATE
    ${STB_DIR}/stb_image.h
    ${STB_DIR}/stb_impl.c
)

target_include_directories(stb PUBLIC ${STB_DIR})
list(APPEND ADDITIONAL_LIB_INCLUDES ${STB_DIR})

#=================== libgfxd ===================
if (GFX_DEBUG_DISASSEMBLER)
    FetchContent_Declare(
        libgfxd
        GIT_REPOSITORY https://github.com/glankk/libgfxd.git
        GIT_TAG 008f73dca8ebc9151b205959b17773a19c5bd0da
    )
    FetchContent_MakeAvailable(libgfxd)

    add_library(libgfxd STATIC)
    set_property(TARGET libgfxd PROPERTY C_STANDARD 11)

    target_sources(libgfxd PRIVATE
        ${libgfxd_SOURCE_DIR}/gbi.h
        ${libgfxd_SOURCE_DIR}/gfxd.h
        ${libgfxd_SOURCE_DIR}/priv.h
        ${libgfxd_SOURCE_DIR}/gfxd.c
        ${libgfxd_SOURCE_DIR}/uc.c
        ${libgfxd_SOURCE_DIR}/uc_f3d.c
        ${libgfxd_SOURCE_DIR}/uc_f3db.c
        ${libgfxd_SOURCE_DIR}/uc_f3dex.c
        ${libgfxd_SOURCE_DIR}/uc_f3dex2.c
        ${libgfxd_SOURCE_DIR}/uc_f3dexb.c
    )

    target_include_directories(libgfxd PUBLIC ${libgfxd_SOURCE_DIR})
endif()

#======== thread-pool ========
FetchContent_Declare(
    ThreadPool
    GIT_REPOSITORY https://github.com/bshoshany/thread-pool.git
    GIT_TAG v4.1.0
)
FetchContent_MakeAvailable(ThreadPool)

list(APPEND ADDITIONAL_LIB_INCLUDES ${threadpool_SOURCE_DIR}/include)

#=========== prism ===========
option(PRISM_STANDALONE "Build prism as a standalone library" OFF)
FetchContent_Declare(
    prism
    GIT_REPOSITORY https://github.com/KiritoDv/prism-processor.git
    GIT_TAG 1de054450e7b3c5f777d2e3dfcb228ad120c329d
)
FetchContent_MakeAvailable(prism)

# prism's CMakeLists.txt calls cmake_minimum_required(VERSION <3.10), which causes
# CMake to explicitly set CMP0141=OLD in prism's scope (cmake_policy(VERSION) disables
# all policies newer than the specified version).  With CMP0141=OLD the compile
# template always appends "/Fd <target>.pdb /FS" to every compile command.  sccache
# parses the command line, sees "/Fd prism.pdb", and expects that file to exist after
# compilation.  When our /Z7 override wins (no PDB written) sccache aborts with
# "failed to open file prism.pdb".
#
# The simplest fix is to compile prism without sccache at all (clear the launcher).
# With the launcher cleared, cl.exe compiles prism directly; /Z7 (embedded debug info)
# is still applied so no PDB file is written and no race over a shared .pdb occurs.
if(MSVC AND TARGET prism)
    set_target_properties(prism PROPERTIES
        C_COMPILER_LAUNCHER   ""
        CXX_COMPILER_LAUNCHER ""
    )
    target_compile_options(prism PRIVATE $<$<CONFIG:Debug>:/Z7>)
endif()

#=========== monocypher ===========
FetchContent_Declare(
    monocypher
    GIT_REPOSITORY https://github.com/LoupVaillant/Monocypher.git
    GIT_TAG 0d85f98c9d9b0227e42cf795cb527dff372b40a4
)
FetchContent_MakeAvailable(monocypher)

add_library(monocypher STATIC)
set_property(TARGET monocypher PROPERTY C_STANDARD 11)

target_sources(monocypher PRIVATE
    ${monocypher_SOURCE_DIR}/src/monocypher.c
    ${monocypher_SOURCE_DIR}/src/optional/monocypher-ed25519.c
)

target_include_directories(monocypher PUBLIC 
    ${monocypher_SOURCE_DIR}/src
    ${monocypher_SOURCE_DIR}/src/optional
)

#=========== libtcc ===========
if(ENABLE_SCRIPTING)

FetchContent_Declare(
    tinycc
    GIT_REPOSITORY https://github.com/TinyCC/tinycc.git
    GIT_TAG        mob
)

FetchContent_MakeAvailable(tinycc)
if(NOT TARGET libtcc)
    if(NOT EXISTS "${tinycc_SOURCE_DIR}/config.h")
        message(STATUS "Configuring TinyCC to generate config.h...")
        if(WIN32)
            execute_process(
                COMMAND cmd /c build-tcc.bat -c cl
                WORKING_DIRECTORY "${tinycc_SOURCE_DIR}/win32"
                RESULT_VARIABLE tcc_config_result
            )
        else()
            execute_process(
                COMMAND ./configure
                WORKING_DIRECTORY "${tinycc_SOURCE_DIR}"
                RESULT_VARIABLE tcc_config_result
            )
        endif()

        if(NOT tcc_config_result EQUAL 0)
            message(WARNING "TinyCC configuration script returned non-zero. The build might fail.")
        endif()

        if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
            message(STATUS "iOS target detected: Disabling CONFIG_CODESIGN...")
            file(APPEND "${tinycc_SOURCE_DIR}/config.h" "\n/* Force disable code signing for iOS cross-compilation */\n#undef CONFIG_CODESIGN\n")
        endif()
    endif()

    if(CMAKE_CROSSCOMPILING)
        find_program(HOST_C_COMPILER NAMES cc clang gcc REQUIRED)
        set(C2STR_EXE "${tinycc_BINARY_DIR}/tcc_c2str_host")
        if(CMAKE_HOST_WIN32)
            set(C2STR_EXE "${C2STR_EXE}.exe")
        endif()

        set(SIGN_COMMAND "")
        if(CMAKE_HOST_APPLE)
            set(SIGN_COMMAND COMMAND codesign -f -s - "${C2STR_EXE}")
        endif()

        add_custom_command(
            OUTPUT "${C2STR_EXE}"
            COMMAND ${CMAKE_COMMAND} -E env --unset=SDKROOT --unset=IPHONEOS_DEPLOYMENT_TARGET --unset=TVOS_DEPLOYMENT_TARGET
                    ${HOST_C_COMPILER} -DC2STR -o "${C2STR_EXE}" "${tinycc_SOURCE_DIR}/conftest.c"
            ${SIGN_COMMAND}
            DEPENDS "${tinycc_SOURCE_DIR}/conftest.c"
            COMMENT "Compiling host tool c2str natively..."
        )

        add_custom_command(
            OUTPUT "${tinycc_BINARY_DIR}/tccdefs_.h"
            COMMAND "${C2STR_EXE}" "${tinycc_SOURCE_DIR}/include/tccdefs.h" "${tinycc_BINARY_DIR}/tccdefs_.h"
            DEPENDS "${tinycc_SOURCE_DIR}/include/tccdefs.h" "${C2STR_EXE}"
            COMMENT "Generating tccdefs_.h for TinyCC (Cross-compiling)..."
        )
    else()
        add_executable(tcc_c2str "${tinycc_SOURCE_DIR}/conftest.c")
        target_compile_definitions(tcc_c2str PRIVATE C2STR)
        target_include_directories(tcc_c2str PRIVATE "${tinycc_SOURCE_DIR}")

        if(APPLE)
            set_target_properties(tcc_c2str PROPERTIES
                CODE_SIGNING_ALLOWED NO
                CODE_SIGNING_REQUIRED NO
                XCODE_ATTRIBUTE_CODE_SIGNING_ALLOWED "NO"
                XCODE_ATTRIBUTE_CODE_SIGNING_REQUIRED "NO"
                XCODE_ATTRIBUTE_CODE_SIGN_IDENTITY ""
                XCODE_ATTRIBUTE_DEVELOPMENT_TEAM ""
            )
        endif()

        add_custom_command(
            OUTPUT "${tinycc_BINARY_DIR}/tccdefs_.h"
            COMMAND tcc_c2str "${tinycc_SOURCE_DIR}/include/tccdefs.h" "${tinycc_BINARY_DIR}/tccdefs_.h"
            DEPENDS "${tinycc_SOURCE_DIR}/include/tccdefs.h" tcc_c2str
            COMMENT "Generating tccdefs_.h for TinyCC..."
        )
    endif()

    # libtcc is LGPL; keep it as a shared library so consumers link against it
    # dynamically rather than incorporating it into their binary.
    set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
    add_library(libtcc SHARED
        "${tinycc_SOURCE_DIR}/libtcc.c"
        "${tinycc_BINARY_DIR}/tccdefs_.h"
    )

    add_library(libtcc1 STATIC
        "${tinycc_SOURCE_DIR}/lib/libtcc1.c"
    )
    
    target_include_directories(libtcc1 PRIVATE 
        "${tinycc_SOURCE_DIR}"
        "${tinycc_BINARY_DIR}"
    )

    if(MSVC)
        if(CMAKE_GENERATOR_PLATFORM MATCHES "ARM64" OR CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|aarch64")
            target_compile_definitions(libtcc1 PRIVATE __aarch64__ _WIN64)
            target_compile_definitions(libtcc  PRIVATE __aarch64__ TCC_TARGET_ARM64 _WIN64)
        else()
            target_compile_definitions(libtcc1 PRIVATE __x86_64__ _WIN64)
            target_compile_definitions(libtcc  PRIVATE __x86_64__ TCC_TARGET_X86_64 _WIN64)
        endif()
        target_compile_definitions(libtcc1 PRIVATE "__faststorefence=__faststorefence_tcc_unused")
        # MSVC's <assert.h> defines `__assert`, which collides with TCC's internal
        # `__assert` symbol. Rename TCC's use the same way `__faststorefence` is above.
        target_compile_definitions(libtcc PRIVATE "__assert=__assert_tcc_unused")
    endif()

    set(TCC_SAFE_INCLUDE_DIR "${tinycc_BINARY_DIR}/safe_include")
    configure_file(
        "${tinycc_SOURCE_DIR}/libtcc.h"
        "${TCC_SAFE_INCLUDE_DIR}/libtcc.h"
        COPYONLY
    )

    target_include_directories(libtcc PRIVATE
        "${tinycc_SOURCE_DIR}"
        "${tinycc_BINARY_DIR}"
    )
    target_include_directories(libtcc PUBLIC
        $<BUILD_INTERFACE:${TCC_SAFE_INCLUDE_DIR}>
    )

    if(ANDROID)
        target_link_libraries(libtcc PRIVATE dl m)
    elseif(UNIX AND NOT APPLE)
        target_link_libraries(libtcc PRIVATE dl m pthread)
    endif()
    
    set_target_properties(libtcc  PROPERTIES OUTPUT_NAME "tcc")
    set_target_properties(libtcc1 PROPERTIES OUTPUT_NAME "tcc1")

    if(APPLE)
        set_target_properties(libtcc libtcc1 PROPERTIES
            CODE_SIGNING_ALLOWED NO
            CODE_SIGNING_REQUIRED NO
            XCODE_ATTRIBUTE_CODE_SIGNING_ALLOWED "NO"
            XCODE_ATTRIBUTE_CODE_SIGNING_REQUIRED "NO"
            XCODE_ATTRIBUTE_CODE_SIGN_IDENTITY ""
            XCODE_ATTRIBUTE_DEVELOPMENT_TEAM ""
        )
    endif()
endif()

endif() # ENABLE_SCRIPTING