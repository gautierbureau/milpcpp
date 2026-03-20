cmake_minimum_required(VERSION 3.20)
project(milpcpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ── Compiler warnings ─────────────────────────────────────────────────────────
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -Wpedantic -Wno-unused-parameter)
elseif(MSVC)
    add_compile_options(/W4)
endif()

# ── Core library (solver-agnostic) ────────────────────────────────────────────
add_library(milpcpp_core STATIC src/model.cpp)
target_include_directories(milpcpp_core
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
           $<INSTALL_INTERFACE:include>
)

# ── HiGHS backend (ON by default — free, no licence needed) ──────────────────
option(MILPCPP_ENABLE_HIGHS "Build the HiGHS solver backend" ON)

if(MILPCPP_ENABLE_HIGHS)
    find_package(HiGHS QUIET)

    if(HiGHS_FOUND)
        message(STATUS "Found HiGHS via find_package")
        set(HIGHS_TARGET highs::highs)
    else()
        message(STATUS "HiGHS not found locally — downloading v1.7.2 via FetchContent")
        include(FetchContent)
        FetchContent_Declare(highs
            GIT_REPOSITORY https://github.com/ERGO-Code/HiGHS.git
            GIT_TAG        v1.7.2
        )
        set(FAST_BUILD   ON  CACHE BOOL "" FORCE)
        set(ZLIB         OFF CACHE BOOL "" FORCE)
        set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(highs)
        set(HIGHS_TARGET highs)
    endif()

    add_library(milpcpp_highs STATIC backends/highs/highs_backend.cpp)
    target_include_directories(milpcpp_highs
        PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/backends/highs>
               $<INSTALL_INTERFACE:backends/highs>
    )
    target_link_libraries(milpcpp_highs
        PUBLIC  milpcpp_core
        PRIVATE ${HIGHS_TARGET}
    )
    target_compile_definitions(milpcpp_highs PUBLIC MILPCPP_HAS_HIGHS)
    message(STATUS "HiGHS backend: enabled")
endif()

# ── Xpress backend (optional) ────────────────────────────────────────────────
option(MILPCPP_ENABLE_XPRESS "Build the Xpress solver backend" OFF)

if(MILPCPP_ENABLE_XPRESS)
    if(NOT DEFINED XPRESS_DIR)
        if(DEFINED ENV{XPRESSDIR})
            set(XPRESS_DIR "$ENV{XPRESSDIR}")
        else()
            message(FATAL_ERROR "Set -DXPRESS_DIR= or XPRESSDIR env variable.")
        endif()
    endif()
    find_path(XPRESS_INCLUDE_DIR NAMES xprs.h
              PATHS "${XPRESS_DIR}/include" NO_DEFAULT_PATH)
    find_library(XPRESS_LIBRARY NAMES xprs libxprs
                 PATHS "${XPRESS_DIR}/lib"
                       "${XPRESS_DIR}/lib/linux64"
                       "${XPRESS_DIR}/lib/win64"
                 NO_DEFAULT_PATH)
    if(NOT XPRESS_INCLUDE_DIR OR NOT XPRESS_LIBRARY)
        message(FATAL_ERROR "Cannot find Xpress under ${XPRESS_DIR}")
    endif()
    add_library(Xpress::xprs UNKNOWN IMPORTED)
    set_target_properties(Xpress::xprs PROPERTIES
        IMPORTED_LOCATION             "${XPRESS_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${XPRESS_INCLUDE_DIR}"
    )
    add_library(milpcpp_xpress STATIC backends/xpress/xpress_backend.cpp)
    target_include_directories(milpcpp_xpress
        PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/backends/xpress>
    )
    target_link_libraries(milpcpp_xpress
        PUBLIC  milpcpp_core
        PRIVATE Xpress::xprs
    )
    target_compile_definitions(milpcpp_xpress PUBLIC MILPCPP_HAS_XPRESS)
    message(STATUS "Xpress backend: enabled (${XPRESS_DIR})")
endif()

# ── Tests ─────────────────────────────────────────────────────────────────────
enable_testing()

# Core unit tests — no solver needed, always built.
add_executable(test_core tests/test_model_data.cpp)
target_link_libraries(test_core PRIVATE milpcpp_core)
set_target_properties(test_core PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
add_test(NAME core COMMAND test_core)

# HiGHS integration tests.
if(MILPCPP_ENABLE_HIGHS)
    add_executable(test_highs tests/test_highs.cpp)
    target_include_directories(test_highs PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(test_highs PRIVATE milpcpp_highs)
    set_target_properties(test_highs PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    add_test(NAME highs COMMAND test_highs)
endif()

# Xpress integration tests.
if(MILPCPP_ENABLE_XPRESS)
    add_executable(test_xpress tests/test_xpress.cpp)
    target_include_directories(test_xpress PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(test_xpress PRIVATE milpcpp_xpress)
    set_target_properties(test_xpress PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    add_test(NAME xpress COMMAND test_xpress)
endif()

# ── SIP framework (requires HiGHS or any LP backend) ─────────────────────────

if(MILPCPP_ENABLE_HIGHS)
    add_library(milpcpp_sip STATIC sip/bf_solver.cpp)
    target_include_directories(milpcpp_sip
        PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    )
    target_link_libraries(milpcpp_sip PUBLIC milpcpp_highs)

    add_executable(sip_chebyshev examples/sip_chebyshev.cpp)
    target_include_directories(sip_chebyshev PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(sip_chebyshev PRIVATE milpcpp_sip)
    set_target_properties(sip_chebyshev PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()

# ── Examples ─────────────────────────────────────────────────────────────────

if(MILPCPP_ENABLE_HIGHS)
    add_executable(dc_opf_2bus examples/dc_opf_2bus.cpp)
    target_include_directories(dc_opf_2bus PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(dc_opf_2bus PRIVATE milpcpp_highs)
    set_target_properties(dc_opf_2bus PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

    add_executable(sip_bnf_framework examples/sip_bnf_framework.cpp)
    target_include_directories(sip_bnf_framework PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(sip_bnf_framework PRIVATE milpcpp_highs)
    set_target_properties(sip_bnf_framework PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()

# ── Summary ───────────────────────────────────────────────────────────────────
message(STATUS "")
message(STATUS "milpcpp | HiGHS:${MILPCPP_ENABLE_HIGHS}  Xpress:${MILPCPP_ENABLE_XPRESS}")
message(STATUS "  cmake -B build && cmake --build build -j")
message(STATUS "  ./build/test_core      # no solver")
message(STATUS "  ./build/test_highs     # requires HiGHS")
message(STATUS "  ctest --test-dir build # run all")
message(STATUS "")
