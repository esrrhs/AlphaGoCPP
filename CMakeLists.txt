cmake_minimum_required(VERSION 3.12)
project(AlphaGoCPP LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(MSVC)
  add_compile_options(/bigobj /utf-8)
else()
  set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
endif()

find_package(Threads REQUIRED)

find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

add_library(alphago STATIC
  src/go/board.cpp
  src/go/features.cpp
  src/go/agents.cpp
  src/algo/mcts.cpp
  src/algo/eval_actor.cpp
  src/algo/ppo.cpp
  src/algo/replay.cpp
  src/algo/rollout.cpp
  src/torch_nn/model.cpp
  src/torch_nn/ppo_models.cpp
  src/torch_nn/ppo_learner.cpp
  src/torch_nn/tensor_bridge.cpp
  src/torch_nn/checkpoint.cpp
)
target_include_directories(alphago PUBLIC src ${TORCH_INCLUDE_DIRS})
target_link_libraries(alphago PUBLIC Threads::Threads ${TORCH_LIBRARIES})

add_executable(alphago_train src/train_main.cpp)
target_link_libraries(alphago_train PRIVATE alphago)

add_executable(alphago_eval src/eval_main.cpp)
target_link_libraries(alphago_eval PRIVATE alphago)

enable_testing()
include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)
include(GoogleTest)

add_executable(test_board tests/test_board.cpp)
target_link_libraries(test_board PRIVATE alphago GTest::gtest_main)
gtest_discover_tests(test_board)

add_executable(test_features tests/test_features.cpp)
target_link_libraries(test_features PRIVATE alphago GTest::gtest_main)
gtest_discover_tests(test_features)

add_executable(test_mcts tests/test_mcts.cpp)
target_link_libraries(test_mcts PRIVATE alphago GTest::gtest_main)
gtest_discover_tests(test_mcts)

add_executable(test_model tests/test_model.cpp)
target_link_libraries(test_model PRIVATE alphago GTest::gtest_main)
gtest_discover_tests(test_model)

add_executable(test_ppo tests/test_ppo.cpp)
target_link_libraries(test_ppo PRIVATE alphago GTest::gtest_main)
gtest_discover_tests(test_ppo)
