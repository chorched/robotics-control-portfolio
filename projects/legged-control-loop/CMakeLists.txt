cmake_minimum_required(VERSION 3.22)
project(legged_control_loop LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(Threads REQUIRED)

# Everything the loop needs that knows neither ROS nor the simulator.
add_library(control_core STATIC src/periodic_loop.cpp src/policy.cpp)
target_include_directories(control_core PUBLIC include)
target_link_libraries(control_core PUBLIC Eigen3::Eigen yaml-cpp::yaml-cpp Threads::Threads)

# MuJoCo is not packaged for ROS: point MUJOCO_DIR at an unpacked release.
set(MUJOCO_DIR "$ENV{MUJOCO_DIR}" CACHE PATH "Unpacked MuJoCo release (include/, lib/)")
find_path(MUJOCO_INCLUDE mujoco/mujoco.h PATHS ${MUJOCO_DIR}/include REQUIRED)
find_library(MUJOCO_LIBRARY mujoco PATHS ${MUJOCO_DIR}/lib REQUIRED)

# DAQP, the QP solver, is built from its C sources: point DAQP_DIR at the directory with include/ and src/.
set(DAQP_DIR "$ENV{DAQP_DIR}" CACHE PATH "DAQP C sources")
if(NOT EXISTS ${DAQP_DIR}/include/api.h)
  message(FATAL_ERROR "DAQP_DIR does not contain include/api.h")
endif()
set(daqp_sources api avi auxiliary bnb daqp daqp_prox eq_elim factorization hierarchical presolve utils)
list(TRANSFORM daqp_sources PREPEND ${DAQP_DIR}/src/)
list(TRANSFORM daqp_sources APPEND .c)
add_library(daqp STATIC ${daqp_sources})
target_include_directories(daqp SYSTEM PUBLIC ${DAQP_DIR}/include)
target_compile_options(daqp PRIVATE -w)

add_library(control_sim STATIC src/controller.cpp src/plant.cpp src/episode.cpp src/realtime.cpp src/qp.cpp src/robot_model.cpp
  src/convex_mpc.cpp src/whole_body.cpp src/trot_controller.cpp)
target_include_directories(control_sim SYSTEM PUBLIC ${MUJOCO_INCLUDE})
target_link_libraries(control_sim PUBLIC control_core ${MUJOCO_LIBRARY} PRIVATE daqp)

add_executable(lockstep_exam apps/lockstep_exam.cpp)
target_link_libraries(lockstep_exam control_sim)
add_executable(realtime_exam apps/realtime_exam.cpp)
target_link_libraries(realtime_exam control_sim)

find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)
add_executable(loop_node apps/loop_node.cpp)
target_link_libraries(loop_node control_sim rclcpp::rclcpp ${geometry_msgs_TARGETS} ${sensor_msgs_TARGETS} ${nav_msgs_TARGETS} ${diagnostic_msgs_TARGETS})
install(TARGETS lockstep_exam realtime_exam loop_node DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_core test/test_core.cpp)
  target_link_libraries(test_core control_core)
  ament_add_gtest(test_sim test/test_sim.cpp TIMEOUT 120)
  target_link_libraries(test_sim control_sim)
  ament_add_gtest(test_alloc test/test_alloc.cpp)
  target_link_libraries(test_alloc control_sim)
  ament_add_gtest(test_trot test/test_trot.cpp)
  target_link_libraries(test_trot control_sim)
endif()

ament_package()
